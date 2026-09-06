//! Train a tiny SuperBPE tokenizer in memory, then encode and decode with it.
//!
//! ```sh
//! cargo run -p samwise --example basic
//! ```

use samwise::{train, Event, Tokenizer, TrainConfig};

fn main() -> samwise::Result<()> {
    // Any Vec<String> works as a corpus; see `samwise::corpus` for file loading.
    let sentences = [
        "the quick brown fox jumps over the lazy dog",
        "by the way, the quick brown fox is back",
        "on the other hand, the dog was very excited",
        "as a matter of fact, it's one of the best",
    ];
    let texts: Vec<String> = (0..200).map(|i| sentences[i % sentences.len()].to_string()).collect();

    let cfg = TrainConfig { vocab_size: 512, transition: 0.7, min_frequency: 1, ..TrainConfig::default() };
    let model = train(&cfg, texts, &mut |ev: Event| {
        if let Event::MergesDone { stage, learned, .. } = ev {
            eprintln!("{}: {learned} merges", stage.label());
        }
    })?;

    println!("vocab: {} tokens, {} superwords", model.vocab_size(), model.superwords().count());
    for (id, s) in model.superwords().take(8) {
        println!("  {id:>4}  {:?}", samwise::bytelevel::token_to_text(s));
    }

    let tok = Tokenizer::from_model(model)?;
    let text = "by the way, the quick brown fox is back";
    let tokens = tok.tokenize(text)?;
    println!("\n{text:?} -> {} tokens", tokens.len());
    for t in &tokens {
        println!("  {:>4}  {:?}", t.id, t.text);
    }
    let ids: Vec<u32> = tokens.iter().map(|t| t.id).collect();
    assert_eq!(tok.decode(&ids, false)?, text);
    Ok(())
}
