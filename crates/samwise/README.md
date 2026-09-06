# samwise

The **library** crate of [Samwise](https://github.com/Theoistic/Samwise), a
[SuperBPE](https://arxiv.org/abs/2503.13423) tokenizer trainer and runtime in
pure Rust. Add it to embed tokenizer training, encoding and decoding in your own
program. Looking for the command-line tool instead? That is the
[`samwise-cli`](https://crates.io/crates/samwise-cli) crate, which installs the
`samwise` binary and is built on this library.

```bash
cargo add samwise
```

## What it does

Classic byte-level BPE never merges across whitespace, so `"by the way"` is
always at least three tokens. SuperBPE trains in two stages over one id space:
ordinary subword merges first, then merges that cross word boundaries, so
frequent phrases become single tokens. The result is still a plain byte-level
BPE model: every byte sequence round-trips exactly, and it exports to a
Hugging Face `tokenizer.json`.

## Quick start

```rust
use samwise::{corpus, train, EncodeOptions, Silent, Tokenizer, TrainConfig};

fn main() -> samwise::Result<()> {
    // Any Vec<String> is a corpus; `corpus` loads JSONL / text files with sampling.
    let texts = corpus::load_file("corpus.jsonl", "text", 0, &mut Silent)?;

    let cfg = TrainConfig { vocab_size: 32_768, transition: 0.8, ..TrainConfig::default() };
    let model = train(&cfg, texts, &mut Silent)?;
    model.save("my-32k.samwise")?;
    model.export_hf("my-32k-hf/", true)?; // tokenizer.json + tokenizer_config.json

    let tok = Tokenizer::from_model(model)?;
    let ids = tok.encode("by the way, this is one token now")?;
    assert_eq!(tok.decode(&ids, false)?, "by the way, this is one token now");

    // Per-token text and byte spans; BOS/EOS; BPE-dropout; special-token policy.
    for t in tok.tokenize("in the middle of the night")? {
        println!("{:>6} {:?} {}..{}", t.id, t.text, t.start, t.end);
    }
    let enc = tok.encode_with("prompt", &EncodeOptions::text().with_bos().with_eos())?;
    println!("{:?}", enc.ids);
    Ok(())
}
```

## API map

| Type / function | Purpose |
|---|---|
| `train(&TrainConfig, Vec<String>, &mut dyn Reporter) -> Model` | The two-stage trainer. Progress arrives as `Event`s; pass `Silent` or a closure. |
| `Model` | The packed `.samwise` file: dense vocab, merges as id pairs, special tokens, pre-tokenizer regex, optional chat template and metadata. `save` / `load` / `to_bytes` / `from_bytes`, `export_hf`, `validate`, `superwords`. |
| `Tokenizer` | The runtime. `encode`, `encode_with(&EncodeOptions)` (special-token handling, BOS/EOS, dropout, byte offsets), `encode_batch`, `tokenize`, `decode`, `decode_bytes`, `encode_chat`. `Send + Sync`. |
| `EncodeOptions` / `SpecialHandling` | Literal special tokens in input are **text** by default (the safe choice); opt into matching, an allow-list, or an error. |
| `StreamDecoder` | Incremental decoding for generation loops; never emits a half-finished UTF-8 sequence. |
| `extend(&Model, &ExtendConfig, Vec<String>, ..)` | Grow a trained vocabulary from a new corpus; existing ids stay put. |
| `Model::prune(keep)` | Drop unused tokens and renumber, with an id remap. Token strings for any text are unchanged. |
| `corpus::load_with(&paths, &LoadOptions, ..)` | JSONL / ShareGPT / OpenAI / plain-text loading with `head`, `uniform` or `coverage` (rare-word) sampling and dedup. |
| `analyze(&paths, field, slices, ..) -> CorpusReport` | Is the corpus shuffled? Duplicates? Long-tail load? With plain-language warnings. |
| `TrainSpec` | The YAML/JSON config schema shared with the CLI (serde). |
| `Preset` | Named pre-tokenizer regex pairs: `default`, `cl100k`, `single-digit`. |
| `render_chat_template` / `ChatMessage` | Jinja chat templates with `transformers` conventions, rendered in Rust (feature `chat`, on by default). |
| `hf` | `tokenizer.json` + `tokenizer_config.json` export. |

## Features

- `chat` (default) — chat-template rendering via `minijinja`. Disable with
  `default-features = false` to drop the Jinja dependency.

Pure Rust: the `tokenizers` dependency is built with its `fancy-regex` backend,
so no C toolchain is required.

Full documentation, the CLI, measurements and the file-format description live
in the [repository README](https://github.com/Theoistic/Samwise#readme).

## License

MIT.
