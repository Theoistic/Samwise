//! End-to-end: train on a small synthetic corpus, save, reload, encode/decode,
//! export to Hugging Face format and check the exported pipeline agrees.

use samwise::bytelevel::word_count;
use samwise::{
    train, ChatMessage, EncodeOptions, Event, Model, Silent, StreamDecoder, Tokenizer, TrainConfig,
};

/// A deterministic synthetic corpus: varied enough to fill a 600-token vocab,
/// with a few fixed phrases frequent enough for stage 2 to learn as superwords.
fn corpus() -> Vec<String> {
    const WORDS: &[&str] = &[
        "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "night", "barked", "story", "matter",
        "fact", "best", "hand", "excited", "river", "mountain", "castle", "garden", "silver", "golden",
        "whisper", "thunder", "window", "letter", "morning", "evening", "travel", "return", "journey",
        "kingdom", "shadow", "candle", "harbour", "village", "Dragon", "Knight", "Queen", "Wizard", "42",
        "1999", "7", "running", "walked", "sings",
    ];
    const PHRASES: &[&str] = &["by the way", "as a matter of fact", "on the other hand", "in the end"];
    let mut seed: u64 = 0x5EED_1234_ABCD;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut out = Vec::new();
    for i in 0..3000 {
        let mut s = String::new();
        if i % 3 == 0 {
            s.push_str(PHRASES[(next() % PHRASES.len() as u64) as usize]);
            s.push_str(", ");
        }
        let n = 4 + (next() % 8) as usize;
        for j in 0..n {
            if j > 0 {
                s.push(' ');
            }
            s.push_str(WORDS[(next() % WORDS.len() as u64) as usize]);
        }
        s.push_str(if next() % 2 == 0 { "." } else { "!" });
        if i % 50 == 0 {
            s.push_str(" こんにちは世界 — héllo");
        }
        out.push(s);
    }
    out
}

fn small_config() -> TrainConfig {
    TrainConfig { vocab_size: 600, transition: 0.7, min_frequency: 1, ..TrainConfig::default() }
}

#[test]
fn trains_saves_reloads_and_roundtrips() {
    let cfg = small_config();
    let model = train(&cfg, corpus(), &mut Silent).unwrap();
    assert_eq!(model.vocab_size(), 600, "final vocab is exactly what was asked for");
    assert_eq!(model.special_tokens.len(), 4);
    assert_eq!(model.eos_id(), Some(599));
    assert_eq!(model.unk_id(), Some(596));
    assert_eq!(model.metadata["algorithm"], "superbpe");

    // Superwords exist and respect the 3-word cap.
    let supers: Vec<&str> = model.superwords().map(|(_, s)| s).collect();
    assert!(!supers.is_empty(), "stage 2 should have produced multi-word tokens");
    assert!(supers.iter().all(|s| word_count(s) <= 3), "cap violated: {supers:?}");

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.samwise");
    model.save(&path).unwrap();
    let back = Model::load(&path).unwrap();
    assert_eq!(back, model);

    let tok = Tokenizer::load(&path).unwrap();
    for text in [
        "by the way, the quick brown fox is back",
        "Totally unseen text with CAPITALS, numbers 9876543 and émojis 🦊🐶.",
        "  leading spaces\n\nand\tblank lines  ",
        "こんにちは世界",
    ] {
        let ids = tok.encode(text).unwrap();
        assert!(!ids.is_empty());
        assert_eq!(tok.decode(&ids, false).unwrap(), text, "roundtrip of {text:?}");
    }

    // A frequent phrase becomes one token.
    let ids = tok.encode("by the way").unwrap();
    assert!(
        ids.len() <= 2,
        "expected a superword for 'by the way', got {:?}",
        tok.tokenize("by the way").unwrap()
    );

    // Literal specials are text by default; with `matching_specials` they
    // encode atomically and can be skipped on decode.
    let text = "<|BOS|>hello<|EOS|>";
    let as_text = tok.encode(text).unwrap();
    assert!(!as_text.contains(&598) && !as_text.contains(&599), "{as_text:?}");
    assert_eq!(tok.decode(&as_text, false).unwrap(), text);
    let ids = tok.encode_with(text, &EncodeOptions::matching_specials()).unwrap().ids;
    assert_eq!(ids.first(), Some(&598));
    assert_eq!(ids.last(), Some(&599));
    assert_eq!(tok.decode(&ids, true).unwrap(), "hello");
    assert_eq!(tok.decode(&ids, false).unwrap(), text);
    // Allow-list: only EOS is recognised; BOS stays text.
    let ids = tok.encode_with(text, &EncodeOptions::text().allow("<|EOS|>")).unwrap().ids;
    assert_eq!(ids.last(), Some(&599));
    assert!(!ids.contains(&598));
    assert!(tok.encode_with(text, &EncodeOptions::text().allow("<|nope|>")).is_err());
    // Error mode refuses unexpected specials but honours the allow-list.
    assert!(tok.encode_with(text, &EncodeOptions::rejecting_specials()).is_err());
    assert!(tok.encode_with("plain", &EncodeOptions::rejecting_specials()).is_ok());
    assert!(tok.encode_with("x<|EOS|>", &EncodeOptions::rejecting_specials().allow("<|EOS|>")).is_ok());

    // Offsets are char-aligned byte spans in order, covering the input; a token
    // holding part of a multi-byte character reports that whole character's
    // span, so its bytes are a sub-slice of the span.
    let text = "héllo wörld, 🦊 by the way!";
    let enc = tok.encode_with(text, &EncodeOptions::text().with_bos().with_eos()).unwrap();
    assert_eq!(enc.ids.first(), Some(&598));
    assert_eq!(enc.ids.last(), Some(&599));
    assert_eq!(enc.offsets.first(), Some(&(0, 0)));
    assert_eq!(enc.offsets.last(), Some(&(text.len(), text.len())));
    let (mut prev_s, mut prev_e) = (0, 0);
    for (&id, &(s, e)) in enc.ids.iter().zip(&enc.offsets).skip(1).take(enc.len() - 2) {
        assert!(
            s >= prev_s && e >= prev_e && e > s,
            "offsets must be ordered: {s}..{e} after {prev_s}..{prev_e}"
        );
        assert!(s <= prev_e, "offsets must leave no gap: {s} after {prev_e}");
        assert!(text.is_char_boundary(s) && text.is_char_boundary(e));
        let piece = tok.decode_bytes(&[id], false).unwrap();
        let span = &text.as_bytes()[s..e];
        assert!(span.windows(piece.len()).any(|w| w == &piece[..]), "token {id} bytes not inside its span");
        (prev_s, prev_e) = (s, e);
    }
    assert_eq!(prev_e, text.len());
    assert_eq!(tok.decode_bytes(&enc.ids, true).unwrap(), text.as_bytes());
    assert_eq!(tok.decode_bytes(&enc.ids, false).unwrap().len(), text.len() + "<|BOS|><|EOS|>".len());
    let toks = tok.tokenize(text).unwrap();
    assert_eq!(toks[0].start, 0);
    assert_eq!(toks.last().unwrap().end, text.len());

    // BPE-dropout: always round-trips, and some segmentations differ from the
    // deterministic one.
    let text = "the quick brown fox jumps over the lazy dog and the story continues";
    let base = tok.encode(text).unwrap();
    let mut differed = false;
    for _ in 0..20 {
        let ids = tok.encode_with(text, &EncodeOptions::text().with_dropout(0.5)).unwrap().ids;
        assert_eq!(tok.decode(&ids, false).unwrap(), text);
        differed |= ids != base;
    }
    assert!(differed, "dropout 0.5 should change the segmentation sometimes");
    assert!(tok.encode_with(text, &EncodeOptions::text().with_dropout(1.5)).is_err());

    // Streaming decode emits exactly the text, never a partial code point.
    let text = "héllo wörld 🦊 and more";
    let ids = tok.encode(text).unwrap();
    let mut sd = StreamDecoder::new(&tok, false);
    let mut acc = String::new();
    for id in ids {
        let piece = sd.push(id).unwrap();
        assert!(!piece.contains('\u{FFFD}'));
        acc.push_str(&piece);
    }
    assert_eq!(acc, text);
}

#[test]
fn training_is_deterministic() {
    let cfg = small_config();
    let a = train(&cfg, corpus(), &mut Silent).unwrap();
    let b = train(&cfg, corpus(), &mut Silent).unwrap();
    assert_eq!(a.vocab, b.vocab);
    assert_eq!(a.merges, b.merges);
}

#[test]
fn transition_at_one_disables_superwords() {
    let cfg = TrainConfig { transition: 1.0, ..small_config() };
    let model = train(&cfg, corpus(), &mut Silent).unwrap();
    assert_eq!(model.superwords().count(), 0);
    assert_eq!(model.metadata["superword_merges"], "0");
}

#[test]
fn pad_to_multiple_and_reserved_fill() {
    // Tiny corpus + big vocab: BPE runs out of pairs, reserved tokens fill up.
    let cfg = TrainConfig { vocab_size: 1000, pad_to_multiple_of: 128, ..small_config() };
    let texts: Vec<String> = (0..20).map(|_| "aaa bbb ccc".to_string()).collect();
    let model = train(&cfg, texts, &mut Silent).unwrap();
    assert_eq!(model.vocab_size(), 1024);
    assert!(model.special_tokens.iter().any(|s| s.starts_with("<|RESERVED_")));
    assert_eq!(model.eos_id(), Some(model.bpe_size() as u32 + 3));
    let tok = Tokenizer::from_model(model).unwrap();
    assert_eq!(tok.decode(&tok.encode("aaa bbb").unwrap(), false).unwrap(), "aaa bbb");
}

#[test]
fn reporter_sees_both_stages() {
    let cfg = small_config();
    let mut stages = Vec::new();
    let mut merges = 0usize;
    train(&cfg, corpus(), &mut |ev: Event| {
        if let Event::MergesDone { stage, learned, .. } = ev {
            stages.push(stage);
            merges += learned;
        }
    })
    .unwrap();
    assert_eq!(stages, vec![samwise::Stage::Subword, samwise::Stage::Superword]);
    assert!(merges > 0);
}

#[test]
fn hf_export_matches_native_encoding() {
    let mut cfg = small_config();
    cfg.chat_template = Some("{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}".into());
    let model = train(&cfg, corpus(), &mut Silent).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let [tok_path, cfg_path] = model.export_hf(dir.path(), true).unwrap();

    let hf = tokenizers::Tokenizer::from_file(&tok_path).unwrap();
    let native = Tokenizer::from_model(model.clone()).unwrap();
    for text in ["by the way, the quick brown fox is back", "<|BOS|>unseen ünïcode<|EOS|>", "12345 67"] {
        // HF pipelines always match registered specials; compare like for like.
        let a = native.encode_with(text, &EncodeOptions::matching_specials()).unwrap().ids;
        let b = hf.encode(text, false).unwrap().get_ids().to_vec();
        assert_eq!(a, b, "HF export disagrees on {text:?}");
    }
    assert_eq!(hf.get_vocab_size(true), model.vocab_size());

    // The embedded template renders in Rust and encodes with specials matched.
    let msgs = [ChatMessage::new("user", "hi")];
    assert_eq!(model.apply_chat_template(&msgs, false).unwrap(), "<|BOS|>hi");
    let ids = native.encode_chat(&msgs, false).unwrap();
    assert_eq!(ids.first(), Some(&598));

    let cfg_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(cfg_path).unwrap()).unwrap();
    assert_eq!(cfg_json["eos_token"], "<|EOS|>");
    assert_eq!(cfg_json["added_tokens_decoder"]["599"]["content"], "<|EOS|>");
    assert!(cfg_json["chat_template"].as_str().unwrap().contains("bos_token"));
}
