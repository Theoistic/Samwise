//! SuperBPE training.
//!
//! Pipeline:
//!
//! 1. **Stage 1** — pre-tokenize with the subword regex, count words, learn
//!    ordinary BPE merges up to the transition point `t`.
//! 2. Build a stage-1 BPE model and re-encode the corpus under the superword
//!    regex into chunks of stage-1 token ids.
//! 3. **Stage 2** — continue merging those chunks (same id space) until the BPE
//!    vocabulary is full, so frequent multi-word chunks become single tokens.
//! 4. Reserve the special-token block so the final vocabulary is exactly
//!    `vocab_size` (rounded up to `pad_to_multiple_of`).

mod bpe;
mod extend;
pub mod pretok;

pub use extend::{extend, ExtendConfig};
pub use pretok::Preset;

use std::path::PathBuf;

use tokenizers::models::bpe::{Merges, BPE};

use crate::corpus;
use crate::model::{Model, NamedSpecials};
use crate::progress::{Event, Reporter, Stage};
use crate::{Error, Result};

use bpe::{Pair, Vocab};

/// The default special-token block, in id order.
pub const DEFAULT_SPECIAL_TOKENS: [&str; 4] = ["<|UNK|>", "<|PAD|>", "<|BOS|>", "<|EOS|>"];

/// Everything that shapes a training run. Start from [`TrainConfig::default`]
/// and override what you need.
#[derive(Debug, Clone)]
pub struct TrainConfig {
    /// The **final** vocabulary size, special tokens included. This is exactly
    /// the number of embedding rows a model needs. Default 32 768.
    pub vocab_size: usize,
    /// Where stage 2 begins. `<= 1.0` is a fraction of the BPE vocabulary
    /// (`vocab_size` minus specials); `> 1.0` is an absolute token count.
    /// `1.0` disables superwords entirely (plain BPE). Default 0.8.
    pub transition: f64,
    /// Stop merging once no pair occurs at least this often. Default 2.
    pub min_frequency: u64,
    /// Never form a token longer than this many bytes (0 = unlimited). Default 128.
    pub max_token_length: usize,
    /// Never form a token spanning more than this many whitespace-delimited
    /// words (0 = unlimited). Stops templated phrases and whole sentences from
    /// collapsing into one token. Default 3.
    pub max_superword_words: usize,
    /// Special tokens in id order; they get ids `bpe_size + index`. Default
    /// [`DEFAULT_SPECIAL_TOKENS`].
    pub special_tokens: Vec<String>,
    /// Which specials play the BOS / EOS / PAD / UNK roles (each must be in
    /// `special_tokens`). Default: the four defaults.
    pub specials: NamedSpecials,
    /// Round the final vocabulary up to a multiple of this (1 = exact). Extra
    /// slots are filled with `<|RESERVED_n|>` specials. Default 1.
    pub pad_to_multiple_of: usize,
    /// Stage-1 (subword) pre-tokenizer regex. Default [`pretok::SUBWORD_REGEX`].
    pub subword_regex: String,
    /// Stage-2 (superword) pre-tokenizer regex; also stored in the model and
    /// used at inference. Default [`pretok::SUPERWORD_REGEX`]. See
    /// [`TrainConfig::with_pretok`] for named presets.
    pub superword_regex: String,
    /// Optional Jinja chat template to carry in the model.
    pub chat_template: Option<String>,
    /// Stage 2 learns superwords from at most this many MB of the (already
    /// sampled) corpus; 0 = all of it. The superword merge loop is serial and
    /// its cost grows with the number of *unique* multi-word chunks, which is
    /// roughly linear in corpus bytes (almost every clause is unique), while the
    /// ranking of frequent phrases stabilises after a couple of GB. Default 0.
    pub superword_bytes_mb: u64,
    /// Seed for the stage-2 sub-sample (a seeded shuffle of the documents).
    pub superword_seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            vocab_size: 32_768,
            transition: 0.8,
            min_frequency: 2,
            max_token_length: 128,
            max_superword_words: 3,
            special_tokens: DEFAULT_SPECIAL_TOKENS.iter().map(|s| s.to_string()).collect(),
            specials: NamedSpecials {
                bos: Some("<|BOS|>".into()),
                eos: Some("<|EOS|>".into()),
                pad: Some("<|PAD|>".into()),
                unk: Some("<|UNK|>".into()),
            },
            pad_to_multiple_of: 1,
            subword_regex: pretok::SUBWORD_REGEX.into(),
            superword_regex: pretok::SUPERWORD_REGEX.into(),
            chat_template: None,
            superword_bytes_mb: 0,
            superword_seed: 42,
        }
    }
}

/// The resolved vocabulary budget for a config.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    /// Final vocabulary size after `pad_to_multiple_of` rounding.
    pub total: usize,
    /// Number of special tokens requested (before any reserved padding).
    pub specials: usize,
    /// BPE tokens to learn (`total - specials`), including the 256 base bytes.
    pub bpe_target: usize,
    /// Vocabulary size at which stage 2 begins.
    pub transition: usize,
}

impl TrainConfig {
    /// Use a named pre-tokenizer preset for both stages.
    pub fn with_pretok(mut self, preset: Preset) -> Self {
        let (a, b) = preset.regexes();
        self.subword_regex = a.into();
        self.superword_regex = b.into();
        self
    }

    /// Validate the config and compute the vocabulary budget.
    pub fn budget(&self) -> Result<Budget> {
        let bad = Error::Config;
        if self.vocab_size == 0 {
            return Err(bad("vocab_size must be > 0".into()));
        }
        if self.transition.is_nan() || self.transition <= 0.0 {
            return Err(bad("transition must be > 0".into()));
        }
        let mut seen = std::collections::HashSet::new();
        for s in &self.special_tokens {
            if s.is_empty() {
                return Err(bad("special tokens must not be empty".into()));
            }
            if !seen.insert(s.as_str()) {
                return Err(bad(format!("duplicate special token {s:?}")));
            }
        }
        for (role, name) in [
            ("bos", &self.specials.bos),
            ("eos", &self.specials.eos),
            ("pad", &self.specials.pad),
            ("unk", &self.specials.unk),
        ] {
            if let Some(n) = name {
                if !seen.contains(n.as_str()) {
                    return Err(bad(format!("{role} token {n:?} is not in special_tokens")));
                }
            }
        }
        pretok::build(&self.subword_regex)?;
        pretok::build(&self.superword_regex)?;

        let base = 256usize;
        let specials = self.special_tokens.len();
        let m = self.pad_to_multiple_of.max(1);
        let total = self.vocab_size.div_ceil(m) * m;
        if total <= specials + base + 16 {
            return Err(bad(format!(
                "vocab_size {} is too small: it must fit {specials} special tokens + {base} base byte tokens with room to learn merges",
                self.vocab_size
            )));
        }
        let bpe_target = total - specials;
        // <= 1.0 is a fraction of the BPE vocab (1.0 = all subword, no stage 2);
        // > 1.0 is an absolute token count.
        let transition = if self.transition > 1.0 {
            self.transition.round() as usize
        } else {
            (self.transition * bpe_target as f64).round() as usize
        }
        .clamp(base + 1, bpe_target);
        Ok(Budget { total, specials, bpe_target, transition })
    }
}

/// Train a SuperBPE tokenizer over `texts` (one document per entry — see
/// [`corpus`] for loading files). Takes the corpus by value so it can be freed
/// before the memory-heavy stage-2 merge loop.
pub fn train(cfg: &TrainConfig, texts: Vec<String>, reporter: &mut dyn Reporter) -> Result<Model> {
    let budget = cfg.budget()?;
    if texts.is_empty() {
        return Err(Error::Train("the corpus is empty".into()));
    }
    let base = 256usize;
    let Budget { total, bpe_target, transition: t, .. } = budget;

    reporter.report(Event::Info(format!(
        "SuperBPE: {} docs -> vocab {} = {} BPE tokens + {} specials; transition at {} ({} subword + {} superword merges); min_frequency {}, max_token_length {}, max_superword_words {}",
        texts.len(),
        total,
        bpe_target,
        budget.specials,
        t,
        t.saturating_sub(base),
        bpe_target.saturating_sub(t),
        cfg.min_frequency,
        if cfg.max_token_length == 0 { "unlimited".to_string() } else { cfg.max_token_length.to_string() },
        if cfg.max_superword_words == 0 { "unlimited".to_string() } else { cfg.max_superword_words.to_string() },
    )));

    let max_len = if cfg.max_token_length == 0 { usize::MAX } else { cfg.max_token_length };
    let seq1 = pretok::build(&cfg.subword_regex)?;
    let seq2 = pretok::build(&cfg.superword_regex)?;

    // ── Stage 1: subword merges ──────────────────────────────────────────────
    let mut vocab = Vocab::byte_level_base();
    let word_counts = corpus::count_words(&texts, &seq1, reporter);
    let words1: Vec<(Vec<u32>, i64)> = word_counts
        .into_iter()
        .map(|(w, c)| {
            let ids = w
                .chars()
                .map(|ch| {
                    let mut buf = [0u8; 4];
                    vocab.get(ch.encode_utf8(&mut buf)).expect("byte-level char is in the base vocab")
                })
                .collect();
            (ids, c)
        })
        .collect();
    let merges1 = bpe::learn_merges(
        &mut vocab,
        &words1,
        t,
        cfg.min_frequency,
        max_len,
        cfg.max_superword_words,
        Stage::Subword,
        reporter,
    );
    drop(words1);

    // ── Stage 2: superword merges ────────────────────────────────────────────
    // Only when stage 2 has a budget (t < bpe_target) and stage 1 left room —
    // if stage 1 underfilled (small corpus), stage 2 still fills toward the
    // target, which is what a `transition` below 1.0 asks for.
    let merges2 = if t < bpe_target && vocab.len() < bpe_target {
        let bpe1 = build_bpe(&vocab, &merges1)?;
        let texts = subsample_for_superwords(texts, cfg.superword_bytes_mb, cfg.superword_seed, reporter);
        let chunk_counts = corpus::count_chunks(&texts, &seq2, &bpe1, reporter);
        drop(texts); // free the corpus before the merge loop
        let words2: Vec<(Vec<u32>, i64)> = chunk_counts.into_iter().collect();
        bpe::learn_merges(
            &mut vocab,
            &words2,
            bpe_target,
            cfg.min_frequency,
            max_len,
            cfg.max_superword_words,
            Stage::Superword,
            reporter,
        )
    } else {
        Vec::new()
    };

    let n1 = merges1.len();
    let n2 = merges2.len();
    let mut all_merges = merges1;
    all_merges.extend(merges2);

    // ── Reserve the special block so the final vocab is exactly `total` ──────
    // v <= bpe_target = total - specials, so the block is >= specials; if the
    // BPE underfilled (corpus too small to reach bpe_target) the shortfall is
    // taken up by reserved tokens, keeping the total at the requested size.
    let v = vocab.len();
    let mut special_tokens = cfg.special_tokens.clone();
    let target_block = total - v;
    let mut reserved = 0usize;
    let mut k = 0usize;
    while special_tokens.len() < target_block {
        let name = format!("<|RESERVED_{k}|>");
        k += 1;
        if special_tokens.contains(&name) || vocab.get(&name).is_some() {
            continue;
        }
        special_tokens.push(name);
        reserved += 1;
    }
    if reserved > 0 {
        reporter.report(Event::Info(format!(
            "BPE reached {v} of {bpe_target} tokens (corpus exhausted or min_frequency hit); reserved {reserved} padding special(s) to hold the total at {total}"
        )));
    }

    let mut model =
        Model::new(vocab.id_to_str.clone(), all_merges, special_tokens, cfg.superword_regex.clone());
    model.specials = cfg.specials.clone();
    model.chat_template = cfg.chat_template.clone();
    let meta = &mut model.metadata;
    meta.insert("trainer".into(), format!("samwise {}", env!("CARGO_PKG_VERSION")));
    meta.insert("algorithm".into(), "superbpe".into());
    meta.insert("transition".into(), t.to_string());
    meta.insert("subword_merges".into(), n1.to_string());
    meta.insert("superword_merges".into(), n2.to_string());
    meta.insert("min_frequency".into(), cfg.min_frequency.to_string());
    meta.insert("max_token_length".into(), cfg.max_token_length.to_string());
    meta.insert("max_superword_words".into(), cfg.max_superword_words.to_string());
    meta.insert("subword_regex".into(), cfg.subword_regex.clone());
    meta.insert("reserved_specials".into(), reserved.to_string());

    // Self-check: the model must be internally consistent and its rebuilt
    // pipeline must assign the named specials the ids we recorded.
    model.validate()?;
    let tok = model.build_tokenizer()?;
    for (role, name, id) in [
        ("bos", &model.specials.bos, model.bos_id()),
        ("eos", &model.specials.eos, model.eos_id()),
        ("pad", &model.specials.pad, model.pad_id()),
        ("unk", &model.specials.unk, model.unk_id()),
    ] {
        if let Some(name) = name {
            let actual = tok.token_to_id(name);
            if actual != id {
                return Err(Error::Train(format!(
                    "{role} token {name:?}: pipeline assigns id {actual:?}, model recorded {id:?}"
                )));
            }
        }
    }
    debug_assert_eq!(model.vocab_size(), total);
    Ok(model)
}

/// Seeded uniform sub-sample of `texts` down to `max_mb` MB (0 = keep all). Fisher-Yates with a splitmix64
/// stream so the pick is reproducible without pulling in an RNG crate.
fn subsample_for_superwords(
    mut texts: Vec<String>,
    max_mb: u64,
    seed: u64,
    reporter: &mut dyn Reporter,
) -> Vec<String> {
    if max_mb == 0 {
        return texts;
    }
    let budget = max_mb.saturating_mul(1_000_000);
    let total: u64 = texts.iter().map(|t| t.len() as u64).sum();
    if total <= budget {
        return texts;
    }
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next = move || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for i in (1..texts.len()).rev() {
        let j = (next() % (i as u64 + 1)) as usize;
        texts.swap(i, j);
    }
    let mut used = 0u64;
    let mut keep = 0usize;
    for t in &texts {
        if used >= budget {
            break;
        }
        used += t.len() as u64;
        keep += 1;
    }
    texts.truncate(keep);
    reporter.report(Event::Info(format!(
        "stage 2 (superwords): sub-sampled {keep} docs ({} MB of {} MB, seed {seed}) for the superword merges",
        used / 1_000_000,
        total / 1_000_000
    )));
    texts
}

/// Build a BPE model from the current vocab + merge list (string space).
pub(crate) fn build_bpe(vocab: &Vocab, merges: &[Pair]) -> Result<BPE> {
    let vm: tokenizers::models::bpe::Vocab =
        vocab.id_to_str.iter().enumerate().map(|(i, s)| (s.clone(), i as u32)).collect();
    let ms: Merges = merges
        .iter()
        .map(|&(a, b)| (vocab.id_to_str[a as usize].clone(), vocab.id_to_str[b as usize].clone()))
        .collect();
    BPE::builder()
        .vocab_and_merges(vm, ms)
        .cache_capacity(0) // stage-2 chunks are ~unique, so a shared cache is pure lock contention
        .build()
        .map_err(|e| Error::Tokenizer(format!("building stage-1 BPE model: {e}")))
}

/// Load special tokens from a file: either a Hugging Face `tokenizer_config.json`
/// (its `added_tokens_decoder`, in id order) or a plain text file with one token
/// per line (blank lines ignored).
pub fn load_special_tokens(path: impl AsRef<std::path::Path>) -> Result<Vec<String>> {
    let path: PathBuf = path.as_ref().to_path_buf();
    let text = std::fs::read_to_string(&path).map_err(|e| Error::io(&path, e))?;
    let trimmed = text.trim_start();
    if trimmed.starts_with('{') {
        let v: serde_json::Value = serde_json::from_str(trimmed)
            .map_err(|e| Error::Config(format!("parsing {}: {e}", path.display())))?;
        let decoder = v
            .get("added_tokens_decoder")
            .and_then(|d| d.as_object())
            .ok_or_else(|| Error::Config(format!("{} has no added_tokens_decoder object", path.display())))?;
        let mut by_id: Vec<(u64, String)> = decoder
            .iter()
            .filter_map(|(id, obj)| {
                let id: u64 = id.parse().ok()?;
                let content = obj.get("content")?.as_str()?.to_string();
                Some((id, content))
            })
            .collect();
        by_id.sort_by_key(|(id, _)| *id);
        let tokens: Vec<String> = by_id.into_iter().map(|(_, c)| c).collect();
        if tokens.is_empty() {
            return Err(Error::Config(format!("no special tokens found in {}", path.display())));
        }
        Ok(tokens)
    } else {
        let tokens: Vec<String> =
            text.lines().map(str::trim).filter(|l| !l.is_empty()).map(String::from).collect();
        if tokens.is_empty() {
            return Err(Error::Config(format!("no special tokens found in {}", path.display())));
        }
        Ok(tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_math() {
        let cfg = TrainConfig { vocab_size: 1000, pad_to_multiple_of: 128, ..Default::default() };
        let b = cfg.budget().unwrap();
        assert_eq!(b.total, 1024);
        assert_eq!(b.specials, 4);
        assert_eq!(b.bpe_target, 1020);
        assert_eq!(b.transition, 816); // round(0.8 * 1020)

        let cfg = TrainConfig { vocab_size: 1000, transition: 600.0, ..Default::default() };
        assert_eq!(cfg.budget().unwrap().transition, 600);

        // 1.0 = the whole BPE budget is subword (no stage 2).
        let cfg = TrainConfig { vocab_size: 1000, transition: 1.0, ..Default::default() };
        assert_eq!(cfg.budget().unwrap().transition, 996);

        // Absolute transition beyond the BPE size clamps (no superwords).
        let cfg = TrainConfig { vocab_size: 1000, transition: 5000.0, ..Default::default() };
        assert_eq!(cfg.budget().unwrap().transition, 996);

        assert!(TrainConfig { vocab_size: 260, ..Default::default() }.budget().is_err());
        assert!(TrainConfig { transition: 0.0, ..Default::default() }.budget().is_err());
        let cfg = TrainConfig { special_tokens: vec!["<|X|>".into()], ..Default::default() };
        assert!(cfg.budget().is_err(), "named specials must be present");
    }

    #[test]
    fn special_token_files() {
        let dir = tempfile::tempdir().unwrap();
        let txt = dir.path().join("s.txt");
        std::fs::write(&txt, "<a>\n\n<b>\n").unwrap();
        assert_eq!(load_special_tokens(&txt).unwrap(), vec!["<a>", "<b>"]);
        let json = dir.path().join("tokenizer_config.json");
        std::fs::write(
            &json,
            r#"{"added_tokens_decoder": {"10": {"content": "<y>"}, "9": {"content": "<x>"}}}"#,
        )
        .unwrap();
        assert_eq!(load_special_tokens(&json).unwrap(), vec!["<x>", "<y>"]);
    }
}
