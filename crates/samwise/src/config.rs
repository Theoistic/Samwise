//! A declarative training spec — the shape of a `samwise train` YAML/JSON
//! config file and of the CLI flags, so both resolve through one path.
//!
//! Every field is optional; unset fields take the [`TrainConfig`] /
//! [`LoadOptions`] defaults. Two specs can be layered with
//! [`TrainSpec::overlay`] (CLI flags over a config file). Relative paths are
//! resolved against a base directory (the config file's directory).
//!
//! ```yaml
//! corpus: [data/math.jsonl, data/poetry.jsonl]
//! out: tokenizers/mixed-32k.samwise
//! hf: tokenizers/mixed-32k-hf        # also export tokenizer.json + tokenizer_config.json
//! vocab_size: 32768
//! transition: 0.8
//! max_bytes_mb: 500
//! sample: coverage                   # head | uniform | coverage
//! dedup: true
//! special_tokens: ["<|unk|>", "<|pad|>", "<|bos|>", "<|eos|>", "<|user|>", "<|assistant|>"]
//! bos: "<|bos|>"
//! eos: "<|eos|>"
//! chat_template_file: chat_template.jinja
//! ```

use std::path::{Path, PathBuf};

use serde::{Deserialize, Deserializer, Serialize};

use crate::corpus::{LoadOptions, Sampling};
use crate::model::NamedSpecials;
use crate::train::{self, Preset, TrainConfig};
use crate::{Error, Result};

/// A training spec (see the module docs). All fields optional.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TrainSpec {
    /// Corpus file(s). A single string is accepted as well as a list.
    #[serde(deserialize_with = "one_or_many")]
    pub corpus: Vec<PathBuf>,
    /// Output `.samwise` path.
    pub out: Option<PathBuf>,
    /// Directory to also export `tokenizer.json` + `tokenizer_config.json` into.
    pub hf: Option<PathBuf>,

    // ── corpus loading ──
    pub field: Option<String>,
    pub max_bytes_mb: Option<u64>,
    pub sample: Option<Sampling>,
    pub seed: Option<u64>,
    pub rare_fraction: Option<f64>,
    pub dedup: Option<bool>,

    // ── vocabulary ──
    pub vocab_size: Option<usize>,
    pub transition: Option<f64>,
    pub min_frequency: Option<u64>,
    pub max_token_length: Option<usize>,
    pub max_superword_words: Option<usize>,
    pub pad_to_multiple_of: Option<usize>,
    /// Stage 2 (superwords) learns from at most this many MB of the sampled corpus; 0 / unset = all.
    pub superword_bytes_mb: Option<u64>,

    // ── specials ──
    /// Special tokens in id order. Replaces the defaults.
    pub special_tokens: Option<Vec<String>>,
    /// Load special tokens from a file (one per line, or a `tokenizer_config.json`).
    pub specials_file: Option<PathBuf>,
    /// Role assignments; `"none"` leaves a role unset. When unset, the default
    /// name is used if it is in the special list.
    pub bos: Option<String>,
    pub eos: Option<String>,
    pub pad: Option<String>,
    pub unk: Option<String>,

    // ── template + regexes ──
    /// Inline Jinja chat template.
    pub chat_template: Option<String>,
    /// Chat template read from a file (wins over `chat_template`).
    pub chat_template_file: Option<PathBuf>,
    /// Named pre-tokenizer preset (`default`, `cl100k`, `single-digit`); the
    /// explicit regexes below override it.
    pub pretok: Option<Preset>,
    pub subword_regex: Option<String>,
    pub superword_regex: Option<String>,

    /// Worker threads (0 / unset = all cores).
    pub threads: Option<usize>,
}

fn one_or_many<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<Vec<PathBuf>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum OneOrMany {
        One(PathBuf),
        Many(Vec<PathBuf>),
    }
    Ok(match OneOrMany::deserialize(d)? {
        OneOrMany::One(p) => vec![p],
        OneOrMany::Many(v) => v,
    })
}

/// A spec resolved into concrete settings.
#[derive(Debug, Clone)]
pub struct Resolved {
    pub corpus: Vec<PathBuf>,
    pub out: Option<PathBuf>,
    pub hf: Option<PathBuf>,
    pub load: LoadOptions,
    pub config: TrainConfig,
    pub threads: Option<usize>,
}

impl TrainSpec {
    /// Parse a JSON spec.
    pub fn from_json_str(s: &str) -> Result<Self> {
        serde_json::from_str(s).map_err(|e| Error::Config(format!("parsing train spec: {e}")))
    }

    /// Layer `over` on top of `self`: every field set in `over` wins.
    pub fn overlay(mut self, over: TrainSpec) -> TrainSpec {
        macro_rules! take {
            ($($f:ident),*) => { $( if over.$f.is_some() { self.$f = over.$f; } )* };
        }
        if !over.corpus.is_empty() {
            self.corpus = over.corpus;
        }
        take!(
            out,
            hf,
            field,
            max_bytes_mb,
            sample,
            seed,
            rare_fraction,
            dedup,
            vocab_size,
            transition,
            min_frequency,
            max_token_length,
            max_superword_words,
            pad_to_multiple_of,
            superword_bytes_mb,
            special_tokens,
            specials_file,
            bos,
            eos,
            pad,
            unk,
            chat_template,
            chat_template_file,
            pretok,
            subword_regex,
            superword_regex,
            threads
        );
        self
    }

    /// Resolve into concrete settings. Relative paths are joined onto `base`.
    pub fn resolve(&self, base: &Path) -> Result<Resolved> {
        let join = |p: &PathBuf| if p.is_absolute() { p.clone() } else { base.join(p) };
        if self.corpus.is_empty() {
            return Err(Error::Config("no corpus files given (`corpus:` / --corpus)".into()));
        }
        let mut config = TrainConfig::default();
        let mut load = LoadOptions::default();

        if let Some(v) = &self.field {
            load.field = v.clone();
        }
        if let Some(v) = self.max_bytes_mb {
            load.max_bytes = v.saturating_mul(1_000_000);
        }
        if let Some(v) = self.sample {
            load.sampling = v;
        }
        if let Some(v) = self.seed {
            load.seed = v;
        }
        if let Some(v) = self.rare_fraction {
            load.rare_fraction = v;
        }
        if let Some(v) = self.dedup {
            load.dedup = v;
        }

        if let Some(v) = self.vocab_size {
            config.vocab_size = v;
        }
        if let Some(v) = self.transition {
            config.transition = v;
        }
        if let Some(v) = self.min_frequency {
            config.min_frequency = v;
        }
        if let Some(v) = self.max_token_length {
            config.max_token_length = v;
        }
        if let Some(v) = self.max_superword_words {
            config.max_superword_words = v;
        }
        if let Some(v) = self.superword_bytes_mb {
            config.superword_bytes_mb = v;
        }
        config.superword_seed = load.seed;
        if let Some(v) = self.pad_to_multiple_of {
            config.pad_to_multiple_of = v;
        }

        if let Some(p) = &self.specials_file {
            config.special_tokens = train::load_special_tokens(join(p))?;
        } else if let Some(v) = &self.special_tokens {
            config.special_tokens = v.clone();
        }
        let role = |explicit: &Option<String>, default: &str| -> Option<String> {
            match explicit.as_deref().map(str::trim) {
                Some("") | Some("none") | Some("None") | Some("NONE") => None,
                Some(name) => Some(name.to_string()),
                None => config.special_tokens.iter().find(|s| *s == default).cloned(),
            }
        };
        config.specials = NamedSpecials {
            bos: role(&self.bos, "<|BOS|>"),
            eos: role(&self.eos, "<|EOS|>"),
            pad: role(&self.pad, "<|PAD|>"),
            unk: role(&self.unk, "<|UNK|>"),
        };

        if let Some(p) = &self.chat_template_file {
            let p = join(p);
            config.chat_template = Some(std::fs::read_to_string(&p).map_err(|e| Error::io(&p, e))?);
        } else if let Some(t) = &self.chat_template {
            config.chat_template = Some(t.clone());
        }
        if let Some(p) = self.pretok {
            config = config.with_pretok(p);
        }
        if let Some(r) = &self.subword_regex {
            config.subword_regex = r.clone();
        }
        if let Some(r) = &self.superword_regex {
            config.superword_regex = r.clone();
        }
        config.budget()?;

        Ok(Resolved {
            corpus: self.corpus.iter().map(join).collect(),
            out: self.out.as_ref().map(join),
            hf: self.hf.as_ref().map(join),
            load,
            config,
            threads: self.threads.filter(|&n| n > 0),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_spec_overlay_and_resolve() {
        let base = TrainSpec::from_json_str(
            r#"{"corpus": "data/a.jsonl", "vocab_size": 1000, "sample": "coverage", "dedup": true,
                "special_tokens": ["<s>", "</s>"], "bos": "<s>", "eos": "</s>", "chat_template": "{{ x }}"}"#,
        )
        .unwrap();
        assert_eq!(base.corpus, vec![PathBuf::from("data/a.jsonl")]);
        let over = TrainSpec { vocab_size: Some(2000), corpus: vec!["b.jsonl".into()], ..Default::default() };
        let merged = base.overlay(over);
        let r = merged.resolve(Path::new("/root")).unwrap();
        assert_eq!(r.corpus, vec![Path::new("/root").join("b.jsonl")]);
        assert_eq!(r.config.vocab_size, 2000);
        assert_eq!(r.load.sampling, Sampling::Coverage);
        assert!(r.load.dedup);
        assert_eq!(r.config.special_tokens, vec!["<s>", "</s>"]);
        assert_eq!(r.config.specials.bos.as_deref(), Some("<s>"));
        // PAD/UNK defaults are not in the custom list, so they resolve to None.
        assert_eq!(r.config.specials.pad, None);
        assert_eq!(r.config.chat_template.as_deref(), Some("{{ x }}"));
    }

    #[test]
    fn unknown_fields_and_bad_roles_are_rejected() {
        assert!(TrainSpec::from_json_str(r#"{"corpus": "a", "vocabsize": 5}"#).is_err());
        let spec =
            TrainSpec::from_json_str(r#"{"corpus": "a", "special_tokens": ["<s>"], "eos": "<missing>"}"#)
                .unwrap();
        assert!(spec.resolve(Path::new(".")).is_err());
        let spec = TrainSpec::from_json_str(r#"{"corpus": "a", "eos": "none"}"#).unwrap();
        assert_eq!(spec.resolve(Path::new(".")).unwrap().config.specials.eos, None);
    }
}
