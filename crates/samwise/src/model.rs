//! The `.samwise` tokenizer container.
//!
//! A [`Model`] holds only the data that varies between tokenizers — the dense
//! vocabulary, the merge rules as id pairs, the special tokens, the pre-tokenizer
//! regex, and optional chat template / metadata. The pipeline shape (byte-level
//! BPE → regex `Split` + `ByteLevel` pre-tokenizer → `ByteLevel` decoder → added
//! special tokens) is fixed and rebuilt deterministically by
//! [`Model::build_tokenizer`].
//!
//! On disk: `MAGIC` (8 bytes) · `FORMAT_VERSION` (u32 LE) · gzip(bincode(body)).

use std::collections::BTreeMap;
use std::path::Path;

use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::{AddedToken, SplitDelimiterBehavior};

use crate::bytelevel;
use crate::pack;
use crate::{Error, Result};

/// File signature at offset 0.
pub const MAGIC: [u8; 8] = *b"SAMWISE\0";
/// Current on-disk format version.
pub const FORMAT_VERSION: u32 = 1;

/// The named special tokens. Each is a string that must also appear in
/// [`Model::special_tokens`]; ids are derived from its position there.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NamedSpecials {
    pub bos: Option<String>,
    pub eos: Option<String>,
    pub pad: Option<String>,
    pub unk: Option<String>,
}

/// A trained tokenizer in packed form.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Model {
    /// BPE vocabulary, dense: `vocab[id]` is the byte-level token string for that
    /// id. Covers ids `0..bpe_size()`.
    pub vocab: Vec<String>,
    /// Merge rules in learned order, as `(left_id, right_id)` pairs indexing
    /// `vocab`. The merged string `vocab[left] + vocab[right]` is itself in `vocab`.
    pub merges: Vec<(u32, u32)>,
    /// Special tokens in id order; special `i` has id `bpe_size() + i`.
    pub special_tokens: Vec<String>,
    /// The `Split` pre-tokenizer regex applied before byte-level BPE.
    pub pretok_regex: String,
    /// Which specials play the BOS / EOS / PAD / UNK roles.
    pub specials: NamedSpecials,
    /// Optional Jinja chat template, carried for export to `tokenizer_config.json`.
    pub chat_template: Option<String>,
    /// Free-form key/value metadata (the trainer records its settings here).
    pub metadata: BTreeMap<String, String>,
}

impl Model {
    /// Assemble a model from its parts. `specials`, `chat_template` and
    /// `metadata` start empty.
    pub fn new(
        vocab: Vec<String>,
        merges: Vec<(u32, u32)>,
        special_tokens: Vec<String>,
        pretok_regex: impl Into<String>,
    ) -> Self {
        Self {
            vocab,
            merges,
            special_tokens,
            pretok_regex: pretok_regex.into(),
            specials: NamedSpecials::default(),
            chat_template: None,
            metadata: BTreeMap::new(),
        }
    }

    /// Number of BPE (non-special) tokens.
    pub fn bpe_size(&self) -> usize {
        self.vocab.len()
    }

    /// Total vocabulary size: BPE tokens + special tokens.
    pub fn vocab_size(&self) -> usize {
        self.vocab.len() + self.special_tokens.len()
    }

    /// Byte-level string for `id` (BPE token or special), if in range.
    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        let id = id as usize;
        if id < self.vocab.len() {
            Some(&self.vocab[id])
        } else {
            self.special_tokens.get(id - self.vocab.len()).map(String::as_str)
        }
    }

    /// Id of a byte-level token string or special token. Linear scan — use
    /// [`Tokenizer`](crate::Tokenizer) for hot paths.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.special_id(token).or_else(|| self.vocab.iter().position(|t| t == token).map(|i| i as u32))
    }

    /// Id of a special token (by exact string).
    pub fn special_id(&self, token: &str) -> Option<u32> {
        self.special_tokens.iter().position(|t| t == token).map(|i| (self.vocab.len() + i) as u32)
    }

    pub fn bos_id(&self) -> Option<u32> {
        self.specials.bos.as_deref().and_then(|s| self.special_id(s))
    }
    pub fn eos_id(&self) -> Option<u32> {
        self.specials.eos.as_deref().and_then(|s| self.special_id(s))
    }
    pub fn pad_id(&self) -> Option<u32> {
        self.specials.pad.as_deref().and_then(|s| self.special_id(s))
    }
    pub fn unk_id(&self) -> Option<u32> {
        self.specials.unk.as_deref().and_then(|s| self.special_id(s))
    }

    /// Ids and strings of every token that spans more than one word.
    pub fn superwords(&self) -> impl Iterator<Item = (u32, &str)> + '_ {
        self.vocab
            .iter()
            .enumerate()
            .filter(|(_, t)| bytelevel::is_superword(t))
            .map(|(i, t)| (i as u32, t.as_str()))
    }

    /// Check internal consistency: unique vocab strings, merges in range whose
    /// product is in the vocab, unique specials that don't collide with the
    /// vocab, named specials present, and a compilable regex.
    pub fn validate(&self) -> Result<()> {
        let bad = Error::Format;
        let mut index: FxHashMap<&str, u32> = FxHashMap::default();
        index.reserve(self.vocab.len());
        for (i, t) in self.vocab.iter().enumerate() {
            if index.insert(t.as_str(), i as u32).is_some() {
                return Err(bad(format!("duplicate vocab entry {t:?} at id {i}")));
            }
        }
        let n = self.vocab.len() as u32;
        for (k, &(a, b)) in self.merges.iter().enumerate() {
            if a >= n || b >= n {
                return Err(bad(format!("merge #{k} references out-of-range id ({a}, {b})")));
            }
            let merged = format!("{}{}", self.vocab[a as usize], self.vocab[b as usize]);
            if !index.contains_key(merged.as_str()) {
                return Err(bad(format!(
                    "merge #{k} ({a}, {b}) produces {merged:?}, which is not in the vocab"
                )));
            }
        }
        let mut seen: FxHashSet<&str> = FxHashSet::default();
        for s in &self.special_tokens {
            if s.is_empty() {
                return Err(bad("empty special token".into()));
            }
            if !seen.insert(s.as_str()) {
                return Err(bad(format!("duplicate special token {s:?}")));
            }
            if index.contains_key(s.as_str()) {
                return Err(bad(format!("special token {s:?} collides with a vocab entry")));
            }
        }
        for (role, name) in [
            ("bos", &self.specials.bos),
            ("eos", &self.specials.eos),
            ("pad", &self.specials.pad),
            ("unk", &self.specials.unk),
        ] {
            if let Some(name) = name {
                if !seen.contains(name.as_str()) {
                    return Err(bad(format!("{role} token {name:?} is not in special_tokens")));
                }
            }
        }
        build_split(&self.pretok_regex)?;
        Ok(())
    }

    /// Serialize to the packed `.samwise` byte layout.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let body = pack::pack(self)?;
        let mut out = Vec::with_capacity(12 + body.len());
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&body);
        Ok(out)
    }

    /// Parse a `.samwise` file's bytes (validated).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 12 || bytes[..8] != MAGIC {
            return Err(Error::Format("not a .samwise file (bad magic)".into()));
        }
        let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let model: Model = match version {
            1 => pack::unpack(&bytes[12..])?,
            v => {
                return Err(Error::Format(format!(
                    "unsupported .samwise format version {v} (this build reads up to {FORMAT_VERSION})"
                )))
            }
        };
        model.validate()?;
        Ok(model)
    }

    /// Write a `.samwise` file.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        std::fs::write(path, self.to_bytes()?).map_err(|e| Error::io(path, e))
    }

    /// Read and validate a `.samwise` file.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|e| Error::io(path, e))?;
        Self::from_bytes(&bytes)
    }

    /// Rebuild the exact `tokenizers` pipeline this model describes: byte-level
    /// BPE from `vocab` + `merges`, the `Split(regex)` + `ByteLevel` pre-tokenizer,
    /// a `ByteLevel` decoder, and the special tokens added on top (ids
    /// `bpe_size() + i`). Deterministic.
    pub fn build_tokenizer(&self) -> Result<tokenizers::Tokenizer> {
        self.build_tokenizer_opts(true, None)
    }

    /// [`build_tokenizer`](Self::build_tokenizer) with knobs: `with_specials =
    /// false` leaves the special tokens unregistered (their strings encode as
    /// plain bytes), and `dropout` enables BPE-dropout with that probability.
    pub fn build_tokenizer_opts(
        &self,
        with_specials: bool,
        dropout: Option<f32>,
    ) -> Result<tokenizers::Tokenizer> {
        if let Some(p) = dropout {
            if !(p > 0.0 && p <= 1.0) {
                return Err(Error::Config(format!("dropout must be within (0, 1], got {p}")));
            }
        }
        let vocab: tokenizers::models::bpe::Vocab =
            self.vocab.iter().enumerate().map(|(i, s)| (s.clone(), i as u32)).collect();
        let merges: tokenizers::models::bpe::Merges = self
            .merges
            .iter()
            .map(|&(a, b)| {
                let (a, b) = (a as usize, b as usize);
                if a >= self.vocab.len() || b >= self.vocab.len() {
                    return Err(Error::Format(format!("merge references out-of-range id ({a}, {b})")));
                }
                Ok((self.vocab[a].clone(), self.vocab[b].clone()))
            })
            .collect::<Result<_>>()?;

        let mut builder = BPE::builder().vocab_and_merges(vocab, merges);
        if let Some(p) = dropout {
            builder = builder.dropout(p);
        }
        let bpe = builder.build().map_err(|e| Error::Tokenizer(format!("building BPE model: {e}")))?;
        let mut tok = tokenizers::Tokenizer::new(bpe);

        let seq = Sequence::new(vec![
            PreTokenizerWrapper::Split(build_split(&self.pretok_regex)?),
            PreTokenizerWrapper::ByteLevel(ByteLevel::new(false, true, false)),
        ]);
        tok.with_pre_tokenizer(Some(seq));
        tok.with_decoder(Some(ByteLevelDecoder::default()));

        if with_specials {
            let added: Vec<AddedToken> = self
                .special_tokens
                .iter()
                .map(|s| AddedToken::from(s.clone(), true).normalized(false))
                .collect();
            let _ = tok.add_special_tokens(added);
        }
        Ok(tok)
    }
}

/// The `Split` pre-tokenizer for a SuperBPE regex (delimiters isolated, so the
/// regex matches become their own pieces and the text between them stays whole).
pub(crate) fn build_split(regex: &str) -> Result<Split> {
    Split::new(SplitPattern::Regex(regex.to_string()), SplitDelimiterBehavior::Isolated, false)
        .map_err(|e| Error::Format(format!("pre-tokenizer regex {regex:?}: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> Model {
        let mut m = Model::new(
            vec!["a".into(), "b".into(), "c".into(), "Ġ".into(), "ab".into()],
            vec![(0, 1)],
            vec!["<|BOS|>".into(), "<|EOS|>".into()],
            r"\S+| +",
        );
        m.specials.bos = Some("<|BOS|>".into());
        m.specials.eos = Some("<|EOS|>".into());
        m
    }

    #[test]
    fn bytes_roundtrip_and_ids() {
        let m = tiny();
        let bytes = m.to_bytes().unwrap();
        assert_eq!(&bytes[..8], &MAGIC);
        let back = Model::from_bytes(&bytes).unwrap();
        assert_eq!(back, m);
        assert_eq!(back.vocab_size(), 7);
        assert_eq!(back.bos_id(), Some(5));
        assert_eq!(back.eos_id(), Some(6));
        assert_eq!(back.pad_id(), None);
        assert_eq!(back.id_to_token(6), Some("<|EOS|>"));
        assert_eq!(back.token_to_id("ab"), Some(4));
        let tok = back.build_tokenizer().unwrap();
        assert_eq!(tok.token_to_id("<|EOS|>"), Some(6));
        assert_eq!(tok.token_to_id("ab"), Some(4));
    }

    #[test]
    fn rejects_bad_magic_and_versions() {
        assert!(matches!(Model::from_bytes(b"nope"), Err(Error::Format(_))));
        let mut bytes = tiny().to_bytes().unwrap();
        bytes[8..12].copy_from_slice(&99u32.to_le_bytes());
        let err = Model::from_bytes(&bytes).unwrap_err().to_string();
        assert!(err.contains("version 99"), "{err}");
    }

    #[test]
    fn validate_catches_inconsistencies() {
        let mut m = tiny();
        m.merges.push((0, 2)); // "ac" not in vocab
        assert!(m.validate().is_err());

        let mut m = tiny();
        m.special_tokens.push("ab".into()); // collides with vocab
        assert!(m.validate().is_err());

        let mut m = tiny();
        m.specials.pad = Some("<|PAD|>".into()); // not in the list
        assert!(m.validate().is_err());

        let mut m = tiny();
        m.pretok_regex = "(".into();
        assert!(m.validate().is_err());
    }
}
