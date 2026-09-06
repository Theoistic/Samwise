//! The runtime: encode / decode with a [`Model`].
//!
//! # Special tokens in input text
//!
//! By default, [`Tokenizer::encode`] treats a literal `<|EOS|>` in the input as
//! *text*, never as the EOS id — the same stance as tiktoken's
//! `disallowed_special` and SentencePiece's control symbols. That closes the
//! classic prompt-injection hole where user-supplied text ends a turn. Use
//! [`EncodeOptions`] to match all specials (for text you rendered yourself, e.g.
//! a chat template), to allow a specific few, or to error on any.

use std::path::Path;
use std::sync::{Arc, Mutex};

use rayon::prelude::*;

use crate::model::Model;
use crate::{bytelevel, Error, Result};

/// What to do with special-token strings that appear literally in input text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpecialHandling {
    /// Treat them as ordinary text (the safe default).
    #[default]
    Text,
    /// Recognise every special token and emit its id.
    Match,
    /// Fail if any special not in `allowed_specials` occurs.
    Error,
}

/// Options for [`Tokenizer::encode_with`].
#[derive(Debug, Clone, Default)]
pub struct EncodeOptions {
    /// How literal special-token strings are handled. Default [`SpecialHandling::Text`].
    pub specials: SpecialHandling,
    /// Specials that are recognised even in `Text` / `Error` mode.
    pub allowed_specials: Vec<String>,
    /// Prepend the BOS id (the model must name one).
    pub add_bos: bool,
    /// Append the EOS id (the model must name one).
    pub add_eos: bool,
    /// BPE-dropout probability in `(0, 1]`: each merge is skipped with this
    /// probability, producing a random alternative segmentation of the same
    /// bytes (subword regularisation for model training). `None` = deterministic.
    pub dropout: Option<f32>,
}

impl EncodeOptions {
    /// Specials as text, nothing added (the default).
    pub fn text() -> Self {
        Self::default()
    }
    /// Recognise every special token in the input.
    pub fn matching_specials() -> Self {
        Self { specials: SpecialHandling::Match, ..Default::default() }
    }
    /// Fail on any special token in the input.
    pub fn rejecting_specials() -> Self {
        Self { specials: SpecialHandling::Error, ..Default::default() }
    }
    pub fn allow(mut self, special: impl Into<String>) -> Self {
        self.allowed_specials.push(special.into());
        self
    }
    pub fn with_bos(mut self) -> Self {
        self.add_bos = true;
        self
    }
    pub fn with_eos(mut self) -> Self {
        self.add_eos = true;
        self
    }
    pub fn with_dropout(mut self, p: f32) -> Self {
        self.dropout = Some(p);
        self
    }
}

/// The result of an encode: ids and, for each, the byte span `[start, end)` of
/// the input it covers. Added BOS/EOS ids get empty spans at the ends.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Encoding {
    pub ids: Vec<u32>,
    pub offsets: Vec<(usize, usize)>,
}

impl Encoding {
    pub fn len(&self) -> usize {
        self.ids.len()
    }
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

/// One emitted token: its id, the text it decodes to on its own, and the byte
/// span of the input it came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub id: u32,
    /// Decoded text of this single token (lossy for tokens that end mid-UTF-8).
    pub text: String,
    pub start: usize,
    pub end: usize,
}

/// A ready-to-use tokenizer built from a [`Model`]. `Send + Sync`; encoding
/// from many threads at once is fine.
pub struct Tokenizer {
    model: Model,
    /// Pipeline with special tokens registered (matches them in text).
    inner: Arc<tokenizers::Tokenizer>,
    /// Pipeline without special tokens (they encode as bytes).
    plain: Arc<tokenizers::Tokenizer>,
    /// Lazily built dropout pipelines, keyed by (with_specials, p.to_bits()).
    dropout: Mutex<Vec<(bool, u32, Arc<tokenizers::Tokenizer>)>>,
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tokenizer")
            .field("vocab_size", &self.model.vocab_size())
            .field("special_tokens", &self.model.special_tokens.len())
            .finish()
    }
}

impl Tokenizer {
    /// Build the pipeline for `model`.
    pub fn from_model(model: Model) -> Result<Self> {
        let inner = Arc::new(model.build_tokenizer_opts(true, None)?);
        let plain = Arc::new(model.build_tokenizer_opts(false, None)?);
        Ok(Self { model, inner, plain, dropout: Mutex::new(Vec::new()) })
    }

    /// Load a `.samwise` file and build its pipeline.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_model(Model::load(path)?)
    }

    /// Parse `.samwise` bytes and build the pipeline.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_model(Model::from_bytes(bytes)?)
    }

    /// The underlying packed model.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// Give back the model.
    pub fn into_model(self) -> Model {
        self.model
    }

    /// The underlying `tokenizers` pipeline (with special tokens registered),
    /// for anything not wrapped here.
    pub fn inner(&self) -> &tokenizers::Tokenizer {
        &self.inner
    }

    /// Total vocabulary size (BPE tokens + specials).
    pub fn vocab_size(&self) -> usize {
        self.model.vocab_size()
    }

    fn pipeline(&self, with_specials: bool, dropout: Option<f32>) -> Result<Arc<tokenizers::Tokenizer>> {
        let Some(p) = dropout else {
            return Ok(if with_specials { self.inner.clone() } else { self.plain.clone() });
        };
        if !(p > 0.0 && p <= 1.0) {
            return Err(Error::Config(format!("dropout must be within (0, 1], got {p}")));
        }
        let key = p.to_bits();
        let mut cache = self.dropout.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, t)) = cache.iter().find(|(s, k, _)| *s == with_specials && *k == key) {
            return Ok(t.clone());
        }
        let t = Arc::new(self.model.build_tokenizer_opts(with_specials, Some(p))?);
        cache.push((with_specials, key, t.clone()));
        Ok(t)
    }

    fn run_pipeline(
        &self,
        pipe: &tokenizers::Tokenizer,
        text: &str,
        base: usize,
        out: &mut Encoding,
    ) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        let enc = pipe.encode(text, false)?;
        out.ids.extend_from_slice(enc.get_ids());
        out.offsets.extend(enc.get_offsets().iter().map(|&(s, e)| (s + base, e + base)));
        Ok(())
    }

    /// Encode `text` with full control over special tokens, BOS/EOS and dropout.
    pub fn encode_with(&self, text: &str, opts: &EncodeOptions) -> Result<Encoding> {
        let mut out = Encoding::default();
        if opts.add_bos {
            let id =
                self.bos_id().ok_or_else(|| Error::Config("add_bos: the model names no BOS token".into()))?;
            out.ids.push(id);
            out.offsets.push((0, 0));
        }
        match opts.specials {
            SpecialHandling::Match => {
                let pipe = self.pipeline(true, opts.dropout)?;
                self.run_pipeline(&pipe, text, 0, &mut out)?;
            }
            SpecialHandling::Text | SpecialHandling::Error => {
                for s in &opts.allowed_specials {
                    if self.model.special_id(s).is_none() {
                        return Err(Error::Config(format!(
                            "allowed special {s:?} is not a special token of this model"
                        )));
                    }
                }
                if opts.specials == SpecialHandling::Error {
                    if let Some(s) = self
                        .model
                        .special_tokens
                        .iter()
                        .find(|s| !opts.allowed_specials.contains(s) && text.contains(s.as_str()))
                    {
                        return Err(Error::Tokenizer(format!(
                            "input contains the special token {s:?}; allow it explicitly or encode it as text"
                        )));
                    }
                }
                let pipe = self.pipeline(false, opts.dropout)?;
                if opts.allowed_specials.is_empty() {
                    self.run_pipeline(&pipe, text, 0, &mut out)?;
                } else {
                    // Split on allowed specials (leftmost match, longest on ties),
                    // encoding the text between them with the special-free pipeline.
                    let mut pos = 0;
                    while pos < text.len() {
                        let rest = &text[pos..];
                        let mut best: Option<(usize, &str)> = None;
                        for s in &opts.allowed_specials {
                            if let Some(i) = rest.find(s.as_str()) {
                                let better = match best {
                                    None => true,
                                    Some((bi, bs)) => i < bi || (i == bi && s.len() > bs.len()),
                                };
                                if better {
                                    best = Some((i, s.as_str()));
                                }
                            }
                        }
                        match best {
                            None => {
                                self.run_pipeline(&pipe, rest, pos, &mut out)?;
                                break;
                            }
                            Some((i, s)) => {
                                self.run_pipeline(&pipe, &rest[..i], pos, &mut out)?;
                                let id = self.model.special_id(s).expect("validated above");
                                out.ids.push(id);
                                out.offsets.push((pos + i, pos + i + s.len()));
                                pos += i + s.len();
                            }
                        }
                    }
                }
            }
        }
        if opts.add_eos {
            let id =
                self.eos_id().ok_or_else(|| Error::Config("add_eos: the model names no EOS token".into()))?;
            out.ids.push(id);
            out.offsets.push((text.len(), text.len()));
        }
        Ok(out)
    }

    /// Encode `text` to ids. Special-token strings in the input are treated as
    /// plain text; nothing is added. See [`encode_with`](Self::encode_with).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.encode_with(text, &EncodeOptions::default())?.ids)
    }

    /// Encode many texts in parallel (same semantics as [`encode`](Self::encode)).
    pub fn encode_batch<S: AsRef<str> + Send + Sync>(&self, texts: &[S]) -> Result<Vec<Vec<u32>>> {
        let inputs: Vec<&str> = texts.iter().map(AsRef::as_ref).collect();
        let encs = self.plain.encode_batch(inputs, false)?;
        Ok(encs.into_iter().map(|e| e.get_ids().to_vec()).collect())
    }

    /// Encode many texts in parallel with options.
    pub fn encode_batch_with<S: AsRef<str> + Send + Sync>(
        &self,
        texts: &[S],
        opts: &EncodeOptions,
    ) -> Result<Vec<Encoding>> {
        texts.par_iter().map(|t| self.encode_with(t.as_ref(), opts)).collect()
    }

    /// Encode and pair each id with the text it decodes to and its byte span.
    pub fn tokenize(&self, text: &str) -> Result<Vec<Token>> {
        self.tokenize_with(text, &EncodeOptions::default())
    }

    /// [`tokenize`](Self::tokenize) with options.
    pub fn tokenize_with(&self, text: &str, opts: &EncodeOptions) -> Result<Vec<Token>> {
        let enc = self.encode_with(text, opts)?;
        enc.ids
            .iter()
            .zip(enc.offsets)
            .map(|(&id, (start, end))| Ok(Token { id, text: self.token_text(id)?, start, end }))
            .collect()
    }

    /// Decode ids to text. With `skip_special_tokens`, special tokens are dropped.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        Ok(self.inner.decode(ids, skip_special_tokens)?)
    }

    /// Decode ids to raw bytes — exact, never lossy — for callers that assemble
    /// UTF-8 themselves (e.g. across a stream of partial tokens).
    pub fn decode_bytes(&self, ids: &[u32], skip_special_tokens: bool) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        let bpe = self.model.bpe_size() as u32;
        for &id in ids {
            let s = self
                .model
                .id_to_token(id)
                .ok_or_else(|| Error::Tokenizer(format!("token id {id} is out of range")))?;
            if id >= bpe {
                if !skip_special_tokens {
                    out.extend_from_slice(s.as_bytes());
                }
            } else {
                out.extend(bytelevel::token_to_bytes(s));
            }
        }
        Ok(out)
    }

    /// Byte-level token string for `id` (e.g. `"Ġthe"`).
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.inner.id_to_token(id)
    }

    /// Id of a byte-level token string or special token.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// Readable text of a single token (`" the"` for `"Ġthe"`; specials verbatim).
    pub fn token_text(&self, id: u32) -> Result<String> {
        let s = self
            .model
            .id_to_token(id)
            .ok_or_else(|| Error::Tokenizer(format!("token id {id} is out of range")))?;
        if id as usize >= self.model.bpe_size() {
            Ok(s.to_string())
        } else {
            Ok(bytelevel::token_to_text(s))
        }
    }

    pub fn bos_id(&self) -> Option<u32> {
        self.model.bos_id()
    }
    pub fn eos_id(&self) -> Option<u32> {
        self.model.eos_id()
    }
    pub fn pad_id(&self) -> Option<u32> {
        self.model.pad_id()
    }
    pub fn unk_id(&self) -> Option<u32> {
        self.model.unk_id()
    }
}

/// Incremental detokenizer for streaming generation. Feed one id at a time and
/// get back only the newly completed text, so multi-token UTF-8 sequences from
/// the byte-level BPE never print half-finished.
pub struct StreamDecoder<'a> {
    tokenizer: &'a Tokenizer,
    skip_special_tokens: bool,
    ids: Vec<u32>,
    printed: usize, // chars already emitted
}

impl<'a> StreamDecoder<'a> {
    pub fn new(tokenizer: &'a Tokenizer, skip_special_tokens: bool) -> Self {
        Self { tokenizer, skip_special_tokens, ids: Vec::new(), printed: 0 }
    }

    /// Push one generated id; returns newly completed text (possibly empty).
    pub fn push(&mut self, id: u32) -> Result<String> {
        self.ids.push(id);
        let full = self.tokenizer.decode(&self.ids, self.skip_special_tokens)?;
        // Hold back a trailing replacement char: it usually means the last token
        // ended mid-UTF-8-sequence and the next token completes it.
        let stable_end =
            if full.ends_with('\u{FFFD}') { full.len() - '\u{FFFD}'.len_utf8() } else { full.len() };
        let chars: Vec<char> = full[..stable_end].chars().collect();
        if chars.len() <= self.printed {
            return Ok(String::new());
        }
        let new: String = chars[self.printed..].iter().collect();
        self.printed = chars.len();
        Ok(new)
    }

    /// Everything pushed so far.
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }
}
