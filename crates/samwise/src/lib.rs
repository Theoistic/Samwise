//! # Samwise
//!
//! A [SuperBPE](https://arxiv.org/abs/2503.13423) tokenizer trainer and runtime.
//!
//! Classic byte-level BPE learns merges *within* whitespace-delimited words, so a
//! phrase like `"by the way"` always costs at least three tokens. SuperBPE trains
//! in two stages over one id space: stage 1 learns ordinary subword merges, then
//! stage 2 lifts the word boundary and keeps merging, so frequent multi-word
//! chunks ("superwords") become single tokens. The result encodes the same text in
//! noticeably fewer tokens while remaining a plain byte-level BPE model that any
//! `tokenizers`-compatible runtime can load.
//!
//! What this crate gives you:
//!
//! * [`train`] — the two-stage trainer (parallel, deterministic, HF-faithful
//!   merge selection) producing a [`Model`].
//! * [`Model`] — the compact `.samwise` file: dense vocab, merges as id pairs,
//!   special tokens, the pre-tokenizer regex, optional chat template + metadata.
//! * [`Tokenizer`] — the runtime: encode / decode / streaming decode, backed by
//!   the `tokenizers` crate.
//! * [`hf`] — export to a Hugging Face `tokenizer.json` (+ `tokenizer_config.json`)
//!   so the vocabulary is usable from Python `tokenizers` / `transformers`.
//!
//! ```no_run
//! use samwise::{train, TrainConfig, Tokenizer, Silent};
//!
//! let texts = samwise::corpus::load_file("corpus.jsonl", "text", 0, &mut Silent)?;
//! let cfg = TrainConfig { vocab_size: 32_768, ..TrainConfig::default() };
//! let model = train(&cfg, texts, &mut Silent)?;
//! model.save("my.samwise")?;
//!
//! let tok = Tokenizer::from_model(model)?;
//! let ids = tok.encode("by the way, this is one token now")?;
//! assert_eq!(tok.decode(&ids, false)?, "by the way, this is one token now");
//! # Ok::<(), samwise::Error>(())
//! ```

pub mod analysis;
pub mod bytelevel;
pub mod config;
pub mod corpus;
mod error;
pub mod hf;
pub mod model;
mod pack;
pub mod progress;
pub mod prune;
#[cfg(feature = "chat")]
pub mod template;
pub mod tokenizer;
pub mod train;

pub use analysis::{analyze, CorpusReport};
pub use config::TrainSpec;
pub use corpus::{LoadOptions, Sampling};
pub use error::{Error, Result};
pub use model::{Model, NamedSpecials, FORMAT_VERSION, MAGIC};
pub use progress::{Event, Reporter, Silent, Stage};
pub use prune::PruneReport;
#[cfg(feature = "chat")]
pub use template::{render_chat_template, ChatMessage};
pub use tokenizer::{EncodeOptions, Encoding, SpecialHandling, StreamDecoder, Token, Tokenizer};
pub use train::pretok::{SUBWORD_REGEX, SUPERWORD_REGEX};
pub use train::{extend, train, ExtendConfig, Preset, TrainConfig, DEFAULT_SPECIAL_TOKENS};
