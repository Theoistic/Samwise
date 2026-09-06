//! The SuperBPE pre-tokenizers, built from the `tokenizers` crate so training
//! splits text *identically* to how the exported tokenizer will at inference.
//!
//! The two stages differ only in the `Split` regex:
//!
//! * **stage 1 (subwords)** — a cl100k/GPT-4-style pattern that splits on word
//!   and whitespace boundaries, so merges stay *within* words.
//! * **stage 2 (superwords)** — drops the word/whitespace split, so merges may
//!   cross spaces and form multi-word tokens. This is the regex stored in the
//!   trained model and used at inference.
//!
//! Both are followed by a `ByteLevel` map (`add_prefix_space = false`,
//! `use_regex = false`) so every byte becomes one of the 256 base tokens.

use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::{OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer};

use crate::model::build_split;
use crate::Result;

/// Stage-1 regex: GPT-4 (cl100k) style word/number/punctuation/whitespace split.
pub const SUBWORD_REGEX: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Stage-2 regex, the "isolate-punctuation" SuperBPE variant. Only three things
/// are split off: digit runs (chunked to ≤3), punctuation runs (with an optional
/// leading space; the apostrophe is excluded so contractions stay whole), and
/// trailing whitespace. Everything else — runs of words and the spaces between
/// them — stays in one piece, which is what lets merges cross word boundaries.
/// Isolating even a single punctuation char keeps `",Ġyour"` / `".ĠThe"`-style
/// tokens from forming while whole-word superwords are unaffected.
pub const SUPERWORD_REGEX: &str = r"\p{N}{1,3}| ?[^\s\p{L}\p{N}']+[\r\n/]*| +(?!\S)";

/// GPT-2 / cl100k-style subword regex: explicit English contractions, letters
/// only after an optional leading non-letter, digits chunked to ≤3.
pub const CL100K_SUBWORD_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Subword regex with every digit its own piece (LLaMA-style), so numbers are
/// always spelled digit by digit — better for arithmetic, more tokens per number.
pub const SINGLE_DIGIT_SUBWORD_REGEX: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Superword regex matching [`SINGLE_DIGIT_SUBWORD_REGEX`].
pub const SINGLE_DIGIT_SUPERWORD_REGEX: &str = r"\p{N}| ?[^\s\p{L}\p{N}']+[\r\n/]*| +(?!\S)";

/// Named pre-tokenizer regex pairs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Preset {
    /// [`SUBWORD_REGEX`] + [`SUPERWORD_REGEX`]: GPT-4o-style word split, digits ≤3.
    #[default]
    Default,
    /// [`CL100K_SUBWORD_REGEX`] + [`SUPERWORD_REGEX`]: GPT-4-style contractions.
    Cl100k,
    /// [`SINGLE_DIGIT_SUBWORD_REGEX`] + [`SINGLE_DIGIT_SUPERWORD_REGEX`]: one digit per token.
    SingleDigit,
}

impl Preset {
    /// `(subword_regex, superword_regex)`.
    pub fn regexes(self) -> (&'static str, &'static str) {
        match self {
            Preset::Default => (SUBWORD_REGEX, SUPERWORD_REGEX),
            Preset::Cl100k => (CL100K_SUBWORD_REGEX, SUPERWORD_REGEX),
            Preset::SingleDigit => (SINGLE_DIGIT_SUBWORD_REGEX, SINGLE_DIGIT_SUPERWORD_REGEX),
        }
    }

    pub const ALL: [Preset; 3] = [Preset::Default, Preset::Cl100k, Preset::SingleDigit];

    pub fn name(self) -> &'static str {
        match self {
            Preset::Default => "default",
            Preset::Cl100k => "cl100k",
            Preset::SingleDigit => "single-digit",
        }
    }
}

impl std::str::FromStr for Preset {
    type Err = crate::Error;
    fn from_str(s: &str) -> Result<Self> {
        Preset::ALL.into_iter().find(|p| p.name() == s.trim().to_ascii_lowercase()).ok_or_else(|| {
            crate::Error::Config(format!("unknown pretok preset {s:?} (default, cl100k, single-digit)"))
        })
    }
}

/// Build a `Split(regex) → ByteLevel` pre-tokenizer sequence.
pub fn build(regex: &str) -> Result<Sequence> {
    Ok(Sequence::new(vec![
        PreTokenizerWrapper::Split(build_split(regex)?),
        PreTokenizerWrapper::ByteLevel(ByteLevel::new(false, true, false)),
    ]))
}

/// Pre-tokenize `text`, pushing each byte-level piece string into `out`.
pub fn pieces_into(seq: &Sequence, text: &str, out: &mut Vec<String>) {
    let mut pts = PreTokenizedString::from(text);
    if seq.pre_tokenize(&mut pts).is_err() {
        return;
    }
    for (s, _, _) in pts.get_splits(OffsetReferential::Normalized, OffsetType::Char) {
        if !s.is_empty() {
            out.push(s.to_string());
        }
    }
}

/// Pre-tokenize `text` into byte-level pieces (convenience over [`pieces_into`]).
pub fn pieces(seq: &Sequence, text: &str) -> Vec<String> {
    let mut out = Vec::new();
    pieces_into(seq, text, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage1_splits_words_stage2_keeps_phrases() {
        let s1 = build(SUBWORD_REGEX).unwrap();
        let s2 = build(SUPERWORD_REGEX).unwrap();
        let text = "by the way, it's 2024 now";
        let p1 = pieces(&s1, text);
        let p2 = pieces(&s2, text);
        assert_eq!(p1, vec!["by", "Ġthe", "Ġway", ",", "Ġit", "'s", "Ġ", "202", "4", "Ġnow"]);
        // Stage 2: words + the spaces between them stay in one piece; only the
        // comma and the digits are isolated.
        assert_eq!(p2, vec!["byĠtheĠway", ",", "Ġit'sĠ", "202", "4", "Ġnow"]);
    }

    #[test]
    fn presets_compile_and_differ_on_digits_and_contractions() {
        for p in Preset::ALL {
            let (a, b) = p.regexes();
            build(a).unwrap();
            build(b).unwrap();
            assert_eq!(p.name().parse::<Preset>().unwrap(), p);
        }
        let (sd1, sd2) = Preset::SingleDigit.regexes();
        assert_eq!(pieces(&build(sd1).unwrap(), "in 2024"), vec!["in", "Ġ", "2", "0", "2", "4"]);
        assert_eq!(pieces(&build(sd2).unwrap(), "in 2024"), vec!["inĠ", "2", "0", "2", "4"]);
        let (cl, _) = Preset::Cl100k.regexes();
        assert_eq!(pieces(&build(cl).unwrap(), "it's Done"), vec!["it", "'s", "ĠDone"]);
        assert!("nope".parse::<Preset>().is_err());
    }

    #[test]
    fn stage2_isolates_single_punctuation() {
        let s2 = build(SUPERWORD_REGEX).unwrap();
        assert_eq!(pieces(&s2, "end. The"), vec!["end", ".", "ĠThe"]);
    }
}
