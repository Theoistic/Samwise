//! Corpus analysis: is this data safe to sample from, and how?
//!
//! [`analyze`] streams the corpus once and reports, per position slice (the
//! first tenth of the bytes, the second tenth, …):
//!
//! * size, document count and average length,
//! * lexical density (distinct words per KB),
//! * character-class mix (letters, digits, whitespace, punctuation, non-ASCII),
//! * **novelty** — the share of a slice's distinct words that never appeared in
//!   any earlier slice. In shuffled data novelty decays smoothly; a *jump* means
//!   a new domain starts there (all the maths, then all the poetry), and
//!   training on the head of the file would never see it.
//!
//! Plus corpus-wide figures — distinct words, hapax legomena (words seen in
//! exactly one document), exact-duplicate documents — and plain-language
//! warnings with the sampling settings that address them. Words are runs of
//! alphanumerics; words containing digits are ignored for novelty and hapax
//! counts (numbers are almost always novel and would swamp the signal).

use std::path::PathBuf;
use std::time::Instant;

use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

use crate::corpus::{self, Doc};
use crate::progress::{Event, Reporter};
use crate::Result;

/// Character-class shares of a stretch of text (fractions of all chars).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct CharMix {
    pub letters: f64,
    pub digits: f64,
    pub whitespace: f64,
    pub punctuation: f64,
    pub non_ascii: f64,
}

#[derive(Debug, Clone, Copy, Default)]
struct CharCounts {
    letters: u64,
    digits: u64,
    whitespace: u64,
    punctuation: u64,
    non_ascii: u64,
    total: u64,
}

impl CharCounts {
    fn of(text: &str) -> Self {
        let mut c = CharCounts::default();
        for ch in text.chars() {
            c.total += 1;
            if !ch.is_ascii() {
                c.non_ascii += 1;
            } else if ch.is_ascii_alphabetic() {
                c.letters += 1;
            } else if ch.is_ascii_digit() {
                c.digits += 1;
            } else if ch.is_ascii_whitespace() {
                c.whitespace += 1;
            } else {
                c.punctuation += 1;
            }
        }
        c
    }
    fn add(&mut self, o: &CharCounts) {
        self.letters += o.letters;
        self.digits += o.digits;
        self.whitespace += o.whitespace;
        self.punctuation += o.punctuation;
        self.non_ascii += o.non_ascii;
        self.total += o.total;
    }
    fn mix(&self) -> CharMix {
        let t = self.total.max(1) as f64;
        CharMix {
            letters: self.letters as f64 / t,
            digits: self.digits as f64 / t,
            whitespace: self.whitespace as f64 / t,
            punctuation: self.punctuation as f64 / t,
            non_ascii: self.non_ascii as f64 / t,
        }
    }
}

/// Statistics for one position slice of the corpus.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SliceStats {
    /// 0-based slice number.
    pub index: usize,
    pub docs: u64,
    pub bytes: u64,
    pub avg_doc_bytes: f64,
    /// Distinct words in this slice.
    pub unique_words: u64,
    /// Distinct words in this slice not seen in any earlier slice.
    pub novel_words: u64,
    /// `novel_words / unique_words`.
    pub novelty: f64,
    /// Distinct words per KB of text: lexical density. Drops sharply when the
    /// content switches to simpler or repetitive text (children's stories, logs).
    pub words_per_kb: f64,
    pub chars: CharMix,
    /// Exact duplicates of a document seen earlier (anywhere).
    pub duplicate_docs: u64,
}

/// Statistics for one input file.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FileStats {
    pub path: String,
    pub docs: u64,
    pub bytes: u64,
}

/// The full report.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CorpusReport {
    pub docs: u64,
    /// Raw input bytes read.
    pub bytes: u64,
    /// Bytes of extracted text.
    pub text_bytes: u64,
    pub avg_doc_bytes: f64,
    pub unique_words: u64,
    /// Words that occur in exactly one document.
    pub hapax_words: u64,
    pub hapax_share: f64,
    pub duplicate_docs: u64,
    pub duplicate_share: f64,
    pub chars: CharMix,
    pub files: Vec<FileStats>,
    pub slices: Vec<SliceStats>,
    /// Plain-language findings and the settings that address them.
    pub warnings: Vec<String>,
    pub seconds: f64,
}

/// Analyze a corpus in `slices` position slices (10 is a good default).
pub fn analyze(
    paths: &[PathBuf],
    field: &str,
    slices: usize,
    reporter: &mut dyn Reporter,
) -> Result<CorpusReport> {
    let t0 = Instant::now();
    let slices = slices.max(1);
    let total = corpus::total_bytes(paths)?.max(1);
    let mut df: FxHashMap<u64, u32> = FxHashMap::default();
    let mut seen_docs: FxHashSet<u64> = FxHashSet::default();
    let mut slice_counts: Vec<CharCounts> = vec![CharCounts::default(); slices];
    let mut slice_stats: Vec<SliceStats> =
        (0..slices).map(|i| SliceStats { index: i, ..Default::default() }).collect();
    let mut files: Vec<FileStats> =
        paths.iter().map(|p| FileStats { path: p.display().to_string(), ..Default::default() }).collect();
    let mut all_chars = CharCounts::default();
    let mut text_bytes = 0u64;
    let mut docs = 0u64;
    // Documents arrive in position order, so one set tracks the distinct words
    // of the slice currently being filled.
    let mut cur_slice = 0usize;
    let mut cur_words: FxHashSet<u64> = FxHashSet::default();

    let bytes = corpus::for_each_batch(paths, field, |batch: Vec<Doc>| {
        let per_doc: Vec<(FxHashSet<u64>, CharCounts, u64)> = batch
            .par_iter()
            .map(|d| (corpus::word_hashes(&d.text, true), CharCounts::of(&d.text), corpus::hash_str(&d.text)))
            .collect();
        for (d, (words, chars, h)) in batch.iter().zip(per_doc) {
            let s = ((d.offset * slices as u64) / total).min(slices as u64 - 1) as usize;
            if s != cur_slice {
                slice_stats[cur_slice].unique_words = cur_words.len() as u64;
                cur_words.clear();
                cur_slice = s;
            }
            let st = &mut slice_stats[s];
            st.docs += 1;
            st.bytes += d.text.len() as u64;
            if !seen_docs.insert(h) {
                st.duplicate_docs += 1;
            }
            for w in words {
                cur_words.insert(w);
                let e = df.entry(w).or_insert(0);
                if *e == 0 {
                    st.novel_words += 1;
                }
                *e += 1;
            }
            slice_counts[s].add(&chars);
            all_chars.add(&chars);
            text_bytes += d.text.len() as u64;
            docs += 1;
            files[d.file].docs += 1;
            files[d.file].bytes += d.text.len() as u64;
        }
        reporter.report(Event::CorpusProgress {
            bytes: batch.last().map_or(0, |d| d.offset),
            docs: docs as usize,
        });
        Ok(true)
    })?;

    slice_stats[cur_slice].unique_words = cur_words.len() as u64;
    for (i, st) in slice_stats.iter_mut().enumerate() {
        st.avg_doc_bytes = if st.docs > 0 { st.bytes as f64 / st.docs as f64 } else { 0.0 };
        st.chars = slice_counts[i].mix();
        st.novelty = if st.unique_words > 0 { st.novel_words as f64 / st.unique_words as f64 } else { 0.0 };
        st.words_per_kb = if st.bytes > 0 { st.unique_words as f64 * 1000.0 / st.bytes as f64 } else { 0.0 };
    }

    let hapax = df.values().filter(|&&c| c == 1).count() as u64;
    let dupes: u64 = slice_stats.iter().map(|s| s.duplicate_docs).sum();
    let mut report = CorpusReport {
        docs,
        bytes,
        text_bytes,
        avg_doc_bytes: if docs > 0 { text_bytes as f64 / docs as f64 } else { 0.0 },
        unique_words: df.len() as u64,
        hapax_words: hapax,
        hapax_share: if df.is_empty() { 0.0 } else { hapax as f64 / df.len() as f64 },
        duplicate_docs: dupes,
        duplicate_share: if docs > 0 { dupes as f64 / docs as f64 } else { 0.0 },
        chars: all_chars.mix(),
        files,
        slices: slice_stats,
        warnings: Vec::new(),
        seconds: t0.elapsed().as_secs_f64(),
    };
    report.warnings = warnings(&report);
    Ok(report)
}

fn warnings(r: &CorpusReport) -> Vec<String> {
    let mut w = Vec::new();
    let slices: Vec<&SliceStats> = r.slices.iter().filter(|s| s.docs > 0).collect();
    if slices.len() >= 3 {
        // A domain shift shows as novelty rising sharply again after it has
        // decayed: compare each slice with the minimum novelty seen before it.
        // Thresholds are deliberately loose about ordinary topic clustering in
        // web text (which moves novelty by ±10 points) and tight on a genuine
        // new domain (which doubles it).
        let mut min_before = slices[0].novelty;
        let mut shifts = Vec::new();
        for s in &slices[1..] {
            if s.novelty > 0.2 && s.novelty > min_before * 2.0 && s.novelty - min_before > 0.15 {
                shifts.push(s.index);
            }
            min_before = min_before.min(s.novelty);
        }
        if !shifts.is_empty() {
            let pos: Vec<String> =
                shifts.iter().map(|i| format!("{}%", i * 100 / r.slices.len().max(1))).collect();
            w.push(format!(
                "Vocabulary shifts part-way through the corpus (new words spike at {}): the data is not shuffled, so a head sample would miss whole domains. Use `--sample uniform` (default) or `--sample coverage`; do not use `--sample head`.",
                pos.join(", ")
            ));
        }
        // Character-class drift: digit or non-ASCII share far from the overall.
        let drift = |name: &str, get: fn(&CharMix) -> f64| -> Option<String> {
            let overall = get(&r.chars);
            if overall < 0.002 {
                return None;
            }
            let max = slices.iter().map(|s| get(&s.chars)).fold(0.0, f64::max);
            let min = slices.iter().map(|s| get(&s.chars)).fold(1.0, f64::min);
            (max > overall * 2.0 || min < overall * 0.5).then(|| {
                format!(
                    "The {name} share ranges from {:.1}% to {:.1}% across the corpus (overall {:.1}%): content differs by position. Prefer `--sample uniform` or `--sample coverage` over a head sample.",
                    min * 100.0,
                    max * 100.0,
                    overall * 100.0
                )
            })
        };
        if let Some(m) = drift("digit", |c| c.digits) {
            w.push(m);
        }
        if let Some(m) = drift("non-ASCII", |c| c.non_ascii) {
            w.push(m);
        }
        // Shape drift: document length or lexical density varying widely by position.
        let ratio_warn = |name: &str, unit: &str, get: fn(&SliceStats) -> f64| -> Option<String> {
            let vals: Vec<f64> = slices.iter().map(|s| get(s)).filter(|v| *v > 0.0).collect();
            if vals.len() < 3 {
                return None;
            }
            let max = vals.iter().cloned().fold(0.0, f64::max);
            let min = vals.iter().cloned().fold(f64::MAX, f64::min);
            (max > min * 2.5).then(|| {
                format!(
                    "{name} ranges from {min:.0} to {max:.0} {unit} across the corpus: the content changes character by position (different domains or sources laid out one after another). Prefer `--sample uniform` or `--sample coverage` over a head sample."
                )
            })
        };
        if let Some(m) = ratio_warn("Document length", "bytes/doc", |s| s.avg_doc_bytes) {
            w.push(m);
        }
        if let Some(m) = ratio_warn("Lexical density", "distinct words/KB", |s| s.words_per_kb) {
            w.push(m);
        }
    }
    if r.duplicate_share > 0.02 {
        w.push(format!(
            "{:.1}% of documents are exact duplicates ({}). They skew merge counts and waste budget: pass `--dedup`.",
            r.duplicate_share * 100.0,
            r.duplicate_docs
        ));
    }
    if r.hapax_share > 0.5 && r.unique_words > 10_000 {
        w.push(format!(
            "{:.0}% of distinct words occur in only one document (long-tail heavy). `--sample coverage` reserves part of the budget for the documents richest in rare words.",
            r.hapax_share * 100.0
        ));
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Silent;

    #[test]
    fn detects_domain_shift_and_duplicates() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("c.jsonl");
        let mut s = String::new();
        // Maths for the first half, poetry (3x longer documents) for the
        // second, then duplicates.
        for i in 0..400 {
            s.push_str(&format!(
                "{{\"text\":\"theorem {i}: let x{i} be an integer; then {i}^2 >= 0 holds\"}}\n"
            ));
        }
        for i in 0..400 {
            let line = format!("poem {i}: the moon whispers softly over silver waves and stars{i}; ");
            s.push_str(&format!("{{\"text\":\"{line}{line}{line}\"}}\n"));
        }
        let first_poem = "poem 0: the moon whispers softly over silver waves and stars0; ".repeat(3);
        for _ in 0..40 {
            s.push_str(&format!("{{\"text\":\"{first_poem}\"}}\n"));
        }
        std::fs::write(&p, s).unwrap();
        let r = analyze(&[p], "text", 10, &mut Silent).unwrap();
        assert_eq!(r.docs, 840);
        assert_eq!(r.slices.len(), 10);
        assert_eq!(r.duplicate_docs, 40);
        assert!(r.warnings.iter().any(|w| w.contains("not shuffled")), "{:?}", r.warnings);
        assert!(r.warnings.iter().any(|w| w.contains("duplicates")), "{:?}", r.warnings);
        assert!(r.warnings.iter().any(|w| w.contains("Document length")), "{:?}", r.warnings);
        // Novelty is ~0 through the maths half, then spikes where poetry begins.
        let novelty: Vec<f64> = r.slices.iter().map(|s| s.novelty).collect();
        let spike = novelty[2..].iter().cloned().fold(0.0, f64::max);
        assert!(spike > 0.3 && novelty[1] < 0.05, "{novelty:?}");
        // Digit share drops in the poetry half.
        assert!(r.slices[0].chars.digits > r.slices[9].chars.digits);
    }

    #[test]
    fn shuffled_corpus_is_quiet() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("c.jsonl");
        let mut s = String::new();
        for i in 0..800 {
            if i % 2 == 0 {
                s.push_str(&format!(
                    "{{\"text\":\"theorem {i}: let x{i} be an integer; then {i}^2 >= 0 holds\"}}\n"
                ));
            } else {
                s.push_str(&format!(
                    "{{\"text\":\"poem {i}: the moon whispers softly over silver waves and stars{i}\"}}\n"
                ));
            }
        }
        std::fs::write(&p, s).unwrap();
        let r = analyze(&[p], "text", 10, &mut Silent).unwrap();
        assert!(r.warnings.is_empty(), "{:?}", r.warnings);
        assert_eq!(r.duplicate_docs, 0);
    }
}
