//! Reading training text from JSONL / plain-text files, with sampling.
//!
//! One rule decides what "the text" of a line is ([`line_text`]):
//!
//! * a JSON object with a string `field` (default `"text"`) → that string;
//! * a JSON object with a `conversations` (ShareGPT) or `messages` (OpenAI) array
//!   → every turn's `value` / `content`, joined by newlines;
//! * a JSON object with neither → skipped;
//! * any other non-empty line → the line itself (so plain `.txt` files work).
//!
//! # Sampling
//!
//! Vocabulary training rarely needs a whole multi-gigabyte corpus, but taking
//! the *first* N megabytes is only safe when the data is shuffled: a corpus laid
//! out as "all the maths, then all the poetry" would never show the trainer a
//! poem. [`LoadOptions::sampling`] chooses how a byte budget is filled:
//!
//! * [`Sampling::Head`] — the first `max_bytes` (fastest; fine for shuffled data).
//! * [`Sampling::Uniform`] — every document has the same chance of being kept,
//!   wherever it sits in the files (one streaming pass, deterministic per seed).
//! * [`Sampling::Coverage`] — a uniform sample for most of the budget plus the
//!   documents richest in *rare* words (highest mean inverse document
//!   frequency) for the rest, so edge cases and long-tail vocabulary make it in.
//!   Two streaming passes.
//!
//! Exact-duplicate documents can be dropped in any mode (`dedup`), and
//! [`crate::analysis`] reports whether a corpus needs any of this.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fs::File;
use std::hash::{Hash, Hasher};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::Instant;

use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet, FxHasher};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::Model as _;

use crate::progress::{Event, Reporter, Stage};
use crate::train::pretok;
use crate::{Error, Result};

const BATCH: usize = 50_000;

// ── text extraction ───────────────────────────────────────────────────────────

fn record_turns(record: &Value) -> Option<&Vec<Value>> {
    record.get("conversations").or_else(|| record.get("messages")).and_then(Value::as_array)
}

/// Extract the text of one parsed JSON record (see module docs).
pub fn record_text(record: &Value, field: &str) -> Option<String> {
    if let Some(s) = record.get(field).and_then(Value::as_str) {
        let s = s.trim();
        if !s.is_empty() {
            return Some(s.to_string());
        }
    }
    if let Some(turns) = record_turns(record) {
        let parts: Vec<&str> = turns
            .iter()
            .filter_map(|t| t.get("value").or_else(|| t.get("content")).and_then(Value::as_str))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if !parts.is_empty() {
            return Some(parts.join("\n"));
        }
    }
    None
}

/// Extract the text of one input line (JSONL record or raw text).
pub fn line_text(line: &str, field: &str) -> Option<String> {
    let t = line.trim();
    if t.is_empty() {
        return None;
    }
    if t.starts_with('{') {
        // A JSON object: use its text, or skip it if it has none — never fall
        // back to the raw JSON, which would feed braces into the vocabulary.
        return serde_json::from_str::<Value>(t).ok().and_then(|v| record_text(&v, field));
    }
    Some(t.to_string())
}

// ── streaming reader ──────────────────────────────────────────────────────────

/// One extracted document during a streaming pass.
pub(crate) struct Doc {
    pub text: String,
    /// Global 0-based line index across all files (stable across passes).
    pub index: u64,
    /// Byte offset of the line, cumulative across files.
    pub offset: u64,
    /// Index into the `paths` slice.
    pub file: usize,
}

/// Sum of the input file sizes (the denominator for position-based sampling).
pub(crate) fn total_bytes(paths: &[PathBuf]) -> Result<u64> {
    let mut total = 0;
    for p in paths {
        total += std::fs::metadata(p).map_err(|e| Error::io(p, e))?.len();
    }
    Ok(total)
}

/// Stream the corpus in batches: lines are read sequentially, the JSON parse
/// runs in parallel, and `f` receives each batch of extracted documents in
/// order. Returning `Ok(false)` from `f` stops early. Returns the number of
/// raw bytes read.
pub(crate) fn for_each_batch(
    paths: &[PathBuf],
    field: &str,
    mut f: impl FnMut(Vec<Doc>) -> Result<bool>,
) -> Result<u64> {
    let mut raw: Vec<String> = Vec::with_capacity(BATCH);
    let mut bytes: u64 = 0;
    let mut index: u64 = 0;
    'outer: for (fi, path) in paths.iter().enumerate() {
        let file = File::open(path).map_err(|e| Error::io(path, e))?;
        let mut reader = BufReader::with_capacity(8 << 20, file);
        let mut line = String::new();
        let mut batch_start_offset = bytes;
        let mut batch_start_index = index;
        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(n) => bytes += n as u64,
                Err(e) => return Err(Error::io(path, e)),
            }
            raw.push(std::mem::take(&mut line));
            index += 1;
            if raw.len() >= BATCH {
                let docs = extract(&raw, field, batch_start_index, batch_start_offset, fi);
                raw.clear();
                batch_start_offset = bytes;
                batch_start_index = index;
                if !f(docs)? {
                    break 'outer;
                }
            }
        }
        if !raw.is_empty() {
            let docs = extract(&raw, field, batch_start_index, batch_start_offset, fi);
            raw.clear();
            if !f(docs)? {
                break 'outer;
            }
        }
    }
    Ok(bytes)
}

fn extract(raw: &[String], field: &str, first_index: u64, start_offset: u64, file: usize) -> Vec<Doc> {
    // Offsets of each line within the batch (prefix sums), then extract in parallel.
    let mut offsets = Vec::with_capacity(raw.len());
    let mut o = start_offset;
    for l in raw {
        offsets.push(o);
        o += l.len() as u64;
    }
    raw.par_iter()
        .zip(offsets.par_iter())
        .enumerate()
        .filter_map(|(i, (line, &offset))| {
            line_text(line, field).map(|text| Doc { text, index: first_index + i as u64, offset, file })
        })
        .collect()
}

// ── words + hashing helpers (shared with `analysis`) ──────────────────────────

pub(crate) fn hash_str(s: &str) -> u64 {
    let mut h = FxHasher::default();
    s.hash(&mut h);
    h.finish()
}

/// Add a word unless `alpha_only` and it contains a digit (numbers are almost
/// always novel, which would swamp the novelty signal).
fn push_word(set: &mut FxHashSet<u64>, word: &str, alpha_only: bool) {
    if !alpha_only || !word.chars().any(|c| c.is_numeric()) {
        set.insert(hash_str(word));
    }
}

/// Distinct word hashes of a document. A "word" is a maximal run of
/// alphanumeric chars (case-sensitive), which is cheap and close enough to a
/// pre-tokenizer for frequency purposes. With `alpha_only`, words containing
/// digits are skipped.
pub(crate) fn word_hashes(text: &str, alpha_only: bool) -> FxHashSet<u64> {
    let mut set = FxHashSet::default();
    let mut start: Option<usize> = None;
    for (i, c) in text.char_indices() {
        match (c.is_alphanumeric(), start) {
            (true, None) => start = Some(i),
            (false, Some(s)) => {
                push_word(&mut set, &text[s..i], alpha_only);
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        push_word(&mut set, &text[s..], alpha_only);
    }
    set
}

/// A deterministic uniform number in `[0, 1)` for (seed, index) — SplitMix64,
/// so sampling decisions do not depend on thread scheduling or read order.
fn unit_hash(seed: u64, index: u64) -> f64 {
    let mut z = seed ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

// ── loading ───────────────────────────────────────────────────────────────────

/// How a byte budget (`max_bytes`) is filled from a larger corpus.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Sampling {
    /// The first `max_bytes` of the files. Fastest; assumes shuffled data.
    Head,
    /// Every document is kept with the same probability, regardless of position.
    #[default]
    Uniform,
    /// A uniform sample for `1 - rare_fraction` of the budget, plus the
    /// documents with the highest mean inverse document frequency (the most
    /// rare words) for the rest.
    Coverage,
}

impl Sampling {
    pub fn label(self) -> &'static str {
        match self {
            Sampling::Head => "head",
            Sampling::Uniform => "uniform",
            Sampling::Coverage => "coverage",
        }
    }
}

/// Everything that shapes corpus loading.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadOptions {
    /// JSON field holding the text of plain records. Default `"text"`.
    pub field: String,
    /// Byte budget (0 = load everything). Measured on the raw input lines.
    pub max_bytes: u64,
    /// How the budget is filled. Ignored when `max_bytes` is 0.
    pub sampling: Sampling,
    /// Seed for the sampling decisions. Default 42.
    pub seed: u64,
    /// For [`Sampling::Coverage`]: share of the budget reserved for rare-word
    /// documents. Default 0.3.
    pub rare_fraction: f64,
    /// Drop exact-duplicate documents. Default false.
    pub dedup: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            field: "text".into(),
            max_bytes: 0,
            sampling: Sampling::Uniform,
            seed: 42,
            rare_fraction: 0.3,
            dedup: false,
        }
    }
}

/// Load a corpus into memory. Stops after `max_bytes` of input (0 =
/// unlimited): the *first* `max_bytes` — see [`load_with`] for sampling that
/// covers the whole corpus.
pub fn load_texts(
    paths: &[PathBuf],
    field: &str,
    max_bytes: u64,
    reporter: &mut dyn Reporter,
) -> Result<Vec<String>> {
    let opts = LoadOptions { field: field.into(), max_bytes, sampling: Sampling::Head, ..Default::default() };
    load_with(paths, &opts, reporter)
}

/// Convenience: [`load_texts`] for a single file.
pub fn load_file(
    path: impl AsRef<Path>,
    field: &str,
    max_bytes: u64,
    reporter: &mut dyn Reporter,
) -> Result<Vec<String>> {
    load_texts(&[path.as_ref().to_path_buf()], field, max_bytes, reporter)
}

/// Load a corpus according to `opts` (see the module docs for the sampling
/// modes). Memory is roughly the kept text size.
pub fn load_with(paths: &[PathBuf], opts: &LoadOptions, reporter: &mut dyn Reporter) -> Result<Vec<String>> {
    if paths.is_empty() {
        return Err(Error::Config("no corpus files given".into()));
    }
    if !(0.0..=1.0).contains(&opts.rare_fraction) {
        return Err(Error::Config("rare_fraction must be within 0..=1".into()));
    }
    let t = Instant::now();
    let total = total_bytes(paths)?;
    let budget = opts.max_bytes;
    let unlimited = budget == 0 || budget >= total;
    let mode = if unlimited { None } else { Some(opts.sampling) };
    let mut seen: FxHashSet<u64> = FxHashSet::default();
    let dedup = opts.dedup;
    let keep = |seen: &mut FxHashSet<u64>, texts: &mut Vec<String>, doc: Doc| {
        if dedup && !seen.insert(hash_str(&doc.text)) {
            return;
        }
        texts.push(doc.text);
    };

    let mut texts: Vec<String> = Vec::new();
    let bytes = match mode {
        None | Some(Sampling::Head) => {
            let mut read = 0u64;
            for_each_batch(paths, &opts.field, |docs| {
                for d in docs {
                    if !unlimited && d.offset >= budget {
                        return Ok(false);
                    }
                    read = read.max(d.offset);
                    keep(&mut seen, &mut texts, d);
                }
                reporter.report(Event::CorpusProgress { bytes: read, docs: texts.len() });
                Ok(true)
            })?
        }
        Some(Sampling::Uniform) => {
            let p = budget as f64 / total as f64;
            for_each_batch(paths, &opts.field, |docs| {
                for d in docs {
                    if unit_hash(opts.seed, d.index) < p {
                        keep(&mut seen, &mut texts, d);
                    }
                }
                reporter.report(Event::CorpusProgress { bytes: docs_end(&texts, total), docs: texts.len() });
                Ok(true)
            })?
        }
        Some(Sampling::Coverage) => {
            // Pass 1: document frequency of every word.
            reporter.report(Event::Info(format!(
                "coverage sampling: pass 1 (document frequencies) over {} MB",
                total / 1_000_000
            )));
            let mut df: FxHashMap<u64, u32> = FxHashMap::default();
            let mut n_docs = 0u64;
            for_each_batch(paths, &opts.field, |docs| {
                n_docs += docs.len() as u64;
                let sets: Vec<FxHashSet<u64>> =
                    docs.par_iter().map(|d| word_hashes(&d.text, false)).collect();
                for s in sets {
                    for h in s {
                        *df.entry(h).or_insert(0) += 1;
                    }
                }
                reporter.report(Event::CorpusProgress {
                    bytes: docs.last().map_or(0, |d| d.offset),
                    docs: n_docs as usize,
                });
                Ok(true)
            })?;
            reporter.report(Event::Info(format!(
                "coverage sampling: {n_docs} docs, {} distinct words; pass 2 (scoring + selection)",
                df.len()
            )));
            // Pass 2: uniform share by Bernoulli, rare share by a bounded heap
            // of the highest mean-IDF documents.
            let rare_budget = (budget as f64 * opts.rare_fraction) as u64;
            let p = (budget - rare_budget) as f64 / total as f64;
            let ln_n = ((n_docs + 1) as f64).ln();
            let mut heap: BinaryHeap<Reverse<(u64, u64)>> = BinaryHeap::new(); // (score bits, index)
            let mut rare: FxHashMap<u64, String> = FxHashMap::default();
            let mut rare_bytes = 0u64;
            let bytes = for_each_batch(paths, &opts.field, |docs| {
                let scored: Vec<(Doc, f64)> = docs
                    .into_par_iter()
                    .map(|d| {
                        let words = word_hashes(&d.text, false);
                        let score = if words.is_empty() {
                            0.0
                        } else {
                            let sum: f64 = words
                                .iter()
                                .map(|h| ln_n - ((df.get(h).copied().unwrap_or(0) + 1) as f64).ln())
                                .sum();
                            sum / words.len() as f64
                        };
                        (d, score)
                    })
                    .collect();
                for (d, score) in scored {
                    if unit_hash(opts.seed, d.index) < p {
                        keep(&mut seen, &mut texts, d);
                        continue;
                    }
                    if rare_budget == 0 || (opts.dedup && seen.contains(&hash_str(&d.text))) {
                        continue;
                    }
                    let len = d.text.len() as u64;
                    if len > rare_budget {
                        continue;
                    }
                    let key = (score.max(0.0).to_bits(), d.index);
                    heap.push(Reverse(key));
                    rare_bytes += len;
                    rare.insert(d.index, d.text);
                    while rare_bytes > rare_budget {
                        if let Some(Reverse((_, idx))) = heap.pop() {
                            if let Some(t) = rare.remove(&idx) {
                                rare_bytes -= t.len() as u64;
                            }
                        }
                    }
                }
                reporter.report(Event::CorpusProgress {
                    bytes: docs_end(&texts, total),
                    docs: texts.len() + rare.len(),
                });
                Ok(true)
            })?;
            let n_uniform = texts.len();
            let mut rare_docs: Vec<(u64, String)> = rare.into_iter().collect();
            rare_docs.sort_by_key(|(i, _)| *i);
            for (_, text) in rare_docs {
                keep(&mut seen, &mut texts, Doc { text, index: 0, offset: 0, file: 0 });
            }
            reporter.report(Event::Info(format!(
                "coverage sampling: kept {n_uniform} uniform + {} rare-word docs",
                texts.len() - n_uniform
            )));
            bytes
        }
    };
    let kept: u64 = texts.iter().map(|t| t.len() as u64).sum();
    reporter.report(Event::Info(format!(
        "corpus: {} docs, {} MB of text kept from {} MB read ({} sampling{})",
        texts.len(),
        kept / 1_000_000,
        bytes / 1_000_000,
        mode.map_or("no", Sampling::label),
        if opts.dedup { ", dedup" } else { "" }
    )));
    reporter.report(Event::CorpusLoaded { bytes, docs: texts.len(), secs: t.elapsed().as_secs_f64() });
    Ok(texts)
}

/// Rough progress position for sampling passes (kept text as a share of total).
fn docs_end(texts: &[String], total: u64) -> u64 {
    texts.iter().map(|t| t.len() as u64).sum::<u64>().min(total)
}

fn merge_into<K: std::hash::Hash + Eq>(global: &mut FxHashMap<K, i64>, batch: FxHashMap<K, i64>) {
    for (k, v) in batch {
        *global.entry(k).or_insert(0) += v;
    }
}

// ── training count passes ─────────────────────────────────────────────────────

/// Stage 1: count byte-level *word* strings over the corpus (parallel).
pub(crate) fn count_words(
    texts: &[String],
    seq: &Sequence,
    reporter: &mut dyn Reporter,
) -> FxHashMap<String, i64> {
    let t = Instant::now();
    reporter.report(Event::CountStart(Stage::Subword));
    let m = texts
        .par_iter()
        .with_min_len(256)
        .fold(
            || (FxHashMap::<String, i64>::default(), Vec::<String>::new()),
            |(mut m, mut buf), text| {
                buf.clear();
                pretok::pieces_into(seq, text, &mut buf);
                for p in buf.drain(..) {
                    *m.entry(p).or_insert(0) += 1;
                }
                (m, buf)
            },
        )
        .map(|(m, _)| m)
        .reduce(FxHashMap::default, |mut a, b| {
            merge_into(&mut a, b);
            a
        });
    reporter.report(Event::CountDone {
        stage: Stage::Subword,
        unique: m.len(),
        secs: t.elapsed().as_secs_f64(),
    });
    m
}

/// Stage 2: count superword *chunks* as stage-1 token-id sequences (parallel).
pub(crate) fn count_chunks(
    texts: &[String],
    seq: &Sequence,
    bpe: &BPE,
    reporter: &mut dyn Reporter,
) -> FxHashMap<Vec<u32>, i64> {
    let t = Instant::now();
    reporter.report(Event::CountStart(Stage::Superword));
    let m = texts
        .par_iter()
        .with_min_len(128)
        .fold(
            || (FxHashMap::<Vec<u32>, i64>::default(), Vec::<String>::new()),
            |(mut m, mut buf), text| {
                buf.clear();
                pretok::pieces_into(seq, text, &mut buf);
                for p in buf.drain(..) {
                    if let Ok(toks) = bpe.tokenize(&p) {
                        let ids: Vec<u32> = toks.iter().map(|t| t.id).collect();
                        if !ids.is_empty() {
                            *m.entry(ids).or_insert(0) += 1;
                        }
                    }
                }
                (m, buf)
            },
        )
        .map(|(m, _)| m)
        .reduce(FxHashMap::default, |mut a, b| {
            merge_into(&mut a, b);
            a
        });
    reporter.report(Event::CountDone {
        stage: Stage::Superword,
        unique: m.len(),
        secs: t.elapsed().as_secs_f64(),
    });
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Silent;
    use serde_json::json;

    #[test]
    fn line_text_shapes() {
        assert_eq!(line_text("  ", "text"), None);
        assert_eq!(line_text("plain text line", "text").as_deref(), Some("plain text line"));
        assert_eq!(line_text(r#"{"text":"hi"}"#, "text").as_deref(), Some("hi"));
        assert_eq!(line_text(r#"{"body":"hi"}"#, "body").as_deref(), Some("hi"));
        assert_eq!(
            line_text(
                r#"{"conversations":[{"from":"human","value":"a"},{"from":"gpt","value":"b"}]}"#,
                "text"
            )
            .as_deref(),
            Some("a\nb")
        );
        assert_eq!(
            line_text(
                r#"{"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"y"}]}"#,
                "text"
            )
            .as_deref(),
            Some("x\ny")
        );
        assert_eq!(line_text(r#"{"meta":1}"#, "text"), None);
        assert_eq!(line_text(r#"{"text": "#, "text"), None);
    }

    #[test]
    fn plain_field_wins_over_conversations() {
        let rec = json!({"text": "direct", "conversations": [{"from": "gpt", "value": "ignored"}]});
        assert_eq!(record_text(&rec, "text").as_deref(), Some("direct"));
    }

    #[test]
    fn word_hashes_split_on_non_alphanumerics() {
        let h = word_hashes("Hello, hello world-wide 42 ünïcode", false);
        assert_eq!(h.len(), 6); // Hello hello world wide 42 ünïcode
        assert!(h.contains(&hash_str("wide")));
    }

    /// Two "domains" laid out one after the other: 300 maths lines then 300
    /// poetry lines, all distinct, plus 50 exact duplicates at the end.
    fn ordered_corpus(dir: &Path) -> PathBuf {
        let p = dir.join("c.jsonl");
        let mut s = String::new();
        for i in 0..300 {
            s.push_str(&format!("{{\"text\":\"theorem {i}: let x{i} be an integer, then x{i}^2 >= 0\"}}\n"));
        }
        for i in 0..300 {
            s.push_str(&format!(
                "{{\"text\":\"poem {i}: the moon whispers softly over silver waves {i}\"}}\n"
            ));
        }
        for _ in 0..50 {
            s.push_str("{\"text\":\"poem 0: the moon whispers softly over silver waves 0\"}\n");
        }
        std::fs::write(&p, s).unwrap();
        p
    }

    #[test]
    fn head_uniform_and_coverage_sampling() {
        let dir = tempfile::tempdir().unwrap();
        let p = ordered_corpus(dir.path());
        let paths = vec![p.clone()];
        let total = total_bytes(&paths).unwrap();
        let budget = total / 4;

        let all = load_with(&paths, &LoadOptions::default(), &mut Silent).unwrap();
        assert_eq!(all.len(), 650);

        // Head: only maths.
        let head = load_with(
            &paths,
            &LoadOptions { max_bytes: budget, sampling: Sampling::Head, ..Default::default() },
            &mut Silent,
        )
        .unwrap();
        assert!(!head.is_empty() && head.iter().all(|t| t.starts_with("theorem")));

        // Uniform: both domains, roughly a quarter of the docs, deterministic.
        let opts = LoadOptions { max_bytes: budget, sampling: Sampling::Uniform, ..Default::default() };
        let uni = load_with(&paths, &opts, &mut Silent).unwrap();
        let poems = uni.iter().filter(|t| t.starts_with("poem")).count();
        assert!(poems > 0 && poems < uni.len(), "uniform sample should mix domains: {poems}/{}", uni.len());
        assert!((100..=230).contains(&uni.len()), "got {}", uni.len());
        assert_eq!(uni, load_with(&paths, &opts, &mut Silent).unwrap());
        let other_seed = load_with(&paths, &LoadOptions { seed: 7, ..opts.clone() }, &mut Silent).unwrap();
        assert_ne!(uni, other_seed);

        // Dedup drops the 50 copies.
        let dd = load_with(&paths, &LoadOptions { dedup: true, ..Default::default() }, &mut Silent).unwrap();
        assert_eq!(dd.len(), 600);

        // Coverage: mixes domains and the rare-word slice is filled.
        let cov = load_with(
            &paths,
            &LoadOptions {
                max_bytes: budget,
                sampling: Sampling::Coverage,
                dedup: true,
                ..Default::default()
            },
            &mut Silent,
        )
        .unwrap();
        let poems = cov.iter().filter(|t| t.starts_with("poem")).count();
        assert!(poems > 0 && poems < cov.len());
        let kept: usize = cov.iter().map(String::len).sum();
        assert!(kept as u64 <= budget + budget / 5, "coverage overshoot: {kept} vs {budget}");
        let uniq: FxHashSet<&String> = cov.iter().collect();
        assert_eq!(uniq.len(), cov.len(), "dedup applies to the rare slice too");
    }

    #[test]
    fn missing_file_and_max_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("c.jsonl");
        let mut s = String::new();
        for i in 0..100 {
            s.push_str(&format!("{{\"text\":\"doc {i}\"}}\n"));
        }
        std::fs::write(&p, &s).unwrap();
        let some = load_texts(std::slice::from_ref(&p), "text", 100, &mut Silent).unwrap();
        assert!(some.len() < 100 && !some.is_empty());
        assert!(load_texts(&[dir.path().join("missing")], "text", 0, &mut Silent).is_err());
    }
}
