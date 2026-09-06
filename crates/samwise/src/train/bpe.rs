//! Incremental byte-pair-encoding merge learner.
//!
//! A faithful port of Hugging Face `tokenizers`' BPE trainer core (`Word::merge`
//! plus the `do_train` merge loop), generalised so it can *continue* from an
//! existing vocabulary. That generalisation is what makes the SuperBPE stage-2
//! (superword) pass possible: stage 1 learns subword merges over
//! whitespace-pretokenized words, then stage 2 keeps the same id space and
//! continues merging over longer chunks whose initial symbols are stage-1 tokens.
//!
//! Operating on `u32` symbol ids (not chars) is the key: in stage 1 the symbols
//! are the 256 byte-level base ids; in stage 2 they are stage-1 token ids.

use std::collections::BinaryHeap;

use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::bytelevel::is_whitespace_char;
use crate::progress::{Event, Reporter, Stage};

pub(crate) type Pair = (u32, u32);

/// Above this many words touched by a single merge, apply them in parallel. Early
/// merges touch huge word sets, so this is the dominant cost of the merge loop.
const PAR_MERGE_THRESHOLD: usize = 256;

/// Raw pointer to the word arena, shared across rayon threads. Sound because a
/// merge's position set holds *unique* word indices, so threads touch disjoint
/// `Word`s (no aliasing).
struct WordsPtr(*mut Word);
unsafe impl Sync for WordsPtr {}
unsafe impl Send for WordsPtr {}
impl WordsPtr {
    /// SAFETY: caller guarantees `i < len` and that no other thread touches word `i`.
    // Intentional interior mutability through a shared raw pointer: rayon threads
    // hand out `&mut Word` for *disjoint* indices (see `WordsPtr`), so the
    // aliasing clippy warns about cannot occur.
    #[allow(clippy::mut_from_ref)]
    #[inline]
    unsafe fn word(&self, i: usize) -> &mut Word {
        &mut *self.0.add(i)
    }
}

/// Growing token vocabulary shared across both SuperBPE stages.
pub(crate) struct Vocab {
    pub id_to_str: Vec<String>,
    /// UTF-8 byte length of each token's byte-level string.
    pub id_to_len: Vec<usize>,
    // Whitespace-run metadata per token, for the superword-length cap:
    id_words: Vec<u32>,      // count of maximal non-whitespace runs
    id_starts_ws: Vec<bool>, // first char is whitespace
    id_ends_ws: Vec<bool>,   // last char is whitespace
    str_to_id: FxHashMap<String, u32>,
}

impl Vocab {
    /// The 256 byte-level base tokens, ordered by codepoint and assigned ids
    /// 0..255 — identical to what `ByteLevel::alphabet()` + HF's BpeTrainer yield
    /// (so `"!"` = 0, `"\""` = 1, …).
    pub fn byte_level_base() -> Self {
        use tokenizers::pre_tokenizers::byte_level::ByteLevel;
        let mut chars: Vec<char> = ByteLevel::alphabet().into_iter().collect();
        chars.sort_unstable();
        let mut v = Vocab {
            id_to_str: Vec::with_capacity(chars.len()),
            id_to_len: Vec::with_capacity(chars.len()),
            id_words: Vec::with_capacity(chars.len()),
            id_starts_ws: Vec::with_capacity(chars.len()),
            id_ends_ws: Vec::with_capacity(chars.len()),
            str_to_id: FxHashMap::default(),
        };
        for c in chars {
            let ws = is_whitespace_char(c);
            let s = c.to_string();
            let id = v.id_to_str.len() as u32;
            v.id_to_len.push(s.len());
            v.id_words.push(if ws { 0 } else { 1 });
            v.id_starts_ws.push(ws);
            v.id_ends_ws.push(ws);
            v.str_to_id.insert(s.clone(), id);
            v.id_to_str.push(s);
        }
        v
    }

    /// Rebuild the learner state from a trained vocabulary (for extending it).
    /// `strings[id]` must be the byte-level token string for `id`.
    pub fn from_strings(strings: &[String]) -> Self {
        let mut v = Vocab {
            id_to_str: Vec::with_capacity(strings.len()),
            id_to_len: Vec::with_capacity(strings.len()),
            id_words: Vec::with_capacity(strings.len()),
            id_starts_ws: Vec::with_capacity(strings.len()),
            id_ends_ws: Vec::with_capacity(strings.len()),
            str_to_id: FxHashMap::default(),
        };
        for s in strings {
            let id = v.id_to_str.len() as u32;
            v.id_to_len.push(s.len());
            v.id_words.push(crate::bytelevel::word_count(s) as u32);
            v.id_starts_ws.push(s.chars().next().is_some_and(is_whitespace_char));
            v.id_ends_ws.push(s.chars().next_back().is_some_and(is_whitespace_char));
            v.str_to_id.insert(s.clone(), id);
            v.id_to_str.push(s.clone());
        }
        v
    }

    pub fn len(&self) -> usize {
        self.id_to_str.len()
    }

    pub fn get(&self, s: &str) -> Option<u32> {
        self.str_to_id.get(s).copied()
    }

    /// Word-run count of merging token `a` with token `b` (O(1) from their
    /// metadata): the two runs at the seam fuse only if neither side is
    /// whitespace there.
    #[inline]
    fn merged_words(&self, a: u32, b: u32) -> u32 {
        let fuse = !self.id_ends_ws[a as usize] && !self.id_starts_ws[b as usize];
        self.id_words[a as usize] + self.id_words[b as usize] - fuse as u32
    }

    /// Intern a merged token `a`+`b`, returning its (possibly new) id. Two
    /// distinct pairs can produce the same string (`"a"+"bc"` == `"ab"+"c"`);
    /// like HF we dedup so the vocab stays a clean string→id bijection. Metadata
    /// is composed from the parents so we never rescan the merged string.
    fn intern(&mut self, a: u32, b: u32) -> u32 {
        let s = format!("{}{}", self.id_to_str[a as usize], self.id_to_str[b as usize]);
        if let Some(&id) = self.str_to_id.get(&s) {
            return id;
        }
        let id = self.id_to_str.len() as u32;
        self.id_to_len.push(s.len());
        self.id_words.push(self.merged_words(a, b));
        self.id_starts_ws.push(self.id_starts_ws[a as usize]);
        self.id_ends_ws.push(self.id_ends_ws[b as usize]);
        self.str_to_id.insert(s.clone(), id);
        self.id_to_str.push(s);
        id
    }
}

/// A pretokenized word/chunk as a mutable sequence of symbols (`c`) with their
/// byte lengths (`len`, used only for the max-token-length gate). `len` is a
/// token byte length (always small), so `u32` keeps `Symbol` at 8 bytes —
/// halving the per-chunk arena, the dominant memory cost on large corpora.
#[derive(Clone, Copy)]
struct Symbol {
    c: u32,
    len: u32,
}

#[derive(Default)]
struct Word {
    symbols: Vec<Symbol>,
}

impl Word {
    fn from_ids(ids: &[u32], vocab: &Vocab) -> Self {
        let symbols = ids.iter().map(|&c| Symbol { c, len: vocab.id_to_len[c as usize] as u32 }).collect();
        Word { symbols }
    }

    /// Merge every (non-overlapping, left-to-right) occurrence of `(c1, c2)` into
    /// `replacement`, returning the resulting per-pair count deltas for
    /// neighbours. Direct port of HF `Word::merge`.
    fn merge(&mut self, c1: u32, c2: u32, replacement: u32, max_length: usize) -> Vec<(Pair, i32)> {
        let mut changes: Vec<(Pair, i32)> = Vec::new();
        let mut i = 0;
        while i < self.symbols.len() {
            if self.symbols[i].c == c1 && i + 1 < self.symbols.len() && self.symbols[i + 1].c == c2 {
                let first = self.symbols[i];
                let second = self.symbols[i + 1];
                let new_len = first.len + second.len;

                // Left neighbour: (prev, c1) disappears, (prev, replacement) appears.
                if i > 0 {
                    let prev = self.symbols[i - 1];
                    changes.push(((prev.c, c1), -1));
                    if ((prev.len + new_len) as usize) < max_length {
                        changes.push(((prev.c, replacement), 1));
                    }
                }

                // Collapse [i], [i+1] into a single replacement symbol.
                self.symbols[i] = Symbol { c: replacement, len: new_len };
                self.symbols.remove(i + 1);

                // Right neighbour: (c2, next) disappears, (replacement, next) appears.
                if i < self.symbols.len() - 1 {
                    let next = self.symbols[i + 1];
                    changes.push(((c2, next.c), -1));
                    if ((next.len + new_len) as usize) < max_length {
                        changes.push(((replacement, next.c), 1));
                    }
                }
            }
            i += 1;
        }
        changes
    }
}

/// Heap entry: a candidate pair with its global count and the set of word
/// indices it occurs in. Max-heap on `count`; ties resolve toward the *smaller*
/// pair (so merge order is deterministic), matching HF.
struct HeapItem {
    pair: Pair,
    count: u64,
    pos: FxHashSet<u32>, // word indices (u32: corpora stay well under 4.3B chunks)
}
impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.count == other.count && self.pair == other.pair
    }
}
impl Eq for HeapItem {}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        if self.count != other.count {
            self.count.cmp(&other.count)
        } else {
            other.pair.cmp(&self.pair) // ascending pair => smaller pair pops first
        }
    }
}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Learn merges over `words` (each `(symbol_ids, count)`), extending `vocab`
/// until it reaches `target_vocab` tokens (or no pair clears `min_frequency`).
/// Returns the ordered list of merged id-pairs; new token ids are assigned
/// densely from `vocab.len()` upward.
#[allow(clippy::too_many_arguments)]
pub(crate) fn learn_merges(
    vocab: &mut Vocab,
    words: &[(Vec<u32>, i64)],
    target_vocab: usize,
    min_frequency: u64,
    max_token_length: usize,
    max_words: usize,
    stage: Stage,
    reporter: &mut dyn Reporter,
) -> Vec<Pair> {
    let t_setup = std::time::Instant::now();
    let counts: Vec<i64> = words.iter().map(|(_, c)| *c).collect();
    let vocab_ref: &Vocab = vocab;
    let mut words: Vec<Word> = words.par_iter().map(|(ids, _)| Word::from_ids(ids, vocab_ref)).collect();

    // Initial pair counts + per-pair word-index lists, built in parallel. `seen`
    // dedups pairs within a word so each word index appears once per pair (the
    // merge loop relies on unique indices for safe parallel word updates).
    type Acc = (FxHashMap<Pair, i64>, FxHashMap<Pair, Vec<u32>>);
    let (pair_counts, where_lists): Acc = (0..words.len())
        .into_par_iter()
        .fold(
            || {
                (
                    FxHashMap::<Pair, i64>::default(),
                    FxHashMap::<Pair, Vec<u32>>::default(),
                    FxHashSet::<Pair>::default(),
                )
            },
            |(mut pc, mut wl, mut seen), i| {
                seen.clear();
                for win in words[i].symbols.windows(2) {
                    let p = (win[0].c, win[1].c);
                    *pc.entry(p).or_insert(0) += counts[i];
                    if seen.insert(p) {
                        wl.entry(p).or_default().push(i as u32);
                    }
                }
                (pc, wl, seen)
            },
        )
        .map(|(pc, wl, _)| (pc, wl))
        .reduce(
            || (FxHashMap::default(), FxHashMap::default()),
            |(mut pc1, mut wl1), (pc2, wl2)| {
                for (p, c) in pc2 {
                    *pc1.entry(p).or_insert(0) += c;
                }
                for (p, mut v) in wl2 {
                    wl1.entry(p).or_default().append(&mut v);
                }
                (pc1, wl1)
            },
        );

    // Heapify (building each pos set from its unique index list) in parallel.
    let mut queue: BinaryHeap<HeapItem> = BinaryHeap::from(
        where_lists
            .into_par_iter()
            .filter_map(|(pair, list)| {
                let count = *pair_counts.get(&pair).unwrap_or(&0);
                (count > 0).then(|| HeapItem { pair, count: count as u64, pos: list.into_iter().collect() })
            })
            .collect::<Vec<_>>(),
    );
    let mut pair_counts = pair_counts;
    let mut where_to_update: FxHashMap<Pair, FxHashSet<u32>> = FxHashMap::default();

    let setup_secs = t_setup.elapsed().as_secs_f64();
    let t_loop = std::time::Instant::now();
    let start = vocab.len();
    let to_learn = target_vocab.saturating_sub(start);
    reporter.report(Event::MergesStart { stage, total: to_learn });

    // Pairs whose merged token would exceed the superword-length cap. Once
    // blocked, a pair is never selected or re-queued (it can keep reappearing via
    // neighbour updates, so we filter it both on pop and on re-push).
    let mut blocked: FxHashSet<Pair> = FxHashSet::default();
    let mut merges: Vec<Pair> = Vec::new();
    loop {
        if vocab.len() >= target_vocab {
            break;
        }
        let Some(mut top) = queue.pop() else { break };
        if blocked.contains(&top.pair) {
            continue;
        }

        // Lazy invalidation: skip/refresh entries whose count is stale.
        let live = pair_counts.get(&top.pair).copied().unwrap_or(0);
        if top.count != live as u64 {
            if live > 0 {
                top.count = live as u64;
                queue.push(top);
            }
            continue;
        }
        if top.count < 1 || min_frequency > top.count {
            break;
        }

        let (a, b) = top.pair;
        // Superword-length cap: never form a token spanning more than `max_words`
        // whitespace-delimited word runs (stops templated phrases / whole
        // sentences collapsing into one token). 0 = unlimited. Subwords are
        // always ≤ 1 word, so this only ever bites stage-2 superword merges.
        if max_words > 0 && vocab.merged_words(a, b) as usize > max_words {
            blocked.insert(top.pair);
            continue;
        }
        let new_id = vocab.intern(a, b);
        merges.push((a, b));
        reporter.report(Event::MergeProgress { stage, done: merges.len(), total: to_learn });

        // Apply the merge in every word that contains this pair, collecting
        // deltas. The position set has unique indices => disjoint words =>
        // parallel-safe.
        let pos: Vec<u32> = top.pos.iter().copied().collect();
        let changes: Vec<((Pair, i32), u32)> = if pos.len() >= PAR_MERGE_THRESHOLD {
            let wp = WordsPtr(words.as_mut_ptr());
            let wlen = words.len();
            pos.par_iter()
                .flat_map_iter(|&iw| {
                    assert!((iw as usize) < wlen);
                    // SAFETY: `iw < wlen` (asserted) and `pos` holds unique
                    // indices, so no two rayon tasks touch the same `Word`.
                    let w = unsafe { wp.word(iw as usize) };
                    w.merge(a, b, new_id, max_token_length).into_iter().map(move |c| (c, iw))
                })
                .collect()
        } else {
            pos.iter()
                .flat_map(|&iw| {
                    words[iw as usize].merge(a, b, new_id, max_token_length).into_iter().map(move |c| (c, iw))
                })
                .collect()
        };
        for ((pair, change), iw) in changes {
            *pair_counts.entry(pair).or_insert(0) += change as i64 * counts[iw as usize];
            if change > 0 {
                where_to_update.entry(pair).or_default().insert(iw);
            }
        }
        for (pair, pos) in where_to_update.drain() {
            if blocked.contains(&pair) {
                continue;
            }
            let count = pair_counts[&pair];
            if count > 0 {
                queue.push(HeapItem { pair, count: count as u64, pos });
            }
        }
    }
    reporter.report(Event::MergesDone {
        stage,
        learned: merges.len(),
        setup_secs,
        loop_secs: t_loop.elapsed().as_secs_f64(),
    });
    merges
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Silent;

    #[test]
    fn base_alphabet_matches_hf_order() {
        let v = Vocab::byte_level_base();
        assert_eq!(v.len(), 256);
        assert_eq!(v.get("!"), Some(0));
        assert_eq!(v.get("\""), Some(1));
        assert_eq!(v.get("Ġ"), Some(220)); // the GPT-2 id of the space char
    }

    #[test]
    fn learns_most_frequent_pair_first_and_dedups_strings() {
        let mut v = Vocab::byte_level_base();
        let ids = |s: &str| s.chars().map(|c| v.get(&c.to_string()).unwrap()).collect::<Vec<_>>();
        let words = vec![(ids("abab"), 10), (ids("ab"), 5), (ids("cd"), 3)];
        let merges = learn_merges(&mut v, &words, 256 + 2, 1, usize::MAX, 0, Stage::Subword, &mut Silent);
        assert_eq!(v.len(), 258);
        assert_eq!(merges.len(), 2);
        // "ab" is the most frequent pair (25 occurrences), learned first as id 256.
        assert_eq!(v.id_to_str[256], "ab");
        assert_eq!(merges[0], (v.get("a").unwrap(), v.get("b").unwrap()));
    }

    #[test]
    fn superword_cap_blocks_long_merges() {
        let mut v = Vocab::byte_level_base();
        let ids = |s: &str| s.chars().map(|c| v.get(&c.to_string()).unwrap()).collect::<Vec<_>>();
        // A single 3-word chunk repeated: uncapped it collapses fully; with a
        // cap of 2 words no token may span all three.
        let words = vec![(ids("aĠbĠc"), 100)];
        let _ = learn_merges(&mut v, &words, 300, 1, usize::MAX, 2, Stage::Superword, &mut Silent);
        for s in &v.id_to_str[256..] {
            assert!(crate::bytelevel::word_count(s) <= 2, "token {s:?} exceeds cap");
        }
        // Some 2-word token was still allowed; the full 3-word chunk never formed.
        assert!(v.id_to_str[256..].iter().any(|s| crate::bytelevel::word_count(s) == 2));
        assert!(v.get("aĠbĠc").is_none());
    }
}
