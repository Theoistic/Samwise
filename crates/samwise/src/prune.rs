//! Vocabulary pruning: train big, ship small.
//!
//! [`Model::prune`] drops BPE tokens a caller no longer wants (typically ones
//! never emitted on a representative corpus) and renumbers the rest densely.
//! Byte tokens and special tokens are always kept. A token is also kept when a
//! surviving merge needs it as an input, so the merge rules stay a valid
//! derivation and every kept token is still reachable: for any text, the token
//! *strings* produced after pruning are the same as before, only the ids move.

use rustc_hash::FxHashMap;

use crate::model::Model;
use crate::Result;

/// What a prune did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PruneReport {
    /// Old id → new id (`None` for dropped tokens). Indexed by old id, BPE and
    /// specials alike.
    pub remap: Vec<Option<u32>>,
    /// BPE tokens removed.
    pub dropped: usize,
    /// Tokens the caller wanted dropped but that surviving merges still need.
    pub kept_as_dependency: usize,
}

impl Model {
    /// Drop every BPE token for which `keep(id)` is false, unless it is a byte
    /// token or an input to a merge whose product survives. Returns the pruned
    /// model (validated) and the id remap. Merges keep their relative order.
    pub fn prune(&self, keep: impl Fn(u32) -> bool) -> Result<(Model, PruneReport)> {
        let n = self.vocab.len();
        let index: FxHashMap<&str, u32> =
            self.vocab.iter().enumerate().map(|(i, s)| (s.as_str(), i as u32)).collect();
        // Product id of each merge.
        let products: Vec<u32> = self
            .merges
            .iter()
            .map(|&(a, b)| {
                let s = format!("{}{}", self.vocab[a as usize], self.vocab[b as usize]);
                *index.get(s.as_str()).expect("validated model: merge product is in vocab")
            })
            .collect();

        let mut kept: Vec<bool> = (0..n as u32).map(|id| id < 256 || keep(id)).collect();
        let wanted_dropped = kept.iter().filter(|&&k| !k).count();
        // Merges are in derivation order (inputs come from earlier merges), so
        // one reverse pass propagates "needed" from products to inputs.
        for (k, &(a, b)) in self.merges.iter().enumerate().rev() {
            if kept[products[k] as usize] {
                kept[a as usize] = true;
                kept[b as usize] = true;
            }
        }
        let dropped = kept.iter().filter(|&&k| !k).count();

        let mut remap: Vec<Option<u32>> = Vec::with_capacity(self.vocab_size());
        let mut vocab = Vec::with_capacity(n - dropped);
        for (id, s) in self.vocab.iter().enumerate() {
            if kept[id] {
                remap.push(Some(vocab.len() as u32));
                vocab.push(s.clone());
            } else {
                remap.push(None);
            }
        }
        let new_bpe = vocab.len() as u32;
        for i in 0..self.special_tokens.len() as u32 {
            remap.push(Some(new_bpe + i));
        }
        let merges: Vec<(u32, u32)> = self
            .merges
            .iter()
            .zip(&products)
            .filter(|(_, &p)| kept[p as usize])
            .map(|(&(a, b), _)| (remap[a as usize].unwrap(), remap[b as usize].unwrap()))
            .collect();

        let mut model = self.clone();
        model.vocab = vocab;
        model.merges = merges;
        model.metadata.insert("pruned_tokens".into(), dropped.to_string());
        model.validate()?;
        Ok((model, PruneReport { remap, dropped, kept_as_dependency: wanted_dropped - dropped }))
    }
}

#[cfg(test)]
mod tests {
    use crate::{train, Silent, Tokenizer, TrainConfig};

    #[test]
    fn prune_keeps_encodings_identical_up_to_renumbering() {
        let texts: Vec<String> = (0..300)
            .map(|i| format!("the quick brown fox {i} jumps over the lazy dog; hello world number {i}"))
            .collect();
        let cfg = TrainConfig { vocab_size: 600, min_frequency: 1, ..TrainConfig::default() };
        let model = train(&cfg, texts.clone(), &mut Silent).unwrap();
        let tok = Tokenizer::from_model(model.clone()).unwrap();

        // Keep only tokens emitted on a subset of the texts.
        let mut used = vec![0u32; model.vocab_size()];
        for ids in tok.encode_batch(&texts[..100]).unwrap() {
            for id in ids {
                used[id as usize] += 1;
            }
        }
        let (pruned, report) = model.prune(|id| used[id as usize] > 0).unwrap();
        assert!(report.dropped > 0, "expected some unused tokens to go");
        assert!(pruned.vocab_size() < model.vocab_size());
        assert_eq!(pruned.special_tokens, model.special_tokens);
        assert_eq!(report.remap.len(), model.vocab_size());

        let ptok = Tokenizer::from_model(pruned.clone()).unwrap();
        for t in &texts[..100] {
            let before: Vec<String> = tok.tokenize(t).unwrap().into_iter().map(|x| x.text).collect();
            let after: Vec<String> = ptok.tokenize(t).unwrap().into_iter().map(|x| x.text).collect();
            assert_eq!(before, after, "token strings must not change for {t:?}");
            assert_eq!(ptok.decode(&ptok.encode(t).unwrap(), false).unwrap(), *t);
        }
        // Unseen text still round-trips (byte fallback always works).
        let s = "completely different ünïcode text 🦊";
        assert_eq!(ptok.decode(&ptok.encode(s).unwrap(), false).unwrap(), s);
        // Remap is consistent with the new model.
        let old_eos = model.eos_id().unwrap();
        assert_eq!(report.remap[old_eos as usize], pruned.eos_id());
    }
}
