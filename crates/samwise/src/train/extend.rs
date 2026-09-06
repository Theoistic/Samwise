//! Extend an existing tokenizer with new tokens learned from a new corpus.
//!
//! Because the merge learner continues from any vocabulary, a trained model can
//! grow: every existing BPE id and merge stays exactly as it was, and `add` new
//! tokens are appended from a domain corpus (code, a language, a specialist
//! field) with the same two-stage subword → superword schedule as training.
//!
//! Special tokens always sit at the top of the id range, so they move up by the
//! number of tokens added — [`extend`] reports the new ids, and a model built on
//! the base tokenizer needs its special-token embedding rows moved accordingly
//! (new BPE rows are inserted just below them).

use tokenizers::models::bpe::BPE;

use super::bpe::{self, Vocab};
use super::{build_bpe, pretok};
use crate::corpus;
use crate::model::Model;
use crate::progress::{Event, Reporter, Stage};
use crate::{Error, Result};

/// Settings for [`extend`].
#[derive(Debug, Clone)]
pub struct ExtendConfig {
    /// Number of BPE tokens to add. Default 4096.
    pub add: usize,
    /// Share of the added tokens learned as subwords before superwords begin
    /// (`<= 1.0` fraction, `> 1.0` absolute; `1.0` = subwords only). Default 0.8.
    pub transition: f64,
    /// As in [`TrainConfig`](crate::TrainConfig). Default 2.
    pub min_frequency: u64,
    /// As in [`TrainConfig`](crate::TrainConfig). Default 128.
    pub max_token_length: usize,
    /// As in [`TrainConfig`](crate::TrainConfig). Default 3.
    pub max_superword_words: usize,
}

impl Default for ExtendConfig {
    fn default() -> Self {
        Self { add: 4096, transition: 0.8, min_frequency: 2, max_token_length: 128, max_superword_words: 3 }
    }
}

/// Learn `cfg.add` new tokens from `texts` on top of `base`. See the module docs.
pub fn extend(
    base: &Model,
    cfg: &ExtendConfig,
    texts: Vec<String>,
    reporter: &mut dyn Reporter,
) -> Result<Model> {
    if cfg.add == 0 {
        return Err(Error::Config("extend: add must be > 0".into()));
    }
    if cfg.transition.is_nan() || cfg.transition <= 0.0 {
        return Err(Error::Config("extend: transition must be > 0".into()));
    }
    if texts.is_empty() {
        return Err(Error::Train("the corpus is empty".into()));
    }
    base.validate()?;

    let base_size = base.bpe_size();
    let target = base_size + cfg.add;
    let t = if cfg.transition > 1.0 {
        base_size + cfg.transition.round() as usize
    } else {
        base_size + (cfg.transition * cfg.add as f64).round() as usize
    }
    .clamp(base_size, target);
    let subword_regex =
        base.metadata.get("subword_regex").cloned().unwrap_or_else(|| pretok::SUBWORD_REGEX.to_string());
    let seq1 = pretok::build(&subword_regex)?;
    let seq2 = pretok::build(&base.pretok_regex)?;
    let max_len = if cfg.max_token_length == 0 { usize::MAX } else { cfg.max_token_length };

    reporter.report(Event::Info(format!(
        "extend: {} docs, base {} BPE tokens -> {} (+{} = {} subword + {} superword merges)",
        texts.len(),
        base_size,
        target,
        cfg.add,
        t - base_size,
        target - t
    )));

    let mut vocab = Vocab::from_strings(&base.vocab);
    let mut merges: Vec<(u32, u32)> = base.merges.clone();

    // Stage 1: words under the subword regex, tokenized by the base model.
    let bpe0: BPE = build_bpe(&vocab, &merges)?;
    let words1: Vec<(Vec<u32>, i64)> =
        corpus::count_chunks(&texts, &seq1, &bpe0, reporter).into_iter().collect();
    drop(bpe0);
    let m1 = bpe::learn_merges(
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
    let n1 = m1.len();
    merges.extend(m1);

    // Stage 2: chunks under the superword regex, tokenized by base + stage 1.
    let n2 = if t < target && vocab.len() < target {
        let bpe1 = build_bpe(&vocab, &merges)?;
        let words2: Vec<(Vec<u32>, i64)> =
            corpus::count_chunks(&texts, &seq2, &bpe1, reporter).into_iter().collect();
        drop(texts);
        let m2 = bpe::learn_merges(
            &mut vocab,
            &words2,
            target,
            cfg.min_frequency,
            max_len,
            cfg.max_superword_words,
            Stage::Superword,
            reporter,
        );
        let n = m2.len();
        merges.extend(m2);
        n
    } else {
        0
    };

    let added = vocab.len() - base_size;
    if added < cfg.add {
        reporter.report(Event::Info(format!(
            "extend: learned {added} of {} requested tokens (corpus exhausted or min_frequency hit)",
            cfg.add
        )));
    }

    let mut model = base.clone();
    model.vocab = vocab.id_to_str.clone();
    model.merges = merges;
    let meta = &mut model.metadata;
    meta.insert("extended_from_bpe_size".into(), base_size.to_string());
    meta.insert("extended_tokens".into(), added.to_string());
    meta.insert("extend_subword_merges".into(), n1.to_string());
    meta.insert("extend_superword_merges".into(), n2.to_string());
    model.validate()?;

    for (role, old, new) in [
        ("bos", base.bos_id(), model.bos_id()),
        ("eos", base.eos_id(), model.eos_id()),
        ("pad", base.pad_id(), model.pad_id()),
        ("unk", base.unk_id(), model.unk_id()),
    ] {
        if let (Some(o), Some(n)) = (old, new) {
            reporter.report(Event::Info(format!("extend: {role} id {o} -> {n}")));
        }
    }
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{train, Silent, Tokenizer, TrainConfig};

    #[test]
    fn extend_keeps_base_ids_and_learns_new_domain() {
        let base_texts: Vec<String> = (0..300)
            .map(|i| format!("the quick brown fox {i} jumps over the lazy dog and runs away {i}"))
            .collect();
        let cfg = TrainConfig { vocab_size: 500, min_frequency: 1, ..TrainConfig::default() };
        let base = train(&cfg, base_texts, &mut Silent).unwrap();

        let domain: Vec<String> = (0..300)
            .map(|i| format!("myocardial infarction with tachycardia; administer acetylsalicylic acid {i}"))
            .collect();
        let ext_cfg = ExtendConfig { add: 100, min_frequency: 1, ..Default::default() };
        let ext = extend(&base, &ext_cfg, domain.clone(), &mut Silent).unwrap();

        // Base ids and merges are an exact prefix.
        assert_eq!(&ext.vocab[..base.bpe_size()], &base.vocab[..]);
        assert_eq!(&ext.merges[..base.merges.len()], &base.merges[..]);
        assert_eq!(ext.bpe_size(), base.bpe_size() + 100);
        assert_eq!(ext.special_tokens, base.special_tokens);
        assert_eq!(ext.eos_id(), Some(base.eos_id().unwrap() + 100));
        assert_eq!(ext.metadata["extended_tokens"], "100");

        // The domain text now tokenizes much more compactly, and base text is unchanged.
        let btok = Tokenizer::from_model(base.clone()).unwrap();
        let etok = Tokenizer::from_model(ext.clone()).unwrap();
        let before = btok.encode(&domain[0]).unwrap().len();
        let after = etok.encode(&domain[0]).unwrap().len();
        assert!(after < before * 2 / 3, "before {before} after {after}");
        assert_eq!(etok.decode(&etok.encode(&domain[0]).unwrap(), false).unwrap(), domain[0]);
        let s = "the quick brown fox jumps";
        assert_eq!(btok.encode(s).unwrap(), etok.encode(s).unwrap());
        assert!(ext.vocab[base.bpe_size()..].iter().any(|t| t.contains("cardi")), "domain subwords learned");
    }
}
