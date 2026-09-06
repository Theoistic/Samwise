//! Export to the Hugging Face `tokenizers` / `transformers` file layout.
//!
//! * `tokenizer.json` — the full pipeline as serialized by the `tokenizers`
//!   crate; loadable with `tokenizers.Tokenizer.from_file(...)` in Python or
//!   `tokenizers::Tokenizer::from_file` in Rust.
//! * `tokenizer_config.json` — the `transformers` sidecar: special-token roles,
//!   the added-tokens table and the chat template, so
//!   `AutoTokenizer.from_pretrained(dir)` works.

use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::model::Model;
use crate::{Error, Result};

/// The `tokenizer.json` document.
pub fn tokenizer_json(model: &Model, pretty: bool) -> Result<String> {
    let tok = model.build_tokenizer()?;
    Ok(tok.to_string(pretty)?)
}

/// The `tokenizer_config.json` document.
pub fn tokenizer_config_json(model: &Model, pretty: bool) -> Result<String> {
    let mut added = Map::new();
    for (i, s) in model.special_tokens.iter().enumerate() {
        let id = model.bpe_size() + i;
        added.insert(
            id.to_string(),
            json!({
                "content": s,
                "lstrip": false,
                "normalized": false,
                "rstrip": false,
                "single_word": false,
                "special": true,
            }),
        );
    }
    let mut cfg = Map::new();
    cfg.insert("tokenizer_class".into(), json!("PreTrainedTokenizerFast"));
    cfg.insert("clean_up_tokenization_spaces".into(), json!(false));
    cfg.insert("add_bos_token".into(), json!(false));
    cfg.insert("add_eos_token".into(), json!(false));
    for (key, val) in [
        ("bos_token", &model.specials.bos),
        ("eos_token", &model.specials.eos),
        ("pad_token", &model.specials.pad),
        ("unk_token", &model.specials.unk),
    ] {
        cfg.insert(key.into(), val.as_ref().map(|s| json!(s)).unwrap_or(Value::Null));
    }
    if let Some(t) = &model.chat_template {
        cfg.insert("chat_template".into(), json!(t));
    }
    cfg.insert("added_tokens_decoder".into(), Value::Object(added));
    let v = Value::Object(cfg);
    Ok(if pretty { serde_json::to_string_pretty(&v)? } else { serde_json::to_string(&v)? })
}

/// Write `tokenizer.json` and `tokenizer_config.json` into `dir` (created if
/// missing). Returns the two paths.
pub fn export_dir(model: &Model, dir: impl AsRef<Path>, pretty: bool) -> Result<[PathBuf; 2]> {
    let dir = dir.as_ref();
    std::fs::create_dir_all(dir).map_err(|e| Error::io(dir, e))?;
    let tok_path = dir.join("tokenizer.json");
    let cfg_path = dir.join("tokenizer_config.json");
    std::fs::write(&tok_path, tokenizer_json(model, pretty)?).map_err(|e| Error::io(&tok_path, e))?;
    std::fs::write(&cfg_path, tokenizer_config_json(model, pretty)?).map_err(|e| Error::io(&cfg_path, e))?;
    Ok([tok_path, cfg_path])
}

impl Model {
    /// See [`export_dir`].
    pub fn export_hf(&self, dir: impl AsRef<Path>, pretty: bool) -> Result<[PathBuf; 2]> {
        export_dir(self, dir, pretty)
    }
}
