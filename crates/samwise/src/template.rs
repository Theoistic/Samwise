//! Chat-template rendering (Jinja, Hugging Face conventions) in Rust, so a
//! chat model's prompt can be built without Python.
//!
//! The template receives `messages` (a list of `{role, content}`),
//! `add_generation_prompt`, and `bos_token` / `eos_token` / `pad_token` /
//! `unk_token` (empty strings when the model names none). `raise_exception(msg)`
//! is available, blocks are trimmed like `transformers` does, and Python-style
//! string methods (`.strip()`, `.startswith()`, …) work.

use serde::{Deserialize, Serialize};

use crate::model::{Model, NamedSpecials};
use crate::tokenizer::{EncodeOptions, Tokenizer};
use crate::{Error, Result};

/// One turn of a conversation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self { role: role.into(), content: content.into() }
    }
}

/// Render `template` for `messages`.
pub fn render_chat_template(
    template: &str,
    messages: &[ChatMessage],
    add_generation_prompt: bool,
    specials: &NamedSpecials,
) -> Result<String> {
    let mut env = minijinja::Environment::new();
    minijinja_contrib::add_to_environment(&mut env);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    env.add_function("raise_exception", |msg: String| -> std::result::Result<(), minijinja::Error> {
        Err(minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, msg))
    });
    let tmpl = env.template_from_str(template).map_err(|e| Error::Template(e.to_string()))?;
    let s = |v: &Option<String>| v.clone().unwrap_or_default();
    tmpl.render(minijinja::context! {
        messages => messages,
        add_generation_prompt => add_generation_prompt,
        bos_token => s(&specials.bos),
        eos_token => s(&specials.eos),
        pad_token => s(&specials.pad),
        unk_token => s(&specials.unk),
    })
    .map_err(|e| Error::Template(e.to_string()))
}

impl Model {
    /// Render the model's embedded chat template for `messages`.
    pub fn apply_chat_template(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
    ) -> Result<String> {
        let template = self
            .chat_template
            .as_deref()
            .ok_or_else(|| Error::Config("the model has no chat template".into()))?;
        render_chat_template(template, messages, add_generation_prompt, &self.specials)
    }
}

impl Tokenizer {
    /// Render the chat template and encode the result. Special tokens the
    /// template emits are matched; nothing else is added.
    pub fn encode_chat(&self, messages: &[ChatMessage], add_generation_prompt: bool) -> Result<Vec<u32>> {
        let text = self.model().apply_chat_template(messages, add_generation_prompt)?;
        Ok(self.encode_with(&text, &EncodeOptions::matching_specials())?.ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEMPLATE: &str = "{{ bos_token }}\
{%- for m in messages %}\
{%- if m['role'] == 'user' %}<|user|>{{ m['content'] | trim }}<|end|>\
{%- elif m['role'] == 'assistant' %}<|assistant|>{{ m['content'].strip() }}<|end|>{{ eos_token }}\
{%- else %}{{ raise_exception('bad role: ' + m['role']) }}\
{%- endif %}\
{%- endfor %}\
{%- if add_generation_prompt %}<|assistant|>{% endif %}";

    fn specials() -> NamedSpecials {
        NamedSpecials { bos: Some("<s>".into()), eos: Some("</s>".into()), ..Default::default() }
    }

    #[test]
    fn renders_like_transformers() {
        let msgs = [ChatMessage::new("user", "  hi  "), ChatMessage::new("assistant", "hello ")];
        let out = render_chat_template(TEMPLATE, &msgs, true, &specials()).unwrap();
        assert_eq!(out, "<s><|user|>hi<|end|><|assistant|>hello<|end|></s><|assistant|>");
        let out = render_chat_template(TEMPLATE, &msgs[..1], false, &specials()).unwrap();
        assert_eq!(out, "<s><|user|>hi<|end|>");
    }

    #[test]
    fn raise_exception_and_missing_template_error() {
        let bad = [ChatMessage::new("tool", "x")];
        let err = render_chat_template(TEMPLATE, &bad, false, &specials()).unwrap_err().to_string();
        assert!(err.contains("bad role: tool"), "{err}");
        let m = Model::new(vec!["a".into()], vec![], vec![], r"\S+| +");
        assert!(matches!(m.apply_chat_template(&[], false), Err(Error::Config(_))));
    }
}
