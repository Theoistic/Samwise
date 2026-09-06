use std::path::{Path, PathBuf};

/// Every error Samwise can return.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A filesystem read/write failed; `path` is set when one is known.
    #[error("io error{}: {source}", .path.as_ref().map(|p| format!(" ({})", p.display())).unwrap_or_default())]
    Io {
        path: Option<PathBuf>,
        #[source]
        source: std::io::Error,
    },
    /// The bytes are not a valid `.samwise` file (bad magic, unsupported
    /// version, corrupt payload, or an internally inconsistent model).
    #[error("invalid tokenizer file: {0}")]
    Format(String),
    /// The underlying `tokenizers` pipeline failed to build, encode, or decode.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
    /// A [`TrainConfig`](crate::TrainConfig) value is out of range or inconsistent.
    #[error("invalid configuration: {0}")]
    Config(String),
    /// Training could not complete (e.g. an empty corpus).
    #[error("training error: {0}")]
    Train(String),
    /// A chat template failed to parse or render.
    #[error("chat template error: {0}")]
    Template(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub(crate) fn io(path: &Path, source: std::io::Error) -> Self {
        Error::Io { path: Some(path.to_path_buf()), source }
    }
}

impl From<std::io::Error> for Error {
    fn from(source: std::io::Error) -> Self {
        Error::Io { path: None, source }
    }
}

impl From<tokenizers::Error> for Error {
    fn from(e: tokenizers::Error) -> Self {
        Error::Tokenizer(e.to_string())
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Format(e.to_string())
    }
}
