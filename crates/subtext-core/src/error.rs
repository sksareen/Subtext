use thiserror::Error;

#[derive(Debug, Error)]
pub enum Error {
    #[error("{stage} backend '{backend}' failed: {message}")]
    Backend {
        stage: &'static str,
        backend: String,
        message: String,
    },
    #[error("bad configuration: {0}")]
    Config(String),
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
}

impl Error {
    pub fn backend(stage: &'static str, backend: impl Into<String>, message: impl Into<String>) -> Self {
        Error::Backend {
            stage,
            backend: backend.into(),
            message: message.into(),
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;
