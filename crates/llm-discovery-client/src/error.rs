//! Errors. Step 2.1b-1 lands only the variants that options and keys need; 2.1b-2 completes the enum
//! (kind, Display snapshots, the scrub pipeline).

use crate::key::ApiKeyError;

/// Everything the client can fail with.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum ClientError {
    /// An option is invalid.
    #[non_exhaustive]
    #[error("invalid option {option}: {reason}")]
    Options {
        /// The option name.
        option: &'static str,
        /// What is wrong with it.
        reason: String,
    },
    /// The API key is unusable.
    #[error(transparent)]
    ApiKey(#[from] ApiKeyError),
}
