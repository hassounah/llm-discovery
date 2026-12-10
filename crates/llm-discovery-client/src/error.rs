//! Errors. Steps 2.1b-1 and 2.1a land only the variants that options, keys and messages need;
//! 2.1b-2 completes the enum (kind, Display snapshots, the scrub pipeline).

use crate::key::ApiKeyError;

/// The most raw reply text a `StructuredOutput` error keeps.
const MAX_RAW_BYTES: usize = 4096;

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
    /// A reply (or tool-call arguments) could not be read.
    #[non_exhaustive]
    #[error("could not read the reply from {origin}: {reason}")]
    Decode {
        /// Where the data came from.
        origin: String,
        /// The model id, when known.
        model: String,
        /// What went wrong.
        reason: String,
    },
    /// The reply is not the requested JSON.
    #[non_exhaustive]
    #[error("the reply is not the requested JSON: {reason}")]
    StructuredOutput {
        /// What went wrong.
        reason: String,
        /// The reply text, sanitized and capped at 4 KiB.
        raw: String,
    },
}

impl ClientError {
    /// A `StructuredOutput` error with `raw` stripped of control characters and capped.
    pub(crate) fn structured_output(reason: String, raw: &str) -> Self {
        let clean = llm_discovery::sanitize_multiline(raw);
        let mut end = clean.len().min(MAX_RAW_BYTES);
        while !clean.is_char_boundary(end) {
            end -= 1;
        }
        Self::StructuredOutput {
            reason,
            raw: clean[..end].to_owned(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn structured_output_strips_controls_and_caps_on_a_char_boundary() {
        let raw = format!("a\u{1b}[31mb{}", "\u{e9}".repeat(5000));
        let ClientError::StructuredOutput { raw, .. } =
            ClientError::structured_output("r".into(), &raw)
        else {
            panic!("wrong variant");
        };
        assert!(raw.starts_with("a[31mb"));
        assert!(raw.len() <= MAX_RAW_BYTES);
        assert!(raw.chars().all(|c| c == 'a'
            || c == 'b'
            || c == '['
            || c == '3'
            || c == '1'
            || c == 'm'
            || c == '\u{e9}'));
    }

    #[test]
    fn display_names_the_problem() {
        let e = ClientError::structured_output("expected value".into(), "x");
        assert_eq!(
            e.to_string(),
            "the reply is not the requested JSON: expected value"
        );
    }
}
