//! The model-facing text of every error (D147, D168, TRD section 3.5).
//!
//! The template is `<input>: <reason>. <next step>.`, and the verb is "refused". Owner of the body: step 2.
//! This file does no I/O.

use super::error::SandboxError;

impl SandboxError {
    /// The text `Display` shows.
    pub(super) fn message(&self) -> String {
        // STUB(step 2): one `match` arm per kind over TRD section 3.5.
        let input = self
            .input
            .as_ref()
            .map_or("the path", |shown| shown.as_str());
        format!("{input}: refused ({:?})", self.kind)
    }
}
