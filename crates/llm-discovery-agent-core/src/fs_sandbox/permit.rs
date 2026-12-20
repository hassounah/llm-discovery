//! The permit token `Rest` (PS-H2): the path below a base dir, after the deny check.
//!
//! A resolver takes a `&Rest`, and the only way to build one is [`Rest::mint`], which runs the deny check
//! itself. So "resolve before deny" does not compile. The permit also carries the protected dirs of the
//! sandbox that minted it, so a resolver can run the deny check again on the real path after an open without
//! reaching back to the sandbox (`deny::evaluate(real, rest.op(), rest.protected())`). The set is an
//! `Arc<ProtectedSet>` shared with the sandbox, so minting a permit copies no strings. This file does no I/O.
//!
//! Post-SF seam amendment (additive): `Rest::mint(full, rest, op, Arc<ProtectedSet>)` and
//! `Rest::protected() -> &ProtectedSet`.

use std::sync::Arc;

use super::deny::{self, ProtectedSet};
use super::error::{Op, SandboxError, SandboxErrorKind};

/// The components below a base dir that have passed the deny check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Rest {
    components: Vec<String>,
    op: Op,
    protected: Arc<ProtectedSet>,
}

impl Rest {
    /// Runs [`deny::evaluate`] on `full` (the whole anchored component list) and, when it passes, returns
    /// the permit for `rest` (the components below the base dir). A hit is `Denied`, with no input: the
    /// caller that holds the model's text adds it.
    pub(super) fn mint(
        full: &[&str],
        rest: Vec<String>,
        op: Op,
        protected: Arc<ProtectedSet>,
    ) -> Result<Rest, SandboxError> {
        // `rest` must be the tail of `full`: a caller that passes only a child name would skip the rules that
        // look at the parent components (N2). It is a bug in the caller, so it is refused, never allowed.
        let tail_ok = full.len() >= rest.len()
            && full[full.len() - rest.len()..]
                .iter()
                .zip(&rest)
                .all(|(a, b)| a == b);
        // Every component must be one plain name: the walk opens each with `openat`, which would follow a
        // `..` and read a `/` as a path. `shape` and `syntax` already remove these; this is the last guard.
        let plain = rest
            .iter()
            .all(|c| !c.is_empty() && c != "." && c != ".." && !c.contains(['/', '\0']));
        if !tail_ok || !plain {
            // A bug in the caller, not a refusal of the model's path: `Internal`, which stays after step 9.
            return Err(SandboxError::path(SandboxErrorKind::Internal));
        }
        match deny::evaluate(full, op, &protected) {
            Some(kind) => Err(SandboxError::path(SandboxErrorKind::Denied(kind))),
            None => Ok(Rest {
                components: rest,
                op,
                protected,
            }),
        }
    }

    /// A permit with no deny check and no protected dirs, for resolver tests.
    #[cfg(test)]
    pub(super) fn for_test(rest: Vec<String>, op: Op) -> Rest {
        Rest {
            components: rest,
            op,
            protected: Arc::default(),
        }
    }

    /// The components below the base dir.
    pub(super) fn components(&self) -> &[String] {
        &self.components
    }

    /// What the operation does, for the error messages and the scope of the deny rules.
    pub(super) fn op(&self) -> Op {
        self.op
    }

    /// The shared protected set, for a `SandboxDir` that denies its children again (step 6). A clone of the
    /// `Arc`, so no strings are copied.
    pub(super) fn protected_arc(&self) -> Arc<ProtectedSet> {
        Arc::clone(&self.protected)
    }

    /// The protected dirs to deny again on the real path.
    pub(super) fn protected(&self) -> &ProtectedSet {
        &self.protected
    }
}
