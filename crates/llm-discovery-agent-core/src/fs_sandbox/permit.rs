//! The permit token `Rest` (PS-H2): the path below a base dir, after the deny check.
//!
//! A resolver takes a `&Rest`, and the only way to build one is [`Rest::mint`], which runs the deny check
//! itself. So "resolve before deny" does not compile. This file does no I/O.

use super::deny;
use super::error::{Op, SandboxError};

/// The components below a base dir that have passed the deny check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Rest {
    components: Vec<String>,
    op: Op,
}

impl Rest {
    /// Runs [`deny::evaluate`] on `full` (the whole anchored component list) and, when it passes, returns
    /// the permit for `rest` (the components below the base dir). A hit is `Denied`, with no input: the
    /// caller that holds the model's text adds it.
    pub(super) fn mint(full: &[&str], rest: Vec<String>, op: Op) -> Result<Rest, SandboxError> {
        match deny::evaluate(full, op) {
            Some(kind) => Err(SandboxError::path(super::error::SandboxErrorKind::Denied(
                kind,
            ))),
            None => Ok(Rest {
                components: rest,
                op,
            }),
        }
    }

    /// A permit with no deny check, for resolver tests.
    #[cfg(test)]
    pub(super) fn for_test(rest: Vec<String>, op: Op) -> Rest {
        Rest {
            components: rest,
            op,
        }
    }

    /// The components below the base dir.
    pub(super) fn components(&self) -> &[String] {
        &self.components
    }

    /// What the operation does, for the error messages.
    pub(super) fn op(&self) -> Op {
        self.op
    }
}
