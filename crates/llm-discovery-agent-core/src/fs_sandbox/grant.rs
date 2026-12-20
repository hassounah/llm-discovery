//! Grants (D152, OD-5): a per-call or per-turn permission made from a `Checked`.
//!
//! A grant is opaque and holds the identity recorded at check time. It belongs to the sandbox, or the clones
//! of the sandbox, that minted it (PS-L4). This file does no I/O. Owner of the bodies: step 3.

use super::canonical::CanonicalDir;
use super::{Access, AllowedEntry, Checked};

/// A per-call or per-turn permission. Opaque. The identity is the one recorded at check time.
///
/// A grant belongs to the sandbox that minted it, and to its clones. Another sandbox ignores it.
#[derive(Debug, Clone)]
pub struct Grant {
    pub(super) scope: GrantScope,
    pub(super) access: Access,
    /// The covering dir, with the identity recorded at check time.
    pub(super) dir: CanonicalDir,
    /// The exact target (scope `Target`), or the dir (scope `Dir`), escaped and capped.
    pub(super) display: String,
    /// The folded anchored input, matched by a `Target` grant.
    pub(super) lexical: Vec<String>,
    /// The components below `dir` that a `Target` grant may open or create.
    pub(super) canonical_rest: Vec<String>,
    /// The new levels a `Target` grant may create.
    pub(super) new_dirs: usize,
    /// The id of the sandbox that minted it.
    pub(super) owner: u64,
}

impl Grant {
    /// Whether the grant is for one exact target or for a whole directory.
    pub fn scope(&self) -> GrantScope {
        self.scope
    }

    /// The access the grant gives.
    pub fn access(&self) -> Access {
        self.access
    }

    /// The covering directory, in canonical form, with the identity recorded at check time.
    pub fn dir(&self) -> &CanonicalDir {
        &self.dir
    }

    /// The exact target (scope `Target`), or the directory (scope `Dir`), as a display string.
    pub fn display(&self) -> &str {
        &self.display
    }

    /// Whether `other` gives exactly the same permission: the same sandbox, scope, access, dir (identity
    /// included), target and new levels. `with_grant` keeps one of two equal grants.
    pub(super) fn same_as(&self, other: &Grant) -> bool {
        self.owner == other.owner
            && self.scope == other.scope
            && self.access == other.access
            && self.dir == other.dir
            && self.dir.same_identity(&other.dir)
            && self.lexical == other.lexical
            && self.canonical_rest == other.canonical_rest
            && self.new_dirs == other.new_dirs
    }

    /// The entry an "always" answer persists: `Some` for scope `Dir` only.
    pub fn to_entry(&self) -> Option<AllowedEntry> {
        match self.scope {
            GrantScope::Dir => Some(AllowedEntry::new(self.dir.clone(), self.access)),
            GrantScope::Target => None,
        }
    }
}

/// How far a [`Grant`] reaches.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrantScope {
    /// The exact target of the check, and the `created_dirs()` new levels it needs.
    Target,
    /// A directory and everything below it.
    Dir,
}

/// The "once" grant of `checked`: scope `Target`, bound to its exact target and its new levels (OD-5).
pub(super) fn once(checked: &Checked) -> Grant {
    Grant {
        scope: GrantScope::Target,
        access: checked.need,
        dir: checked.dir.clone(),
        display: checked.display.clone(),
        lexical: checked.lexical.clone(),
        canonical_rest: checked.canonical_rest.clone(),
        new_dirs: checked.created_dirs,
        owner: checked.owner,
    }
}

/// The "always" or "for this turn" grant of `checked`: scope `Dir` on its covering dir. `None` when the dir is
/// not `always_eligible` (OD-5).
pub(super) fn dir(checked: &Checked) -> Option<Grant> {
    if !checked.always_eligible {
        return None;
    }
    Some(Grant {
        scope: GrantScope::Dir,
        access: checked.need,
        dir: checked.dir.clone(),
        display: checked.dir.display().to_owned(),
        lexical: Vec::new(),
        canonical_rest: Vec::new(),
        new_dirs: 0,
        owner: checked.owner,
    })
}
