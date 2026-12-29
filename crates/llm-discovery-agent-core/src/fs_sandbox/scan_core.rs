//! The walker-independent core of a folder move's deny-diff scan (0012, D409, D438).
//!
//! Both walkers (the unix one on held fds, the portable one on paths) and the property test dm42 call
//! [`visit`]; nobody else implements the comparison. The depth convention is in one place: a direct child of the
//! moved folder is depth 1, and nothing deeper than `D` is visited.
//!
//! `MountBoundary` and `NonUtf8` are not judged here. A walker judges them only for an entry that `visit` says is
//! within `D` (they cannot change a verdict below it, D409 step 3 and 4).

use super::change::deny_diff;
use super::deny::{ProtectedSet, hits, scan_depth};
use super::error::{Op, SandboxErrorKind};

/// What a walker does with an entry after [`visit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(
    not(any(test, unix)),
    expect(dead_code, reason = "wired by P2.3 (the portable scan)")
)]
pub(super) enum Visit {
    /// The entry is within `D` and above it: judge it, then walk into it when it is a folder.
    Descend,
    /// The entry is exactly at depth `D`: judge it, and do not walk into it.
    Leaf,
    /// The entry is deeper than `D`: it cannot change a verdict, so it is neither judged nor walked.
    BelowDepth,
}

/// The fixed inputs of one scan: the old and the new path of the moved folder (the real base plus rest, as
/// components), the protected set and the depth `D`.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(
    not(any(test, unix)),
    expect(dead_code, reason = "wired by P2.3 (the portable scan)")
)]
pub(super) struct ScanCtx<'a> {
    old_full: &'a [&'a str],
    new_full: &'a [&'a str],
    protected: &'a ProtectedSet,
    depth: usize,
}

/// The operation every scan compares under: a move writes at both ends, so the write-only (`AutoRun`) rules apply
/// (SP-L7).
#[cfg_attr(
    not(any(test, unix)),
    expect(dead_code, reason = "wired by P2.3 (the portable scan)")
)]
pub(super) const SCAN_OP: Op = Op::Move;

#[cfg_attr(
    not(any(test, unix)),
    expect(dead_code, reason = "wired by P2.3 (the portable scan)")
)]
impl<'a> ScanCtx<'a> {
    /// A scan context for moving the folder at `old_full` to `new_full`. `D` is computed here from the two
    /// prefixes (`deny::scan_depth`), at run time, per move.
    pub(super) fn new(
        old_full: &'a [&'a str],
        new_full: &'a [&'a str],
        protected: &'a ProtectedSet,
    ) -> Self {
        Self {
            old_full,
            new_full,
            protected,
            depth: scan_depth(old_full, new_full, protected),
        }
    }

    /// The depth `D`: the deepest level below the moved folder that is visited.
    #[cfg(test)]
    pub(super) fn depth(&self) -> usize {
        self.depth
    }
}

/// Judges one entry below the moved folder. `rel` is the entry's path relative to the moved folder, and `depth`
/// its depth (`rel.len()`; a direct child is 1).
///
/// An entry deeper than `D` is `BelowDepth` and is not compared. Otherwise the kinds that `deny::hits` finds for
/// the old and the new full path are compared, `path` and `last` apart (`change::deny_diff`): any difference is
/// `HoldsDenied(kind)` with the strongest kind of the difference. No difference gives `Leaf` at depth `D` and
/// `Descend` above it.
#[cfg_attr(
    not(any(test, unix)),
    expect(dead_code, reason = "wired by P2.3 (the portable scan)")
)]
pub(super) fn visit(
    ctx: &ScanCtx<'_>,
    rel: &[&str],
    depth: usize,
) -> Result<Visit, SandboxErrorKind> {
    debug_assert_eq!(rel.len(), depth, "the depth of an entry is its path length");
    if depth > ctx.depth {
        return Ok(Visit::BelowDepth);
    }
    let mut old: Vec<&str> = Vec::with_capacity(ctx.old_full.len() + rel.len());
    old.extend_from_slice(ctx.old_full);
    old.extend_from_slice(rel);
    let mut new: Vec<&str> = Vec::with_capacity(ctx.new_full.len() + rel.len());
    new.extend_from_slice(ctx.new_full);
    new.extend_from_slice(rel);
    let old_hits = hits(&old, SCAN_OP, ctx.protected);
    let new_hits = hits(&new, SCAN_OP, ctx.protected);
    if let Some(kind) = deny_diff(old_hits, new_hits) {
        return Err(SandboxErrorKind::HoldsDenied(kind));
    }
    Ok(if depth == ctx.depth {
        Visit::Leaf
    } else {
        Visit::Descend
    })
}
