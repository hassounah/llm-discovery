//! The tool-side front half and the policy-side `check` (steps 3 to 6 of the checks).
//!
//! This is the one file that may call `Rest::mint(`, so every path that reaches a resolver has passed the deny
//! check first (D156, PS-H2). The `check-deps` scan enforces that, and also that this file never touches the
//! file system itself: `check` reaches it only through `canonical::probe`, which records every path it is
//! given, so a test can show that a denied input is never probed (H39b).
//!
//! **Order (D156).** Shape, syntax, anchoring and the deny check on the anchored components run with no I/O
//! at all. The deny check comes before the entry match, so a denied path is `Denied` whatever its standing.
//! The one thing that reads the file system before the deny check is the recomputation of a protected dir
//! that does not exist yet, and its paths come from the app's own `protect` call, never from the input.

use std::sync::Arc;

use super::canonical::{CanonicalDir, join_components, join_text, probe, split_components};
use super::change::{self, Guards};
use super::deny::{self, ProtectedSet};
use super::display;
use super::error::{DenyKind, MoveSide, Op, SandboxError, SandboxErrorKind};
use super::fold;
use super::grant::GrantOp;
use super::permit::Rest;
use super::shape;
use super::syntax::{self, Flavor};
use super::{Access, AllowedEntry, Checked, EntryKind, Grant, GrantScope, Sandbox, Standing};

/// What a tool entry point wants to open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Want {
    /// A regular file, for reading (`open_file`).
    File,
    /// A directory, for listing (`open_dir`). Zero components below the entry are allowed.
    Dir,
    /// A regular file, for an atomic write (`write_file`).
    Write,
    /// The name to delete: a file, a link or an empty folder, whose parent is opened (`remove`).
    Remove,
    /// The source of a move (`rename`).
    MoveFrom,
    /// The destination of a move (`rename`).
    MoveTo,
}

impl Want {
    fn op(self) -> Op {
        match self {
            Want::File | Want::Dir => Op::Open,
            Want::Write => Op::Write,
            Want::Remove => Op::Delete,
            Want::MoveFrom | Want::MoveTo => Op::Move,
        }
    }

    fn need(self) -> Access {
        match self {
            Want::File | Want::Dir => Access::Read,
            Want::Write | Want::Remove | Want::MoveFrom | Want::MoveTo => Access::ReadWrite,
        }
    }

    /// Whether this is a delete or a move (the wants with the D408 and D411 rules).
    fn manages(self) -> bool {
        matches!(self, Want::Remove | Want::MoveFrom | Want::MoveTo)
    }

    /// The kind of once grant that this want matches (a read, a write and an edit are one kind).
    fn grant_op(self) -> GrantOp {
        match self {
            Want::File | Want::Dir | Want::Write => GrantOp::Access,
            Want::Remove => GrantOp::Remove,
            Want::MoveFrom => GrantOp::MoveFrom,
            Want::MoveTo => GrantOp::MoveTo,
        }
    }

    /// The side of a move that an error is about (D446).
    fn side(self) -> Option<MoveSide> {
        match self {
            Want::MoveFrom => Some(MoveSide::From),
            Want::MoveTo => Some(MoveSide::To),
            _ => None,
        }
    }
}

/// What the tool-side front half hands to a resolver.
#[derive(Debug)]
pub(super) struct Front {
    /// The entry or grant dir, pinned by identity.
    pub(super) base: CanonicalDir,
    /// The path below `base`, after the deny check.
    pub(super) rest: Rest,
    /// The new levels a `Target` grant allows, for a write; `None` when an entry or a `Dir` grant covers it.
    pub(super) grant_new_dirs: Option<usize>,
    /// The folders a delete or a move never takes (D408); empty for the other ops. The body checks them against
    /// the real path of the parent.
    pub(super) guards: Guards,
}

/// Whether a test turned the ancestor rules of a move off on this thread (`ForceNoAncestorRule`).
#[cfg(all(test, unix))]
fn ancestor_rule_off() -> bool {
    super::unix::ancestor_rule_off()
}

/// Never in a production build, and never off unix.
#[cfg(not(all(test, unix)))]
fn ancestor_rule_off() -> bool {
    false
}

/// What `rename` gets from the front half of both sides (D402 step 1): the two permits and bases, the inputs for
/// the error texts, and what the lexical pair rule left open.
#[derive(Debug)]
pub(super) struct MoveJob<'a> {
    /// The source side.
    pub(super) from: Front,
    /// The destination side.
    pub(super) to: Front,
    /// The model's text of the source.
    pub(super) from_input: &'a str,
    /// The model's text of the destination.
    pub(super) to_input: &'a str,
    /// The two inputs are one path under the deny fold without being the same text: a case-only rename on a
    /// case-insensitive volume, or two names that only differ in case on a case-sensitive one. The identity of
    /// the two names decides, at tool time (D406).
    pub(super) fold_equal: bool,
    /// The D408 forms, for the pass on the real paths.
    pub(super) guards: Guards,
}

/// Mints the permit for `rest` below `full`, running the deny check, and shows `input` in a refusal. Private
/// on purpose: only `front` mints, so no resolver can build a permit of its own (N2).
fn mint(
    full: &[&str],
    rest: Vec<String>,
    op: Op,
    protected: Arc<ProtectedSet>,
    input: &str,
) -> Result<Rest, SandboxError> {
    Rest::mint(full, rest, op, protected).map_err(|error| error.with_input(input))
}

/// Mints the permit for the child `name` of an open dir (`SandboxDir::open_dir` and `open_file`): the name is
/// checked as one component by the syntax rules of the platform, then the deny set runs on `dir_full` (the dir's
/// folded components, entry first) plus the name. The permit's rest is `[name]`, so the resolver opens it below
/// the dir's fd. This is the only other mint site besides `front` (the lead's ruling), so no resolver can build a
/// permit of its own.
///
/// # Errors
///
/// The syntax refusal of a bad name, or `Denied` from the deny set. The error shows `name`.
pub(super) fn mint_child(
    dir_full: &[String],
    name: &str,
    op: Op,
    protected: Arc<ProtectedSet>,
) -> Result<Rest, SandboxError> {
    syntax::check_child(name)?;
    let mut full: Vec<&str> = dir_full.iter().map(String::as_str).collect();
    full.push(name);
    mint(&full, vec![name.to_owned()], op, protected, name)
}

/// Why a path in no entry was refused. Only these three can leave the outside branch, so a "tool only" kind
/// (`NotADirectory`, `NotFound`, `Io`) cannot reach a model before a person has approved (PS-H3). No file
/// system error ever leaves it: every error of the walk is absorbed into `Ok(Outside)`, or, when not even the
/// root can be opened (it cannot happen on a working system), into the same `NotAllowed` that the model
/// gets for any path in no entry.
#[derive(Debug)]
pub(super) enum OutsideRefusal {
    /// The canonical form hit the deny set.
    Denied(DenyKind),
    /// The canonical form is not valid UTF-8 (a documented one-bit oracle).
    NonUtf8,
    /// No dir could be opened to cover the path, not even the root. The error is dropped on purpose.
    NoCover,
}

impl OutsideRefusal {
    /// The error for the model: the input only, never the canonical path.
    pub(super) fn into_error(self, input: &str) -> SandboxError {
        match self {
            OutsideRefusal::Denied(kind) => {
                SandboxError::input(SandboxErrorKind::Denied(kind), input)
            }
            // TRD 3.5: `NonUtf8` shows no input ("the path"), so the text is the same for every path.
            OutsideRefusal::NonUtf8 => SandboxError::path(SandboxErrorKind::NonUtf8),
            OutsideRefusal::NoCover => SandboxError::input(SandboxErrorKind::NotAllowed, input),
        }
    }
}

/// Whether the fold-aware names `a` and `b` are the same entry-side name: folded on macOS and Windows, exact
/// elsewhere.
pub(super) fn same_name(a: &str, b: &str) -> bool {
    if fold::allow_side() {
        fold::fold(a) == fold::fold(b)
    } else {
        a == b
    }
}

/// Whether `prefix` is a component-wise prefix of `full`, under the allow-side fold.
pub(super) fn is_prefix(prefix: &[&str], full: &[String]) -> bool {
    prefix.len() <= full.len() && prefix.iter().zip(full).all(|(p, f)| same_name(p, f))
}

/// The longest entry that is a prefix of `full`, with its length in components. `entries` are sorted longest
/// first, so the first match is the longest.
fn find_entry<'a>(
    entries: &'a [AllowedEntry],
    full: &[String],
) -> Option<(&'a AllowedEntry, usize)> {
    entries.iter().find_map(|entry| {
        let comps = entry.dir().components();
        is_prefix(&comps, full).then_some((entry, comps.len()))
    })
}

/// The anchored component list of `path`: absolute paths as they are, relative ones joined to the anchor.
fn anchored(sandbox: &Sandbox, path: &str) -> Result<Vec<String>, SandboxError> {
    shape::check(path)?;
    let parsed = syntax::parse(path, Flavor::native())?;
    if parsed.absolute {
        return Ok(parsed.components);
    }
    let mut full: Vec<String> = sandbox
        .inner
        .anchor
        .components()
        .into_iter()
        .map(str::to_owned)
        .collect();
    full.extend(parsed.components);
    Ok(full)
}

fn refs(components: &[String]) -> Vec<&str> {
    components.iter().map(String::as_str).collect()
}

/// The reserved names of a write, a delete and a move (CR-5 N2, F4, D411): a temp name (`.<name>.<16 hex>.tmp`,
/// also without trailing dots and spaces), and for a delete or a move also a `..namedfork` component.
fn reserved_names(rest: &[String], path: &str, manage: bool) -> Result<(), SandboxError> {
    if rest
        .iter()
        .any(|c| super::is_temp_name(c) || super::is_temp_name(c.trim_end_matches(['.', ' '])))
    {
        return Err(SandboxError::rule(
            SandboxErrorKind::ReservedName,
            path,
            super::message::TEMP_NAME_RULE,
        ));
    }
    if manage && rest.iter().any(|c| deny::deny_fold(c) == "..namedfork") {
        return Err(SandboxError::rule(
            SandboxErrorKind::ReservedName,
            path,
            super::message::NAMEDFORK_RULE,
        ));
    }
    Ok(())
}

fn denied(path: &str, kind: DenyKind) -> SandboxError {
    SandboxError::input(SandboxErrorKind::Denied(kind), path)
}

impl Sandbox {
    /// Policy side. **Blocking:** call it through `spawn_blocking`. Lexical steps 1 to 6 run first with no
    /// I/O; then an lstat walk below a matched entry, or a canonicalize of the prefix for an outside path.
    ///
    /// | Situation | `check` | Tool (no grant) | Usual verdict |
    /// |---|---|---|---|
    /// | inside an entry that covers the need | `Ok(Allowed)` | Ok | Allow |
    /// | write inside a `Read` entry | `Ok(NeedsWrite)` | `ReadOnly` | Ask (`grant_once`, `grant_dir` when eligible) |
    /// | in no entry (any links in the prefix) | `Ok(Outside)`, canonical `dir` and `display` | `NotAllowed` | Ask; or Deny naming `suggestion()` when it is `Some` |
    /// | below an entry, through a link | `Err(Symlink)` | `Symlink` | Deny |
    /// | deny set, raw or canonical | `Err(Denied(k))` | `Denied(k)` | Deny |
    /// | bad shape or syntax | `Err(..)` | same | Deny |
    /// | any future `Standing` | | | Ask or Deny, never Allow |
    ///
    /// For a path in no entry, `check` returns only a lexical kind, `Denied` or `NonUtf8`: every error of the
    /// file system is absorbed into `Ok(Outside)`, so a model learns nothing about the host before a person
    /// has said yes.
    ///
    /// # Errors
    ///
    /// A [`SandboxError`] for a bad shape or syntax, a deny hit, or a link or a file in the middle of a path
    /// below an entry (`Symlink`, `NotADirectory`). Below an entry the walk reads the file system, so it can
    /// also fail with `Io` (a folder that cannot be searched) or `NonUtf8` (a canonical form that is not UTF-8).
    /// Treat an unknown kind as Deny.
    pub fn check(&self, path: &str, need: Access) -> Result<Checked, SandboxError> {
        let op = match need {
            Access::Read => Op::Read,
            Access::ReadWrite => Op::Write,
        };
        let raw = anchored(self, path)?;
        let protected = self.protected_set();
        if let Some(kind) = deny::evaluate(&refs(&raw), op, &protected) {
            return Err(denied(path, kind));
        }
        match find_entry(&self.inner.entries, &raw) {
            Some((entry, len)) => self.below_entry(path, need, entry, &raw, len, &protected),
            None => self
                .outside(&raw, need, op, &protected)
                .map_err(|refusal| refusal.into_error(path)),
        }
    }

    /// The walk below a matched entry: a link is `Symlink`, and a middle component that is not a directory is
    /// `NotADirectory`. The model can already reach this area, so naming these reveals nothing new.
    fn below_entry(
        &self,
        path: &str,
        need: Access,
        entry: &AllowedEntry,
        raw: &[String],
        len: usize,
        protected: &ProtectedSet,
    ) -> Result<Checked, SandboxError> {
        let rest = &raw[len..];
        let op = match need {
            Access::Read => Op::Read,
            Access::ReadWrite => Op::Write,
        };
        let mut current = entry.dir().path().to_path_buf();
        let mut existing_dirs = 0;
        let mut target_exists = false;
        // What the final lstat of this walk saw: no syscall is added for it (B-M7, dm35).
        let mut target_kind = None;
        for (index, name) in rest.iter().enumerate() {
            current.push(name);
            match probe::lstat_kind(&current) {
                Ok(EntryKind::Symlink) => {
                    return Err(SandboxError::input(SandboxErrorKind::Symlink, path));
                }
                Ok(EntryKind::Dir) => {
                    existing_dirs = index + 1;
                    if index + 1 == rest.len() {
                        target_kind = Some(EntryKind::Dir);
                    }
                }
                Ok(_) if index + 1 < rest.len() => {
                    return Err(SandboxError::input(SandboxErrorKind::NotADirectory, path));
                }
                Ok(kind) => {
                    target_exists = true;
                    target_kind = Some(kind);
                }
                Err(_) => break,
            }
        }
        if existing_dirs == rest.len() {
            target_exists = true;
        }
        let dir = if existing_dirs == 0 {
            entry.dir().clone()
        } else {
            let mut dir_path = entry.dir().path().to_path_buf();
            dir_path.extend(&rest[..existing_dirs]);
            let dir = CanonicalDir::open(&dir_path).map_err(|error| error.with_input(path))?;
            // L3: the walk saw no link, so `dir` must still be inside the entry; a link that appeared since
            // the walk is refused, and the deny set runs again on the canonical form.
            let comps = dir.components();
            if !is_prefix(
                &entry.dir().components(),
                &comps.iter().map(|c| (*c).to_owned()).collect::<Vec<_>>(),
            ) {
                return Err(SandboxError::input(SandboxErrorKind::Symlink, path));
            }
            let mut target = comps;
            target.extend(rest[existing_dirs..].iter().map(String::as_str));
            if let Some(kind) = deny::evaluate(&target, op, protected) {
                return Err(denied(path, kind));
            }
            dir
        };
        // The levels `create_dirs` would make: every missing component but the last, which is the file.
        let created_dirs = if target_exists {
            0
        } else {
            (rest.len() - existing_dirs).saturating_sub(1)
        };
        let standing = if entry.access().covers(need) {
            Standing::Allowed
        } else {
            Standing::NeedsWrite
        };
        let shown = if rest.is_empty() {
            ".".to_owned()
        } else {
            rest.join("/")
        };
        Ok(Checked {
            standing,
            need,
            entry: Some(entry.clone()),
            always_eligible: created_dirs == 0
                && !display::is_elided(&shown)
                && self.always_eligible(&dir),
            dir,
            display: display::escape_capped(&shown),
            created_dirs,
            target_exists,
            suggestion: None,
            lexical: raw.iter().map(|c| fold::fold(c)).collect(),
            canonical_rest: rest[existing_dirs..].to_vec(),
            owner: self.inner.id,
            target_kind,
            op: GrantOp::Access,
        })
    }

    /// The outside branch (TRD section 3.8): find the deepest existing component, canonicalize it, build the
    /// canonical covering dir, and run the deny set again on the canonical target. Errors of the walk are
    /// absorbed: not-found, `EACCES` and the like stop the walk, and a canonicalize failure keeps the lexical
    /// tail with the dir set to the deepest prefix that did canonicalize.
    fn outside(
        &self,
        raw: &[String],
        need: Access,
        op: Op,
        protected: &ProtectedSet,
    ) -> Result<Checked, OutsideRefusal> {
        // On Windows the first component is the drive, so an empty list is never canonicalized: it would
        // resolve to the current drive, and a missing or unready drive would get a made-up target (N1).
        let floor = usize::from(cfg!(windows));
        // 1. The deepest component that exists, walking from the top.
        let mut deepest = 0;
        for end in 1..=raw.len() {
            if probe::lstat_kind(&join_components(&raw[..end])).is_err() {
                break;
            }
            deepest = end;
        }
        // 2. The canonical form of the deepest one that canonicalizes.
        let mut canonical_deepest = None;
        for end in (floor..=deepest).rev() {
            // An error here (a loop, no permission, a vanished dir) only moves the cut one level up.
            if let Ok(real) = probe::real_path(&join_components(&raw[..end])) {
                let Some(text) = real.to_str() else {
                    return Err(OutsideRefusal::NonUtf8);
                };
                canonical_deepest = Some((
                    split_components(text)
                        .into_iter()
                        .map(str::to_owned)
                        .collect::<Vec<_>>(),
                    end,
                ));
                break;
            }
        }
        let Some((mut canon, end)) = canonical_deepest else {
            return Err(OutsideRefusal::NoCover);
        };
        let deepest_len = canon.len();
        canon.extend(raw[end..].iter().cloned());
        // 3. The covering dir: the canonical deepest if it is a dir, else its parent; then the deepest prefix
        //    that opens. It is built first, so that the deny runs on `dir.path() ++ tail` (PS-M1).
        let deepest_is_dir = end == 0
            || probe::lstat_kind(&join_components(&canon[..deepest_len]))
                .is_ok_and(|kind| kind == EntryKind::Dir);
        let top = if deepest_is_dir {
            deepest_len
        } else {
            deepest_len.saturating_sub(1)
        };
        let mut chosen = None;
        for len in (floor..=top).rev() {
            match CanonicalDir::open(&join_components(&canon[..len])) {
                Ok(dir) => {
                    chosen = Some((dir, len));
                    break;
                }
                Err(error) if error.kind() == SandboxErrorKind::NonUtf8 => {
                    return Err(OutsideRefusal::NonUtf8);
                }
                Err(_) => {}
            }
        }
        let Some((dir, dir_len)) = chosen else {
            return Err(OutsideRefusal::NoCover);
        };
        let canonical_rest: Vec<String> = canon[dir_len..].to_vec();
        // 4. The deny set again, on the canonical target.
        let mut target = dir.components();
        target.extend(canonical_rest.iter().map(String::as_str));
        if let Some(kind) = deny::evaluate(&target, op, protected) {
            return Err(OutsideRefusal::Denied(kind));
        }
        // 5. What a prompt shows.
        let target_exists = end == raw.len();
        let created_dirs = if target_exists {
            0
        } else {
            canonical_rest.len().saturating_sub(1)
        };
        let suggestion = find_entry(&self.inner.entries, &canon).map(|(_, len)| {
            let below = &canon[len..];
            display::escape_capped(&if below.is_empty() {
                ".".to_owned()
            } else {
                below.join("/")
            })
        });
        let shown_target = join_text(&canon);
        Ok(Checked {
            standing: Standing::Outside,
            need,
            entry: None,
            // L2: a dir grant is offered only for a target directly in the dir that is shown; after a
            // fallback to an ancestor (an unreadable dir) it would cover more than the target.
            always_eligible: created_dirs == 0
                && canonical_rest.len() <= 1
                && !display::is_elided(&shown_target)
                && self.always_eligible(&dir),
            display: display::escape_capped(&shown_target),
            dir,
            created_dirs,
            target_exists,
            suggestion,
            lexical: raw.iter().map(|c| fold::fold(c)).collect(),
            canonical_rest,
            owner: self.inner.id,
            target_kind: None,
            op: GrantOp::Access,
        })
    }

    /// The tool-side front half (D137, D138, D152, D156, D159, B-M1): shape, syntax and anchoring; the deny
    /// check; the longest matching entry, or else a grant of this sandbox; and the permit. The result before
    /// any syscall is `NotAllowed`, `ReadOnly` or `Denied`. There is no lstat walk and no canonicalize of the
    /// model's path here. The one file access is the app's own: a `protect` dir that did not exist at `build` is
    /// canonicalized again on each call (B-M2, D156), along paths the app named and never along the input.
    ///
    /// For a delete or a move the front half also applies the D408 rule (`ContainsProtected`) and the D411 reserved
    /// names, and every error carries the op (so the op-aware texts apply) and, for a move, its side (D446).
    pub(super) fn front(&self, path: &str, want: Want) -> Result<Front, SandboxError> {
        self.front_of(path, want).map_err(|error| {
            if !want.manages() {
                return error;
            }
            let error = error.with_op(want.op());
            match want.side() {
                Some(side) => error.with_side(side),
                None => error,
            }
        })
    }

    /// The component lists that a delete or a move never touches, nor their ancestors (D408, D441): the entries,
    /// the dir of every grant this sandbox holds (the parent, for a `Target` grant), the guarded dirs, home, the
    /// anchor, and the protected dirs in their lexical and canonical forms, with the form that D154 recomputes
    /// while a protected dir is missing.
    fn guards(&self) -> Guards {
        let mut forms: Vec<Vec<String>> = self
            .inner
            .entries
            .iter()
            .map(AllowedEntry::dir)
            .chain(self.inner.grants.iter().map(|grant| &grant.dir))
            .chain(self.inner.guarded.iter())
            .chain(self.inner.home.iter())
            .chain(std::iter::once(&self.inner.anchor))
            .map(|dir| dir.components().into_iter().map(str::to_owned).collect())
            .collect();
        forms.extend(self.inner.guarded_forms.iter().cloned());
        for protected in self.inner.protected.iter() {
            forms.push(protected.lexical.clone());
            forms.push(protected.canonical.clone());
            if !protected.complete
                && let Some((now, _)) = super::canonical_form(&protected.lexical)
            {
                forms.push(now);
            }
        }
        Guards::new(forms)
    }

    fn front_of(&self, path: &str, want: Want) -> Result<Front, SandboxError> {
        let need = want.need();
        let op = want.op();
        let raw = anchored(self, path)?;
        let folded: Vec<String> = raw.iter().map(|c| fold::fold(c)).collect();
        let protected = self.protected_set();
        if let Some(kind) = deny::evaluate(&refs(&raw), op, &protected) {
            return Err(denied(path, kind));
        }
        // D408: a delete or a move never takes a guarded dir or an ancestor of one. It comes before the entry
        // match, so an ancestor of an entry is `ContainsProtected` and not `NotAllowed`.
        let guards = (want.manages() && !ancestor_rule_off()).then(|| self.guards());
        let guarded = |components: &[String]| {
            guards
                .as_ref()
                .is_some_and(|g| change::contains_protected(&refs(components), g))
        };
        let contains = || SandboxError::input(SandboxErrorKind::ContainsProtected, path);
        if guarded(&raw) {
            return Err(contains());
        }
        let (base, rest, grant_new_dirs, full) =
            match self.target_of(&raw, &folded, need, want.grant_op()) {
                Target::Entry { entry, len } => {
                    (entry.dir().clone(), raw[len..].to_vec(), None, raw.clone())
                }
                Target::Grant {
                    grant,
                    rest,
                    new_dirs,
                } => {
                    // PS-M1: the grant's canonical form is denied too, with no syscall.
                    let mut canonical: Vec<String> = grant
                        .dir
                        .components()
                        .into_iter()
                        .map(str::to_owned)
                        .collect();
                    canonical.extend(rest.iter().cloned());
                    if let Some(kind) = deny::evaluate(&refs(&canonical), op, &protected) {
                        return Err(denied(path, kind));
                    }
                    if guarded(&canonical) {
                        return Err(contains());
                    }
                    (grant.dir.clone(), rest, new_dirs, canonical)
                }
                Target::ReadOnly => {
                    return Err(SandboxError::input(SandboxErrorKind::ReadOnly, path));
                }
                Target::NotAllowed => {
                    return Err(SandboxError::input(SandboxErrorKind::NotAllowed, path));
                }
            };
        if want.manages() {
            // An empty rest is the entry or the grant dir itself, which is guarded by construction (D441, D408).
            if rest.is_empty() {
                return Err(contains());
            }
        } else if rest.is_empty() && want != Want::Dir {
            return Err(SandboxError::input(SandboxErrorKind::NotRegular, path));
        }
        // CR-5 N2: a write may not create a name that a listing hides (`.<name>.<16 hex>.tmp`), whether a file
        // or a folder on the way: it would be a stash that nobody sees. The sandbox's own temp files never go
        // through here. The name is also tried without trailing dots and spaces, which vfat and SMB strip, so
        // `.x.<16 hex>.tmp.` would land on a hidden name too (F4). A delete or a move refuses the same names
        // (D411), and also a `..namedfork` component, on every platform.
        if want == Want::Write || want.manages() {
            reserved_names(&rest, path, want.manages())?;
        }
        let rest = mint(&refs(&full), rest, op, protected, path)?;
        Ok(Front {
            base,
            rest,
            grant_new_dirs: if want == Want::Write || want == Want::MoveTo {
                grant_new_dirs
            } else {
                None
            },
            guards: guards.unwrap_or_default(),
        })
    }

    /// Matches the entries, then the grants of this sandbox, for `need`. It is pure.
    ///
    /// A `Target` grant matches only a front half of the kind that minted it (`op`): a once grant for a write
    /// says nothing about a delete of the same name, since `check` follows a final link and `check_remove` does
    /// not (D414). A `Dir` grant covers by scope and ignores `op`.
    fn target_of<'a>(
        &'a self,
        raw: &[String],
        folded: &[String],
        need: Access,
        op: GrantOp,
    ) -> Target<'a> {
        let found = find_entry(&self.inner.entries, raw);
        if let Some((entry, len)) = found
            && entry.access().covers(need)
        {
            return Target::Entry { entry, len };
        }
        // A grant is consulted only when the standing would not be `Allowed` (D152), and only if this
        // sandbox, or a clone of it, minted the grant (PS-L4).
        for grant in self.inner.grants.iter() {
            if grant.owner != self.inner.id || !grant.access.covers(need) {
                continue;
            }
            match grant.scope {
                GrantScope::Target if grant.lexical == folded && grant.op == op => {
                    return Target::Grant {
                        grant,
                        rest: grant.canonical_rest.clone(),
                        new_dirs: Some(grant.new_dirs),
                    };
                }
                GrantScope::Dir => {
                    let comps = grant.dir.components();
                    if is_prefix(&comps, raw) {
                        return Target::Grant {
                            grant,
                            rest: raw[comps.len()..].to_vec(),
                            new_dirs: None,
                        };
                    }
                }
                _ => {}
            }
        }
        if found.is_some() {
            Target::ReadOnly
        } else {
            Target::NotAllowed
        }
    }
}

/// How the two names of a move relate when they are one path under the deny fold (D406, D407).
enum Pair {
    /// The same path: `SamePath`.
    Same,
    /// A case-only rename: one directory entry on a case-insensitive volume.
    CaseOnly,
    /// Two names that differ only in case on a case-sensitive volume: an ordinary move.
    Ordinary,
}

impl Sandbox {
    /// The front half of `rename`: both sides (the source first), then the lexical pair rules of D407. The same
    /// text twice is `SamePath` and a destination below the source is `IntoItself`, both naming the destination.
    /// A pair that is one path only under the deny fold is left to the identity of the two names (D406).
    pub(super) fn front_move<'a>(
        &self,
        from: &'a str,
        to: &'a str,
    ) -> Result<MoveJob<'a>, SandboxError> {
        let source = self.front(from, Want::MoveFrom)?;
        let dest = self.front(to, Want::MoveTo)?;
        let on_to = |error: SandboxError| error.with_op(Op::Move).with_side(MoveSide::To);
        let raw_from = anchored(self, from).map_err(on_to)?;
        let raw_to = anchored(self, to).map_err(on_to)?;
        let mut fold_equal = false;
        match change::pair_rule(&refs(&raw_from), &refs(&raw_to)) {
            Some(SandboxErrorKind::SamePath) if raw_from == raw_to => {
                return Err(on_to(SandboxError::input(SandboxErrorKind::SamePath, to)));
            }
            Some(SandboxErrorKind::SamePath) => fold_equal = true,
            Some(_) if ancestor_rule_off() => {}
            Some(kind) => return Err(on_to(SandboxError::input(kind, to))),
            None => {}
        }
        Ok(MoveJob {
            from: source,
            to: dest,
            from_input: from,
            to_input: to,
            fold_equal,
            guards: self.guards(),
        })
    }

    /// The policy side of `remove` (D414): the parent is resolved as `check` resolves a dir, and the name is
    /// lstat'ed and never followed. A missing source below an entry is `NotFound`.
    pub(super) fn check_remove_impl(&self, path: &str) -> Result<Checked, SandboxError> {
        let fail = |error: SandboxError| error.with_op(Op::Delete);
        let checked = self.check_name(path, Want::Remove, false).map_err(fail)?;
        if checked.entry.is_some() && checked.target_kind.is_none() {
            return Err(fail(SandboxError::input(SandboxErrorKind::NotFound, path)));
        }
        Ok(checked)
    }

    /// The policy side of `rename`: both halves as [`Self::check_remove_impl`] (the destination may be missing),
    /// the lexical pair rules (D407), D406 and the state refusals below an entry (PS-H3).
    pub(super) fn check_move_impl(
        &self,
        from: &str,
        to: &str,
        options: &super::RenameOptions,
    ) -> Result<super::CheckedMove, SandboxError> {
        let on =
            |side: MoveSide| move |error: SandboxError| error.with_op(Op::Move).with_side(side);
        let source = self
            .check_name(from, Want::MoveFrom, false)
            .map_err(on(MoveSide::From))?;
        let mut dest = self
            .check_name(to, Want::MoveTo, options.create_dirs)
            .map_err(on(MoveSide::To))?;
        let raw_from = anchored(self, from).map_err(on(MoveSide::From))?;
        let raw_to = anchored(self, to).map_err(on(MoveSide::To))?;
        let mut case_only = false;
        if let Some(kind) = change::pair_rule(&refs(&raw_from), &refs(&raw_to)) {
            let inside = source.entry.is_some() && dest.entry.is_some();
            let pair = if kind != SandboxErrorKind::SamePath {
                Pair::Same
            } else if raw_from == raw_to {
                // The same input twice: lexical, no state is read.
                Pair::Same
            } else if inside {
                Self::pair_of(&raw_from, &raw_to, &source, &dest)
            } else {
                // PS-H3: a side outside every entry gets no state refusal, and the pair is not looked up on
                // disk either, or the refusal would tell whether the path exists. The case-only decision and
                // the identity check happen at tool time, after any approval (P1c.2).
                Pair::Ordinary
            };
            match pair {
                Pair::Same => return Err(on(MoveSide::To)(SandboxError::input(kind, to))),
                Pair::CaseOnly => case_only = true,
                Pair::Ordinary => {}
            }
        }
        if source.entry.is_some() && source.target_kind.is_none() {
            return Err(on(MoveSide::From)(SandboxError::input(
                SandboxErrorKind::NotFound,
                from,
            )));
        }
        if case_only {
            // One directory entry: the destination is not "existing" (D406).
            dest.target_exists = false;
            dest.target_kind = None;
        } else if dest.entry.is_some()
            && let Some(kind) = dest.target_kind
        {
            let refusal = if !options.overwrite {
                Some(SandboxErrorKind::AlreadyExists)
            } else if matches!(kind, EntryKind::Dir | EntryKind::Symlink) {
                Some(SandboxErrorKind::NotReplaced)
            } else {
                None
            };
            if let Some(refusal) = refusal {
                return Err(on(MoveSide::To)(SandboxError::input(refusal, to)));
            }
        }
        Ok(super::CheckedMove::new(source, dest, case_only))
    }

    /// D406: decides a pair that is `SamePath` under the deny fold. It is a case-only rename when the names
    /// differ in case only, sit in one parent, and are one file-system object that is a folder or has one name.
    fn pair_of(raw_from: &[String], raw_to: &[String], source: &Checked, dest: &Checked) -> Pair {
        let (Some(from_name), Some(to_name)) = (raw_from.last(), raw_to.last()) else {
            return Pair::Same;
        };
        let one_parent = source.dir.same_identity(&dest.dir)
            && source.canonical_rest.len() == 1
            && dest.canonical_rest.len() == 1;
        let fold_equal = fold::fold(from_name) == fold::fold(to_name);
        if from_name == to_name || !fold_equal || !one_parent {
            return Pair::Same;
        }
        let from_facts = probe::lstat_facts(&source.dir.path().join(from_name));
        let to_facts = probe::lstat_facts(&dest.dir.path().join(to_name));
        match (from_facts, to_facts) {
            (Ok(a), Ok(b)) if a.id == b.id => {
                if change::case_only(a.id, b.id, a.kind, a.nlink, fold_equal) {
                    Pair::CaseOnly
                } else {
                    Pair::Same
                }
            }
            _ => Pair::Ordinary,
        }
    }

    /// One half of `check_remove` and `check_move` (D414): shape, syntax, the deny set and D408 with no I/O; then
    /// the parent is resolved (the lstat walk below an entry, a canonicalize outside), the final name is lstat'ed
    /// without being followed, and the deny set and D408 run again on the canonical form. It reads the state
    /// but refuses none of it: that is the caller's, and only below an entry (PS-H3).
    fn check_name(
        &self,
        path: &str,
        want: Want,
        create_dirs: bool,
    ) -> Result<Checked, SandboxError> {
        let op = want.op();
        let need = Access::ReadWrite;
        let raw = anchored(self, path)?;
        let protected = self.protected_set();
        if let Some(kind) = deny::evaluate(&refs(&raw), op, &protected) {
            return Err(denied(path, kind));
        }
        let guards = self.guards();
        let contains = || SandboxError::input(SandboxErrorKind::ContainsProtected, path);
        let Some((name, parent_raw)) = raw.split_last() else {
            return Err(contains());
        };
        if change::contains_protected(&refs(&raw), &guards) {
            return Err(contains());
        }
        let lexical: Vec<String> = raw.iter().map(|c| fold::fold(c)).collect();
        let found = find_entry(&self.inner.entries, &raw);
        let (dir, missing, facts, standing, entry, suggestion, shown) = match found {
            Some((_, len)) if len >= raw.len() => return Err(contains()),
            Some((entry, len)) => {
                reserved_names(&raw[len..], path, true)?;
                let parent_rest = &raw[len..raw.len() - 1];
                let (dir, existing) = self.walk_parents(entry, parent_rest, path)?;
                let missing: Vec<String> = parent_rest[existing..].to_vec();
                let mut canonical: Vec<&str> = dir.components();
                canonical.extend(missing.iter().map(String::as_str));
                canonical.push(name);
                if let Some(kind) = deny::evaluate(&canonical, op, &protected) {
                    return Err(denied(path, kind));
                }
                if change::contains_protected(&canonical, &guards) {
                    return Err(contains());
                }
                let facts = if missing.is_empty() {
                    probe::lstat_facts(&dir.path().join(name)).ok()
                } else {
                    None
                };
                let standing = if entry.access().covers(need) {
                    Standing::Allowed
                } else {
                    Standing::NeedsWrite
                };
                let shown = raw[len..].join("/");
                (
                    dir,
                    missing,
                    facts,
                    standing,
                    Some(entry.clone()),
                    None,
                    shown,
                )
            }
            None => {
                reserved_names(&raw, path, true)?;
                let parent = self
                    .outside(parent_raw, need, op, &protected)
                    .map_err(|refusal| refusal.into_error(path))?;
                let mut canon: Vec<String> = parent
                    .dir
                    .components()
                    .into_iter()
                    .map(str::to_owned)
                    .collect();
                canon.extend(parent.canonical_rest.iter().cloned());
                canon.push(name.clone());
                let canonical = refs(&canon);
                if let Some(kind) = deny::evaluate(&canonical, op, &protected) {
                    return Err(denied(path, kind));
                }
                if change::contains_protected(&canonical, &guards) {
                    return Err(contains());
                }
                let facts = if parent.canonical_rest.is_empty() {
                    probe::lstat_facts(&parent.dir.path().join(name)).ok()
                } else {
                    None
                };
                let suggestion = find_entry(&self.inner.entries, &canon)
                    .map(|(_, len)| display::escape_capped(&canon[len..].join("/")));
                let shown = join_text(&canon);
                (
                    parent.dir.clone(),
                    parent.canonical_rest.clone(),
                    facts,
                    Standing::Outside,
                    None,
                    suggestion,
                    shown,
                )
            }
        };
        let kind = facts.map(|f| f.kind);
        let created_dirs = if want == Want::MoveTo && create_dirs {
            missing.len()
        } else {
            0
        };
        // D414: a source that is not a regular file is never offered an "always" or a dir grant. A destination
        // is not a source, so it keeps the rule of `check`.
        let file_ok = want == Want::MoveTo || kind == Some(EntryKind::File);
        let always_eligible = file_ok
            && missing.is_empty()
            && !display::is_elided(&shown)
            && self.always_eligible(&dir);
        let mut canonical_rest = missing;
        canonical_rest.push(name.clone());
        Ok(Checked {
            standing,
            need,
            entry,
            always_eligible,
            dir,
            display: display::escape_capped(&shown),
            created_dirs,
            target_exists: kind.is_some(),
            suggestion,
            lexical,
            canonical_rest,
            owner: self.inner.id,
            target_kind: kind,
            op: want.grant_op(),
        })
    }

    /// The lstat walk over the parents only, below `entry`: a link is `Symlink` and a file is `NotADirectory`.
    /// Returns the deepest existing parent, opened and checked to be still inside the entry (L3), and how many
    /// of `parent_rest` exist.
    fn walk_parents(
        &self,
        entry: &AllowedEntry,
        parent_rest: &[String],
        path: &str,
    ) -> Result<(CanonicalDir, usize), SandboxError> {
        let mut current = entry.dir().path().to_path_buf();
        let mut existing = 0;
        for (index, component) in parent_rest.iter().enumerate() {
            current.push(component);
            match probe::lstat_kind(&current) {
                Ok(EntryKind::Symlink) => {
                    return Err(SandboxError::input(SandboxErrorKind::Symlink, path));
                }
                Ok(EntryKind::Dir) => existing = index + 1,
                Ok(_) => return Err(SandboxError::input(SandboxErrorKind::NotADirectory, path)),
                Err(_) => break,
            }
        }
        if existing == 0 {
            return Ok((entry.dir().clone(), 0));
        }
        let mut dir_path = entry.dir().path().to_path_buf();
        dir_path.extend(&parent_rest[..existing]);
        let dir = CanonicalDir::open(&dir_path).map_err(|error| error.with_input(path))?;
        let comps: Vec<String> = dir.components().into_iter().map(str::to_owned).collect();
        if !is_prefix(&entry.dir().components(), &comps) {
            return Err(SandboxError::input(SandboxErrorKind::Symlink, path));
        }
        Ok((dir, existing))
    }
}

/// What a tool-side input matched.
enum Target<'a> {
    Entry {
        entry: &'a AllowedEntry,
        len: usize,
    },
    Grant {
        grant: &'a Grant,
        rest: Vec<String>,
        new_dirs: Option<usize>,
    },
    ReadOnly,
    NotAllowed,
}
