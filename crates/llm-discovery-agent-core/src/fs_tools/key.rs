//! The grant key of the fs policy, the one eligibility rule, and the tool side of a grant (TRD 4.3, 4.8, D221,
//! D248): the key is a covering dir, a wider-than-Once grant is possible only where [`wide_grant_eligible`] says
//! so, and a tool call derives its sandbox from the grants that admitted it.

#[cfg(unix)]
use std::ffi::OsString;
#[cfg(unix)]
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};

use super::access::FsAccess;
use super::run::refuse;
use crate::fs_sandbox::{
    Access, CanonicalDir, Checked, LexicalRefusal, RenameOptions, Sandbox, Standing,
};
use crate::policy::{
    Grant, GrantKey, GrantScope, GrantsView, MAX_LABEL_BYTES, SubjectAction, tidy,
};
use crate::tool::{CallAdmission, ToolError};

/// The toolkit name.
pub const TOOLKIT: &str = "fs";

/// The name of the toolkit that holds `delete_file` and `move_file` (0012). It exists only when
/// [`FsAccess::with_delete_and_move`] is on.
pub const MANAGE_TOOLKIT: &str = "fs_manage";

/// The name of the tool that deletes a file, a symbolic link or an empty folder (0012).
pub const DELETE_TOOL: &str = "delete_file";

/// The name of the tool that moves or renames a file, a symbolic link or a folder (0012).
///
/// **The subject order is a contract.** An ask for this tool carries two path subjects in this order: subject 0 is
/// `from`, subject 1 is `to`, even when one side is inside an allowed folder. A UI can rely on it to label them.
/// The ask `reason` is the stable human text, `move "<from>" to "<to>"` with both displays quoted, so an app that
/// shows only the reason still shows both sides in order. For `delete_file` there is one subject, the target.
pub const MOVE_TOOL: &str = "move_file";

/// The grant-key owner of the fs policy (D221).
pub const KEY_OWNER: &str = "fs";

/// The key kind: a covering dir, as its canonical path (non-UTF-8 bytes percent-encoded, `%` as `%25`).
pub const KEY_DIR: &str = "dir";

/// The text of a call whose approval no longer fits its path (A11).
pub(super) const CHANGED: &str =
    "refused: the path changed after it was approved. Call the tool again.";
/// The text of a call under a wide grant whose own folder cannot carry one (S-H3, A25).
pub(super) const OWN_APPROVAL: &str =
    "refused: this folder needs its own approval. Call the tool again.";
/// The text of a call the tool side cannot place at all.
const REFUSED: &str = "refused";

/// The longest key value (`GrantKey::new`).
const MAX_VALUE: usize = 1024;
/// The end of a key for a dir that cannot be keyed (too long): it decodes to a NUL, so no grant under it covers a
/// call.
const UNDECODABLE_TAIL: &str = "%00";
/// The hex digits of an escape.
const HEX: &[u8; 16] = b"0123456789ABCDEF";

/// The dirs under which a wider-than-Once grant is never possible, as lowercase components from the root (TRD 4.8).
const NEVER_ALWAYS_UNIX: [&[&str]; 27] = [
    &["proc"],
    &["sys"],
    &["dev"],
    &["etc"],
    &["usr"],
    &["var"],
    &["bin"],
    &["sbin"],
    &["lib"],
    &["lib64"],
    &["opt"],
    &["boot"],
    &["srv"],
    &["tmp"],
    &["mnt"],
    &["media"],
    &["run"],
    &["nix"],
    &["snap"],
    &["root"],
    &["cores"],
    &["private", "etc"],
    &["private", "var"],
    &["private", "tmp"],
    &["system"],
    &["library"],
    &["applications"],
];

/// The same on Windows, as lowercase components after the drive, on any drive letter.
const NEVER_ALWAYS_WINDOWS: [&[&str]; 4] = [
    &["windows"],
    &["program files"],
    &["program files (x86)"],
    &["programdata"],
];

/// The temp folders of a Windows user, which no wider-than-Once grant may name (the `/tmp` of Windows): the
/// process's own temp dir (`TEMP`/`TMP`, as given and as canonicalized, read once) and `<home>\AppData\Local\Temp`.
/// As lowercase components with the drive first. `C:\Windows\Temp` is already under `windows` above.
#[cfg(windows)]
fn windows_temp_roots(home: Option<&[String]>) -> Vec<Vec<String>> {
    static PROCESS: std::sync::OnceLock<Vec<Vec<String>>> = std::sync::OnceLock::new();
    let mut roots = PROCESS
        .get_or_init(|| {
            let raw = std::env::temp_dir();
            let mut roots: Vec<Vec<String>> = components_of(&raw).into_iter().collect();
            if let Some(real) = std::fs::canonicalize(&raw)
                .ok()
                .and_then(|real| components_of(&real))
            {
                roots.push(real);
            }
            roots
        })
        .clone();
    if let Some(home) = home {
        let mut user = home.to_vec();
        user.extend(["appdata", "local", "temp"].map(str::to_owned));
        roots.push(user);
    }
    roots
}

/// Whether `comps` is one of `roots` or below it, component by component (an empty root names nothing).
#[cfg(any(windows, test))]
fn under_any(comps: &[String], roots: &[Vec<String>]) -> bool {
    roots
        .iter()
        .any(|root| !root.is_empty() && comps.starts_with(root))
}

/// Whether `comps` is a strict ancestor of one of `roots` (so a grant on it would reach the root by a walk).
#[cfg(any(windows, test))]
fn above_any(comps: &[String], roots: &[Vec<String>]) -> bool {
    roots
        .iter()
        .any(|root| comps.len() < root.len() && root.starts_with(comps))
}

/// Whether `comps` is in or under a Windows temp folder, or a strict ancestor of one (a recursive tool started
/// there would walk into it); always false elsewhere (`/tmp` and the macOS temp dir are on the never-always list
/// already).
fn under_windows_temp(comps: &[String], home: Option<&[String]>) -> bool {
    #[cfg(windows)]
    {
        let roots = windows_temp_roots(home);
        under_any(comps, &roots) || above_any(comps, &roots)
    }
    #[cfg(not(windows))]
    {
        let _ = (comps, home);
        false
    }
}

/// Whether `c` is shown as nothing, or as something else: encoded in a key so that the key text is plain.
pub(super) fn is_invisible(c: char) -> bool {
    matches!(
        c,
        '\u{00AD}'
            | '\u{034F}'
            | '\u{061C}'
            | '\u{115F}'..='\u{1160}'
            | '\u{17B4}'..='\u{17B5}'
            | '\u{180B}'..='\u{180F}'
            | '\u{200B}'..='\u{200F}'
            | '\u{2028}'..='\u{202E}'
            | '\u{2060}'..='\u{206F}'
            | '\u{3164}'
            | '\u{FE00}'..='\u{FE0F}'
            | '\u{FEFF}'
            | '\u{FFA0}'
            | '\u{FFF0}'..='\u{FFFB}'
            | '\u{1BCA0}'..='\u{1BCA3}'
            | '\u{1D173}'..='\u{1D17A}'
            | '\u{E0000}'..='\u{E0FFF}'
    )
}

/// Appends `%XX` for `byte`.
fn push_escape(out: &mut String, byte: u8) {
    out.push('%');
    out.push(char::from(HEX[usize::from(byte >> 4)]));
    out.push(char::from(HEX[usize::from(byte & 0x0F)]));
}

/// `bytes` with `%`, control and invisible characters and every byte that is not UTF-8 escaped as `%XX`; with
/// `all_non_ascii`, every non-ASCII character too (the plain form of last resort).
fn encode(bytes: &[u8], all_non_ascii: bool) -> String {
    let mut out = String::with_capacity(bytes.len());
    for chunk in bytes.utf8_chunks() {
        for c in chunk.valid().chars() {
            if c == '%' || c.is_control() || is_invisible(c) || (all_non_ascii && !c.is_ascii()) {
                let mut buf = [0u8; 4];
                for byte in c.encode_utf8(&mut buf).bytes() {
                    push_escape(&mut out, byte);
                }
            } else {
                out.push(c);
            }
        }
        for &byte in chunk.invalid() {
            push_escape(&mut out, byte);
        }
    }
    out
}

/// The key of a dir whose path is `bytes`. Lossless where the key can hold it; for a path that is too long it is a
/// key that no grant can use, so such a dir only ever gets a Once grant, which the tool cannot match either: the
/// call is asked again (fail closed).
fn key_of_bytes(bytes: &[u8]) -> GrantKey {
    for all_non_ascii in [false, true] {
        if let Ok(key) = GrantKey::new(KEY_OWNER, KEY_DIR, &encode(bytes, all_non_ascii)) {
            return key;
        }
    }
    let full = encode(bytes, true);
    let keep = MAX_VALUE - UNDECODABLE_TAIL.len();
    let cut = full.get(..keep).unwrap_or(&full);
    GrantKey::raw(KEY_OWNER, KEY_DIR, &format!("{cut}{UNDECODABLE_TAIL}"))
}

/// The grant key the fs policy uses for `dir` (for a `GrantSink` that writes `allowed-dirs.json`, or a UI): its
/// canonical path, with `%` and control and invisible characters as `%XX`.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::fs_sandbox::CanonicalDir;
/// use llm_discovery_agent_core::fs_tools::{KEY_DIR, KEY_OWNER, dir_key};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let dir = CanonicalDir::new(std::env::temp_dir())?;
/// let key = dir_key(&dir);
/// assert_eq!((key.owner(), key.kind()), (KEY_OWNER, KEY_DIR));
/// # Ok(())
/// # }
/// ```
#[must_use]
pub fn dir_key(dir: &CanonicalDir) -> GrantKey {
    key_of_bytes(&path_bytes(dir.path()))
}

/// The bytes of a path as a key holds them: every byte on unix, the text without `\\?\` elsewhere.
#[cfg(unix)]
fn path_bytes(path: &Path) -> Vec<u8> {
    path.as_os_str().as_bytes().to_vec()
}

/// The bytes of a path as a key holds them: every byte on unix, the text without `\\?\` elsewhere.
#[cfg(not(unix))]
fn path_bytes(path: &Path) -> Vec<u8> {
    let text = path.to_str().unwrap_or("");
    text.strip_prefix(r"\\?\")
        .unwrap_or(text)
        .as_bytes()
        .to_vec()
}

/// The path a key value stands for: `%XX` decoded, absolute, no NUL.
fn decode_value(value: &str) -> Option<PathBuf> {
    let raw = value.as_bytes();
    let mut bytes = Vec::with_capacity(raw.len());
    let mut at = 0;
    while at < raw.len() {
        if raw[at] == b'%' {
            let pair = raw.get(at + 1..at + 3)?;
            let high = hex_value(pair[0])?;
            let low = hex_value(pair[1])?;
            bytes.push(high << 4 | low);
            at += 3;
        } else {
            bytes.push(raw[at]);
            at += 1;
        }
    }
    if bytes.is_empty() || bytes.contains(&0) {
        return None;
    }
    let path = path_from_bytes(bytes)?;
    path.is_absolute().then_some(path)
}

/// The value of a hex digit.
fn hex_value(digit: u8) -> Option<u8> {
    match digit {
        b'0'..=b'9' => Some(digit - b'0'),
        b'A'..=b'F' => Some(digit - b'A' + 10),
        b'a'..=b'f' => Some(digit - b'a' + 10),
        _ => None,
    }
}

/// A path from raw bytes: any bytes on unix, UTF-8 elsewhere.
#[cfg(unix)]
fn path_from_bytes(bytes: Vec<u8>) -> Option<PathBuf> {
    Some(PathBuf::from(OsString::from_vec(bytes)))
}

/// A path from raw bytes: any bytes on unix, UTF-8 elsewhere.
#[cfg(not(unix))]
fn path_from_bytes(bytes: Vec<u8>) -> Option<PathBuf> {
    String::from_utf8(bytes).ok().map(PathBuf::from)
}

/// The dir an `fs/dir` grant is on; `None` for another key or an undecodable value.
fn grant_dir_path(grant: &Grant) -> Option<PathBuf> {
    let key = grant.key();
    if key.owner() == KEY_OWNER && key.kind() == KEY_DIR {
        decode_value(key.value())
    } else {
        None
    }
}

/// The dir and access an `fs/dir` grant stands for; `None` for another key or an undecodable value. B3's sink turns
/// it into an `allowed-dirs.json` entry (Read, or ReadWrite for a Write action).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::fs_sandbox::CanonicalDir;
/// use llm_discovery_agent_core::fs_tools::{dir_key, entry_of};
/// use llm_discovery_agent_core::{Grant, GrantScope, SubjectAction, SubjectKind};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let dir = CanonicalDir::new(std::env::temp_dir())?;
/// let grant = Grant::seed(
///     dir_key(&dir),
///     SubjectAction::Read,
///     GrantScope::Always,
///     dir.display(),
///     SubjectKind::Path,
/// );
/// let (path, _access) = entry_of(&grant).ok_or("no entry")?;
/// // the key spells the shown form, which has no Windows `\\?\` prefix
/// assert_eq!(path, std::path::Path::new(dir.display()));
/// # Ok(())
/// # }
/// ```
#[must_use]
pub fn entry_of(grant: &Grant) -> Option<(PathBuf, Access)> {
    let path = grant_dir_path(grant)?;
    let access = match grant.action() {
        SubjectAction::Read => Access::Read,
        SubjectAction::Write => Access::ReadWrite,
        _ => return None,
    };
    Some((path, access))
}

/// Whether file names on this platform compare without case (macOS, Windows), as the sandbox's own matching does.
fn folds() -> bool {
    cfg!(any(target_vendor = "apple", windows))
}

/// The components of an absolute path as text, with no I/O: `\\?\` stripped, split on `/` (and `\` on Windows),
/// lowercased where names fold. `None` for a path that is not UTF-8 or has a `.` or `..` component.
fn components_of(path: &Path) -> Option<Vec<String>> {
    let text = path.to_str()?;
    let text = text.strip_prefix(r"\\?\").unwrap_or(text);
    let mut parts = Vec::new();
    for part in text.split(|c| c == '/' || (cfg!(windows) && c == '\\')) {
        if part.is_empty() {
            continue;
        }
        if part == "." || part == ".." {
            return None;
        }
        parts.push(if folds() {
            part.to_lowercase()
        } else {
            part.to_owned()
        });
    }
    Some(parts)
}

/// Whether `dir` is `ancestor` or below it, component by component.
fn within(ancestor: &[String], dir: &[String]) -> bool {
    dir.starts_with(ancestor)
}

/// Whether `comps` (any case) is, or is under, a dir on the never-always list.
#[cfg(test)]
fn never_always(comps: &[String]) -> bool {
    never_entry(comps).is_some()
}

/// The never-always entry that `comps` (any case) is, or is under.
fn never_entry(comps: &[String]) -> Option<&'static [&'static str]> {
    let lower: Vec<String> = comps.iter().map(|c| c.to_lowercase()).collect();
    let drive = lower.first().is_some_and(|first| first.ends_with(':'));
    let (rest, list): (&[String], &[&'static [&'static str]]) = if drive {
        (&lower[1..], &NEVER_ALWAYS_WINDOWS)
    } else {
        (&lower, &NEVER_ALWAYS_UNIX)
    };
    list.iter().copied().find(|entry| {
        rest.len() >= entry.len()
            && rest
                .iter()
                .zip(entry.iter())
                .all(|(have, want)| have == want)
    })
}

/// Whether `comps` (any case) is a strict ancestor of a never-always entry (`/private` above `/private/etc`): a wide
/// grant there would reach the entry by a recursive walk, so none may sit on such a dir. The root and a drive are
/// ancestors of everything and are refused elsewhere too. (The Windows temp folders are checked by
/// [`under_windows_temp`], since they depend on the environment.)
fn ancestor_of_never_always(comps: &[String]) -> bool {
    let lower: Vec<String> = comps.iter().map(|c| c.to_lowercase()).collect();
    let drive = lower.first().is_some_and(|first| first.ends_with(':'));
    let (rest, list): (&[String], &[&'static [&'static str]]) = if drive {
        (&lower[1..], &NEVER_ALWAYS_WINDOWS)
    } else {
        (&lower, &NEVER_ALWAYS_UNIX)
    };
    list.iter().any(|entry| {
        rest.len() < entry.len()
            && rest
                .iter()
                .zip(entry.iter())
                .all(|(have, want)| have == want)
    })
}

/// Whether `home` is one of the two canonical forms of a home that lives under `/var` (Silverblue and ostree:
/// `/home` is a link to `/var/home`): `/var/home/<user>` or `/var/roothome`. Nothing else excuses the list.
fn is_var_home(home: &[String]) -> bool {
    match home {
        [var, dir, _user] => var == "var" && dir == "home",
        [var, root] => var == "var" && root == "roothome",
        _ => false,
    }
}

/// Whether `comps` is on the never-always list and not excused. The list is skipped only for a dir below a home
/// that [`is_var_home`]; every other home gets the whole list for every path.
fn never_always_for(comps: &[String], home: Option<&[String]>) -> bool {
    if never_entry(comps).is_none() {
        return false;
    }
    let excused = home.is_some_and(|home| {
        is_var_home(home) && comps.len() > home.len() && comps.starts_with(home)
    });
    !excused
}

/// The one rule for a wider-than-Once `fs/dir` grant (S-H3, D248): `sandbox.path_always_eligible(dir)` and not on
/// the never-always list (`/etc`, `/usr`, `/var`, `/tmp`, ..., `C:\Windows`, ...). Used by the offer, by `check`, by
/// the tool's grant search and by `accept_grant`. Lexical (no I/O) on a canonical absolute path, apart from one
/// read of the process's temp dir on Windows, whose temp folders are never-always too.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::fs_sandbox::{CanonicalDir, Sandbox};
/// use llm_discovery_agent_core::fs_tools::wide_grant_eligible;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let dir = std::env::temp_dir();
/// let sandbox = Sandbox::builder(CanonicalDir::new(&dir)?).no_protected_dirs().build()?;
/// assert!(!wide_grant_eligible(&sandbox, std::path::Path::new("/etc/ssh")));
/// # Ok(())
/// # }
/// ```
#[must_use]
pub fn wide_grant_eligible(sandbox: &Sandbox, dir: &Path) -> bool {
    let Some(comps) = components_of(dir) else {
        return false;
    };
    // The canonical home excuses the one entry it sits under, so `/home` linked to `/var/home` still works.
    let home = sandbox.home_path().and_then(|home| components_of(&home));
    p_lexical(sandbox, dir).is_none()
        && p_not_network(dir).is_none()
        && p_not_never_always(&comps, home.as_deref()).is_none()
        && p_not_above_never_always(&comps).is_none()
        && p_not_windows_temp(&comps, home.as_deref()).is_none()
        && p_key_round_trips(dir).is_none()
}

/// Why a folder cannot carry a wider-than-Once grant. Returned by [`wide_grant_refusal`].
///
/// `SystemOrTemp` holds a path. Log [`describe`](Self::describe), never the `Debug` form, so no path reaches a log.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WideRefusal {
    /// `/` or a drive root.
    Root,
    /// The home folder itself.
    Home,
    /// A folder above home (`/home`, `/Users`, `C:\Users`).
    AboveHome,
    /// Home is not known and the folder is too shallow to tell.
    UnknownHome,
    /// `~/bin`, which is on the user's PATH.
    HomeBin,
    /// On or under a system or temp folder; `folder` is that folder (`/mnt`, `/tmp`, `C:\Windows`, `%TEMP%`).
    #[non_exhaustive]
    SystemOrTemp {
        /// The system or temp folder the refused folder is on or under.
        folder: PathBuf,
    },
    /// Above a system or temp folder (`/private`, `<home>\AppData`).
    AboveSystem,
    /// In or under a protected, secret or auto-run folder.
    Protected,
    /// A name with unusual characters, a display too long to show whole, or a path too long for a grant key.
    UnusualName,
    /// A network (UNC) path, or one with no drive letter. Windows only.
    Network,
    /// Not a canonical absolute path (relative, `..`, not UTF-8).
    NotCanonical,
}

impl WideRefusal {
    /// A short, path-free English sentence for logs and UIs ("inside a system or temp folder").
    #[must_use]
    pub fn describe(&self) -> &'static str {
        match self {
            Self::Root => "the root of a drive",
            Self::Home => "your home folder",
            Self::AboveHome => "a folder above your home folder",
            Self::UnknownHome => "too close to the top to tell where your home folder is",
            Self::HomeBin => "your bin folder, which is on the search path for programs",
            Self::SystemOrTemp { .. } => "inside a system or temp folder",
            Self::AboveSystem => "above a system or temp folder",
            Self::Protected => "inside a protected, secret or auto-run folder",
            Self::UnusualName => "its name has unusual characters or is too long",
            Self::Network => "a network path, or one with no drive letter",
            Self::NotCanonical => "cannot be allowed as a whole",
        }
    }
}

/// `None` when [`wide_grant_eligible`] holds, else the first of its rules that fails, in the order it checks them.
/// Both functions are built from the same five named predicates (D348).
///
/// Log [`WideRefusal::describe`], never the `Debug` form.
#[must_use]
pub fn wide_grant_refusal(sandbox: &Sandbox, dir: &Path) -> Option<WideRefusal> {
    let Some(comps) = components_of(dir) else {
        return Some(WideRefusal::NotCanonical);
    };
    let home = sandbox.home_path().and_then(|home| components_of(&home));
    p_lexical(sandbox, dir)
        .or_else(|| p_not_network(dir))
        .or_else(|| p_not_never_always(&comps, home.as_deref()))
        .or_else(|| p_not_above_never_always(&comps))
        .or_else(|| p_not_windows_temp(&comps, home.as_deref()))
        .or_else(|| p_key_round_trips(dir))
}

/// Predicate 1 of the wide-grant rule: the sandbox's lexical rule (`path_always_eligible`), with its reason.
fn p_lexical(sandbox: &Sandbox, dir: &Path) -> Option<WideRefusal> {
    sandbox.path_refusal(dir).map(|why| match why {
        LexicalRefusal::Root => WideRefusal::Root,
        LexicalRefusal::Home => WideRefusal::Home,
        LexicalRefusal::AboveHome => WideRefusal::AboveHome,
        LexicalRefusal::UnknownHome => WideRefusal::UnknownHome,
        LexicalRefusal::HomeBin => WideRefusal::HomeBin,
        LexicalRefusal::Protected => WideRefusal::Protected,
        LexicalRefusal::UnusualName => WideRefusal::UnusualName,
        LexicalRefusal::NotCanonical => WideRefusal::NotCanonical,
    })
}

/// Whether the path is a Windows network path: `\\server\share` or the verbatim `\\?\UNC\server\share`. A verbatim
/// drive path (`\\?\C:\x`) is local. Always `false` elsewhere, where a backslash is an ordinary character.
fn is_unc(path: &Path) -> bool {
    cfg!(windows) && unc_text(path.to_str().unwrap_or(""))
}

/// The text rule of [`is_unc`], with no platform test so a row can run it anywhere.
fn unc_text(text: &str) -> bool {
    text.starts_with(r"\\?\UNC\") || (text.starts_with(r"\\") && !text.starts_with(r"\\?\"))
}

/// Predicate 1b: not a network path. Checked before the never-always list, so `\\srv\share` is `Network` and not
/// the unix `/srv` (the list is for paths with a drive or a root, and is unchanged for them).
fn p_not_network(dir: &Path) -> Option<WideRefusal> {
    is_unc(dir).then_some(WideRefusal::Network)
}

/// Predicate 2: not on the never-always list (unless excused). The refusal names the list entry.
fn p_not_never_always(comps: &[String], home: Option<&[String]>) -> Option<WideRefusal> {
    if !never_always_for(comps, home) {
        return None;
    }
    let entry = never_entry(comps).unwrap_or_default();
    let drive = comps.first().is_some_and(|first| first.ends_with(':'));
    let folder = if drive {
        format!("{}\\{}", comps[0], entry.join("\\"))
    } else {
        format!("/{}", entry.join("/"))
    };
    Some(WideRefusal::SystemOrTemp {
        folder: PathBuf::from(folder),
    })
}

/// Predicate 3: not a strict ancestor of a never-always entry.
fn p_not_above_never_always(comps: &[String]) -> Option<WideRefusal> {
    ancestor_of_never_always(comps).then_some(WideRefusal::AboveSystem)
}

/// Predicate 4: not in, under or above a Windows temp folder. Always `None` elsewhere. On Windows the two halves
/// are told apart: under a temp root is `SystemOrTemp`, above one is `AboveSystem` (D354).
fn p_not_windows_temp(comps: &[String], home: Option<&[String]>) -> Option<WideRefusal> {
    if !under_windows_temp(comps, home) {
        return None;
    }
    #[cfg(windows)]
    {
        let roots = windows_temp_roots(home);
        for root in &roots {
            if under_any(comps, std::slice::from_ref(root)) {
                return Some(WideRefusal::SystemOrTemp {
                    folder: PathBuf::from(root.join("\\")),
                });
            }
        }
        debug_assert!(above_any(comps, &roots));
    }
    Some(WideRefusal::AboveSystem)
}

/// Predicate 5: the key of the dir decodes back to it. A path with no drive letter (a UNC path) is `Network`, which
/// only Windows can produce; every other failure, a path too long for a key included, is `UnusualName` (D354).
fn p_key_round_trips(dir: &Path) -> Option<WideRefusal> {
    if key_round_trips(dir) {
        return None;
    }
    Some(if drive_based(&shown_form(dir)) {
        WideRefusal::UnusualName
    } else {
        WideRefusal::Network
    })
}

/// Whether the key of the dir `dir` decodes back to it: a path too long for a key, or one a key cannot spell (a
/// Windows UNC path), never carries a wide grant.
fn key_round_trips(dir: &Path) -> bool {
    let key = key_of_bytes(&path_bytes(dir));
    let shown = shown_form(dir);
    drive_based(&shown) && decode_value(key.value()).is_some_and(|back| back == shown)
}

/// Whether the path starts at a drive (`C:\x`) on Windows, where a network path (`\\server\share\x`) has no
/// drive and never carries a wide grant; every absolute path is drive-based elsewhere.
fn drive_based(path: &Path) -> bool {
    if !cfg!(windows) {
        return true;
    }
    let bytes = path.to_str().unwrap_or("").as_bytes();
    matches!(bytes, [letter, b':', ..] if letter.is_ascii_alphabetic())
}

/// The path as a key spells it: a Windows verbatim `\\?\C:\x` (what a `CanonicalDir` holds) is `C:\x`. A verbatim
/// UNC path keeps its `UNC\` part, so it does not decode to an absolute path and never carries a wide grant.
fn shown_form(path: &Path) -> PathBuf {
    match path.to_str().and_then(|text| text.strip_prefix(r"\\?\")) {
        Some(rest) if cfg!(windows) => PathBuf::from(rest),
        _ => path.to_path_buf(),
    }
}

/// Whether a grant on the dir `at` is one the policy may take: an `fs/dir` grant that decodes to a canonical
/// absolute path, and, for any scope but Once, that passes [`wide_grant_eligible`] (D248).
pub(super) fn acceptable(sandbox: &Sandbox, grant: &Grant) -> bool {
    let Some(path) = grant_dir_path(grant) else {
        return false;
    };
    if components_of(&path).is_none() {
        return false;
    }
    if !matches!(grant.action(), SubjectAction::Read | SubjectAction::Write) {
        return false;
    }
    grant.scope() == GrantScope::Once || wide_grant_eligible(sandbox, &path)
}

/// The components of a canonical dir, for [`find_cover`].
pub(super) fn dir_components(dir: &CanonicalDir) -> Option<Vec<String>> {
    components_of(dir.path())
}

/// The grant that covers a call whose covering dir is `dir` and that needs `need` (TRD 4.8 step 4): an `fs/dir`
/// grant whose action covers the need and whose dir is `dir` or above it. A Once grant covers only `dir` itself. A
/// wider grant counts only with `wide_ok` (this call's own dir could carry one) and only when its own dir passes
/// [`wide_grant_eligible`], however the grant came. The newest of the widest scope wins.
pub(super) fn find_cover<'a>(
    sandbox: &Sandbox,
    grants: impl IntoIterator<Item = &'a Grant>,
    dir: &[String],
    need: SubjectAction,
    wide_ok: bool,
) -> Option<&'a Grant> {
    grants
        .into_iter()
        .filter(|grant| grant.action().covers(need))
        .filter(|grant| {
            let Some(path) = grant_dir_path(grant) else {
                return false;
            };
            let Some(at) = components_of(&path) else {
                return false;
            };
            if grant.scope() == GrantScope::Once {
                at == dir
            } else {
                wide_ok && within(&at, dir) && wide_grant_eligible(sandbox, &path)
            }
        })
        .max_by_key(|grant| (grant.scope(), grant.at_ms()))
}

/// Whether this call's own dir may be covered by a wider-than-Once grant: it can carry a grant at all, and it passes
/// the whole rule ([`wide_grant_eligible`]). The check is on the call's dir, not only on the grant's, so a grant on
/// an eligible ancestor (`~/AppData/Local`, `/private`) never covers a never-always dir below it.
pub(super) fn wide_cover_ok(sandbox: &Sandbox, checked: &Checked) -> bool {
    checked.grant_dir().is_some() && wide_grant_eligible(sandbox, checked.dir().path())
}

/// Whether `dir` is strictly below `anchor`, component by component.
fn strictly_below(anchor: &[String], dir: &[String]) -> bool {
    dir.len() > anchor.len() && within(anchor, dir)
}

/// Whether an ask for this call names the anchor, so one approval can cover the whole project (TRD 7.2, D317,
/// D350). All of these must hold, and `find_cover` has already found nothing:
/// 1. `anchor_asks()` is on;
/// 2. the standing is `Outside` or `NeedsWrite` (a link suggestion is denied before this is asked);
/// 3. the call's folder is strictly below the anchor, component by component;
/// 4. `wide_ok` (`wide_cover_ok` on the call's own folder) holds;
/// 5. the anchor itself passes `wide_grant_eligible`;
/// 6. for `NeedsWrite` only: the covering read entry is the anchor or an ancestor of it.
pub(super) fn anchor_ask_applies(
    access: &FsAccess,
    sandbox: &Sandbox,
    checked: &Checked,
    wide_ok: bool,
) -> bool {
    if !access.anchor_asks() {
        return false;
    }
    let needs_write = match checked.standing() {
        Standing::Outside => false,
        Standing::NeedsWrite => true,
        _ => return false,
    };
    let (Some(anchor), Some(dir)) = (
        dir_components(sandbox.anchor()),
        dir_components(checked.dir()),
    ) else {
        return false;
    };
    if !strictly_below(&anchor, &dir) || !wide_ok {
        return false;
    }
    if !wide_grant_eligible(sandbox, sandbox.anchor().path()) {
        return false;
    }
    if needs_write {
        let Some(entry) = checked.entry().and_then(|e| dir_components(e.dir())) else {
            return false;
        };
        if !within(&entry, &anchor) {
            return false;
        }
    }
    true
}

/// The grant a Once answer to an anchor ask gives to the tool, when it still covers this call (TRD 7.2, D349,
/// SD-M1). `find_cover` found nothing among the admitted grants; an admitted grant `g` covers the call only when
/// all of these hold at run time:
/// 1. `anchor_asks()` is on;
/// 2. `g` is in `own`, is `Once`, its action covers the need, and its key is `dir_key(anchor)`;
/// 3. `g.tool()` is not empty (recorded from an ask, never a seed);
/// 4. the call's folder is strictly below the anchor;
/// 5. `wide_cover_ok` holds for the call's folder;
/// 6. the anchor passes `wide_grant_eligible`;
/// 7. label binding: `checked.display() == g.label()`, and it fails closed when the display is cut by the label
///    cap, or when `g.label()` ends in the cap's `…`.
///
/// `None` when none does; the caller then answers `CHANGED`.
fn anchor_once_grant(
    access: &FsAccess,
    base: &Sandbox,
    checked: &Checked,
    own: &[&Grant],
    action: SubjectAction,
) -> Option<crate::fs_sandbox::Grant> {
    if !access.anchor_asks() {
        return None;
    }
    let anchor_key = dir_key(base.anchor());
    let (anchor, dir) = (
        dir_components(base.anchor())?,
        dir_components(checked.dir())?,
    );
    if !strictly_below(&anchor, &dir)
        || !wide_cover_ok(base, checked)
        || !wide_grant_eligible(base, base.anchor().path())
    {
        return None;
    }
    let bound = own.iter().any(|g| {
        g.scope() == GrantScope::Once
            && g.action().covers(action)
            && g.key() == &anchor_key
            && !g.tool().is_empty()
            && label_bound(g, checked)
    });
    bound.then(|| checked.grant_once())
}

/// The label binding of a Once answer to an ask (D349, condition 7): the grant's label is exactly the path this
/// call resolves to now. It fails closed when that path is cut by the label cap, or when the label ends in the
/// cap's `…`, so a cut label never matches.
fn label_bound(grant: &Grant, checked: &Checked) -> bool {
    let (_, cut) = tidy(checked.display(), MAX_LABEL_BYTES);
    !cut && !grant.label().ends_with('…') && grant.label() == checked.display()
}

/// Whether `grant` is a Once answer to an ask that named the anchor (or a folder whose ask recorded a label), that
/// no longer matches what this call resolves to. `find_cover` must never count it, whatever its key says: a swapped
/// link could bring the call's folder to the anchor itself. Off with `anchor_asks`, so today's behaviour is kept.
fn unbound_once(access: &FsAccess, base: &Sandbox, grant: &Grant, checked: &Checked) -> bool {
    access.anchor_asks()
        && grant.scope() == GrantScope::Once
        && !grant.tool().is_empty()
        && grant.key() == &dir_key(base.anchor())
        && !label_bound(grant, checked)
}

/// Whether `grant` is a Once answer of `move_file` that does not belong to this side of the move. A Once grant
/// is keyed by a folder only, so after the approval a parent link retargeted into the other side's folder would
/// let that side's grant cover this one. The ask's subject label is the side's own path, so it must be exactly the
/// path this side resolves to now, failing closed on a cut label as [`label_bound`] does (D419).
fn side_unbound(side: Side, grant: &Grant, checked: &Checked) -> bool {
    side != Side::Remove
        && grant.scope() == GrantScope::Once
        && grant.tool() == MOVE_TOOL
        && !label_bound(grant, checked)
}

/// The subject action of an access need.
pub(super) fn action_of(need: Access) -> SubjectAction {
    match need {
        Access::Read => SubjectAction::Read,
        _ => SubjectAction::Write,
    }
}

/// The sandbox a tool call runs on (TRD 4.8, the tool side). Without an `fs/dir` grant among the grants that
/// admitted the call it is the base sandbox, which refuses an outside path itself. With one, the tool checks its
/// path again, inside its permit: a path inside an entry runs on the base; any other needs a grant that covers the
/// dir this check found, and runs on a sandbox that holds the grant the check mints (never stored).
///
/// # Errors
///
/// The sandbox's own refusal, `CHANGED` when no admitting grant covers the path any more, and `OWN_APPROVAL` when
/// only a wide grant covers it and this call's own folder cannot carry one. With the store unprotected, every call
/// is refused first.
#[cfg(test)]
pub(super) fn sandbox_for(
    access: &FsAccess,
    admission: &CallAdmission,
    path: &str,
    need: Access,
) -> Result<Sandbox, ToolError> {
    sandbox_with(access, admission, None, path, need)
}

/// [`sandbox_for`] with the grants that are live now, read by the tool after it got its permit. A wide grant that
/// admitted the call must still be in `live`, else the call is refused with `CHANGED` (a revoke between admission
/// and run). `None` (no grant state) skips that check.
pub(super) fn sandbox_with(
    access: &FsAccess,
    admission: &CallAdmission,
    live: Option<&GrantsView>,
    path: &str,
    need: Access,
) -> Result<Sandbox, ToolError> {
    if access.writes_refused() {
        return Err(ToolError::failed(super::access::STORE_UNPROTECTED));
    }
    let base = access.sandbox();
    let own: Vec<&Grant> = admission
        .grants
        .iter()
        .filter(|grant| grant.key().owner() == KEY_OWNER && grant.key().kind() == KEY_DIR)
        .collect();
    if own.is_empty() {
        return Ok(base);
    }
    let checked = base.check(path, need).map_err(refuse)?;
    match checked.standing() {
        Standing::Allowed => Ok(base),
        Standing::NeedsWrite | Standing::Outside => {
            let dir = dir_components(checked.dir()).ok_or_else(|| ToolError::failed(CHANGED))?;
            let action = action_of(need);
            let wide_ok = wide_cover_ok(&base, &checked);
            let usable = || {
                own.iter()
                    .copied()
                    .filter(|g| !unbound_once(access, &base, g, &checked))
            };
            let Some(found) = find_cover(&base, usable(), &dir, action, wide_ok) else {
                // an answer of "this call" to an anchor ask (D349); with the flag off this is `None`
                if let Some(minted) = anchor_once_grant(access, &base, &checked, &own, action) {
                    return base
                        .with_grant(&minted)
                        .map_err(|_| ToolError::failed(REFUSED));
                }
                // a wide grant above this folder exists, but the folder cannot be covered by one: it needs its own
                // approval; with no grant at all the grants changed since the call was admitted
                let wide_exists = find_cover(&base, usable(), &dir, action, true).is_some();
                return Err(ToolError::failed(if wide_exists {
                    OWN_APPROVAL
                } else {
                    CHANGED
                }));
            };
            if found.scope() != GrantScope::Once
                && live.is_some_and(|view| !view.is_live(found.id(), found.key()))
            {
                return Err(ToolError::failed(CHANGED));
            }
            let minted = if found.scope() == GrantScope::Once {
                checked.grant_once()
            } else {
                // `wide_ok` held, so the folder can carry a grant
                checked
                    .grant_dir()
                    .ok_or_else(|| ToolError::failed(OWN_APPROVAL))?
            };
            base.with_grant(&minted)
                .map_err(|_| ToolError::failed(REFUSED))
        }
        // a standing added later is refused, never allowed (D161)
        #[allow(unreachable_patterns)]
        _ => Err(ToolError::failed(REFUSED)),
    }
}

/// What a path of a delete or a move is for, so the tool side asks the right question of the sandbox (D419).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Side {
    /// The target of `delete_file`: grants recorded by `move_file` do not cover it (D430).
    Remove,
    /// The source of `move_file`.
    MoveFrom,
    /// The destination of `move_file`.
    MoveTo,
}

/// The folders of the `fs/dir` grants that are live now, for D441. It reads no file system, so it may run on an
/// async task; [`guard_live`] resolves them. `None` when a live `fs/dir` grant has a value that does not decode:
/// the folder it stands for is unknown, so nothing is guarded for certain and the call must be refused.
pub(super) fn live_guard_paths(live: &GrantsView) -> Option<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for grant in live.iter() {
        if grant.key().owner() == KEY_OWNER && grant.key().kind() == KEY_DIR {
            paths.push(decode_value(grant.key().value())?);
        }
    }
    Some(paths)
}

/// `sandbox` also guarding (D441, D408) the folders of `paths`, each by its lexical form and its resolved form,
/// so a folder that was removed or cannot be read still guards its ancestors and itself. It reads the file
/// system: call it on a blocking task. `None` when a path is not text (the caller refuses the call).
pub(super) fn guard_live(sandbox: Sandbox, paths: &[PathBuf]) -> Option<Sandbox> {
    #[cfg(test)]
    guard_threads::record(paths);
    sandbox.with_guarded_paths(paths)
}

/// The thread that each guarded folder was resolved on, for the row that proves the policy resolves them on the
/// blocking task and not on the async side (BE-M5). Keyed by path, so rows that run side by side do not meet.
#[cfg(test)]
pub(super) mod guard_threads {
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};
    use std::sync::{Mutex, OnceLock, PoisonError};
    use std::thread::{self, ThreadId};

    fn seen() -> &'static Mutex<HashMap<PathBuf, ThreadId>> {
        static SEEN: OnceLock<Mutex<HashMap<PathBuf, ThreadId>>> = OnceLock::new();
        SEEN.get_or_init(Mutex::default)
    }

    pub(super) fn record(paths: &[PathBuf]) {
        let mut seen = seen().lock().unwrap_or_else(PoisonError::into_inner);
        for path in paths {
            seen.insert(path.clone(), thread::current().id());
        }
    }

    /// The thread that `guard_live` last resolved `path` on.
    pub(in crate::fs_tools) fn thread_of(path: &Path) -> Option<ThreadId> {
        seen()
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(path)
            .copied()
    }
}

/// [`sandbox_with`] for a delete or a move: the sandbox that one call runs on, with a grant for each of its paths
/// that needs one (D419, SP-M1).
///
/// `sides` holds the path and what it is for: one `Remove`, or one `MoveFrom` and one `MoveTo`. A move is checked
/// once with `check_move` (so a refusal names its side), and `rename` supplies the options of that check
/// (`create_dirs` counts the folders the destination's grant is bound to); it is ignored for a delete. Each
/// side that is not inside an entry is covered by an admitting grant, as in [`sandbox_with`], and the grants it
/// mints are chained into one sandbox.
///
/// **D441.** The folders of every live `fs/dir` grant are guarded first, before any early return, so a move or a
/// delete of such a folder or of an ancestor of it is `ContainsProtected` even on a call with no grant of its
/// own. `live == None` (no grant state) leaves D441 to the policy side.
///
/// **D430.** For `Side::Remove` the grants whose tool is `move_file` are dropped from the admitting set, so
/// `usable`, `find_cover` and the wide-grant probe never see them: a move's grant cannot mint a remove permit.
///
/// **D416.** An answer to an anchor ask never applies to these tools, so `anchor_once_grant` is never called.
///
/// # Errors
///
/// As [`sandbox_with`]: the sandbox's own refusal, `CHANGED` when no admitting grant covers a path any more, and
/// `OWN_APPROVAL` when only a wide grant covers it and the folder cannot carry one.
pub(super) fn sandbox_with_paths(
    access: &FsAccess,
    admission: &CallAdmission,
    live: Option<&GrantsView>,
    sides: &[(&str, Side)],
    rename: Option<&RenameOptions>,
) -> Result<Sandbox, ToolError> {
    if access.writes_refused() {
        return Err(ToolError::failed(super::access::STORE_UNPROTECTED));
    }
    let mut base = access.sandbox();
    if let Some(view) = live {
        let paths = live_guard_paths(view).ok_or_else(|| ToolError::failed(REFUSED))?;
        base = guard_live(base, &paths).ok_or_else(|| ToolError::failed(REFUSED))?;
    }
    let own: Vec<&Grant> = admission
        .grants
        .iter()
        .filter(|grant| grant.key().owner() == KEY_OWNER && grant.key().kind() == KEY_DIR)
        .collect();
    if own.is_empty() {
        return Ok(base);
    }
    let mut moved = None;
    let mut minted = Vec::new();
    for &(path, side) in sides {
        let checked = match side {
            Side::Remove => base.check_remove(path).map_err(refuse)?,
            Side::MoveFrom | Side::MoveTo => {
                if moved.is_none() {
                    let paths = |wanted| {
                        sides
                            .iter()
                            .find(|(_, side)| *side == wanted)
                            .map(|(path, _)| *path)
                    };
                    let (Some(from), Some(to)) = (paths(Side::MoveFrom), paths(Side::MoveTo))
                    else {
                        return Err(ToolError::failed(REFUSED));
                    };
                    let default = RenameOptions::new();
                    let options = rename.unwrap_or(&default);
                    moved = Some(base.check_move(from, to, options).map_err(refuse)?);
                }
                let both = moved.as_ref().ok_or_else(|| ToolError::failed(REFUSED))?;
                if side == Side::MoveFrom {
                    both.source().clone()
                } else {
                    both.destination().clone()
                }
            }
        };
        if matches!(checked.standing(), Standing::Allowed) {
            continue;
        }
        if !matches!(checked.standing(), Standing::NeedsWrite | Standing::Outside) {
            // a standing added later is refused, never allowed (D161)
            return Err(ToolError::failed(REFUSED));
        }
        let own_side: Vec<&Grant> = own
            .iter()
            .copied()
            .filter(|grant| side != Side::Remove || grant.tool() != MOVE_TOOL)
            .collect();
        let dir = dir_components(checked.dir()).ok_or_else(|| ToolError::failed(CHANGED))?;
        let wide_ok = wide_cover_ok(&base, &checked);
        let usable = || {
            own_side
                .iter()
                .copied()
                .filter(|grant| !unbound_once(access, &base, grant, &checked))
                .filter(|grant| !side_unbound(side, grant, &checked))
        };
        let Some(found) = find_cover(&base, usable(), &dir, SubjectAction::Write, wide_ok) else {
            let wide_exists =
                find_cover(&base, usable(), &dir, SubjectAction::Write, true).is_some();
            return Err(ToolError::failed(if wide_exists {
                OWN_APPROVAL
            } else {
                CHANGED
            }));
        };
        if found.scope() != GrantScope::Once
            && live.is_some_and(|view| !view.is_live(found.id(), found.key()))
        {
            return Err(ToolError::failed(CHANGED));
        }
        minted.push(if found.scope() == GrantScope::Once {
            checked.grant_once()
        } else {
            checked
                .grant_dir()
                .ok_or_else(|| ToolError::failed(OWN_APPROVAL))?
        });
    }
    let mut sandbox = base;
    for grant in &minted {
        sandbox = sandbox
            .with_grant(grant)
            .map_err(|_| ToolError::failed(REFUSED))?;
    }
    Ok(sandbox)
}

#[cfg(test)]
mod paths_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// The `f6ad1b2` body of [`wide_grant_eligible`], copied token for token (0009 C1, D348, PS-H3). It differs
    /// in one place: it calls the sandbox's legacy rule, not `path_always_eligible`. It reads the frozen helpers
    /// only, never a predicate that C1 added. Delete it once 0.1.4 is published. Only the unix rows use it.
    #[cfg(unix)]
    fn legacy_wide_grant_eligible(sandbox: &Sandbox, dir: &Path) -> bool {
        let Some(comps) = components_of(dir) else {
            return false;
        };
        // The canonical home excuses the one entry it sits under, so `/home` linked to `/var/home` still works.
        let home = sandbox.home_path().and_then(|home| components_of(&home));
        sandbox.legacy_path_always_eligible(dir)
            && !never_always_for(&comps, home.as_deref())
            && !ancestor_of_never_always(&comps)
            && !under_windows_temp(&comps, home.as_deref())
            && key_round_trips(dir)
    }

    mod rows {
        use super::*;

        /// Every path of 1 to 3 components over `alphabet`, and one in `stride` of those with 4, as absolute
        /// paths, plus the root and the relative forms of the shorter ones.
        #[cfg(unix)]
        fn corpus(alphabet: &[Vec<String>], stride: usize) -> Vec<PathBuf> {
            let join = |picked: &[&Vec<String>]| -> String {
                picked
                    .iter()
                    .flat_map(|token| token.iter())
                    .map(String::as_str)
                    .collect::<Vec<_>>()
                    .join("/")
            };
            let mut paths = vec![PathBuf::from("/"), PathBuf::from("")];
            let mut index = 0_usize;
            let mut push = |picked: &[&Vec<String>], depth: usize| {
                let body = join(picked);
                paths.push(PathBuf::from(format!("/{body}")));
                if depth <= 2 {
                    paths.push(PathBuf::from(&body));
                }
            };
            for a in alphabet {
                push(&[a], 1);
                for b in alphabet {
                    push(&[a, b], 2);
                    for c in alphabet {
                        push(&[a, b, c], 3);
                        for d in alphabet {
                            index += 1;
                            if index.is_multiple_of(stride) {
                                push(&[a, b, c, d], 4);
                            }
                        }
                    }
                }
            }
            paths
        }

        #[cfg(unix)]
        fn token(parts: &[&str]) -> Vec<String> {
            parts.iter().map(|p| (*p).to_owned()).collect()
        }

        #[cfg(unix)]
        fn comps_of_dir(dir: &Path) -> Vec<String> {
            components_of(dir).unwrap()
        }

        /// WR02: each variant is returned for its case, with the home known and unknown.
        #[cfg(unix)]
        #[test]
        fn wr02_each_refusal_is_returned_for_its_case() {
            let tmp = crate::fs_tools::fixture::eligible_tmp();
            let root = CanonicalDir::new(tmp.path()).unwrap();
            let home_dir = root.path().join("home").join("u");
            std::fs::create_dir_all(&home_dir).unwrap();
            let prot = root.path().join("prot");
            let known = Sandbox::builder(root.clone())
                .protect(&prot)
                .home(&home_dir)
                .build()
                .unwrap();
            let unknown = known.without_home();
            let home = CanonicalDir::new(&home_dir).unwrap().path().to_path_buf();
            let refusal = |sandbox: &Sandbox, dir: &Path| wide_grant_refusal(sandbox, dir);
            assert_eq!(refusal(&known, Path::new("/")), Some(WideRefusal::Root));
            assert_eq!(refusal(&known, &home), Some(WideRefusal::Home));
            assert_eq!(
                refusal(&known, home.parent().unwrap()),
                Some(WideRefusal::AboveHome)
            );
            assert_eq!(
                refusal(&known, &home.join("bin")),
                Some(WideRefusal::HomeBin)
            );
            assert_eq!(
                refusal(&unknown, Path::new("/srv/p")),
                Some(WideRefusal::UnknownHome)
            );
            assert_eq!(
                refusal(&known, &prot.join("x")),
                Some(WideRefusal::Protected)
            );
            assert_eq!(
                refusal(&known, &root.path().join("a\u{202E}b")),
                Some(WideRefusal::UnusualName)
            );
            assert_eq!(
                refusal(&known, Path::new("rel/dir")),
                Some(WideRefusal::NotCanonical)
            );
            assert_eq!(
                refusal(&known, &root.path().join("..").join("x")),
                Some(WideRefusal::NotCanonical)
            );
            assert_eq!(
                refusal(&known, Path::new("/mnt/data/proj")),
                Some(WideRefusal::SystemOrTemp {
                    folder: PathBuf::from("/mnt")
                })
            );
            assert_eq!(
                refusal(&known, Path::new("/tmp/x")),
                Some(WideRefusal::SystemOrTemp {
                    folder: PathBuf::from("/tmp")
                })
            );
            assert_eq!(
                refusal(&known, Path::new("/private")),
                Some(WideRefusal::AboveSystem)
            );
            // an eligible folder has no refusal
            assert_eq!(refusal(&known, &root.path().join("proj")), None);
            // a path too long for a key is `UnusualName`, never `Network` (SD-L8)
            let long = PathBuf::from(format!("/srv/{}", "a".repeat(2_000)));
            assert_eq!(refusal(&known, &long), Some(WideRefusal::UnusualName));
            assert!(!wide_grant_eligible(&known, &long));
            // every refusal has a path-free sentence
            for why in [
                WideRefusal::Root,
                WideRefusal::Home,
                WideRefusal::AboveHome,
                WideRefusal::UnknownHome,
                WideRefusal::HomeBin,
                WideRefusal::AboveSystem,
                WideRefusal::Protected,
                WideRefusal::UnusualName,
                WideRefusal::Network,
                WideRefusal::NotCanonical,
                WideRefusal::SystemOrTemp {
                    folder: PathBuf::from("/mnt"),
                },
            ] {
                let text = why.describe();
                assert!(!text.is_empty() && !text.contains('/'), "{text}");
            }
        }

        /// WR03 (Windows only): the Windows cases of the mapping (D354, SD-L8).
        #[cfg(windows)]
        #[test]
        fn wr03_the_windows_refusals() {
            let tmp = crate::fs_tools::fixture::eligible_tmp();
            let root = CanonicalDir::new(tmp.path()).unwrap();
            let home_dir = root.path().join("home").join("u");
            std::fs::create_dir_all(&home_dir).unwrap();
            let sandbox = Sandbox::builder(root.clone())
                .no_protected_dirs()
                .home(&home_dir)
                .build()
                .unwrap();
            assert!(matches!(
                wide_grant_refusal(&sandbox, Path::new(r"C:\Windows\x")),
                Some(WideRefusal::SystemOrTemp { .. })
            ));
            let home = components_of(&sandbox.home_path().unwrap()).unwrap();
            let roots = windows_temp_roots(Some(&home));
            let under = PathBuf::from(format!(r"{}\x", roots.last().unwrap().join(r"\")));
            assert!(matches!(
                wide_grant_refusal(&sandbox, &under),
                Some(WideRefusal::SystemOrTemp { .. })
            ));
            let above = PathBuf::from(format!(r"{}\AppData\Local", home.join(r"\")));
            assert_eq!(
                wide_grant_refusal(&sandbox, &above),
                Some(WideRefusal::AboveSystem)
            );
            let appdata = PathBuf::from(format!(r"{}\AppData", home.join(r"\")));
            assert_eq!(
                wide_grant_refusal(&sandbox, &appdata),
                Some(WideRefusal::AboveSystem)
            );
            assert_eq!(
                wide_grant_refusal(&sandbox, Path::new(r"\\srv\share")),
                Some(WideRefusal::Network)
            );
            let long = PathBuf::from(format!(r"C:\{}", "a".repeat(2_000)));
            assert_eq!(
                wide_grant_refusal(&sandbox, &long),
                Some(WideRefusal::UnusualName)
            );
        }

        /// WR05 (CI fix): a network path is told by its text, before the never-always list is read, so the list is
        /// unchanged for every other path (`/etc`, `/var/log`, `\\?\C:\x` stay what they were).
        #[test]
        fn wr05_a_network_path_is_told_by_its_text() {
            assert!(unc_text(r"\\srv\share"));
            assert!(unc_text(r"\\?\UNC\srv\share\x"));
            assert!(!unc_text(r"\\?\C:\x"));
            assert!(!unc_text(r"C:\x"));
            assert!(!unc_text("/etc"));
            assert!(!unc_text("/var/log"));
            assert_eq!(is_unc(Path::new(r"\\srv\share")), cfg!(windows));
            assert_eq!(p_not_network(Path::new("/etc")), None);
        }

        /// WR04: `always_eligible` and `path_always_eligible` still answer as the `f6ad1b2` rule does.
        #[cfg(unix)]
        #[test]
        fn wr04_the_public_lexical_rules_are_unchanged() {
            let tmp = crate::fs_tools::fixture::eligible_tmp();
            let root = CanonicalDir::new(tmp.path()).unwrap();
            let home_dir = root.path().join("home");
            std::fs::create_dir_all(home_dir.join("bin")).unwrap();
            std::fs::create_dir_all(root.path().join("proj")).unwrap();
            let sandbox = Sandbox::builder(root.clone())
                .no_protected_dirs()
                .home(&home_dir)
                .build()
                .unwrap();
            for sub in ["", "home", "home/bin", "proj"] {
                let dir = CanonicalDir::new(root.path().join(sub)).unwrap();
                assert_eq!(
                    sandbox.always_eligible(&dir),
                    sandbox.legacy_path_always_eligible(dir.path()),
                    "{sub}"
                );
                assert_eq!(
                    sandbox.path_always_eligible(dir.path()),
                    sandbox.legacy_path_always_eligible(dir.path()),
                    "{sub}"
                );
            }
            assert!(sandbox.always_eligible(&CanonicalDir::new(root.path().join("proj")).unwrap()));
            assert!(!sandbox.always_eligible(&CanonicalDir::new(&home_dir).unwrap()));
        }

        /// WR01 (D348, PS-H3): the refactored rule equals the `f6ad1b2` rule on a generated corpus, with the
        /// home unknown and known. The oracle is the copy above and in `fs_sandbox`, which share only the
        /// frozen helpers with the code under test.
        #[cfg(unix)]
        #[test]
        fn wr01_the_rule_equals_the_f6ad1b2_oracle_on_a_generated_corpus() {
            let tmp = tempfile::tempdir().unwrap();
            let root = CanonicalDir::new(tmp.path()).unwrap();
            let home_dir = root.path().join("home").join("u");
            std::fs::create_dir_all(&home_dir).unwrap();
            let prot_dir = root.path().join("prot");
            let known = Sandbox::builder(root.clone())
                .protect(&prot_dir)
                .home(&home_dir)
                .build()
                .unwrap();
            let unknown = known.without_home();
            let home = comps_of_dir(CanonicalDir::new(&home_dir).unwrap().path());
            let home_parent = home[..home.len() - 1].to_vec();
            let prot = comps_of_dir(&prot_dir);
            let alphabet: Vec<Vec<String>> = vec![
                home,
                home_parent,
                token(&["bin"]),
                token(&[".local", "bin"]),
                token(&["etc"]),
                token(&["ETC"]),
                token(&["private"]),
                token(&["private", "etc"]),
                token(&["mnt"]),
                token(&["tmp"]),
                token(&["var", "home", "u"]),
                prot,
                token(&["a\u{202E}b"]),
                vec!["n".repeat(300)],
                token(&[".."]),
                token(&["."]),
                token(&["srv"]),
                token(&["data"]),
            ];
            let paths = corpus(&alphabet, 11);
            assert!(paths.len() >= 1000, "{}", paths.len());
            for (name, sandbox) in [("known", &known), ("unknown", &unknown)] {
                let (mut yes, mut no) = (0_usize, 0_usize);
                for path in &paths {
                    let legacy = legacy_wide_grant_eligible(sandbox, path);
                    let shown = path.display();
                    assert_eq!(wide_grant_eligible(sandbox, path), legacy, "{name} {shown}");
                    assert_eq!(
                        wide_grant_refusal(sandbox, path).is_none(),
                        legacy,
                        "{name} {shown}"
                    );
                    assert_eq!(
                        sandbox.path_always_eligible(path),
                        sandbox.legacy_path_always_eligible(path),
                        "{name} {shown}"
                    );
                    if legacy {
                        yes += 1;
                    } else {
                        no += 1;
                    }
                }
                assert!(
                    yes > 0 && no > 0,
                    "{name}: {} paths, {yes} eligible, {no} refused",
                    paths.len()
                );
            }
        }

        fn seed(value: &str, action: SubjectAction, scope: GrantScope) -> Grant {
            Grant::seed(
                GrantKey::new(KEY_OWNER, KEY_DIR, value).unwrap(),
                action,
                scope,
                "x",
                crate::policy::SubjectKind::Path,
            )
        }

        #[test]
        fn k20_constants_are_valid_key_parts() {
            assert!(GrantKey::new(KEY_OWNER, KEY_DIR, "/srv/p").is_ok());
        }

        /// A21: a dir name that is not UTF-8 is percent-encoded losslessly and decoded again.
        #[cfg(unix)]
        #[test]
        fn a21_a_non_utf8_name_round_trips_through_a_key() {
            let raw: &[u8] = b"/srv/a\xFFb%c\n\x1b/d";
            let key = key_of_bytes(raw);
            assert_eq!(key.value(), "/srv/a%FFb%25c%0A%1B/d");
            let grant = seed(key.value(), SubjectAction::Write, GrantScope::Session);
            let (path, access) = entry_of(&grant).unwrap();
            assert_eq!(path.as_os_str().as_bytes(), raw);
            assert_eq!(access, Access::ReadWrite);
        }

        #[test]
        fn a21_a_plain_name_stays_readable_and_an_invisible_one_is_escaped() {
            assert_eq!(key_of_bytes("/srv/é日".as_bytes()).value(), "/srv/é日");
            let key = key_of_bytes("/srv/a\u{202e}b".as_bytes());
            assert_eq!(key.value(), "/srv/a%E2%80%AEb");
        }

        #[test]
        fn a21_dir_key_decodes_to_the_dir() {
            let tmp = tempfile::tempdir().unwrap();
            let dir = CanonicalDir::new(tmp.path()).unwrap();
            let key = dir_key(&dir);
            // the key spells the shown form, without a Windows `\\?\` prefix
            assert_eq!(
                decode_value(key.value()).unwrap(),
                std::path::Path::new(dir.display())
            );
        }

        #[test]
        fn a21_a_key_that_cannot_decode_gives_no_entry() {
            for value in ["%", "%G0/x", "%2", "rel/dir", "/a%00b", "%00"] {
                let grant = seed(value, SubjectAction::Read, GrantScope::Once);
                assert!(entry_of(&grant).is_none(), "{value}");
            }
            let other = Grant::seed(
                GrantKey::new("mcp", KEY_DIR, "/srv/p").unwrap(),
                SubjectAction::Read,
                GrantScope::Once,
                "x",
                crate::policy::SubjectKind::Path,
            );
            assert!(entry_of(&other).is_none());
            let run = seed("/srv/p", SubjectAction::Execute, GrantScope::Once);
            assert!(entry_of(&run).is_none());
        }

        /// A path too long for a key gets a key no grant can use.
        #[test]
        fn a21_a_path_too_long_for_a_key_is_unusable() {
            let long = format!("/{}", "a".repeat(2_000));
            let key = key_of_bytes(long.as_bytes());
            assert!(key.value().len() <= MAX_VALUE);
            assert!(key.value().ends_with("%00"));
            assert!(decode_value(key.value()).is_none());
        }

        #[test]
        fn k21_the_never_always_list() {
            let comps = |text: &str| components_of(Path::new(text)).unwrap();
            for text in [
                "/etc",
                "/etc/ssh",
                "/usr/local/x",
                "/var/lib",
                "/tmp",
                "/tmp/a/b",
                "/mnt/disk",
                "/media/u",
                "/run/media/u/stick",
                "/nix/store",
                "/snap/x",
                "/root/p",
                "/private/tmp/x",
                "/System/Library",
                "/Library/x",
                "/Applications/X.app",
                "/ETC/x",
                "/run/user/1000",
            ] {
                assert!(never_always(&comps(text)), "{text}");
            }
            for text in [
                "/home/u/p",
                "/running/x",
                "/srv2/x",
                "/opt2",
                "/data/tmp",
                "/home/etc",
            ] {
                assert!(!never_always(&comps(text)), "{text}");
            }
            // `/srv` and `/opt` themselves are on the list
            assert!(never_always(&comps("/srv/www")));
            assert!(never_always(&comps("/opt/x")));
        }

        #[test]
        fn k21_the_windows_list_applies_on_any_drive() {
            let comps = |parts: &[&str]| parts.iter().map(|p| (*p).to_owned()).collect::<Vec<_>>();
            assert!(never_always(&comps(&["C:", "Windows", "System32"])));
            assert!(never_always(&comps(&["d:", "PROGRAM FILES", "x"])));
            assert!(never_always(&comps(&["E:", "Program Files (x86)"])));
            assert!(never_always(&comps(&["C:", "ProgramData"])));
            assert!(!never_always(&comps(&["C:", "Users", "u", "p"])));
            assert!(!never_always(&comps(&["C:", "work", "Windows"])));
        }

        #[test]
        fn k27_under_any_matches_a_root_and_what_is_below_it_only() {
            let strings =
                |parts: &[&str]| parts.iter().map(|p| (*p).to_owned()).collect::<Vec<_>>();
            let roots = vec![strings(&["c:", "u", "temp"]), Vec::new()];
            assert!(under_any(&strings(&["c:", "u", "temp"]), &roots));
            assert!(under_any(&strings(&["c:", "u", "temp", "x", "y"]), &roots));
            assert!(!under_any(&strings(&["c:", "u", "temporary"]), &roots));
            assert!(!under_any(&strings(&["c:", "u"]), &roots));
            // an empty root names nothing, so it does not match everything
            assert!(!under_any(&strings(&["d:", "x"]), &roots));
        }

        #[test]
        fn k29_a_strict_ancestor_of_a_never_always_dir_never_carries_a_wide_grant() {
            let strings =
                |parts: &[&str]| parts.iter().map(|p| (*p).to_owned()).collect::<Vec<_>>();
            // `/private` sits above `/private/etc`; `/private/x` and the entries themselves are not ancestors
            assert!(ancestor_of_never_always(&strings(&["private"])));
            assert!(ancestor_of_never_always(&strings(&["Private"])));
            assert!(!ancestor_of_never_always(&strings(&["private", "x"])));
            assert!(!ancestor_of_never_always(&strings(&["private", "etc"])));
            assert!(!ancestor_of_never_always(&strings(&["srv"])));
            assert!(!ancestor_of_never_always(&strings(&["home", "u", "proj"])));
            // the roots of a temp folder: strictly above it only
            let roots = vec![strings(&["c:", "users", "u", "appdata", "local", "temp"])];
            assert!(above_any(
                &strings(&["c:", "users", "u", "appdata", "local"]),
                &roots
            ));
            assert!(above_any(
                &strings(&["c:", "users", "u", "appdata"]),
                &roots
            ));
            assert!(!above_any(
                &strings(&["c:", "users", "u", "appdata", "local", "temp"]),
                &roots
            ));
            assert!(!above_any(
                &strings(&["c:", "users", "u", "appdata", "local", "programs"]),
                &roots
            ));
            // a wide grant on `/private` is not eligible through the whole rule either
            let (_tmp, sandbox, _home) = homed();
            assert!(!wide_grant_eligible(&sandbox, Path::new("/private")));
        }

        /// A wide grant on a Windows ancestor of the temp folder is not offered, and a seed of one is refused; the
        /// sibling `Programs` folder stays eligible.
        #[cfg(windows)]
        #[test]
        fn k30_windows_ancestors_of_the_temp_folder_refuse_a_wide_grant() {
            let (_tmp, sandbox, home) = homed();
            for dir in ["AppData", "AppData/Local"] {
                let text = under(&home, dir);
                assert!(!wide_grant_eligible(&sandbox, Path::new(&text)), "{text}");
                for scope in [GrantScope::Turn, GrantScope::Session, GrantScope::Always] {
                    let seeded = seed(&text, SubjectAction::Read, scope);
                    assert!(!acceptable(&sandbox, &seeded), "{text} {scope:?}");
                }
            }
            let programs = under(&home, "AppData/Local/Programs/x");
            assert!(wide_grant_eligible(&sandbox, Path::new(&programs)));
        }

        /// The Windows temp folders (the user's and the process's) never carry a wide grant; a dir elsewhere under
        /// home still does.
        #[cfg(windows)]
        #[test]
        fn k28_windows_temp_folders_refuse_a_wide_grant() {
            let (_tmp, sandbox, home) = homed();
            let user_temp = under(&home, "AppData/Local/Temp");
            let process_temp = std::env::temp_dir();
            let real_temp = std::fs::canonicalize(&process_temp).unwrap();
            for temp in [
                std::path::PathBuf::from(&user_temp),
                process_temp,
                real_temp,
            ] {
                let temp = temp
                    .to_str()
                    .unwrap()
                    .trim_start_matches(r"\\?\")
                    .to_owned();
                assert!(!wide_grant_eligible(&sandbox, Path::new(&temp)), "{temp}");
                let below = under(&temp, "proj/sub");
                assert!(!wide_grant_eligible(&sandbox, Path::new(&below)), "{below}");
            }
            assert!(wide_grant_eligible(
                &sandbox,
                Path::new(&under(&home, "projects/p"))
            ));
            assert!(wide_grant_eligible(
                &sandbox,
                Path::new(&under(&home, "AppData/Local/Programs/p"))
            ));
        }

        /// A `CanonicalDir` holds a verbatim path on Windows; its wide grant must still round trip.
        #[cfg(windows)]
        #[test]
        fn k25_a_verbatim_path_round_trips_and_a_verbatim_unc_path_does_not() {
            assert!(key_round_trips(Path::new(r"\\?\C:\work\proj")));
            assert!(!key_round_trips(Path::new(r"\\?\UNC\server\share\x")));
        }

        /// A plain network path has no drive: a seeded wide grant on it is refused, and one on a drive path is not.
        #[cfg(windows)]
        #[test]
        fn k26_a_seeded_wide_grant_on_a_network_path_is_refused() {
            let (_tmp, sandbox, home) = homed();
            assert!(!key_round_trips(Path::new(r"\\server\share\x")));
            assert!(!wide_grant_eligible(
                &sandbox,
                Path::new(r"\\server\share\x")
            ));
            for scope in [GrantScope::Turn, GrantScope::Session, GrantScope::Always] {
                let unc = seed(r"\\server\share\x", SubjectAction::Read, scope);
                assert!(!acceptable(&sandbox, &unc), "{scope:?}");
                let drive = seed(&under(&home, "projects/p"), SubjectAction::Read, scope);
                assert!(acceptable(&sandbox, &drive), "{scope:?}");
            }
        }

        #[test]
        fn k21_a_path_with_a_dot_component_names_no_dir() {
            assert!(components_of(Path::new("/a/../b")).is_none());
            assert!(components_of(Path::new("/a/./b")).is_none());
            assert_eq!(
                components_of(Path::new("/a//b/")).unwrap(),
                ["a".to_owned(), "b".to_owned()]
            );
        }

        /// `rel` (`/` separated) below `base`, joined with the platform's separator.
        fn under(base: &str, rel: &str) -> String {
            let path = rel
                .split('/')
                .fold(std::path::PathBuf::from(base), |path, part| path.join(part));
            path.to_str().unwrap().to_owned()
        }

        /// A sandbox whose home is `<tmp>/home`, and that path as text.
        fn homed() -> (tempfile::TempDir, Sandbox, String) {
            let tmp = crate::fs_tools::fixture::eligible_tmp();
            let top = crate::fs_tools::fixture::canonical(tmp.path());
            let home = top.join("home");
            std::fs::create_dir(&home).unwrap();
            let sandbox = Sandbox::builder(CanonicalDir::new(&top).unwrap())
                .no_protected_dirs()
                .home(&home)
                .build()
                .unwrap();
            (tmp, sandbox, home.to_str().unwrap().to_owned())
        }

        #[test]
        fn k22_find_cover_rules() {
            let (_tmp, sandbox, base) = homed();
            let dir: Vec<String> = components_of(Path::new(&under(&base, "p/sub"))).unwrap();
            let wide = seed(&under(&base, "p"), SubjectAction::Read, GrantScope::Session);
            let once_here = seed(
                &under(&base, "p/sub"),
                SubjectAction::Read,
                GrantScope::Once,
            );
            let once_above = seed(&under(&base, "p"), SubjectAction::Read, GrantScope::Once);
            let home = seed(&base, SubjectAction::Read, GrantScope::Always);
            let root = seed("/", SubjectAction::Read, GrantScope::Always);
            let etc = seed("/etc", SubjectAction::Read, GrantScope::Always);
            let need = SubjectAction::Read;
            // a wide grant above covers; a Once one only its own dir
            assert!(find_cover(&sandbox, [&wide], &dir, need, true).is_some());
            assert!(find_cover(&sandbox, [&once_above], &dir, need, true).is_none());
            assert!(find_cover(&sandbox, [&once_here], &dir, need, true).is_some());
            // an ineligible grant never covers, whatever its scope
            for grant in [&home, &root, &etc] {
                assert!(find_cover(&sandbox, [grant], &dir, need, true).is_none());
            }
            // without wide_ok only a Once grant counts
            assert!(find_cover(&sandbox, [&wide], &dir, need, false).is_none());
            assert!(find_cover(&sandbox, [&wide, &once_here], &dir, need, false).is_some());
            // the widest scope wins
            let found = find_cover(&sandbox, [&once_here, &wide], &dir, need, true).unwrap();
            assert_eq!(found.scope(), GrantScope::Session);
            // the action must cover the need
            assert!(find_cover(&sandbox, [&wide], &dir, SubjectAction::Write, true).is_none());
            let write = seed(&under(&base, "p"), SubjectAction::Write, GrantScope::Turn);
            assert!(find_cover(&sandbox, [&write], &dir, need, true).is_some());
            // a sibling with the same prefix is not below
            let sibling = components_of(Path::new(&under(&base, "pq"))).unwrap();
            assert!(find_cover(&sandbox, [&wide], &sibling, need, true).is_none());
        }

        /// L6: a home that sits under a never-always name (`/home` linked to `/var/home`) excuses that one entry
        /// for the dirs below it, and nothing else.
        #[test]
        fn k24_the_home_exemption_skips_only_the_entry_home_sits_under() {
            let comps = |text: &str| components_of(Path::new(text)).unwrap();
            let refused = |dir: &str, home: Option<&str>| {
                let home = home.map(comps);
                never_always_for(&comps(dir), home.as_deref())
            };
            let silverblue = Some("/var/home/u");
            assert!(!refused("/var/home/u/proj", silverblue));
            assert!(refused("/var/log", silverblue));
            assert!(refused("/var/home/other/p", silverblue));
            assert!(refused("/etc/x", silverblue));
            assert!(refused("/var/home/u/proj", None));
            // a home under an always-refused root, or too shallow, excuses nothing
            assert!(refused("/tmp/u/x", Some("/tmp/u")));
            assert!(refused("/proc/x/y", Some("/proc/x")));
            assert!(refused("/etc/u/x", Some("/etc/u")));
            assert!(refused("/tmp/x", Some("/")));
            assert!(refused("/var/x", Some("/var")));
            assert!(!refused("/var/roothome/p", Some("/var/roothome")));
            assert!(refused("/var/lib/x", Some("/var/roothome")));
            assert!(refused("/var/srv/u/x", Some("/var/srv/u")));
            assert!(refused("/var/home/u/x", Some("/var/home/u/deep")));
            assert!(refused("/tmp/x", Some("/tmp")));
        }

        #[test]
        fn k23_wide_grant_eligible_refuses_the_dirs_of_a10() {
            let (_tmp, sandbox, home) = homed();
            let parent = Path::new(&home)
                .parent()
                .unwrap()
                .to_str()
                .unwrap()
                .to_owned();
            for text in [
                "/",
                &parent,
                &home,
                &under(&home, "bin"),
                "/etc/x",
                "/private/tmp/x",
                "/mnt/x",
                "/nix/x",
                "/proc/self",
                "/sys/kernel",
                "/dev/shm",
                "/run/user/1000",
                "/run/media/u",
                "/tmp",
                "relative/dir",
                "/a/../b",
            ] {
                assert!(!wide_grant_eligible(&sandbox, Path::new(text)), "{text}");
            }
            // a path too long for a key never carries a wide grant, even where the sandbox would allow it
            let long = under(&home, &format!("p/{}", "d".repeat(1100)));
            assert!(!wide_grant_eligible(&sandbox, Path::new(&long)));
            assert!(wide_grant_eligible(
                &sandbox,
                Path::new(&under(&home, "projects/p"))
            ));
        }
    }
}
