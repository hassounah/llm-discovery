//! Step 2 of the checks (D136, D160): the syntax of a path, for one platform flavour.
//!
//! [`Flavor::Unix`] and [`Flavor::Windows`] are pure parsers compiled on every OS. This file does no I/O.
//! Owner of the bodies: step 2.
//!
//! The order of the checks is fixed, so that a path with two faults always gets the same kind: a leading `~`,
//! then (unix) a `\`, then (Windows) a device, verbatim or UNC prefix, then any `..`, then the drive and root
//! forms, then the rules of each component, and last the 8.3 shape.

use super::error::{SandboxError, SandboxErrorKind};
use super::fold;
use super::shape;

/// Which platform's rules to apply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Flavor {
    Unix,
    Windows,
}

impl Flavor {
    /// The flavour of the platform this code runs on.
    pub(super) fn native() -> Self {
        if cfg!(windows) {
            Flavor::Windows
        } else {
            Flavor::Unix
        }
    }
}

/// A path split into components, with `.` and empty components dropped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Parsed {
    /// Whether the path is absolute (a root on unix; a drive and root on Windows, where the drive is the
    /// first component).
    pub(super) absolute: bool,
    pub(super) components: Vec<String>,
}

/// The Windows rule tokens that the `Colon`, `InvalidCharacter`, `ReservedName` and `TrailingDotOrSpace`
/// messages show.
const RULE_COLON: &str = "colon";
const RULE_INVALID: &str = "invalid character";
const RULE_RESERVED: &str = "reserved device name";
const RULE_TRAILING: &str = "trailing dot or space";

/// The characters a Windows file name may not hold, besides `:`.
const WINDOWS_INVALID: [char; 6] = ['<', '>', '"', '|', '?', '*'];

/// Parses `path` under the rules of `flavor`. The 8.3 short-name shape is refused on both flavours (D160).
///
/// The caller has already run the shape check ([`shape::check`]); this function does not repeat it.
pub(super) fn parse(path: &str, flavor: Flavor) -> Result<Parsed, SandboxError> {
    if path.starts_with('~') {
        return Err(SandboxError::input(SandboxErrorKind::Tilde, path));
    }
    parse_untilded(path, flavor)
}

/// [`parse`] without the leading-`~` refusal. A child name is one component joined to a held directory and is
/// never expanded, so `~$doc.docx` is an ordinary name there (D204).
fn parse_untilded(path: &str, flavor: Flavor) -> Result<Parsed, SandboxError> {
    match flavor {
        Flavor::Unix => parse_unix(path),
        Flavor::Windows => parse_windows(path),
    }
}

fn parse_unix(path: &str) -> Result<Parsed, SandboxError> {
    if path.contains('\\') {
        return Err(SandboxError::input(SandboxErrorKind::Backslash, path));
    }
    let components = split(path, &['/']);
    if components.contains(&"..") {
        return Err(SandboxError::input(SandboxErrorKind::ParentComponent, path));
    }
    for component in &components {
        check_short_name(component, path)?;
    }
    Ok(Parsed {
        absolute: path.starts_with('/'),
        components: components.into_iter().map(str::to_owned).collect(),
    })
}

fn parse_windows(path: &str) -> Result<Parsed, SandboxError> {
    let chars: Vec<char> = path.chars().take(4).collect();
    let sep = |i: usize| chars.get(i).is_some_and(|c| is_separator(*c));
    let at = |i: usize, want: char| chars.get(i) == Some(&want);
    // `\\?\`, `\\.\` (and with `/`), and the NT form `\??\`.
    let verbatim_or_device =
        sep(0) && sep(1) && (at(2, '?') || at(2, '.')) && (sep(3) || chars.len() == 3);
    let nt_form = sep(0) && at(1, '?') && at(2, '?') && (sep(3) || chars.len() == 3);
    if verbatim_or_device || nt_form {
        return Err(SandboxError::input(SandboxErrorKind::DevicePath, path));
    }
    if sep(0) && sep(1) {
        return Err(SandboxError::input(SandboxErrorKind::UncPath, path));
    }
    let components = split(path, &['/', '\\']);
    if components.contains(&"..") {
        return Err(SandboxError::input(SandboxErrorKind::ParentComponent, path));
    }
    let mut absolute = false;
    let has_drive = chars.first().is_some_and(char::is_ascii_alphabetic) && at(1, ':');
    if has_drive {
        // `C:` alone, or `C:x`, names the current dir of a drive: not a full path.
        if chars.len() == 2 || !sep(2) {
            return Err(SandboxError::input(SandboxErrorKind::DriveRelative, path));
        }
        absolute = true;
    } else if sep(0) {
        return Err(SandboxError::input(SandboxErrorKind::RootRelative, path));
    }
    let skip = usize::from(has_drive);
    for component in components.iter().skip(skip) {
        check_windows_name(component, path)?;
    }
    for component in components.iter().skip(skip) {
        check_short_name(component, path)?;
    }
    // The drive, if any, stays the first component, as `C:`.
    Ok(Parsed {
        absolute,
        components: components.into_iter().map(str::to_owned).collect(),
    })
}

fn is_separator(c: char) -> bool {
    c == '/' || c == '\\'
}

/// The non-empty parts of `path` between `separators`, with `.` dropped.
fn split<'a>(path: &'a str, separators: &[char]) -> Vec<&'a str> {
    path.split(separators)
        .filter(|c| !c.is_empty() && *c != ".")
        .collect()
}

/// The Windows file-name rules for one component, in this order: a colon, an invalid character, a reserved
/// device name, a trailing dot or space.
fn check_windows_name(component: &str, input: &str) -> Result<(), SandboxError> {
    if component.contains(':') {
        return Err(SandboxError::rule(
            SandboxErrorKind::Colon,
            input,
            RULE_COLON,
        ));
    }
    if component.contains(WINDOWS_INVALID) {
        return Err(SandboxError::rule(
            SandboxErrorKind::InvalidCharacter,
            input,
            RULE_INVALID,
        ));
    }
    if is_reserved(component) {
        return Err(SandboxError::rule(
            SandboxErrorKind::ReservedName,
            input,
            RULE_RESERVED,
        ));
    }
    if component.ends_with(['.', ' ']) {
        return Err(SandboxError::rule(
            SandboxErrorKind::TrailingDotOrSpace,
            input,
            RULE_TRAILING,
        ));
    }
    Ok(())
}

/// Whether the part of `component` before its first dot, minus trailing spaces, is a Windows device name:
/// `CON`, `PRN`, `AUX`, `NUL`, `CONIN$`, `CONOUT$`, `COM0` to `COM9`, `LPT0` to `LPT9`, and the superscript
/// forms `COM¹`, `COM²`, `COM³`, `LPT¹`, `LPT²`, `LPT³`.
fn is_reserved(component: &str) -> bool {
    let stem = component
        .split('.')
        .next()
        .unwrap_or("")
        .trim_end_matches(' ');
    let stem = fold::fold(stem);
    if matches!(
        stem.as_str(),
        "con" | "prn" | "aux" | "nul" | "conin$" | "conout$"
    ) {
        return true;
    }
    for prefix in ["com", "lpt"] {
        if let Some(rest) = stem.strip_prefix(prefix) {
            let mut chars = rest.chars();
            if let (Some(digit), None) = (chars.next(), chars.next()) {
                return digit.is_ascii_digit() || matches!(digit, '\u{b9}' | '\u{b2}' | '\u{b3}');
            }
        }
    }
    false
}

/// Refuses a component of the 8.3 alias shape (D160), on every platform, after the fold: 1 to 6 characters
/// that are not `.`, `~` or a space, then `~`, then 1 to 6 ASCII digits, then optionally `.` and 0 to 3
/// characters that are not `.`.
fn check_short_name(component: &str, input: &str) -> Result<(), SandboxError> {
    if is_short_name_shape(&fold::fold(component)) {
        return Err(SandboxError::input(SandboxErrorKind::ShortName, input));
    }
    Ok(())
}

/// The hand-written 8.3 matcher. `name` is already folded.
pub(super) fn is_short_name_shape(name: &str) -> bool {
    let (base, extension) = match name.split_once('.') {
        Some((base, extension)) => (base, Some(extension)),
        None => (name, None),
    };
    if let Some(extension) = extension
        && (extension.chars().count() > 3 || extension.contains('.'))
    {
        return false;
    }
    let Some(tilde) = base.rfind('~') else {
        return false;
    };
    let (stem, digits) = (&base[..tilde], &base[tilde + 1..]);
    let stem_len = stem.chars().count();
    (1..=6).contains(&stem_len)
        && !stem.contains(['~', ' '])
        && (1..=6).contains(&digits.len())
        && digits.bytes().all(|b| b.is_ascii_digit())
}

/// The single-component rule for the name of a `SandboxDir` child: the shape rules, then not empty, `.` or
/// `..`, no separator, and the syntax rules of the platform flavour.
///
/// A `.` or a name with a separator is `Alias` ("use the exact name as listed"); `..` is `ParentComponent`.
pub(super) fn check_child(name: &str) -> Result<(), SandboxError> {
    check_child_for(name, Flavor::native())
}

/// [`check_child`] under an explicit `flavor`.
///
/// The kind of a bad name follows the order of [`parse`]: `Backslash` (unix), then `Parent` and the Windows
/// kinds, then `ShortName`. A leading `~` is **accepted** (D204): a child is never expanded. A Windows name
/// with a `:` is `Colon`, never `DriveRelative`, because one name cannot be drive-relative. Only a name that
/// `parse` accepts but that is not exactly one component (it holds a `/`, or on Windows a `\`, or is rooted) is
/// `Alias`; a `.` is `Alias` too.
pub(super) fn check_child_for(name: &str, flavor: Flavor) -> Result<(), SandboxError> {
    shape::check(name)?;
    if name == ".." {
        return Err(SandboxError::input(SandboxErrorKind::ParentComponent, name));
    }
    if name == "." {
        return Err(SandboxError::input(SandboxErrorKind::Alias, name));
    }
    if flavor == Flavor::Windows && name.contains(':') {
        return Err(SandboxError::rule(
            SandboxErrorKind::Colon,
            name,
            RULE_COLON,
        ));
    }
    let parsed = parse_untilded(name, flavor)?;
    // `parse` drops `/` (and on Windows `\`) and empty parts, so a name that is not exactly one component, or
    // that is rooted, held a separator.
    if parsed.absolute || parsed.components.len() != 1 || parsed.components[0] != name {
        return Err(SandboxError::input(SandboxErrorKind::Alias, name));
    }
    Ok(())
}
