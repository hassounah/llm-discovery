//! Unit tests of step 2 of the checks, the syntax of a path under both flavours (`syntax.rs`), the fold
//! (`fold.rs`) and the single-component rule: H10 to H21, H66b and the fold cases.

use super::super::error::SandboxErrorKind as K;
use super::super::fold::{allow_side, fold};
use super::super::syntax::{Flavor, Parsed, check_child_for, is_short_name_shape, parse};

const UNIX: Flavor = Flavor::Unix;
const WINDOWS: Flavor = Flavor::Windows;

fn kind(path: &str, flavor: Flavor) -> Option<K> {
    parse(path, flavor).err().map(|e| e.kind())
}

fn ok(path: &str, flavor: Flavor) -> Parsed {
    parse(path, flavor).unwrap_or_else(|e| panic!("{path:?} under {flavor:?}: {e}"))
}

fn parts(path: &str, flavor: Flavor) -> Vec<String> {
    ok(path, flavor).components
}

/// Asserts that every input gets `want` under `flavor`.
fn all(flavor: Flavor, want: K, inputs: &[&str]) {
    for input in inputs {
        assert_eq!(
            kind(input, flavor),
            Some(want),
            "{input:?} under {flavor:?}"
        );
    }
}

#[test]
fn h10_tilde_only_at_the_start() {
    for flavor in [UNIX, WINDOWS] {
        all(flavor, K::Tilde, &["~/x", "~root/.ssh", "~", "~x"]);
        assert_eq!(parts("a/~", flavor), ["a", "~"]);
    }
}

#[test]
fn h11_dot_dot_is_refused_anywhere() {
    for flavor in [UNIX, WINDOWS] {
        all(
            flavor,
            K::ParentComponent,
            &["../x", "a/../b", "a/..", "/r/../etc", ".."],
        );
    }
    all(
        WINDOWS,
        K::ParentComponent,
        &["..\\x", "a\\..\\b", "C:\\a\\..\\b"],
    );
    // `...` is an ordinary name on unix.
    assert_eq!(parts("a/.../b", UNIX), ["a", "...", "b"]);
}

#[test]
fn h12_dot_and_empty_components_are_dropped() {
    for flavor in [UNIX, WINDOWS] {
        assert_eq!(parts("./a/./b", flavor), ["a", "b"]);
        assert_eq!(parts("a//b/", flavor), ["a", "b"]);
        assert!(!ok("a/b", flavor).absolute);
        assert!(parts(".", flavor).is_empty());
        assert!(parts("./", flavor).is_empty());
    }
    let root = ok("/", UNIX);
    assert!(root.absolute && root.components.is_empty());
    assert!(ok("/a/b", UNIX).absolute);
}

#[test]
fn h13_a_backslash_on_unix() {
    all(UNIX, K::Backslash, &["a\\b", "\\", "a\\", "\\x"]);
    // Under the Windows flavour it is a separator.
    assert_eq!(parts("a\\b", WINDOWS), ["a", "b"]);
}

#[test]
fn h14_drive_relative() {
    all(WINDOWS, K::DriveRelative, &["C:foo", "c:", "Z:x\\y"]);
    // On unix `C:foo` is an ordinary name.
    assert_eq!(parts("C:foo", UNIX), ["C:foo"]);
    // A full path with a drive keeps the drive as its first component.
    let full = ok("C:\\Users\\a", WINDOWS);
    assert!(full.absolute);
    assert_eq!(full.components, ["C:", "Users", "a"]);
    assert_eq!(parts("c:/x", WINDOWS), ["c:", "x"]);
    assert!(ok("C:\\", WINDOWS).absolute);
}

#[test]
fn h15_unc() {
    all(
        WINDOWS,
        K::UncPath,
        &["\\\\srv\\s\\x", "//srv/s/x", "\\/srv"],
    );
    // On unix the double slash is an empty component.
    let unc = ok("//srv/s/x", UNIX);
    assert!(unc.absolute);
    assert_eq!(unc.components, ["srv", "s", "x"]);
}

#[test]
fn h16_verbatim_and_device() {
    all(
        WINDOWS,
        K::DevicePath,
        &[
            "\\\\?\\C:\\x",
            "\\\\.\\C:\\x",
            "\\\\?\\UNC\\s\\x",
            "\\\\.\\pipe\\x",
            "\\??\\C:\\x",
            "//?/C:/x",
            "//./pipe/x",
            "\\\\?",
        ],
    );
}

#[test]
fn h17_alternate_data_streams_and_colons() {
    all(
        WINDOWS,
        K::Colon,
        &["a.txt:secret", ".env::$DATA", "a/b:c", "1:x"],
    );
    assert_eq!(parts("a.txt:secret", UNIX), ["a.txt:secret"]);
}

#[test]
fn h18_reserved_names() {
    all(
        WINDOWS,
        K::ReservedName,
        &[
            "CON",
            "nul.txt",
            "Com1.log",
            "COM\u{b9}",
            "CONIN$",
            "con .txt",
            "a/AUX/b",
            "lpt\u{b2}",
            "PRN",
            "COM0",
            "conout$",
            "LPT9.x.y",
            "C:\\dir\\NUL",
        ],
    );
    // Names that only start like one are fine.
    for fine in ["console", "com10", "COMA", "lpt", "auxiliary", "nulls.txt"] {
        assert!(parse(fine, WINDOWS).is_ok(), "{fine}");
    }
    // Plain on unix.
    for plain in ["CON", "nul.txt", "COM1", "a/AUX/b"] {
        assert!(parse(plain, UNIX).is_ok(), "{plain}");
    }
}

#[test]
fn h19_trailing_dot_or_space() {
    all(
        WINDOWS,
        K::TrailingDotOrSpace,
        &[".env.", "a ", "dir./x", "x...", "a/b /c"],
    );
    for plain in [".env.", "a ", "dir./x"] {
        assert!(parse(plain, UNIX).is_ok(), "{plain}");
    }
}

#[test]
fn h20_invalid_characters() {
    all(
        WINDOWS,
        K::InvalidCharacter,
        &["a<b", "a|b", "a?b", "a*b", "a\"b", "a>b"],
    );
    for plain in ["a<b", "a|b", "a?b", "a*b", "a\"b"] {
        assert!(parse(plain, UNIX).is_ok(), "{plain}");
    }
}

#[test]
fn h21_rooted_without_a_drive() {
    all(WINDOWS, K::RootRelative, &["\\x", "/x", "\\"]);
}

#[test]
fn the_windows_errors_carry_their_rule_token() {
    let rule = |path: &str| parse(path, WINDOWS).unwrap_err().to_string();
    assert!(rule("x/a:b").contains("(colon)"));
    assert!(rule("a*b").contains("(invalid character)"));
    assert!(rule("NUL").contains("(reserved device name)"));
    assert!(rule("a.").contains("(trailing dot or space)"));
}

#[test]
fn a_windows_name_with_two_faults_gets_the_first_rule() {
    // A colon before an invalid character; an invalid character before a reserved name.
    assert_eq!(kind("ab:<", WINDOWS), Some(K::Colon));
    assert_eq!(kind("con?", WINDOWS), Some(K::InvalidCharacter));
    assert_eq!(kind("con.", WINDOWS), Some(K::ReservedName));
}

#[test]
fn syntax_errors_echo_the_whole_input_escaped() {
    // No backslash in the input, so the escaped form is the same on every OS.
    let error = parse("~/a b\u{200b}c", UNIX).unwrap_err();
    assert!(
        error.to_string().starts_with("~/a b\\u{200B}c: refused"),
        "{error}"
    );
}

#[test]
fn h66b_short_name_shapes_on_every_flavour() {
    for flavor in [UNIX, WINDOWS] {
        all(
            flavor,
            K::ShortName,
            &[
                "SSH~1/config",
                "PROGRA~1",
                "a~12.txt",
                "CREDEN~1.JSO",
                "x/progra~1/y",
                "A~123456",
            ],
        );
        for fine in [
            "a~b",
            "a~",
            "x/~1x",
            "a~1234567",
            "abcdefg~1",
            "a~1.long",
            "a~1.b.c",
            "a b~1",
            "ab~c1",
        ] {
            assert_ne!(kind(fine, flavor), Some(K::ShortName), "{fine}");
        }
    }
}

#[test]
fn the_short_name_matcher_follows_the_documented_shape() {
    // 1 to 6 stem characters, `~`, 1 to 6 digits, an optional `.` and 0 to 3 characters.
    for yes in [
        "a~1",
        "abcdef~123456",
        "a~1.",
        "a~1.t",
        "a~1.txt",
        "é~1",
        "日本~2.ab",
    ] {
        assert!(is_short_name_shape(yes), "{yes}");
    }
    for no in [
        "",
        "~1",
        "a~",
        "a~b",
        "abcdefg~1",
        "a~1234567",
        "a~1.abcd",
        "a~1.a.b",
        "a b~1",
        "a~~1",
        "a~1x",
        "plain.txt",
    ] {
        assert!(!is_short_name_shape(no), "{no}");
    }
}

#[test]
fn a_short_name_is_matched_after_the_fold() {
    // Upper case, and a Kelvin sign that folds to `k`, still have the shape.
    assert_eq!(kind("CREDEN~1.JSO", UNIX), Some(K::ShortName));
    assert_eq!(kind("\u{212A}~1", UNIX), Some(K::ShortName));
}

#[test]
fn the_native_flavour_is_the_platform_of_the_build() {
    assert_eq!(Flavor::native(), if cfg!(windows) { WINDOWS } else { UNIX });
}

// The fold (`fold.rs`).

#[test]
fn fold_maps_the_documented_cases() {
    // K U+212A (Kelvin sign) folds to k; long s U+017F folds to s; NFD e-acute is NFC e-acute.
    assert_eq!(fold("\u{212A}EY"), "key");
    assert_eq!(fold("\u{17F}sh"), "ssh");
    assert_eq!(fold("cafe\u{301}"), "caf\u{e9}");
    assert_eq!(fold("CAF\u{c9}"), "caf\u{e9}");
    assert_eq!(fold("Makefile"), "makefile");
    assert_eq!(fold("Ma\u{212A}efile"), "makefile");
}

#[test]
fn fold_is_idempotent() {
    // `U+1E9E` (capital sharp s) is the case that upper-then-lower did not settle: it gave `ß`, and `ß` gave `ss`.
    for sample in [
        "Straße",
        "İstanbul",
        "ǅ",
        "A\u{30A}",
        "plain",
        "\u{1E9E}",
        ".\u{1E9E}h",
        "\u{1E9E}\u{1E9E}",
        "ΌΣΟΣ",
    ] {
        let once = fold(sample);
        assert_eq!(fold(&once), once, "{sample}");
    }
    assert_eq!(fold("\u{1E9E}"), "ss");
    assert_eq!(fold(".\u{1E9E}h"), ".ssh");
}

#[test]
fn the_allow_side_folds_on_macos_and_windows_only() {
    assert_eq!(allow_side(), cfg!(any(target_vendor = "apple", windows)));
}

// The single-component rule (`check_child`).

fn child(name: &str, flavor: Flavor) -> Option<K> {
    check_child_for(name, flavor).err().map(|e| e.kind())
}

#[test]
fn h65b_child_names() {
    for flavor in [UNIX, WINDOWS] {
        assert_eq!(child("", flavor), Some(K::Empty));
        assert_eq!(child("..", flavor), Some(K::ParentComponent));
        assert_eq!(child(".", flavor), Some(K::Alias));
        assert_eq!(child("a/b", flavor), Some(K::Alias));
        assert_eq!(child("a/", flavor), Some(K::Alias));
        assert_eq!(child("a\0", flavor), Some(K::ControlCharacter));
        assert_eq!(child("PROGRA~1", flavor), Some(K::ShortName));
        // a child is never expanded, so a leading "~" is an ordinary name there (D204)
        assert_eq!(child("~x", flavor), None);
        assert_eq!(child("~$doc.docx", flavor), None);
        assert_eq!(child("notes.txt", flavor), None);
        assert_eq!(child("a~b", flavor), None);
    }
    assert_eq!(child("/a", UNIX), Some(K::Alias));
    assert_eq!(child("/a", WINDOWS), Some(K::RootRelative));
    assert_eq!(child("a\\b", UNIX), Some(K::Backslash));
    assert_eq!(child("a\\b", WINDOWS), Some(K::Alias));
    // One name cannot be drive-relative, so any colon in a child is `Colon` (D204, H84).
    assert_eq!(child("C:", WINDOWS), Some(K::Colon));
    assert_eq!(child("x:y", WINDOWS), Some(K::Colon));
    assert_eq!(child("xy:z", WINDOWS), Some(K::Colon));
    // An empty extension still has the shape on unix; on Windows the trailing dot is refused first.
    assert_eq!(child("a~1.", UNIX), Some(K::ShortName));
    assert_eq!(child("a~1.", WINDOWS), Some(K::TrailingDotOrSpace));
    assert_eq!(child("nul", WINDOWS), Some(K::ReservedName));
    assert_eq!(child("C:", UNIX), None);
    assert_eq!(child("nul", UNIX), None);
}

mod rows {
    use super::*;

    /// H84 (D204): one name cannot be drive-relative, so a child with a colon is `Colon` on Windows, whether it
    /// is `x:y`, `C:` or a stream name. On unix a colon is an ordinary character.
    #[test]
    fn h84_a_child_with_a_colon_is_colon_not_drive_relative() {
        for name in ["x:y", "C:", "C:x", "xy:z", "a:b:c", "file.txt:stream"] {
            assert_eq!(child(name, WINDOWS), Some(K::Colon), "{name}");
            assert_eq!(child(name, UNIX), None, "{name}");
        }
        // The path form still says drive-relative: only a child is different.
        assert_eq!(kind("C:x", WINDOWS), Some(K::DriveRelative));
        assert_eq!(kind("x:y", WINDOWS), Some(K::DriveRelative));
    }
}
