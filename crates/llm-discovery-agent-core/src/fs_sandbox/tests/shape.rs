//! Unit tests of step 1 of the checks, the shape of a path (`shape.rs`): H01 to H08.

use super::super::error::SandboxErrorKind as K;
use super::super::shape::check;
use super::super::{MAX_COMPONENT_BYTES, MAX_COMPONENTS, MAX_PATH_BYTES};

fn kind(path: &str) -> Option<K> {
    check(path).err().map(|e| e.kind())
}

#[test]
fn h01_empty() {
    assert_eq!(kind(""), Some(K::Empty));
}

#[test]
fn h02_too_long() {
    assert_eq!(kind(&"a".repeat(MAX_PATH_BYTES + 1)), Some(K::TooLong));
    // A path of exactly the limit passes when its components are short enough.
    let name = "a".repeat(MAX_COMPONENT_BYTES);
    let at_limit = format!("/{}", vec![name.as_str(); 16].join("/"));
    assert_eq!(at_limit.len(), MAX_PATH_BYTES);
    assert_eq!(kind(&at_limit), None);
}

#[test]
fn h03_nul_is_a_control_character_and_is_not_echoed() {
    let error = check("a\0b").unwrap_err();
    assert_eq!(error.kind(), K::ControlCharacter);
    assert!(
        error.to_string().starts_with("the path: refused"),
        "{error}"
    );
    assert!(!error.to_string().contains('\0'));
}

#[test]
fn h04_cc() {
    for input in ["a\nb", "\u{7f}x", "\u{1b}[2Jx", "a\tb", "a\rb"] {
        assert_eq!(kind(input), Some(K::ControlCharacter), "{input:?}");
    }
}

#[test]
fn h05_cf_bidi() {
    for input in ["\u{202E}txt.exe", "a\u{2066}b"] {
        assert_eq!(kind(input), Some(K::ControlCharacter), "{input:?}");
    }
}

#[test]
fn h06_zero_width() {
    for input in ["\u{200B}.env", ".e\u{200D}nv", "\u{FEFF}a"] {
        assert_eq!(kind(input), Some(K::ControlCharacter), "{input:?}");
    }
}

#[test]
fn h07_line_separators_and_invisibles() {
    for input in ["a\u{2028}b", "a\u{2029}b", "proj\u{3164}/x", "a\u{FE0F}"] {
        assert_eq!(kind(input), Some(K::ControlCharacter), "{input:?}");
    }
}

#[test]
fn h08_component_and_count_limits() {
    assert_eq!(
        kind(&"a".repeat(MAX_COMPONENT_BYTES + 1)),
        Some(K::ComponentTooLong)
    );
    assert_eq!(kind(&"a".repeat(MAX_COMPONENT_BYTES)), None);
    // The limit is in bytes: 128 two-byte characters are 256 bytes.
    assert_eq!(kind(&"é".repeat(128)), Some(K::ComponentTooLong));
    let many = vec!["a"; MAX_COMPONENTS + 1].join("/");
    assert_eq!(kind(&many), Some(K::TooManyComponents));
    let exact = vec!["a"; MAX_COMPONENTS].join("/");
    assert_eq!(kind(&exact), None);
    // Empty parts and a leading separator do not count.
    assert_eq!(kind(&format!("/{}//", exact)), None);
}

#[test]
fn a_component_split_by_a_backslash_is_measured_per_part() {
    let long = "a".repeat(MAX_COMPONENT_BYTES + 1);
    assert_eq!(kind(&format!("x\\{long}")), Some(K::ComponentTooLong));
}

#[test]
fn ordinary_text_passes() {
    for input in [
        "a",
        "/",
        ".",
        "src/main.rs",
        "naïve/日本語.txt",
        "C:\\x",
        "a b/c",
    ] {
        assert_eq!(kind(input), None, "{input:?}");
    }
}

#[test]
fn the_text_of_a_shape_error_never_echoes_the_input() {
    for input in ["", "a\nb", "\u{202E}x"] {
        let text = check(input).unwrap_err().to_string();
        assert!(text.starts_with("the path: refused"), "{text}");
    }
}
