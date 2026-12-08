use std::fs;

use super::*;

/// A clipboard that works or says why not.
struct Fake {
    fail: bool,
    got: Vec<String>,
}

impl Fake {
    fn working() -> Self {
        Self {
            fail: false,
            got: Vec::new(),
        }
    }

    fn broken() -> Self {
        Self {
            fail: true,
            got: Vec::new(),
        }
    }
}

impl Clipboard for Fake {
    fn set_text(&mut self, text: &str) -> Result<(), String> {
        if self.fail {
            return Err("no display".to_owned());
        }
        self.got.push(text.to_owned());
        Ok(())
    }
}

/// A terminal that cannot be written to.
struct Closed;

impl Write for Closed {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(io::Error::from(io::ErrorKind::BrokenPipe))
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn base64_matches_the_rfc_4648_vectors() {
    for (plain, coded) in [
        ("", ""),
        ("f", "Zg=="),
        ("fo", "Zm8="),
        ("foo", "Zm9v"),
        ("foob", "Zm9vYg=="),
        ("fooba", "Zm9vYmE="),
        ("foobar", "Zm9vYmFy"),
    ] {
        assert_eq!(base64(plain.as_bytes()), coded, "{plain:?}");
    }
    // Every byte value, so the alphabet's ends are covered.
    let all: Vec<u8> = (0..=255).collect();
    assert_eq!(base64(&all).len(), 344);
    assert_eq!(base64(&[0xfb, 0xff]), "+/8=");
}

#[test]
fn the_osc52_sequence_is_framing_around_base64_and_nothing_else() {
    // Text that tries to end the sequence early and start another one.
    let hostile = "a\x07b\x1b]52;c;ZXZpbA==\x07c\x1b\\d\u{9c}\u{9d}";
    let seq = osc52(hostile).unwrap();
    assert!(seq.starts_with(b"\x1b]52;c;"));
    assert_eq!(seq.last(), Some(&0x07));
    let payload = &seq[b"\x1b]52;c;".len()..seq.len() - 1];
    assert!(
        payload
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=')),
        "{payload:?}"
    );
    // The only ESC and the only BEL in the whole sequence are the framing.
    assert_eq!(seq.iter().filter(|b| **b == 0x1b).count(), 1);
    assert_eq!(seq.iter().filter(|b| **b == 0x07).count(), 1);
    assert!(
        !seq.iter().any(|b| *b == 0x9c || *b == 0x9d || *b == 0x9b),
        "no C1 controls"
    );
}

#[test]
fn osc52_refuses_text_that_is_too_long() {
    assert!(osc52(&"x".repeat(OSC52_MAX_BYTES)).is_some());
    assert!(osc52(&"x".repeat(OSC52_MAX_BYTES + 1)).is_none());
}

#[test]
fn the_clipboard_comes_first_and_stops_the_chain() {
    let mut clipboard = Fake::working();
    let mut terminal = Vec::new();
    let (how, toast) = copy("{}", "llama3", "2 B", &mut clipboard, &mut terminal, None);
    assert_eq!(how, Copied::Clipboard);
    assert_eq!(toast.text, "Copied llama3 (2 B) to clipboard");
    assert!(!toast.sticky);
    assert_eq!(clipboard.got, ["{}"]);
    assert!(terminal.is_empty(), "nothing was written to the terminal");
}

#[test]
fn without_a_clipboard_osc52_is_written_to_the_terminal() {
    let mut terminal = Vec::new();
    let (how, toast) = copy(
        "{\"a\":1}",
        "x",
        "7 B",
        &mut Fake::broken(),
        &mut terminal,
        None,
    );
    assert_eq!(how, Copied::Osc52);
    assert_eq!(toast.text, "Sent via OSC 52 (terminal may ignore it)");
    assert!(!toast.sticky);
    assert_eq!(terminal, osc52("{\"a\":1}").unwrap());
}

#[test]
fn with_no_clipboard_and_no_terminal_the_file_is_written_and_the_toast_sticks() {
    let dir = tempfile::tempdir().unwrap();
    let cache = Cache::open(&dir.path().join("c")).unwrap();
    let (how, toast) = copy(
        "{\"a\":1}",
        "x",
        "7 B",
        &mut Fake::broken(),
        &mut Closed,
        Some(&cache),
    );
    let path = cache.dir().join(cache::COPIED);
    assert_eq!(how, Copied::File(path.clone()));
    assert_eq!(
        toast.text,
        format!("Clipboard unavailable; wrote {}", path.display())
    );
    assert!(toast.sticky);
    assert_eq!(fs::read_to_string(&path).unwrap(), "{\"a\":1}");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }
}

#[test]
fn text_too_long_for_osc52_goes_to_the_file() {
    let dir = tempfile::tempdir().unwrap();
    let cache = Cache::open(&dir.path().join("c")).unwrap();
    let big = "y".repeat(OSC52_MAX_BYTES + 1);
    let mut terminal = Vec::new();
    let (how, _) = copy(
        &big,
        "x",
        "75 KB",
        &mut Fake::broken(),
        &mut terminal,
        Some(&cache),
    );
    assert!(matches!(how, Copied::File(_)), "{how:?}");
    assert!(terminal.is_empty(), "no partial sequence was written");
}

#[test]
fn a_failed_chain_says_so_and_sticks() {
    let (how, toast) = copy("{}", "x", "2 B", &mut Fake::broken(), &mut Closed, None);
    assert!(matches!(how, Copied::Failed(_)));
    assert!(toast.sticky);
    assert!(
        toast.text.starts_with("Clipboard unavailable;"),
        "{}",
        toast.text
    );
}

#[cfg(unix)]
#[test]
fn the_file_fallback_replaces_a_symlink_and_never_writes_through_it() {
    let dir = tempfile::tempdir().unwrap();
    let cache = Cache::open(&dir.path().join("c")).unwrap();
    let victim = dir.path().join("victim");
    fs::write(&victim, b"keep").unwrap();
    std::os::unix::fs::symlink(&victim, cache.dir().join(cache::COPIED)).unwrap();
    let (how, _) = copy(
        "{}",
        "x",
        "2 B",
        &mut Fake::broken(),
        &mut Closed,
        Some(&cache),
    );
    assert!(matches!(how, Copied::File(_)));
    assert_eq!(fs::read(&victim).unwrap(), b"keep");
    assert_eq!(fs::read(cache.dir().join(cache::COPIED)).unwrap(), b"{}");
}
