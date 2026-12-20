//! Unit tests of the tool entry points wired to the resolvers: H39c (a denied input never reaches a resolver)
//! and the full H70 constructor-and-tool test (no error text names a part of the host that the input did not).

use std::fs;
use std::path::{MAIN_SEPARATOR_STR, Path, PathBuf};

use tempfile::TempDir;

use super::super::canonical::counter;
use super::super::{
    Access, AllowedEntry, CanonicalDir, DenyKind, Sandbox, SandboxError, SandboxErrorKind,
    WriteOptions,
};

const ROOT_MARK: &str = "ROOTMARK7f3a";
const HOME_MARK: &str = "HOMEMARK91c2";
const PROT_MARK: &str = "PROTMARKd04e";

/// A root, a home and a protected dir inside the root, each with a marker in its name.
struct Fx {
    _tmp: TempDir,
    base: PathBuf,
    root: CanonicalDir,
    home: PathBuf,
    protected: PathBuf,
}

impl Fx {
    fn new() -> Self {
        let tmp = tempfile::Builder::new()
            .prefix("fssbx-wire-")
            .tempdir()
            .unwrap();
        let base = fs::canonicalize(tmp.path()).unwrap();
        let root = base.join(ROOT_MARK);
        let home = base.join(HOME_MARK);
        let protected = root.join(PROT_MARK);
        fs::create_dir_all(&protected).unwrap();
        fs::create_dir(&home).unwrap();
        fs::write(protected.join("x"), b"x").unwrap();
        fs::write(root.join("ok.txt"), b"ok").unwrap();
        Self {
            root: CanonicalDir::new(&root).unwrap(),
            base,
            home,
            protected,
            _tmp: tmp,
        }
    }

    fn builder(&self, entry: &CanonicalDir, access: Access) -> super::super::SandboxBuilder {
        Sandbox::builder(entry.clone())
            .entry(AllowedEntry::new(entry.clone(), access))
            .home(&self.home)
            .protect(&self.protected)
    }

    fn sandbox(&self, access: Access) -> Sandbox {
        self.builder(&self.root, access).build().unwrap()
    }

    /// An absolute input below the root, in the plain form that a model gives.
    ///
    /// `rel` is joined as text: onto a verbatim `\\?\` path, `Path::join` resolves `..` and `.`.
    fn abs(&self, rel: &str) -> String {
        let base = plain(self.root.path());
        if rel.is_empty() {
            base
        } else {
            format!(
                "{base}{MAIN_SEPARATOR_STR}{}",
                rel.replace('/', MAIN_SEPARATOR_STR)
            )
        }
    }
}

/// `path` as text, without the Windows `\\?\` prefix.
fn plain(path: &Path) -> String {
    let text = path.to_str().unwrap();
    text.strip_prefix(r"\\?\").unwrap_or(text).to_owned()
}

/// The root of the file system that holds `path`.
fn fs_root(path: &Path) -> PathBuf {
    path.ancestors().last().unwrap().to_path_buf()
}

/// H39c: an input that the lexical half refuses leaves the resolver counter at 0 through every tool entry
/// point, and a positive control moves it. The entry is the root of the file system, so only the deny set and
/// the shape rules stand between the model and the disk.
#[test]
fn h39c_a_denied_input_never_reaches_a_resolver() {
    let fx = Fx::new();
    let top = CanonicalDir::new(fs_root(fx.root.path())).unwrap();
    let sandbox = fx
        .builder(&top, Access::ReadWrite)
        .build()
        .expect("a sandbox with the root as entry");
    let mut denied = vec![
        fx.abs(".env"),
        fx.abs(".ssh/id_rsa"),
        fx.abs(&format!("{PROT_MARK}/x")),
        fx.abs(PROT_MARK),
        String::new(),
        "a/../b".to_owned(),
        "~/x".to_owned(),
        "a\0b".to_owned(),
        "CREDEN~1.JSO".to_owned(),
    ];
    if cfg!(unix) {
        denied.push("/dev/null".to_owned());
    } else {
        // Windows has no system-dir deny rule (TRD 3.10), so the Windows cases are shape refusals: a device
        // name, a colon in a name and a trailing dot.
        denied.push(fx.abs("NUL"));
        denied.push(fx.abs("a:b"));
        denied.push(fx.abs("x."));
    }
    if cfg!(target_os = "linux") {
        denied.push("/proc/self/environ".to_owned());
    }
    // Names that a read allows and a write refuses: only the write must stay out of the resolver.
    counter::reset();
    for input in [fx.abs(".git/config"), fx.abs("Makefile")] {
        sandbox
            .write_file(&input, b"x", &WriteOptions::new().with_create_dirs(true))
            .unwrap_err();
        assert_eq!(counter::count(), 0, "write_file ran a resolver: {input:?}");
    }
    for input in &denied {
        sandbox.open_file(input).unwrap_err();
        assert_eq!(counter::count(), 0, "open_file ran a resolver: {input:?}");
        sandbox.open_dir(input).unwrap_err();
        assert_eq!(counter::count(), 0, "open_dir ran a resolver: {input:?}");
        sandbox
            .write_file(input, b"x", &WriteOptions::new().with_create_dirs(true))
            .unwrap_err();
        assert_eq!(counter::count(), 0, "write_file ran a resolver: {input:?}");
    }

    // Positive controls: an allowed input does reach each resolver.
    let ok = fx.abs("ok.txt");
    sandbox.open_file(&ok).unwrap();
    assert_eq!(counter::sites().first(), Some(&"resolve"));
    counter::reset();
    sandbox.open_dir(&fx.abs("")).unwrap();
    sandbox
        .write_file(&fx.abs("new.txt"), b"x", &WriteOptions::new())
        .unwrap();
    assert!(counter::count() >= 2, "{:?}", counter::sites());

    // Through a held dir: a refused name never reaches `open_child`, and a good one does.
    let dir = sandbox.open_dir(&fx.abs("")).unwrap();
    counter::reset();
    for name in [PROT_MARK, "..", "", "a/b", ".env", ".ssh"] {
        dir.open_file(name).unwrap_err();
        dir.open_dir(name).unwrap_err();
    }
    assert_eq!(counter::count(), 0, "a resolver ran for a denied child");
    dir.open_file("ok.txt").unwrap();
    assert_eq!(counter::sites(), ["open_child"]);
}

/// A write through a held dir uses the write op: the name is checked for a write, so an auto-run name that a
/// read allows is refused when the dir is opened for a write path (the step 6 forward note).
#[test]
fn a_write_to_an_auto_run_name_is_denied_but_a_read_of_it_is_not() {
    let fx = Fx::new();
    fs::write(fx.root.path().join("Makefile"), b"all:").unwrap();
    let sandbox = fx.sandbox(Access::ReadWrite);
    counter::reset();
    let error = sandbox
        .write_file(&fx.abs("Makefile"), b"x", &WriteOptions::new())
        .unwrap_err();
    assert_eq!(error.kind(), SandboxErrorKind::Denied(DenyKind::AutoRun));
    assert_eq!(counter::count(), 0);
    sandbox.open_file(&fx.abs("Makefile")).unwrap();
}

/// Every text in `errors` (each with the input that the call was given, if it echoes one) holds no marker
/// once the echoed input is taken out.
fn assert_no_host_leak(errors: &[(&str, Option<String>, SandboxError)]) {
    for (what, input, error) in errors {
        let text = error.to_string();
        let rest = match input {
            Some(input) => {
                let echoed = super::super::display::escape_capped(input);
                text.replacen(&echoed, "", 1)
            }
            None => text.clone(),
        };
        for marker in [ROOT_MARK, HOME_MARK, PROT_MARK] {
            assert!(
                !rest.contains(marker),
                "{what}: {text:?} names {marker} outside the echoed input"
            );
        }
    }
}

/// H70 (PS-H1): one test drives every constructor and every tool entry point, with inputs that carry the
/// markers, and no text names a marker that the input did not bring.
#[test]
fn h70_no_error_names_the_host_through_any_constructor_or_tool() {
    let fx = Fx::new();
    fs::write(fx.root.path().join("file"), b"x").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&fx.home, fx.root.path().join("link")).unwrap();
    let sandbox = fx.sandbox(Access::Read);
    let writer = fx.sandbox(Access::ReadWrite);
    let mut errors: Vec<(&str, Option<String>, SandboxError)> = Vec::new();
    let mut add = |what: &'static str, input: Option<String>, error: SandboxError| {
        errors.push((what, input, error));
    };

    // Tool side: policy and fd steps, each with a path that holds the root marker.
    let inputs = [
        ("missing", fx.abs("missing/deeper")),
        ("denied", fx.abs(".env")),
        ("protected", fx.abs(&format!("{PROT_MARK}/x"))),
        ("not a dir", fx.abs("file/below")),
        ("outside", plain(&fx.base.join(HOME_MARK).join("f"))),
        ("parent", fx.abs("a/../../b")),
    ];
    for (what, input) in &inputs {
        add(
            what,
            Some(input.clone()),
            sandbox.check(input, Access::Read).err().unwrap_or_else(|| {
                // An outside path is a standing, not an error: use the tool error instead.
                sandbox.open_file(input).unwrap_err()
            }),
        );
        add(
            "open_file",
            Some(input.clone()),
            sandbox.open_file(input).unwrap_err(),
        );
        add(
            "open_dir",
            Some(input.clone()),
            sandbox.open_dir(input).unwrap_err(),
        );
        add(
            "write (read-only entry)",
            Some(input.clone()),
            sandbox
                .write_file(input, b"x", &WriteOptions::new())
                .unwrap_err(),
        );
        add(
            "write",
            Some(input.clone()),
            writer
                .write_file(input, b"x", &WriteOptions::new())
                .unwrap_err(),
        );
    }
    #[cfg(unix)]
    {
        let input = fx.abs("link/f");
        add(
            "link",
            Some(input.clone()),
            sandbox.open_file(&input).unwrap_err(),
        );
        add(
            "link write",
            Some(input.clone()),
            writer
                .write_file(&input, b"x", &WriteOptions::new())
                .unwrap_err(),
        );
    }

    // `SandboxDir`: children of a held dir.
    let dir = sandbox.open_dir(&fx.abs("")).unwrap();
    for name in ["missing", ".env", "..", "a/b", PROT_MARK, "file/x"] {
        add(
            "dir.open_file",
            Some(name.to_owned()),
            dir.open_file(name).unwrap_err(),
        );
        add(
            "dir.open_dir",
            Some(name.to_owned()),
            dir.open_dir(name).unwrap_err(),
        );
    }
    add(
        "dir.open_dir on a file",
        Some("file".to_owned()),
        dir.open_dir("file").unwrap_err(),
    );

    // Constructors: no input is echoed for the construction kinds.
    let bare = Sandbox::builder(fx.root.clone()).build();
    add("build: no protection", None, bare.unwrap_err());
    let relative = Sandbox::builder(fx.root.clone())
        .protect(format!("relative/{PROT_MARK}"))
        .build();
    add("protect: relative", None, relative.unwrap_err());
    let missing_home = Sandbox::builder(fx.root.clone())
        .protect(&fx.protected)
        .home(fx.base.join(HOME_MARK).join("missing"))
        .build();
    add(
        "home: missing",
        Some(plain(&fx.base.join(HOME_MARK).join("missing"))),
        missing_home.unwrap_err(),
    );
    let missing = fx.base.join(ROOT_MARK).join("missing");
    add(
        "CanonicalDir::new: missing",
        Some(plain(&missing)),
        CanonicalDir::new(&missing).unwrap_err(),
    );
    add(
        "for_dir: missing",
        Some(plain(&missing)),
        Sandbox::for_dir(&missing, Access::Read).unwrap_err(),
    );
    let ssh = fx.home.join(".ssh");
    fs::create_dir(&ssh).unwrap();
    let ssh_dir = CanonicalDir::new(&ssh).unwrap();
    add(
        "with_entry: deny dir",
        Some(ssh_dir.as_str().to_owned()),
        sandbox
            .with_entry(AllowedEntry::new(ssh_dir, Access::Read))
            .unwrap_err(),
    );
    add(
        "CanonicalDir::new: a file",
        Some(plain(&fx.root.path().join("file"))),
        CanonicalDir::new(fx.root.path().join("file")).unwrap_err(),
    );
    assert!(errors.len() > 40, "{} errors driven", errors.len());
    assert_no_host_leak(&errors);

    // The kinds that were driven include each family, so the test cannot pass by refusing everything alike.
    let kinds: Vec<SandboxErrorKind> = errors.iter().map(|(_, _, e)| e.kind()).collect();
    for wanted in [
        SandboxErrorKind::NotFound,
        SandboxErrorKind::Denied(DenyKind::Secret),
        SandboxErrorKind::Denied(DenyKind::Protected),
        SandboxErrorKind::NotADirectory,
        SandboxErrorKind::ReadOnly,
        SandboxErrorKind::NotAllowed,
        SandboxErrorKind::ProtectionUnset,
        SandboxErrorKind::NotAbsolute,
    ] {
        assert!(kinds.contains(&wanted), "no row drove {wanted:?}");
    }
}
