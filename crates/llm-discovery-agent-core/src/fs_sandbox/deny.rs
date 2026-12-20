//! Step 6 of the checks (D140, D157): the fixed deny set.
//!
//! Pure rules over components. They run on the raw anchored form before any syscall, on the canonical form, and
//! on the real path after an open. A call passes the **whole** component list (the entry's own components, then
//! the path below it), so a rule sees `.git` or `.ssh` even when it is part of the entry. This file does no
//! I/O.
//!
//! Every component is folded here (`fold::fold`) before it is compared, on every platform, so a rule written in
//! lower case also catches `.ENV`, `Ma\u{212A}efile` and NFD spellings. The names in [`RULES`] are already
//! folded, and a unit test keeps them so.
//!
//! The rules are data: a [`Rule`] has a kind, a scope (reads and writes, or writes only) and a matcher.
//! `Protected` dirs are the one part that is not a constant: they belong to a sandbox, so the caller passes them
//! as a [`ProtectedSet`].

use super::error::{DenyKind, Op};
use super::fold::fold;

/// Which operations a rule applies to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Scope {
    /// Reads and writes.
    ReadAndWrite,
    /// Writes only (`Write` and `CreateFolder`).
    WriteOnly,
}

/// How a rule matches the last component.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Pat {
    /// The whole name.
    Exact(&'static str),
    /// A name that starts with this text (`prefix*`).
    Prefix(&'static str),
    /// A name that ends with this text (`*suffix`).
    Suffix(&'static str),
    /// A name that starts and ends with these texts, with something in between (`.*_history`).
    Between(&'static str, &'static str),
    /// An OpenSSH key name: `id_` + `[a-z0-9_]+`, then optionally `.pub`, then optionally a backup suffix
    /// (`.bak`, `.old`, `.orig` or `~`).
    SshKey,
}

/// How a rule matches a component list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Matcher {
    /// The first components of an absolute path (`/proc`).
    #[cfg_attr(windows, allow(dead_code, reason = "the root rules are unix paths"))]
    Root(&'static str),
    /// Any one component.
    Any(&'static str),
    /// Consecutive components anywhere (`.config`, `gh`).
    Seq(&'static [&'static str]),
    /// The last component, except for the names in the exclusion list.
    Final {
        pat: Pat,
        except: &'static [&'static str],
    },
}

/// One row of the deny table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Rule {
    pub(super) kind: DenyKind,
    pub(super) scope: Scope,
    pub(super) matcher: Matcher,
}

#[cfg_attr(windows, allow(dead_code, reason = "the root rules are unix paths"))]
const fn system_root(name: &'static str) -> Rule {
    Rule {
        kind: DenyKind::SystemDir,
        scope: Scope::ReadAndWrite,
        matcher: Matcher::Root(name),
    }
}

const fn secret(matcher: Matcher) -> Rule {
    Rule {
        kind: DenyKind::Secret,
        scope: Scope::ReadAndWrite,
        matcher,
    }
}

const fn secret_any(name: &'static str) -> Rule {
    secret(Matcher::Any(name))
}

const fn secret_seq(parts: &'static [&'static str]) -> Rule {
    secret(Matcher::Seq(parts))
}

const fn secret_final(pat: Pat, except: &'static [&'static str]) -> Rule {
    secret(Matcher::Final { pat, except })
}

const fn secret_exact(name: &'static str) -> Rule {
    secret_final(Pat::Exact(name), &[])
}

const fn auto_run(matcher: Matcher) -> Rule {
    Rule {
        kind: DenyKind::AutoRun,
        scope: Scope::WriteOnly,
        matcher,
    }
}

const fn auto_any(name: &'static str) -> Rule {
    auto_run(Matcher::Any(name))
}

const fn auto_seq(parts: &'static [&'static str]) -> Rule {
    auto_run(Matcher::Seq(parts))
}

const fn auto_exact(name: &'static str) -> Rule {
    auto_run(Matcher::Final {
        pat: Pat::Exact(name),
        except: &[],
    })
}

/// The names of `.env` that are templates, not secrets (OD-2).
const ENV_TEMPLATES: &[&str] = &[".env.example", ".env.sample", ".env.template", ".env.dist"];
/// The extensions after `credentials.` that are source or docs, not secrets (OD-2).
const CREDENTIALS_SOURCE: &[&str] = &[
    "credentials.rs",
    "credentials.py",
    "credentials.ts",
    "credentials.js",
    "credentials.go",
    "credentials.md",
];

/// The whole fixed deny table (TRD section 3.10), in folded names.
pub(super) const RULES: &[Rule] = &[
    // SystemDir: kernel, device and automount roots. Windows has none (step 2 of the checks covers devices).
    #[cfg(any(target_os = "linux", target_os = "android"))]
    system_root("proc"),
    #[cfg(any(target_os = "linux", target_os = "android"))]
    system_root("sys"),
    #[cfg(any(target_os = "linux", target_os = "android"))]
    system_root("dev"),
    #[cfg(any(target_os = "linux", target_os = "android"))]
    system_root("run"),
    #[cfg(any(target_os = "linux", target_os = "android"))]
    system_root("net"),
    #[cfg(any(target_os = "linux", target_os = "android"))]
    system_root("misc"),
    #[cfg(any(target_os = "linux", target_os = "android"))]
    system_root("afs"),
    #[cfg(target_vendor = "apple")]
    system_root("dev"),
    #[cfg(target_vendor = "apple")]
    system_root("net"),
    #[cfg(target_vendor = "apple")]
    system_root("network"),
    #[cfg(all(
        unix,
        not(any(target_os = "linux", target_os = "android", target_vendor = "apple"))
    ))]
    system_root("dev"),
    #[cfg(all(
        unix,
        not(any(target_os = "linux", target_os = "android", target_vendor = "apple"))
    ))]
    system_root("proc"),
    #[cfg(all(
        unix,
        not(any(target_os = "linux", target_os = "android", target_vendor = "apple"))
    ))]
    system_root("net"),
    // Secret, any component.
    secret_any(".ssh"),
    secret_any(".gnupg"),
    secret_any(".aws"),
    secret_any(".kube"),
    secret_any(".docker"),
    secret_any(".password-store"),
    secret_any(".azure"),
    secret_any(".mozilla"),
    // Secret, consecutive components.
    secret_seq(&[".config", "gh"]),
    secret_seq(&[".config", "hub"]),
    secret_seq(&[".config", "gcloud"]),
    secret_seq(&[".config", "op"]),
    secret_seq(&[".config", "rclone"]),
    secret_seq(&[".config", "sops"]),
    secret_seq(&[".config", "google-chrome"]),
    secret_seq(&[".config", "chromium"]),
    secret_seq(&[".local", "share", "keyrings"]),
    secret_seq(&["library", "keychains"]),
    secret_seq(&["library", "cookies"]),
    secret_seq(&["appdata", "roaming", "microsoft", "credentials"]),
    secret_seq(&["appdata", "local", "microsoft", "credentials"]),
    secret_seq(&[".m2", "settings.xml"]),
    secret_seq(&[".gradle", "gradle.properties"]),
    // Secret, last component.
    secret_exact(".env"),
    secret_final(Pat::Prefix(".env."), ENV_TEMPLATES),
    secret_final(Pat::Suffix(".pem"), &[]),
    secret_final(Pat::Suffix(".key"), &[]),
    secret_final(Pat::Suffix(".kdbx"), &[]),
    secret_final(Pat::Suffix(".p12"), &[]),
    secret_final(Pat::Suffix(".pfx"), &[]),
    secret_final(Pat::Suffix(".ppk"), &[]),
    secret_final(Pat::Suffix(".jks"), &[]),
    secret_final(Pat::Suffix(".keystore"), &[]),
    secret_final(Pat::Suffix(".ovpn"), &[]),
    secret_final(Pat::Suffix(".gpg"), &[]),
    secret_final(Pat::Suffix(".asc"), &[]),
    secret_exact("model.env"),
    secret_exact("credentials"),
    secret_final(Pat::Prefix("credentials."), CREDENTIALS_SOURCE),
    secret_final(Pat::SshKey, &[]),
    secret_exact(".netrc"),
    secret_exact("_netrc"),
    secret_exact(".git-credentials"),
    secret_exact(".pypirc"),
    secret_exact(".npmrc"),
    secret_exact(".vault-token"),
    secret_exact(".s3cfg"),
    secret_exact(".boto"),
    secret_exact(".pgpass"),
    secret_exact(".my.cnf"),
    secret_final(Pat::Between(".", "_history"), &[]),
    secret_exact(".lesshst"),
    // AutoRun, any component: dirs whose contents run on their own.
    auto_any(".git"),
    auto_any(".direnv"),
    auto_any(".vscode"),
    auto_any(".idea"),
    auto_any(".cargo"),
    auto_any(".husky"),
    auto_any(".githooks"),
    auto_any(".devcontainer"),
    auto_any(".vim"),
    auto_any(".ipython"),
    // AutoRun, consecutive components.
    auto_seq(&[".config", "autostart"]),
    auto_seq(&[".config", "git"]),
    auto_seq(&[".config", "fish"]),
    auto_seq(&[".config", "systemd"]),
    auto_seq(&[".config", "nvim"]),
    auto_seq(&[".config", "mise"]),
    auto_seq(&[".config", "environment.d"]),
    auto_seq(&["library", "launchagents"]),
    auto_seq(&[
        "appdata",
        "roaming",
        "microsoft",
        "windows",
        "start menu",
        "programs",
        "startup",
    ]),
    // AutoRun, last component.
    auto_exact(".envrc"),
    auto_exact("build.rs"),
    auto_run(Matcher::Final {
        pat: Pat::Suffix("makefile"),
        except: &[],
    }),
    auto_run(Matcher::Final {
        pat: Pat::Suffix(".desktop"),
        except: &[],
    }),
    auto_exact("rust-toolchain"),
    auto_exact("rust-toolchain.toml"),
    auto_exact(".pre-commit-config.yaml"),
    auto_run(Matcher::Final {
        pat: Pat::Suffix(".pth"),
        except: &[],
    }),
    auto_exact("sitecustomize.py"),
    auto_exact("usercustomize.py"),
    auto_exact(".gitconfig"),
    auto_exact(".yarnrc"),
    auto_exact(".yarnrc.yml"),
    auto_exact(".pnpmfile.cjs"),
    auto_exact("mise.toml"),
    auto_exact(".mise.toml"),
    auto_exact(".pam_environment"),
    auto_exact(".xprofile"),
    auto_exact(".xinitrc"),
    auto_exact(".xsession"),
    auto_exact(".xsessionrc"),
    // Shell rc files.
    auto_exact(".bashrc"),
    auto_exact(".bash_profile"),
    auto_exact(".bash_login"),
    auto_exact(".bash_logout"),
    auto_exact(".profile"),
    auto_exact(".zshrc"),
    auto_exact(".zshenv"),
    auto_exact(".zprofile"),
    auto_exact(".zlogin"),
    auto_exact(".zlogout"),
    auto_exact(".cshrc"),
    auto_exact(".tcshrc"),
    auto_exact(".kshrc"),
    auto_exact(".mkshrc"),
    // Tool rc files.
    auto_exact(".vimrc"),
    auto_exact(".exrc"),
    auto_exact(".tmux.conf"),
    auto_exact(".pdbrc"),
    auto_exact(".gdbinit"),
    auto_exact(".lldbinit"),
    auto_exact(".irbrc"),
    auto_exact(".pryrc"),
    auto_exact(".rprofile"),
    auto_exact(".psqlrc"),
];

impl Pat {
    pub(super) fn matches(self, name: &str) -> bool {
        match self {
            Pat::Exact(want) => name == want,
            Pat::Prefix(prefix) => name.starts_with(prefix),
            Pat::Suffix(suffix) => name.ends_with(suffix),
            Pat::Between(prefix, suffix) => {
                name.len() > prefix.len() + suffix.len()
                    && name.starts_with(prefix)
                    && name.ends_with(suffix)
            }
            Pat::SshKey => is_ssh_key_name(name),
        }
    }
}

/// Whether `name` is an OpenSSH key file: `id_` + `[a-z0-9_]+`, then optionally `.pub`, then optionally a
/// backup suffix (`.bak`, `.old`, `.orig`, `~`). `name` is folded, so the letters are lower case.
fn is_ssh_key_name(name: &str) -> bool {
    let Some(mut rest) = name.strip_prefix("id_") else {
        return false;
    };
    for backup in [".bak", ".old", ".orig", "~"] {
        if let Some(stripped) = rest.strip_suffix(backup) {
            rest = stripped;
            break;
        }
    }
    rest = rest.strip_suffix(".pub").unwrap_or(rest);
    !rest.is_empty()
        && rest
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

impl Matcher {
    /// Whether this matcher is about a directory (a prefix, or a name or sequence anywhere on the path), as
    /// opposed to the last component, which names a file.
    fn is_dir_rule(self) -> bool {
        !matches!(self, Matcher::Final { .. })
    }

    fn matches(self, folded: &[String]) -> bool {
        match self {
            Matcher::Root(name) => folded.first().is_some_and(|c| c == name),
            Matcher::Any(name) => folded.iter().any(|c| c == name),
            Matcher::Seq(parts) => folded.windows(parts.len()).any(|window| {
                window
                    .iter()
                    .zip(parts.iter())
                    .all(|(have, want)| have == want)
            }),
            Matcher::Final { pat, except } => folded
                .last()
                .is_some_and(|last| pat.matches(last) && !except.contains(&last.as_str())),
        }
    }
}

/// The protected dirs of one sandbox, as folded component lists (lexical and canonical forms alike). The
/// sandbox builds it once and shares it as an `Arc`; it builds a fresh one per call only while a protected
/// dir does not exist yet, because its canonical form is then recomputed (D154).
///
/// Post-SF seam amendment (additive): `evaluate(full, op, &ProtectedSet)` and `evaluate_dir(full,
/// &ProtectedSet)` take the set, so protected dirs are a deny rule like the constant ones.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct ProtectedSet {
    forms: Vec<Vec<String>>,
}

impl ProtectedSet {
    /// A set from the component lists of each form. The components are folded here.
    pub(super) fn new<I, S>(forms: I) -> Self
    where
        I: IntoIterator,
        I::Item: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        Self {
            forms: forms
                .into_iter()
                .map(|form| form.into_iter().map(|c| deny_fold(c.as_ref())).collect())
                .collect(),
        }
    }

    /// Whether `folded` is a protected dir or lies under one.
    pub(super) fn hit(&self, folded: &[String]) -> bool {
        self.forms
            .iter()
            .any(|form| !form.is_empty() && folded.starts_with(form))
    }

    /// Whether the set holds no form.
    #[cfg(test)]
    pub(super) fn is_empty(&self) -> bool {
        self.forms.is_empty()
    }
}

/// The deny-side form of one name: the fold, without trailing dots and spaces. Windows file systems, and
/// vfat and SMB mounts under Linux and macOS, drop them, so `.env.` and `.ssh ` can reach the real `.env` and
/// `.ssh`. They are legal names on unix, so this is only on the deny side; the syntax step does not refuse them
/// there (S-M1).
fn deny_fold(name: &str) -> String {
    let folded = fold(name);
    folded.trim_end_matches(['.', ' ']).to_owned()
}

fn folded(full: &[&str]) -> Vec<String> {
    full.iter().map(|c| deny_fold(c)).collect()
}

/// The deny rule that `full` hits for `op`, if any. `full` is the whole anchored component list: the entry's
/// own components, then the path below it. Components are folded here. When two rules hit, `SystemDir` wins
/// over `Protected`, `Protected` over `Secret`, and `Secret` over `AutoRun` (which applies to writes only).
pub(super) fn evaluate(full: &[&str], op: Op, protected: &ProtectedSet) -> Option<DenyKind> {
    let folded = folded(full);
    hit_in(&folded, op.is_write(), protected, true)
}

/// The deny rule that the directory `full` hits, if any: only the rules about directories (system roots,
/// protected dirs, secret dirs). It decides whether a dir may be an entry (`with_entry`, `build`).
pub(super) fn evaluate_dir(full: &[&str], protected: &ProtectedSet) -> Option<DenyKind> {
    let folded = folded(full);
    for kind in [DenyKind::SystemDir, DenyKind::Protected, DenyKind::Secret] {
        if kind == DenyKind::Protected {
            if protected.hit(&folded) {
                return Some(kind);
            }
            continue;
        }
        if RULES
            .iter()
            .any(|r| r.kind == kind && r.matcher.is_dir_rule() && r.matcher.matches(&folded))
        {
            return Some(kind);
        }
    }
    None
}

fn hit_in(
    folded: &[String],
    write: bool,
    protected: &ProtectedSet,
    files: bool,
) -> Option<DenyKind> {
    let applies = |rule: &Rule| match rule.scope {
        Scope::ReadAndWrite => true,
        Scope::WriteOnly => write,
    };
    let rule_hit = |kind: DenyKind| {
        RULES.iter().any(|r| {
            r.kind == kind
                && applies(r)
                && (files || r.matcher.is_dir_rule())
                && r.matcher.matches(folded)
        })
    };
    if rule_hit(DenyKind::SystemDir) {
        return Some(DenyKind::SystemDir);
    }
    if protected.hit(folded) {
        return Some(DenyKind::Protected);
    }
    if rule_hit(DenyKind::Secret) {
        return Some(DenyKind::Secret);
    }
    if rule_hit(DenyKind::AutoRun) {
        return Some(DenyKind::AutoRun);
    }
    None
}

/// Whether no dir at `full` may ever be offered as "always" (S-H5): the dir is in or under a system, secret or
/// auto-run dir rule. Protected dirs are the sandbox's own check. Components are folded here.
pub(super) fn is_dir_never_eligible(full: &[&str]) -> bool {
    let folded = folded(full);
    RULES.iter().any(|r| {
        matches!(
            r.kind,
            DenyKind::SystemDir | DenyKind::Secret | DenyKind::AutoRun
        ) && r.matcher.is_dir_rule()
            && r.matcher.matches(&folded)
    })
}
