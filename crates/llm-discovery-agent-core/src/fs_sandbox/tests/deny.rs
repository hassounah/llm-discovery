//! Unit tests of the fixed deny set (`deny.rs`): H31, H31b, H32 to H37, H39b (the pure part), H69, H69b, and the
//! structure of the rule table.

use std::collections::HashSet;
use std::sync::Arc;

use super::super::deny::{
    DenyHits, KindSet, Matcher, Pat, ProtectedSet, RULES, Scope, evaluate, evaluate_dir, hits,
    is_dir_never_eligible, longest_seq, scan_depth, under_system_volumes,
};
use super::super::error::{DenyKind, Op, SandboxErrorKind};
use super::super::fold::fold;
use super::super::permit::Rest;

fn parts(path: &str) -> Vec<&str> {
    path.split('/').filter(|c| !c.is_empty()).collect()
}

/// The rule that a read of `path` hits.
fn read(path: &str) -> Option<DenyKind> {
    evaluate(&parts(path), Op::Read, &ProtectedSet::default())
}

/// The rule that a write of `path` hits.
fn write(path: &str) -> Option<DenyKind> {
    evaluate(&parts(path), Op::Write, &ProtectedSet::default())
}

fn secret(path: &str) {
    assert_eq!(read(path), Some(DenyKind::Secret), "read {path:?}");
    assert_eq!(write(path), Some(DenyKind::Secret), "write {path:?}");
}

fn allowed(path: &str) {
    assert_eq!(read(path), None, "read {path:?}");
}

fn auto_run(path: &str) {
    assert_eq!(write(path), Some(DenyKind::AutoRun), "write {path:?}");
    assert_eq!(read(path), None, "read {path:?}");
}

/// S-M1: `/System/Volumes/Data/Users/<u>` is the data volume's second spelling of `/Users/<u>`: on macOS it is a
/// system dir for reads, writes and as an entry, and never an "always" dir. Other platforms have no such rule.
#[test]
fn s_m1_the_system_volumes_tree_is_a_system_dir_on_macos_only() {
    let folded: Vec<String> = ["System", "Volumes", "Data", "Users", "u"]
        .iter()
        .map(|c| fold(c))
        .collect();
    assert!(under_system_volumes(&folded));
    assert!(!under_system_volumes(&folded[1..]));
    assert!(!under_system_volumes(&folded[..1]));
    let path = "/System/Volumes/Data/Users/u/notes.txt";
    let dir = "/System/Volumes/Data/Users/u";
    if cfg!(target_vendor = "apple") {
        assert_eq!(read(path), Some(DenyKind::SystemDir));
        assert_eq!(write(path), Some(DenyKind::SystemDir));
        assert_eq!(
            evaluate_dir(&parts(dir), &ProtectedSet::default()),
            Some(DenyKind::SystemDir)
        );
        assert!(is_dir_never_eligible(&parts(dir)));
        // Any case, as the file system folds it.
        assert_eq!(read("/system/VOLUMES/data/x"), Some(DenyKind::SystemDir));
    } else {
        allowed(path);
        assert!(!is_dir_never_eligible(&parts(dir)));
    }
}

#[test]
fn h31_the_env_family_is_secret() {
    for path in [
        ".env",
        ".ENV",
        ".Env.Local",
        "sub/.env.production",
        "/home/u/p/.env",
    ] {
        secret(path);
    }
}

#[test]
fn h31b_the_env_templates_are_not_secret() {
    for path in [
        ".env.example",
        ".ENV.Sample",
        ".env.template",
        ".env.dist",
        "sub/.env.example",
    ] {
        allowed(path);
        assert_eq!(write(path), None, "write {path:?}");
    }
    // The carve-out is for those names only.
    secret(".env.example.local");
    secret(".env.examples");
}

#[test]
fn h32_ssh_keys_are_secret_and_other_id_names_are_not() {
    for path in [
        "id_rsa",
        "ID_ED25519",
        "k/id_rsa.pub",
        "id_rsa.bak",
        "id_rsa~",
        "id_ed25519.orig",
        "id_ecdsa.old",
        "id_rsa.pub.bak",
        "id_dsa_work",
    ] {
        secret(path);
    }
    for path in [
        "id_generator.rs",
        "id_",
        "id_.pub",
        "id",
        "idx_rsa",
        "id_rsa.txt",
        "id_r-sa",
    ] {
        allowed(path);
    }
}

#[test]
fn h33_key_files_are_secret_under_the_fold() {
    for path in [
        "key.pem",
        "x.KEY",
        "db.kdbx",
        "db.\u{212A}DBX",
        "a.ppk",
        "a.jks",
        "a.p12",
        "a.pfx",
        "a.keystore",
        "a.ovpn",
        "a.gpg",
        "a.asc",
        "model.env",
    ] {
        secret(path);
    }
}

#[test]
fn h34_secret_dirs_and_credentials_files_are_secret() {
    for path in [
        ".ssh/config",
        ".SSH/x",
        ".\u{17F}sh/x",
        ".gnupg/x",
        "credentials.json",
        "CREDENTIALS",
        ".aws/credentials",
        "/home/u/.kube/config",
        ".docker/config.json",
        ".password-store/x.gpg",
        ".azure/x",
        ".mozilla/firefox/x",
    ] {
        secret(path);
    }
}

#[test]
fn h34b_the_credentials_carve_outs_are_source_and_docs_only() {
    for path in [
        "credentials.rs",
        "src/Credentials.py",
        "credentials.md",
        "a/credentials.ts",
        "credentials.js",
        "credentials.go",
    ] {
        allowed(path);
    }
    for path in [
        "credentials.yaml",
        "credentials.toml",
        "credentials.rs.bak",
        "credentials.",
    ] {
        secret(path);
    }
}

#[test]
fn h35_the_git_dir_is_writable_never_and_readable() {
    auto_run(".git/config");
    auto_run(".GIT/hooks/x");
    auto_run("proj/.git/hooks/pre-commit");
    allowed(".git/config");
    allowed(".gitignore");
    assert_eq!(write(".gitignore"), None);
}

#[test]
fn h35b_an_entry_path_that_holds_a_deny_name_is_denied_for_the_whole_list() {
    // The full list is the entry's own components, then the path below it (S-H1).
    assert_eq!(write("tmp/.git/sub/x"), Some(DenyKind::AutoRun));
    assert_eq!(read("tmp/.git/sub/x"), None);
}

#[test]
fn h36_auto_run_names_are_write_denied_and_readable() {
    for path in [
        "Makefile",
        "GNUmakefile",
        "BUILD.RS",
        ".envrc",
        ".vscode/t.json",
        ".cargo/config.toml",
        "a.desktop",
        ".config/autostart/x",
        ".bashrc",
        "rust-toolchain.toml",
        "rust-toolchain",
        "x.pth",
        ".zshrc",
        ".profile",
        ".vimrc",
        ".tmux.conf",
        ".idea/x.xml",
        ".husky/pre-commit",
        ".githooks/x",
        ".direnv/x",
        ".vim/x",
        ".ipython/x",
        "sitecustomize.py",
        "usercustomize.py",
        ".pre-commit-config.yaml",
        ".yarnrc.yml",
        ".pnpmfile.cjs",
        "mise.toml",
        ".mise.toml",
        ".pam_environment",
        ".xsessionrc",
        ".psqlrc",
    ] {
        auto_run(path);
    }
}

#[test]
fn h37_the_fold_catches_kelvin_and_case_variants_of_auto_run_names() {
    for path in [
        "Ma\u{212A}efile",
        "build.rs",
        "BUILD.rs",
        "Build.RS",
        "GNUMa\u{212A}EFILE",
    ] {
        assert_eq!(write(path), Some(DenyKind::AutoRun), "{path:?}");
    }
    // The Kelvin sign folds to `k`, so `.\u{212A}it` is `.kit`, not `.git`.
    assert_eq!(write(".\u{212A}it/x"), None);
    // S-L1: a capital sharp s folds to `ss`, so `.\u{1E9E}h` is `.ssh`, and a name that is already folded is the same.
    secret(".\u{1E9E}h/id_x");
    secret(".\u{1E9E}H/config");
    secret(".ssh/config");
}

/// S-M2: one write sample (H36) for every new auto-run row and one read sample (H69) for every new secret row.
/// An auto-run name is denied for writes and readable; a secret is denied for both.
#[test]
fn s_m2_the_agent_editor_and_credential_names_are_denied() {
    for path in [
        ".claude/settings.json",
        ".claude/hooks/pre.sh",
        "p/.claude/settings.local.json",
        ".mcp.json",
        ".cursor/rules/x.mdc",
        ".zed/settings.json",
        ".helix/languages.toml",
        ".devcontainer.json",
        "x.code-workspace",
        "lefthook.yml",
        ".lefthook.yml",
        "lefthook-local.yml",
        ".overcommit.yml",
        ".nvim.lua",
        ".nvimrc",
        ".emacs",
        ".emacs.d/init.el",
        ".config/emacs/init.el",
        ".hgrc",
        ".screenrc",
        "Documents/PowerShell/profile.ps1",
        "Documents/WindowsPowerShell/profile.ps1",
        ".config/powershell/profile.ps1",
        ".local/bin/tool",
        "desktop.ini",
        "a.url",
        "a.LNK",
        "a.scf",
        "a.library-ms",
        "a.searchConnector-ms",
    ] {
        auto_run(path);
    }
    // The rest of `.claude/` is readable; only a write is denied (owner decision).
    allowed(".claude/projects/notes.md");
    allowed(".claude/settings.json");
    // A near name is not a hit.
    allowed("claude/settings.json");
    allowed("a.urls");
    allowed("lefthook.yaml.bak");

    for path in [
        ".claude/.credentials.json",
        ".codex/auth.json",
        ".config/github-copilot/hosts.json",
        ".huggingface/token",
        ".cache/huggingface/token",
        ".config/containers/auth.json",
        ".terraform.d/credentials.tfrc.json",
        "infra/terraform.tfstate",
        "infra/terraform.tfstate.backup",
        ".oci/config",
        ".config/doctl/config.yaml",
        ".composer/auth.json",
        "Library/Application Support/Google/Chrome/Default/Cookies",
        "Library/Application Support/Firefox/Profiles/x/logins.json",
        "Library/Application Support/BraveSoftware/x",
        "Library/Application Support/Microsoft Edge/x",
        "AppData/Local/Google/Chrome/User Data/Default/Login Data",
        "AppData/Local/Microsoft/Edge/User Data/x",
        "AppData/Local/BraveSoftware/Brave-Browser/User Data/x",
        "AppData/Roaming/Mozilla/Firefox/Profiles/x",
        ".config/BraveSoftware/x",
        ".config/microsoft-edge/Default/Cookies",
    ] {
        secret(path);
    }
    // Only the credential file is secret, not the rest of the folder.
    allowed(".codex/config.toml");
    allowed(".huggingface/other");
    allowed(".config/containers/registries.conf");
}

#[test]
fn h69_the_added_deny_names_are_denied() {
    secret(".config/gh/hosts.yml");
    secret(".bash_history");
    secret(".zsh_history");
    secret(".pgpass");
    secret(".netrc");
    secret("_netrc");
    secret(".npmrc");
    secret(".git-credentials");
    secret(".lesshst");
    secret(".m2/settings.xml");
    secret(".gradle/gradle.properties");
    secret("Library/Keychains/login.keychain-db");
    secret("AppData/Roaming/Microsoft/Credentials/x");
    secret(".local/share/keyrings/login.keyring");
    auto_run(".gitconfig");
    auto_run("Library/LaunchAgents/x.plist");
    auto_run("AppData/Roaming/Microsoft/Windows/Start Menu/Programs/Startup/x.bat");
    auto_run(".devcontainer/devcontainer.json");
    auto_run(".config/fish/conf.d/x.fish");
    auto_run(".config/git/config");
    auto_run(".config/systemd/user/x.service");
    auto_run(".config/nvim/init.lua");
    // A history file needs a name in front of `_history`.
    allowed("._history");
    allowed("my_history");
}

#[test]
fn h69b_auto_run_and_secret_dirs_are_never_eligible() {
    for dir in [
        "/home/u/p/.git",
        "/home/u/Library/LaunchAgents",
        "/home/u/.ssh",
        "/home/u/.config/gh",
        "/home/u/.config/gh/sub",
        "/home/u/.vscode",
    ] {
        assert!(is_dir_never_eligible(&parts(dir)), "{dir}");
    }
    for dir in [
        "/home/u/p",
        "/home/u/.config",
        "/home/u/.config/other",
        "/tmp/x",
    ] {
        assert!(!is_dir_never_eligible(&parts(dir)), "{dir}");
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
#[test]
fn h39b_h39_h40_linux_system_roots_are_denied_for_reads_and_writes() {
    for path in [
        "/proc/self/environ",
        "/PROC/self/environ",
        "/sys/kernel",
        "/dev/null",
        "/dev/tty",
        "/run/user/1000/x",
        "/net/x.invalid/y",
        "/misc/x",
        "/afs/x",
        "/NET/x",
    ] {
        assert_eq!(read(path), Some(DenyKind::SystemDir), "read {path}");
        assert_eq!(write(path), Some(DenyKind::SystemDir), "write {path}");
    }
    // Only the root counts: a dir named `proc` further down is fine.
    allowed("/home/u/proc/x");
    allowed("/home/u/dev/x");
}

#[cfg(target_vendor = "apple")]
#[test]
fn h39b_h40_macos_system_roots_are_denied_in_every_case() {
    for path in [
        "/net/x.invalid/y",
        "/NET/x",
        "/Network/x",
        "/network/X",
        "/dev/null",
        "/dev/tty",
    ] {
        assert_eq!(read(path), Some(DenyKind::SystemDir), "read {path}");
        assert_eq!(write(path), Some(DenyKind::SystemDir), "write {path}");
    }
    allowed("/home/u/dev/x");
}

#[cfg(windows)]
#[test]
fn windows_has_no_system_root_rules() {
    assert!(RULES.iter().all(|r| !matches!(r.matcher, Matcher::Root(_))));
}

#[test]
fn a_secret_wins_over_an_auto_run_and_a_system_dir_wins_over_both() {
    // `.ssh` is a secret dir and `.git` an auto-run dir: the secret is reported.
    assert_eq!(write(".ssh/.git/x"), Some(DenyKind::Secret));
    assert_eq!(write(".git/.ssh/x"), Some(DenyKind::Secret));
    #[cfg(unix)]
    assert_eq!(write("dev/.ssh/x"), Some(DenyKind::SystemDir));
}

#[test]
fn the_create_folder_op_is_a_write_and_open_and_list_are_reads() {
    let none = ProtectedSet::default();
    let parts = parts(".git/x");
    assert_eq!(
        evaluate(&parts, Op::CreateFolder, &none),
        Some(DenyKind::AutoRun)
    );
    assert_eq!(evaluate(&parts, Op::Write, &none), Some(DenyKind::AutoRun));
    for op in [Op::Read, Op::Open, Op::List] {
        assert_eq!(evaluate(&parts, op, &none), None, "{op:?}");
    }
}

#[test]
fn an_empty_list_hits_nothing() {
    assert_eq!(evaluate(&[], Op::Write, &ProtectedSet::default()), None);
    assert!(!is_dir_never_eligible(&[]));
}

#[test]
fn a_rule_that_names_a_file_does_not_hit_a_dir_above_it() {
    // The last component only: `.env` as a parent is not `Final`, but `.ssh` as a parent is `Any`.
    assert_eq!(read(".env/x"), None);
    assert_eq!(read("key.pem/x"), None);
    assert_eq!(read(".ssh/x"), Some(DenyKind::Secret));
}

#[test]
fn a_sequence_needs_its_components_next_to_each_other() {
    allowed(".config/other/gh");
    allowed(".config/x/gh/hosts.yml");
    secret(".config/gh");
    secret("a/.config/gh/b");
    allowed("gh/.config");
}

#[test]
fn protected_dirs_are_denied_for_reads_and_writes_and_by_prefix_only() {
    let set = ProtectedSet::new([vec!["home", "u", "cfg"], vec!["data", "app"]]);
    for path in [
        "home/u/cfg",
        "home/u/cfg/allowed-dirs.json",
        "HOME/U/CFG/x",
        "data/app/x/y",
    ] {
        assert_eq!(
            evaluate(&parts(path), Op::Read, &set),
            Some(DenyKind::Protected),
            "{path}"
        );
        assert_eq!(
            evaluate(&parts(path), Op::Write, &set),
            Some(DenyKind::Protected),
            "{path}"
        );
    }
    for path in ["home/u/cfgx/x", "home/u", "home/u/other/cfg", "data/apple"] {
        assert_eq!(evaluate(&parts(path), Op::Read, &set), None, "{path}");
    }
    assert!(!set.is_empty());
    assert!(ProtectedSet::default().is_empty());
}

#[test]
fn a_protected_dir_wins_over_a_secret_or_auto_run_hit_below_it() {
    let set = ProtectedSet::new([vec!["p", "app"]]);
    assert_eq!(
        evaluate(&parts("p/app/.ssh/x"), Op::Write, &set),
        Some(DenyKind::Protected)
    );
    assert_eq!(
        evaluate(&parts("p/app/.git/x"), Op::Write, &set),
        Some(DenyKind::Protected)
    );
}

#[test]
fn an_empty_protected_form_never_hits() {
    let set = ProtectedSet::new([Vec::<String>::new()]);
    assert_eq!(evaluate(&parts("a/b"), Op::Read, &set), None);
}

#[test]
fn evaluate_dir_covers_only_the_dir_rules() {
    let set = ProtectedSet::new([vec!["tmp", "cfg"]]);
    let dir = |path: &str| evaluate_dir(&parts(path), &set);
    assert_eq!(dir("home/u/.ssh"), Some(DenyKind::Secret));
    assert_eq!(dir("home/u/.config/gh/x"), Some(DenyKind::Secret));
    assert_eq!(dir("tmp/cfg"), Some(DenyKind::Protected));
    assert_eq!(dir("tmp/cfg/sub"), Some(DenyKind::Protected));
    #[cfg(unix)]
    assert_eq!(dir("dev/x"), Some(DenyKind::SystemDir));
    // An auto-run dir may be an entry (H35b), and so may a dir whose name looks like a secret file.
    assert_eq!(dir("tmp/.git/sub"), None);
    assert_eq!(dir("home/u/credentials"), None);
    assert_eq!(dir("home/u/x.pem"), None);
    assert_eq!(dir("home/u/proj"), None);
}

#[test]
fn the_table_has_no_two_identical_rules() {
    let mut seen = HashSet::new();
    for (index, rule) in RULES.iter().enumerate() {
        let key = format!("{rule:?}");
        assert!(seen.insert(key), "rule {index} repeats an earlier rule");
    }
    assert!(RULES.len() > 100);
}

#[test]
fn every_name_in_the_table_is_already_folded() {
    // The messages name the rule by its position, never by the name it holds.
    fn folded(name: &str, index: usize) {
        assert_eq!(fold(name), name, "a name of rule {index} is not folded");
    }
    for (index, rule) in RULES.iter().enumerate() {
        match rule.matcher {
            Matcher::Root(name) | Matcher::Any(name) => folded(name, index),
            Matcher::Seq(parts) => parts.iter().for_each(|p| folded(p, index)),
            Matcher::Final { pat, except } => {
                except.iter().for_each(|e| folded(e, index));
                match pat {
                    Pat::Exact(s) | Pat::Prefix(s) | Pat::Suffix(s) => folded(s, index),
                    Pat::Between(a, b) => {
                        folded(a, index);
                        folded(b, index);
                    }
                    Pat::SshKey => {}
                }
            }
        }
    }
}

#[test]
fn every_exception_is_matched_by_its_own_pattern() {
    // A carve-out that its own rule never matches is dead data.
    for (index, rule) in RULES.iter().enumerate() {
        if let Matcher::Final { pat, except } = rule.matcher {
            for (position, name) in except.iter().enumerate() {
                let hit = match pat {
                    Pat::Prefix(p) => name.starts_with(p),
                    Pat::Suffix(s) => name.ends_with(s),
                    Pat::Exact(e) => *name == e,
                    Pat::Between(a, b) => name.starts_with(a) && name.ends_with(b),
                    Pat::SshKey => false,
                };
                assert!(
                    hit,
                    "except[{position}] of rule {index} is not matched by its own rule"
                );
            }
        }
    }
}

#[test]
fn scopes_follow_the_kinds() {
    for (index, rule) in RULES.iter().enumerate() {
        match rule.kind {
            DenyKind::AutoRun => assert_eq!(rule.scope, Scope::WriteOnly, "rule {index}"),
            _ => assert_eq!(rule.scope, Scope::ReadAndWrite, "rule {index}"),
        }
        assert_ne!(
            rule.kind,
            DenyKind::Protected,
            "protected dirs are not constants"
        );
    }
}

#[test]
fn the_deny_side_folds_on_every_platform() {
    // `Ma\u{212A}efile` folds to `makefile` even where the allow side does not fold.
    assert_eq!(write("Ma\u{212A}efile"), Some(DenyKind::AutoRun));
    // NFD `e` + combining acute is not in the table, but it must not break the match of a plain name.
    assert_eq!(write("caf\u{65}\u{301}/.GIT/x"), Some(DenyKind::AutoRun));
}

// ---------------------------------------------------------------------------- generated, one case per rule

/// A path that the rule `matcher` must hit: one component list built from the rule's own data.
fn sample(matcher: &Matcher) -> Vec<String> {
    let own = |s: &str| s.to_owned();
    match *matcher {
        Matcher::Root(name) => vec![own(name), own("x")],
        Matcher::Any(name) => vec![own("a"), own(name), own("b")],
        Matcher::Seq(parts) => {
            let mut path = vec![own("a")];
            path.extend(parts.iter().map(|p| own(p)));
            path.push(own("b"));
            path
        }
        Matcher::Final { pat, .. } => vec![
            own("a"),
            match pat {
                Pat::Exact(s) => own(s),
                Pat::Prefix(p) => format!("{p}zz"),
                Pat::Suffix(s) => format!("zz{s}"),
                Pat::Between(a, b) => format!("{a}zz{b}"),
                Pat::SshKey => own("id_rsa"),
            },
        ],
    }
}

fn hit(path: &[String], op: Op) -> Option<DenyKind> {
    let refs: Vec<&str> = path.iter().map(String::as_str).collect();
    evaluate(&refs, op, &ProtectedSet::default())
}

#[test]
fn every_rule_hits_its_own_sample_with_its_kind_and_scope() {
    // The messages give the rule's position, never the name it holds.
    for (index, rule) in RULES.iter().enumerate() {
        let path = sample(&rule.matcher);
        assert_eq!(
            hit(&path, Op::Write),
            Some(rule.kind),
            "write, rule {index}"
        );
        let read = match rule.scope {
            Scope::ReadAndWrite => Some(rule.kind),
            Scope::WriteOnly => None,
        };
        assert_eq!(hit(&path, Op::Read), read, "read, rule {index}");
        assert_eq!(hit(&path, Op::Open), read, "open, rule {index}");
        assert_eq!(hit(&path, Op::List), read, "list, rule {index}");
    }
}

#[test]
fn every_rule_hits_its_sample_in_upper_case_and_with_trailing_dots_and_spaces() {
    for (index, rule) in RULES.iter().enumerate() {
        let path = sample(&rule.matcher);
        let upper: Vec<String> = path.iter().map(|c| c.to_uppercase()).collect();
        assert_eq!(
            hit(&upper, Op::Write),
            Some(rule.kind),
            "upper, rule {index}"
        );
        for tail in [".", " ", ". .", "..."] {
            let mut padded = path.clone();
            let last = padded.last_mut().unwrap();
            last.push_str(tail);
            assert_eq!(
                hit(&padded, Op::Write),
                Some(rule.kind),
                "tail {tail:?}, rule {index}"
            );
        }
        if matches!(
            rule.matcher,
            Matcher::Final { .. } | Matcher::Any(_) | Matcher::Root(_)
        ) {
            // A trailing dot on a middle name too, for the rules that name one component.
            let mut padded = path.clone();
            if padded.len() > 1 {
                let middle = padded.len() - 2;
                if matches!(rule.matcher, Matcher::Any(_) | Matcher::Root(_)) {
                    let index = if matches!(rule.matcher, Matcher::Root(_)) {
                        0
                    } else {
                        middle
                    };
                    padded[index].push('.');
                    assert_eq!(
                        hit(&padded, Op::Write),
                        Some(rule.kind),
                        "mid, rule {index}"
                    );
                }
            }
        }
    }
}

#[test]
fn every_carve_out_is_allowed_for_reads_and_writes() {
    for (index, rule) in RULES.iter().enumerate() {
        if let Matcher::Final { except, .. } = rule.matcher {
            for (position, name) in except.iter().enumerate() {
                let case = format!("rule {index}, except[{position}]");
                let path = vec!["a".to_owned(), (*name).to_owned()];
                assert_eq!(hit(&path, Op::Write), None, "write, {case}");
                assert_eq!(hit(&path, Op::Read), None, "read, {case}");
                // And in upper case, and with a trailing dot.
                let loud = vec!["a".to_owned(), format!("{}.", name.to_uppercase())];
                assert_eq!(hit(&loud, Op::Write), None, "loud, {case}");
            }
        }
    }
}

#[test]
fn a_between_pattern_needs_a_name_in_the_middle() {
    assert!(Pat::Between(".", "_history").matches(".zsh_history"));
    assert!(!Pat::Between(".", "_history").matches("._history"));
    assert!(!Pat::Between(".", "_history").matches("zsh_history"));
    assert!(!Pat::Between(".", "_history").matches(".zsh_histor"));
}

#[test]
fn the_ssh_key_names_are_matched_on_the_stem_and_the_backup_suffixes() {
    for name in [
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
        "id_ecdsa_sk",
        "id_ed25519_sk",
        "id_rsa.pub",
        "id_rsa.bak",
        "id_rsa.old",
        "id_rsa.orig",
        "id_rsa~",
        "id_rsa.pub.bak",
        "id_rsa_work",
    ] {
        assert!(Pat::SshKey.matches(name), "{name}");
    }
    for name in ["id_rsa.txt", "id_", "idrsa", "my_id_rsa", "id_rsa.bak.txt"] {
        assert!(!Pat::SshKey.matches(name), "{name}");
    }
}

// ------------------------------------------------------------------------------------------------ permit

#[test]
fn mint_passes_a_clean_path_and_keeps_the_rest_the_op_and_the_set() {
    let set = Arc::new(ProtectedSet::new([vec!["p", "app"]]));
    let rest = Rest::mint(
        &["p", "w", "a.txt"],
        vec!["a.txt".to_owned()],
        Op::Write,
        Arc::clone(&set),
    )
    .unwrap();
    assert_eq!(rest.components(), ["a.txt"]);
    assert_eq!(rest.op(), Op::Write);
    assert!(std::ptr::eq(rest.protected(), &*set));
    let copy = rest.clone();
    assert_eq!(copy, rest);
}

#[test]
fn mint_refuses_a_constant_hit_and_a_protected_hit_with_no_input() {
    let set = Arc::new(ProtectedSet::new([vec!["p", "app"]]));
    let secret = Rest::mint(
        &["w", ".env"],
        vec![".env".to_owned()],
        Op::Read,
        Arc::clone(&set),
    )
    .unwrap_err();
    assert_eq!(secret.kind(), SandboxErrorKind::Denied(DenyKind::Secret));
    assert!(secret.input.is_none());
    let protected = Rest::mint(
        &["p", "app", "f"],
        vec!["f".to_owned()],
        Op::Open,
        Arc::clone(&set),
    )
    .unwrap_err();
    assert_eq!(
        protected.kind(),
        SandboxErrorKind::Denied(DenyKind::Protected)
    );
    // An auto-run name is refused for a write and passes for a read.
    assert!(
        Rest::mint(
            &["w", "Makefile"],
            vec!["Makefile".to_owned()],
            Op::Read,
            Arc::clone(&set)
        )
        .is_ok()
    );
    let auto = Rest::mint(
        &["w", "Makefile"],
        vec!["Makefile".to_owned()],
        Op::Write,
        set,
    )
    .unwrap_err();
    assert_eq!(auto.kind(), SandboxErrorKind::Denied(DenyKind::AutoRun));
}

#[test]
fn mint_refuses_a_rest_that_is_not_the_tail_of_the_full_list() {
    let none = Arc::new(ProtectedSet::default());
    // A child name minted without the components of its dir would skip the rules on the parents (N2).
    for (full, rest) in [
        (vec![".config", "gh"], vec!["hosts.yml"]),
        (vec!["a"], vec!["a", "b"]),
        (vec!["x", "y"], vec!["x"]),
    ] {
        let rest: Vec<String> = rest.into_iter().map(str::to_owned).collect();
        let error = Rest::mint(&full, rest, Op::Read, Arc::clone(&none)).unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::Internal);
        assert!(!error.is_refusal(), "a bug in the caller is not a refusal");
    }
    // A component that is not one plain name is refused, whatever `full` says.
    for bad in ["", ".", "..", "a/b", "a\0b"] {
        let error = Rest::mint(
            &["x", bad],
            vec![bad.to_owned()],
            Op::Read,
            Arc::clone(&none),
        )
        .unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::Internal, "{bad:?}");
    }
    // The whole list as its own tail, and an empty rest, are fine.
    assert!(
        Rest::mint(
            &["a", "b"],
            vec!["a".to_owned(), "b".to_owned()],
            Op::Read,
            Arc::clone(&none)
        )
        .is_ok()
    );
    assert!(Rest::mint(&["a", "b"], Vec::new(), Op::Read, none).is_ok());
}

#[test]
fn protected_arc_shares_the_set_without_copying_it() {
    let set = Arc::new(ProtectedSet::new([vec!["p", "app"]]));
    let rest = Rest::mint(&["a"], vec!["a".to_owned()], Op::Read, Arc::clone(&set)).unwrap();
    assert!(Arc::ptr_eq(&rest.protected_arc(), &set));
}

#[test]
fn deny_hits_bitsets_keep_evaluate_order() {
    let mut set = KindSet::empty();
    assert!(set.is_empty());
    assert_eq!(set.strongest(), None);
    set.insert(DenyKind::AutoRun);
    set.insert(DenyKind::Secret);
    assert!(set.contains(DenyKind::AutoRun) && set.contains(DenyKind::Secret));
    assert!(!set.contains(DenyKind::SystemDir) && !set.contains(DenyKind::Protected));
    assert_eq!(set.strongest(), Some(DenyKind::Secret));

    let mut other = KindSet::empty();
    other.insert(DenyKind::Secret);
    other.insert(DenyKind::Protected);
    let diff = set.symmetric_difference(other);
    assert!(diff.contains(DenyKind::AutoRun) && diff.contains(DenyKind::Protected));
    assert!(!diff.contains(DenyKind::Secret));
    assert_eq!(diff.strongest(), Some(DenyKind::Protected));

    let hits = DenyHits {
        path: KindSet::empty(),
        last: set,
    };
    assert!(!hits.is_empty());
    assert_eq!(hits.strongest(), Some(DenyKind::Secret));
    assert!(DenyHits::default().is_empty());
    assert_eq!(DenyHits::default().strongest(), None);
}

#[test]
fn a_test_permit_has_no_protected_dirs() {
    let rest = Rest::for_test(vec!["a".to_owned(), "b".to_owned()], Op::Read);
    assert_eq!(rest.components(), ["a", "b"]);
    assert!(rest.protected().is_empty());
}

fn owned(path: &str) -> Vec<String> {
    path.split('/').map(str::to_owned).collect()
}

fn hits_of(path: &[String], op: Op, set: &ProtectedSet) -> DenyHits {
    let refs: Vec<&str> = path.iter().map(String::as_str).collect();
    hits(&refs, op, set)
}

fn kinds(set: KindSet) -> Vec<DenyKind> {
    [
        DenyKind::SystemDir,
        DenyKind::Protected,
        DenyKind::Secret,
        DenyKind::AutoRun,
    ]
    .into_iter()
    .filter(|k| set.contains(*k))
    .collect()
}

fn longest_seq_in_rules() -> usize {
    RULES
        .iter()
        .filter_map(|r| match r.matcher {
            Matcher::Seq(parts) => Some(parts.len()),
            _ => None,
        })
        .max()
        .unwrap()
}

#[test]
fn hits_strongest_is_evaluates_kind_for_every_rule_sample() {
    let set = ProtectedSet::new([vec!["a", "prot"]]).with_auto_run([vec!["a", "bin"]]);
    let mut paths: Vec<Vec<String>> = RULES.iter().map(|r| sample(&r.matcher)).collect();
    for extra in [
        "a/prot/x",
        "a/bin/x",
        "a/prot/.git/config",
        "a/.ssh/id_rsa",
        "a/b/c",
        "system/volumes/data/x",
        "a/.git/credentials",
    ] {
        paths.push(owned(extra));
    }
    for path in &paths {
        for op in [
            Op::Read,
            Op::Open,
            Op::List,
            Op::Write,
            Op::CreateFolder,
            Op::Delete,
            Op::Move,
        ] {
            let refs: Vec<&str> = path.iter().map(String::as_str).collect();
            assert_eq!(
                hits_of(path, op, &set).strongest(),
                evaluate(&refs, op, &set),
                "{path:?} {op:?}"
            );
        }
    }
}

#[test]
fn hits_splits_final_kinds_from_prefix_kinds() {
    let set = ProtectedSet::default();
    let h = hits_of(&owned("a/.git/credentials"), Op::Move, &set);
    assert_eq!(kinds(h.path), [DenyKind::AutoRun]);
    assert_eq!(kinds(h.last), [DenyKind::Secret]);
    let h = hits_of(&owned("a/.local/share/keyrings/x"), Op::Move, &set);
    assert_eq!(kinds(h.path), [DenyKind::Secret]);
    assert!(h.last.is_empty());
    // A read does not see a write-only rule.
    assert!(hits_of(&owned("a/.git/x"), Op::Read, &set).is_empty());
}

#[test]
fn hits_reports_every_kind_and_the_protected_forms() {
    let set = ProtectedSet::new([vec!["a", "prot"]]).with_auto_run([vec!["a", "bin"]]);
    let h = hits_of(&owned("a/prot/.ssh/.bashrc"), Op::Move, &set);
    assert_eq!(kinds(h.path), [DenyKind::Protected, DenyKind::Secret]);
    assert_eq!(kinds(h.last), [DenyKind::AutoRun]);
    let h = hits_of(&owned("a/bin/x"), Op::Move, &set);
    assert_eq!(kinds(h.path), [DenyKind::AutoRun]);
    assert!(hits_of(&owned("a/bin/x"), Op::Read, &set).is_empty());
}

#[test]
fn scan_depth_with_empty_sets_is_the_longest_seq_minus_one() {
    let longest = longest_seq_in_rules();
    let none = ProtectedSet::default();
    assert_eq!(longest_seq(), longest);
    assert_eq!(scan_depth(&["h", "x"], &["h", "y"], &none), longest - 1);
    assert_eq!(scan_depth(&[], &[], &none), longest - 1);
}

#[test]
fn scan_depth_grows_for_a_deep_protected_form() {
    let base = longest_seq_in_rules() - 1;
    let deep = ["h", "x", "1", "2", "3", "4", "5", "6", "7"];
    let set = ProtectedSet::new([deep.to_vec()]);
    assert_eq!(scan_depth(&["h", "x"], &["h", "y"], &set), 7.max(base));
    assert_eq!(scan_depth(&["h", "y"], &["h", "x"], &set), 7.max(base));
    // A prefix that is not a prefix of the form, or is the form itself, does not count.
    assert_eq!(scan_depth(&["h", "y"], &["h", "z"], &set), base);
    assert_eq!(scan_depth(&deep, &["h", "z"], &set), base);
    // Case and trailing dots fold.
    assert_eq!(scan_depth(&["H", "X."], &["h", "z"], &set), 7.max(base));
    // The auto-run forms count too.
    let auto = ProtectedSet::default().with_auto_run([deep.to_vec()]);
    assert_eq!(scan_depth(&["h", "x"], &["h", "y"], &auto), 7.max(base));
}

#[test]
fn scan_depth_covers_system_volumes_on_every_platform() {
    let none = ProtectedSet::default();
    assert!(scan_depth(&["System"], &["x"], &none) >= 1);
    let h = hits_of(&owned("System/Volumes/Data"), Op::Move, &none);
    assert_eq!(
        h.path.contains(DenyKind::SystemDir),
        cfg!(target_vendor = "apple")
    );
}
