//! Running one test in a child process, for cases that change process-global state: a lowered file
//! descriptor limit, proxy environment variables, the default crypto provider.
//!
//! The parent test calls [`run_child`] with the child test's full path. The child test starts with
//! `if !in_child("name") { return; }`, so it does nothing in a normal run.

use std::process::Command;

/// The environment variable that selects the child case.
const CASE_VAR: &str = "LLMD_CHILD_CASE";

/// What a child run produced.
#[derive(Debug)]
pub(crate) struct ChildOutcome {
    pub(crate) success: bool,
    pub(crate) stdout: String,
    pub(crate) stderr: String,
}

/// Re-executes the current test binary running only `test_path` (for example
/// `http::tests::emfile_child`), with `LLMD_CHILD_CASE=case` and any extra `envs`.
pub(crate) fn run_child(test_path: &str, case: &str, envs: &[(&str, &str)]) -> ChildOutcome {
    let exe = std::env::current_exe().expect("current_exe");
    let out = Command::new(exe)
        .args(["--exact", test_path, "--nocapture", "--test-threads=1"])
        .env(CASE_VAR, case)
        .envs(envs.iter().copied())
        .output()
        .expect("spawn child");
    ChildOutcome {
        success: out.status.success(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

/// Whether this process is the child for `case`.
pub(crate) fn in_child(case: &str) -> bool {
    std::env::var(CASE_VAR).as_deref() == Ok(case)
}

/// Asserts that the child passed and printed `CHILD_OK <case>`.
pub(crate) fn assert_child_ok(outcome: &ChildOutcome, case: &str) {
    assert!(
        outcome.success && outcome.stdout.contains(&format!("CHILD_OK {case}")),
        "child '{case}' failed.\nstdout: {}\nstderr: {}",
        outcome.stdout,
        outcome.stderr
    );
}
