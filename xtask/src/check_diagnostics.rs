//! `cargo xtask check-diagnostics`: the `on_unimplemented` message of the agent crate is still the one the
//! user is meant to read (TRD 4.8, Decision 2).
//!
//! A fixture crate under `crates/llm-discovery-agent-core/tests/compile_fail/on_unimplemented/` registers
//! a tool whose context type does not match the agent's. It must fail to compile, and the compiler's
//! message must contain both key phrases. There is no `trybuild` and no stderr snapshot, so a toolchain
//! change cannot break the check; only the two phrases are pinned.

use std::fs;
use std::path::Path;
use std::process::Command;

/// The fixture crate, relative to the workspace root.
const FIXTURE: &str = "crates/llm-discovery-agent-core/tests/compile_fail/on_unimplemented";

/// The phrases the compiler's message must contain (TRD 4.8).
const PHRASES: &[&str] = &[
    "is not a tool for this agent's context type",
    "AgentBuilder::<YourContext>::new",
];

/// Checks the fixture build's outcome: it must have failed, and its stderr must hold both phrases.
pub fn check_stderr(success: bool, stderr: &str) -> Vec<String> {
    if success {
        return vec![
            "the fixture compiled, but it must fail: the context-type check is gone".to_owned(),
        ];
    }
    PHRASES
        .iter()
        .filter(|phrase| !stderr.contains(*phrase))
        .map(|phrase| format!("the compiler's message lacks the phrase `{phrase}`"))
        .collect()
}

/// Builds the fixture and checks the message.
///
/// While the fixture directory does not exist (before step 2.1 adds it) this prints a notice and reports
/// nothing.
///
/// # Errors
///
/// Returns a message when the lockfile cannot be copied or `cargo` cannot be run.
pub fn run(root: &Path) -> Result<Vec<String>, String> {
    let fixture = root.join(FIXTURE);
    if !fixture.is_dir() {
        println!("check-diagnostics: no fixture at {FIXTURE} yet; nothing to check");
        return Ok(Vec::new());
    }
    // The workspace lockfile makes the fixture resolve the same versions as the workspace.
    fs::copy(root.join("Cargo.lock"), fixture.join("Cargo.lock"))
        .map_err(|e| format!("cannot copy Cargo.lock into the fixture: {e}"))?;
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let output = Command::new(cargo)
        .current_dir(root)
        .args(["check", "--manifest-path"])
        .arg(fixture.join("Cargo.toml"))
        // The human format: `--message-format short` drops the `note:` lines, and phrase 2 is in a note.
        .args(["--target-dir", "target/compile-fail", "--color", "never"])
        .output()
        .map_err(|e| format!("failed to run cargo check on the fixture: {e}"))?;
    Ok(check_stderr(
        output.status.success(),
        &String::from_utf8_lossy(&output.stderr),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What rustc prints in its default (human) format for the fixture: phrase 1 on the `error:` line,
    /// and phrase 2 in a `= note:` line below the snippet. `--message-format short` prints only the
    /// first line of each diagnostic.
    const BOTH: &str = "\
error[E0277]: `Weather` is not a tool for this agent's context type `Ctx`
  --> src/main.rs:12:24
   |
12 |     let tools = ToolSet::new().with(Weather);
   |                                ---- ^^^^^^^ the trait `Tool<Ctx>` is not implemented for `Weather`
   |                                |
   |                                required by a bound introduced by this call
   |
   = note: build the agent with `AgentBuilder::<YourContext>::new`, or implement `Tool<C>` generically over `C`
note: required by a bound in `ToolSet::<C>::with`
  --> /x/src/tool/set.rs:40:20

error: aborting due to 1 previous error
";

    /// The `short` format of the same diagnostic: phrase 1 only.
    const SHORT: &str = "src/main.rs:12:24: error[E0277]: `Weather` is not a tool for this agent's context type `Ctx`\n\
        error: aborting due to 1 previous error\n";

    #[test]
    fn both_phrases_present_and_a_failed_build_passes() {
        assert_eq!(check_stderr(false, BOTH), Vec::<String>::new());
    }

    #[test]
    fn the_short_format_would_fail_the_check_because_it_drops_the_note() {
        let problems = check_stderr(false, SHORT);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("AgentBuilder::<YourContext>::new"));
    }

    #[test]
    fn one_missing_phrase_fails() {
        let only_first = "x is not a tool for this agent's context type";
        let problems = check_stderr(false, only_first);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("AgentBuilder::<YourContext>::new"));
        let only_second = "use AgentBuilder::<YourContext>::new";
        let problems = check_stderr(false, only_second);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("is not a tool"));
        assert_eq!(check_stderr(false, "something else").len(), 2);
    }

    #[test]
    fn a_build_that_succeeds_fails_the_check() {
        let problems = check_stderr(true, BOTH);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("must fail"));
    }

    #[test]
    fn with_no_fixture_the_command_reports_nothing() {
        let dir = std::env::temp_dir().join(format!("xtask-diag-{}", std::process::id()));
        fs::create_dir_all(&dir).expect("dir");
        let result = run(&dir);
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(result, Ok(Vec::new()));
    }

    #[test]
    fn the_real_tree_has_no_fixture_yet_or_the_command_checks_it() {
        // While the fixture is absent this is the notice path; once it exists the other tests of
        // the suite cover the build, so only the absent case is asserted here.
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        if !root.join(FIXTURE).is_dir() {
            assert_eq!(run(&root), Ok(Vec::new()));
        }
    }
}
