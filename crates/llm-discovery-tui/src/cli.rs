//! The command line (TRD 3.7.8).

use std::path::PathBuf;

use clap::{ArgAction, Parser, ValueEnum};

const AFTER_HELP: &str = "\
ENVIRONMENT:
  LLM_DISCOVERY_TOKEN           Credential offered to servers in scope that ask for one
  LLM_DISCOVERY_TOKEN_<ID>      Credential for one provider (for example LLM_DISCOVERY_TOKEN_SGLANG).
                                Also offered to an in-scope server on that provider's ports that
                                asks for a key but cannot be identified (it is only a port guess)
  NO_COLOR                      Disable colours when set and non-empty

TOKEN RULE:
  With any LLM_DISCOVERY_TOKEN* set and no targets given, the scope would be every local network,
  so a scan never starts by itself: press s in the interface, or pass --yes in headless mode.

HINT CACHE:
  Servers found are remembered for 30 days (addresses, ports, providers and model ids; never keys)
  in $XDG_CACHE_HOME/llm-discovery or ~/.cache/llm-discovery (~/Library/Caches/llm-discovery on
  macOS, %LOCALAPPDATA%\\llm-discovery on Windows). --no-cache skips it, --clear-cache deletes it.

HEADLESS:
  --json (or stdout not being a terminal) writes NDJSON events, or one array with --json=models.
  Diagnostics go to stderr as error[<code>]: <message> and warning[<kind>]: <message>.

EXIT CODES:
  0  the scan completed (including with zero models)
  1  runtime error, a scan deadline that passed, cancellation or SIGINT, or output that could
     not be written
  2  usage error (bad arguments, the token rule without --yes, bad targets or options,
     nothing in scope)

EXAMPLES:
  llm-discovery-tui 192.168.1.0/24,gpu1
  llm-discovery-tui --json=models | jq '.[].card.id'

TROUBLESHOOTING:
  https://github.com/hassounah/llm-discovery/blob/main/crates/llm-discovery/docs/troubleshooting.md";

/// A preset of capabilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum PresetArg {
    /// Port sweep and identify.
    Quick,
    /// Quick plus enrich.
    Standard,
    /// Every capability.
    All,
}

/// The headless output format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum JsonMode {
    /// One NDJSON `ScanEvent` per line.
    Events,
    /// One JSON array of models when the scan finishes.
    Models,
}

/// Discover self-hosted LLM servers on localhost or a network range.
#[derive(Debug, Parser)]
// `bin_name` is fixed so the usage line is the same everywhere (Windows would add `.exe`).
#[command(name = "llm-discovery-tui", bin_name = "llm-discovery-tui", version, about, after_help = AFTER_HELP)]
#[allow(clippy::struct_excessive_bools)]
pub struct Cli {
    /// Addresses, ranges, CIDRs or hostnames, comma- or whitespace-separated. Default: loopback plus every network this host is attached to.
    #[arg(value_name = "TARGETS")]
    pub targets: Vec<String>,

    /// The capability preset.
    #[arg(long, value_enum)]
    pub preset: Option<PresetArg>,

    /// Only look for this provider (repeatable).
    #[arg(long = "provider", value_name = "ID")]
    pub providers: Vec<String>,

    /// Also sweep PORT for provider ID (repeatable).
    #[arg(long = "add-port", value_name = "ID=PORT")]
    pub add_ports: Vec<String>,

    /// Start scanning immediately.
    #[arg(long)]
    pub scan: bool,

    /// Headless mode: write NDJSON events (default) or, with --json=models, one array of models.
    #[arg(long, value_enum, num_args = 0..=1, require_equals = true, default_missing_value = "events", value_name = "FORMAT")]
    pub json: Option<JsonMode>,

    /// Include Progress events in headless NDJSON.
    #[arg(long)]
    pub progress: bool,

    /// Allow credentials to be offered without explicit targets in headless mode.
    #[arg(long)]
    pub yes: bool,

    /// Accept invalid TLS certificates.
    #[arg(long)]
    pub insecure: bool,

    /// Trust this PEM CA file in addition to the built-in roots.
    #[arg(long, value_name = "PATH")]
    pub ca_file: Option<PathBuf>,

    /// The model's context window in tokens for chat; it replaces the size the server reports.
    #[arg(long, value_name = "TOKENS", value_parser = parse_context_length)]
    pub context_length: Option<u64>,

    /// Let the chat's file tools read and write PATH without asking, for this run (repeatable). Home, / and system
    /// or temp folders are refused. See /dirs in the chat.
    #[arg(long = "allow-dir", value_name = "PATH")]
    pub allow_dirs: Vec<PathBuf>,

    /// Let the chat's file tools read PATH without asking, for this run (repeatable); a write there still asks.
    #[arg(long = "allow-dir-read-only", value_name = "PATH")]
    pub allow_dirs_read_only: Vec<PathBuf>,

    /// Offer no file tools to any model in the chat.
    #[arg(long, conflicts_with_all = ["allow_dirs", "allow_dirs_read_only"])]
    pub no_tools: bool,

    /// Allow public addresses.
    #[arg(long)]
    pub allow_public: bool,

    /// Do not read or write the hint cache.
    #[arg(long)]
    pub no_cache: bool,

    /// Delete the hint cache and the last copied JSON, then exit.
    #[arg(long)]
    pub clear_cache: bool,

    /// Raise the file-descriptor soft limit.
    #[arg(long, action = ArgAction::SetTrue, overrides_with = "no_raise_fd_limit")]
    pub raise_fd_limit: bool,

    /// Do not raise the file-descriptor soft limit.
    #[arg(long, action = ArgAction::SetTrue, overrides_with = "raise_fd_limit")]
    pub no_raise_fd_limit: bool,

    /// Disable colours.
    #[arg(long)]
    pub no_color: bool,

    /// Print the provider ids, names and ports, then exit.
    #[arg(long)]
    pub list_providers: bool,
}

impl Cli {
    /// The targets as one string for `Targets::parse`, or `None` when none were given.
    #[must_use]
    pub fn targets_text(&self) -> Option<String> {
        let joined = self.targets.join(" ");
        (!joined.trim().is_empty()).then_some(joined)
    }
}

/// `--context-length`: a whole number of tokens, at least 1, with an error the user can act on.
fn parse_context_length(text: &str) -> Result<u64, String> {
    match text.parse::<u64>() {
        Ok(0) => Err("must be at least 1".to_owned()),
        Ok(tokens) => Ok(tokens),
        Err(_) => Err("must be a whole number of tokens, such as 8192".to_owned()),
    }
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory;

    use super::*;

    fn parse(args: &[&str]) -> Result<Cli, clap::Error> {
        Cli::try_parse_from(std::iter::once("llm-discovery-tui").chain(args.iter().copied()))
    }

    #[test]
    fn the_definition_is_consistent() {
        Cli::command().debug_assert();
    }

    #[test]
    fn no_arguments_means_no_targets() {
        let cli = parse(&[]).expect("parse");
        assert_eq!(cli.targets_text(), None);
        assert!(!cli.scan && cli.json.is_none() && cli.preset.is_none());
    }

    #[test]
    fn targets_join_whatever_separator_they_used() {
        let cli = parse(&["192.168.1.0/24,gpu1", "10.0.0.5"]).expect("parse");
        assert_eq!(
            cli.targets_text().as_deref(),
            Some("192.168.1.0/24,gpu1 10.0.0.5")
        );
    }

    #[test]
    fn json_takes_an_optional_format() {
        assert_eq!(
            parse(&["--json"]).expect("parse").json,
            Some(JsonMode::Events)
        );
        assert_eq!(
            parse(&["--json=models"]).expect("parse").json,
            Some(JsonMode::Models)
        );
        // The format needs `=`, so a bare `--json` never swallows the target after it.
        let cli = parse(&["--json", "192.168.1.0/24"]).expect("parse");
        assert_eq!(cli.json, Some(JsonMode::Events));
        assert_eq!(cli.targets, ["192.168.1.0/24"]);
        assert_eq!(
            parse(&["--json=events"]).expect("parse").json,
            Some(JsonMode::Events)
        );
        assert!(parse(&["--json=csv"]).is_err());
    }

    #[test]
    fn repeatable_and_value_flags() {
        let cli = parse(&[
            "--preset",
            "all",
            "--provider",
            "ollama",
            "--provider",
            "vllm",
            "--add-port",
            "ollama=11500",
            "--ca-file",
            "/tmp/ca.pem",
            "--scan",
            "--insecure",
            "--allow-public",
            "--no-cache",
            "--no-color",
            "--yes",
            "--progress",
        ])
        .expect("parse");
        assert_eq!(cli.preset, Some(PresetArg::All));
        assert_eq!(cli.providers, ["ollama", "vllm"]);
        assert_eq!(cli.add_ports, ["ollama=11500"]);
        assert_eq!(
            cli.ca_file.as_deref(),
            Some(std::path::Path::new("/tmp/ca.pem"))
        );
        assert!(cli.scan && cli.insecure && cli.allow_public && cli.no_cache);
        assert!(cli.no_color && cli.yes && cli.progress);
    }

    #[test]
    fn the_context_length_is_a_positive_token_count() {
        assert_eq!(parse(&[]).expect("parse").context_length, None);
        let cli = parse(&["--context-length", "8192"]).expect("parse");
        assert_eq!(cli.context_length, Some(8192));
        for bad in ["0", "-1", "lots", ""] {
            let err = parse(&["--context-length", bad]).expect_err("must fail");
            assert_eq!(err.exit_code(), 2, "{bad:?}");
        }
        let zero = parse(&["--context-length", "0"]).expect_err("must fail");
        assert!(zero.to_string().contains("must be at least 1"), "{zero}");
        let text = parse(&["--context-length", "lots"]).expect_err("must fail");
        assert!(
            text.to_string().contains("whole number of tokens"),
            "{text}"
        );
        assert_eq!(
            parse(&["--context-length"])
                .expect_err("needs a value")
                .exit_code(),
            2
        );
    }

    #[test]
    fn the_last_fd_limit_flag_wins() {
        let cli = parse(&["--raise-fd-limit", "--no-raise-fd-limit"]).expect("parse");
        assert!(cli.no_raise_fd_limit && !cli.raise_fd_limit);
        let cli = parse(&["--no-raise-fd-limit", "--raise-fd-limit"]).expect("parse");
        assert!(cli.raise_fd_limit && !cli.no_raise_fd_limit);
    }

    #[test]
    fn unknown_flags_and_presets_are_usage_errors() {
        for args in [&["--nope"][..], &["--preset", "huge"]] {
            let err = parse(args).expect_err("must fail");
            assert_eq!(err.exit_code(), 2, "{args:?}");
        }
    }

    #[test]
    fn version_and_help_are_available() {
        for flag in ["--version", "--help"] {
            let err = parse(&[flag]).expect_err("exits");
            assert_eq!(err.exit_code(), 0, "{flag}");
        }
        let help = Cli::command().render_long_help().to_string();
        for needle in ["LLM_DISCOVERY_TOKEN", "NO_COLOR", "EXIT CODES", "EXAMPLES"] {
            assert!(help.contains(needle), "{needle}");
        }
    }
}
