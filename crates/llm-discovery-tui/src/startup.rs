//! Startup decisions: credentials in the environment, banners, and whether a scan starts by itself
//! (TRD 3.7.1).

use std::collections::BTreeMap;
use std::str::FromStr;

use llm_discovery::{ProviderId, Targets};

use crate::app::{App, Banners};
use crate::cli::{Cli, PresetArg};
use crate::keymap::Preset;

const TOKEN_PREFIX: &str = "LLM_DISCOVERY_TOKEN";
const PROVIDER_PREFIX: &str = "LLM_DISCOVERY_TOKEN_";

/// Which credentials the environment holds. Only counts, never values.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TokenInfo {
    /// `LLM_DISCOVERY_TOKEN` is set to a non-empty value.
    pub global: bool,
    /// How many `LLM_DISCOVERY_TOKEN_<ID>` variables are set to a non-empty value.
    pub providers: usize,
}

impl TokenInfo {
    /// Reads the counts from `vars`. Any `LLM_DISCOVERY_TOKEN*` variable counts, including one for
    /// a provider this build does not know, because the safety rule is about credentials leaving
    /// the machine, not about which provider would get them.
    #[must_use]
    pub fn from_vars(vars: &BTreeMap<String, String>) -> Self {
        let mut info = Self::default();
        for (name, value) in vars {
            // The library matches these names case-insensitively on Windows, so the safety rule
            // does on every OS: a variable it would use must never go unnoticed here.
            let upper = name.to_ascii_uppercase();
            if value.trim().is_empty() || !upper.starts_with(TOKEN_PREFIX) {
                continue;
            }
            if upper == TOKEN_PREFIX {
                info.global = true;
            } else if upper.len() > PROVIDER_PREFIX.len() && upper.starts_with(PROVIDER_PREFIX) {
                info.providers += 1;
            }
        }
        info
    }

    /// Whether any credential is configured.
    #[must_use]
    pub fn any(&self) -> bool {
        self.global || self.providers > 0
    }

    /// The header banner, or `None` without credentials.
    #[must_use]
    pub fn banner(&self) -> Option<String> {
        match (self.global, self.providers) {
            (false, 0) => None,
            (true, 0) => Some("[TOKEN: global]".to_owned()),
            (true, n) => Some(format!("[TOKEN: global+{n} providers]")),
            (false, n) => Some(format!("[TOKEN: {n} providers]")),
        }
    }
}

/// The providers of `ids` whose own `LLM_DISCOVERY_TOKEN_<ID>` is set to a non-empty value in
/// `vars`. Setting a provider's key is also the request to try it on a server that is only a port
/// guess for that provider (one that answers 401 on every path, so it cannot be identified), so the
/// scan calls `allow_provider_key_on_port_guess` for these. Names match case-insensitively, like
/// [`TokenInfo`]. The key is only ever sent to an in-scope server that asks for authentication.
#[must_use]
pub fn token_providers(
    vars: &BTreeMap<String, String>,
    ids: impl IntoIterator<Item = ProviderId>,
) -> Vec<ProviderId> {
    let suffixes: Vec<String> = vars
        .iter()
        .filter(|(_, value)| !value.trim().is_empty())
        .filter_map(|(name, _)| {
            let upper = name.to_ascii_uppercase();
            upper.strip_prefix(PROVIDER_PREFIX).map(str::to_owned)
        })
        .collect();
    ids.into_iter()
        .filter(|id| suffixes.contains(&id.env_suffix()))
        .collect()
}

/// What starts the scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Start {
    /// Scan immediately.
    Auto,
    /// Wait for the user to press `s`.
    Manual,
    /// Headless mode with credentials and no explicit targets, without `--yes`: exit 2.
    UsageError,
}

/// The facts the decision depends on.
#[derive(Debug, Clone, Copy)]
pub struct StartInputs {
    /// Targets were given on the command line.
    pub explicit_targets: bool,
    /// `--scan` was passed.
    pub scan_flag: bool,
    /// Headless mode (`--json`, or stdout is not a terminal).
    pub headless: bool,
    /// `--yes` was passed.
    pub yes: bool,
    /// The credentials in the environment.
    pub tokens: TokenInfo,
}

impl StartInputs {
    /// Whether the scope warning line is shown: credentials exist and the scope was not chosen.
    #[must_use]
    pub fn scope_warning(&self) -> bool {
        self.tokens.any() && !self.explicit_targets
    }
}

/// Auto-start rules. A scan starts by itself with targets on the command line, with `--scan`, or in
/// headless mode. The safety rule overrides all of them: with any credential in the environment and
/// no explicit targets, the scope is the whole local network, so the TUI never auto-starts, not even
/// with `--scan`, and headless mode needs `--yes`.
#[must_use]
pub fn decide(i: &StartInputs) -> Start {
    if i.scope_warning() {
        return if i.headless {
            if i.yes {
                Start::Auto
            } else {
                Start::UsageError
            }
        } else {
            Start::Manual
        };
    }
    if i.explicit_targets || i.scan_flag || i.headless {
        Start::Auto
    } else {
        Start::Manual
    }
}

/// One `--add-port ID=PORT`.
fn parse_add_port(spec: &str) -> Result<(ProviderId, u16), String> {
    let (id, port) = spec
        .split_once('=')
        .ok_or_else(|| format!("--add-port expects ID=PORT, got '{spec}'"))?;
    let id = ProviderId::from_str(id.trim()).map_err(|e| e.to_string())?;
    let port: u16 = port
        .trim()
        .parse()
        .ok()
        .filter(|p| *p != 0)
        .ok_or_else(|| format!("--add-port: '{}' is not a port (1-65535)", port.trim()))?;
    Ok((id, port))
}

/// Applies the command line and the environment to a fresh `app` and decides how the scan starts.
/// `headless` is false: headless mode has its own flow.
///
/// # Errors
///
/// Returns a usage error message: an unknown provider id (with the library's "did you mean"), a
/// targets argument that does not parse, or a flag this build does not support yet.
pub fn configure(
    app: &mut App,
    cli: &Cli,
    vars: &BTreeMap<String, String>,
) -> Result<Start, String> {
    for spec in &cli.add_ports {
        app.extra_ports.push(parse_add_port(spec)?);
    }
    if !cli.providers.is_empty() {
        let ids = cli
            .providers
            .iter()
            .map(|s| ProviderId::from_str(s).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        app.select_providers(&ids);
    }
    if let Some(preset) = cli.preset {
        app.set_preset(match preset {
            PresetArg::Quick => Preset::Quick,
            PresetArg::Standard => Preset::Standard,
            PresetArg::All => Preset::All,
        });
    }
    let explicit_targets = match cli.targets_text() {
        Some(text) => {
            Targets::parse(&text).map_err(|e| e.to_string())?;
            app.targets_text = text;
            true
        }
        None => false,
    };
    let tokens = TokenInfo::from_vars(vars);
    let inputs = StartInputs {
        explicit_targets,
        scan_flag: cli.scan,
        headless: false,
        yes: cli.yes,
        tokens,
    };
    app.banners = Banners {
        insecure: cli.insecure,
        token: tokens.banner(),
    };
    app.allow_public = cli.allow_public;
    // Also sets `scope_warning`, from the banner and the targets set above.
    app.refresh_scope();
    Ok(decide(&inputs))
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    fn vars(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect()
    }

    fn inputs(tokens: TokenInfo) -> StartInputs {
        StartInputs {
            explicit_targets: false,
            scan_flag: false,
            headless: false,
            yes: false,
            tokens,
        }
    }

    #[test]
    fn a_provider_token_opts_that_provider_in_to_port_guesses() {
        let ids = || {
            [
                ProviderId::SGLANG,
                ProviderId::VLLM,
                ProviderId::LLAMA_CPP,
                ProviderId::OLLAMA,
            ]
        };
        let got = token_providers(
            &vars(&[
                ("LLM_DISCOVERY_TOKEN_SGLANG", "k"),
                ("llm_discovery_token_llama_cpp", "k"),
                // Empty, a global token, and an unknown provider opt nobody in.
                ("LLM_DISCOVERY_TOKEN_VLLM", "  "),
                ("LLM_DISCOVERY_TOKEN", "g"),
                ("LLM_DISCOVERY_TOKEN_NOPE", "k"),
                ("UNRELATED", "k"),
            ]),
            ids(),
        );
        assert_eq!(got, vec![ProviderId::SGLANG, ProviderId::LLAMA_CPP]);
        assert!(token_providers(&vars(&[("LLM_DISCOVERY_TOKEN", "g")]), ids()).is_empty());
        assert!(token_providers(&vars(&[]), ids()).is_empty());
    }

    #[test]
    fn token_counts_and_banners() {
        let cases = [
            (vec![], None),
            (vec![("LLM_DISCOVERY_TOKEN", "t")], Some("[TOKEN: global]")),
            (
                vec![
                    ("LLM_DISCOVERY_TOKEN", "t"),
                    ("LLM_DISCOVERY_TOKEN_OLLAMA", "k"),
                ],
                Some("[TOKEN: global+1 providers]"),
            ),
            (
                vec![
                    ("LLM_DISCOVERY_TOKEN", "t"),
                    ("LLM_DISCOVERY_TOKEN_OLLAMA", "k"),
                    ("LLM_DISCOVERY_TOKEN_SGLANG", "k"),
                ],
                Some("[TOKEN: global+2 providers]"),
            ),
            (
                vec![("LLM_DISCOVERY_TOKEN_VLLM", "k")],
                Some("[TOKEN: 1 providers]"),
            ),
            // Empty values, bare prefixes and unrelated names do not count.
            (vec![("LLM_DISCOVERY_TOKEN", "  ")], None),
            (vec![("LLM_DISCOVERY_TOKEN_", "k")], None),
            (vec![("LLM_DISCOVERY_TOKENS", "k")], None),
            (vec![("OTHER", "k")], None),
        ];
        for (env, banner) in cases {
            let info = TokenInfo::from_vars(&vars(&env));
            assert_eq!(info.banner().as_deref(), banner, "{env:?}");
            assert_eq!(info.any(), banner.is_some(), "{env:?}");
        }
    }

    #[test]
    fn the_banner_never_contains_a_value() {
        let info = TokenInfo::from_vars(&vars(&[("LLM_DISCOVERY_TOKEN", "super-secret")]));
        assert!(!format!("{info:?}{:?}", info.banner()).contains("super-secret"));
    }

    #[test]
    fn auto_start_rules_without_credentials() {
        let none = TokenInfo::default();
        let base = inputs(none);
        assert_eq!(decide(&base), Start::Manual);
        assert_eq!(
            decide(&StartInputs {
                explicit_targets: true,
                ..base
            }),
            Start::Auto
        );
        assert_eq!(
            decide(&StartInputs {
                scan_flag: true,
                ..base
            }),
            Start::Auto
        );
        assert_eq!(
            decide(&StartInputs {
                headless: true,
                ..base
            }),
            Start::Auto
        );
    }

    /// Sec M4: only a per-provider token is set, no explicit targets.
    #[test]
    fn a_provider_token_alone_blocks_auto_start() {
        let tokens = TokenInfo::from_vars(&vars(&[("LLM_DISCOVERY_TOKEN_OLLAMA", "k")]));
        let base = inputs(tokens);
        assert!(base.scope_warning());
        assert_eq!(decide(&base), Start::Manual);
        assert_eq!(
            decide(&StartInputs {
                scan_flag: true,
                ..base
            }),
            Start::Manual,
            "not even with --scan"
        );
        assert_eq!(
            decide(&StartInputs {
                headless: true,
                ..base
            }),
            Start::UsageError
        );
        assert_eq!(
            decide(&StartInputs {
                headless: true,
                yes: true,
                ..base
            }),
            Start::Auto
        );
    }

    #[test]
    fn explicit_targets_lift_the_safety_rule() {
        let tokens = TokenInfo::from_vars(&vars(&[("LLM_DISCOVERY_TOKEN", "t")]));
        let base = StartInputs {
            explicit_targets: true,
            ..inputs(tokens)
        };
        assert!(!base.scope_warning());
        assert_eq!(decide(&base), Start::Auto);
        assert_eq!(
            decide(&StartInputs {
                headless: true,
                ..base
            }),
            Start::Auto
        );
    }

    /// The library reads these names case-insensitively on Windows, so the rule must see them.
    #[test]
    fn token_names_match_case_insensitively() {
        for name in [
            "llm_discovery_token_ollama",
            "Llm_Discovery_Token",
            "LLM_DISCOVERY_TOKEN_Ollama",
        ] {
            let env = [(name, "k")];
            for args in [&[][..], &["--scan"]] {
                let (app, start) = configured(args, &env);
                assert_eq!(start, Ok(Start::Manual), "{name} {args:?}");
                assert!(app.scope_warning, "{name}");
                assert!(app.banners.token.is_some(), "{name}");
            }
        }
        let bare = TokenInfo::from_vars(&vars(&[("llm_discovery_token_", "k")]));
        assert!(!bare.any());
    }

    fn configured(args: &[&str], env: &[(&str, &str)]) -> (App, Result<Start, String>) {
        let cli =
            Cli::try_parse_from(std::iter::once("llm-discovery-tui").chain(args.iter().copied()))
                .expect("cli");
        let mut app = App::new(120, 40);
        let start = configure(&mut app, &cli, &vars(env));
        (app, start)
    }

    #[test]
    fn configure_applies_flags_to_the_state() {
        let (app, start) = configured(
            &[
                "192.168.1.0/24,gpu1",
                "--preset",
                "quick",
                "--provider",
                "ollama",
                "--insecure",
            ],
            &[],
        );
        assert_eq!(start, Ok(Start::Auto));
        assert_eq!(app.targets_text, "192.168.1.0/24,gpu1");
        assert_eq!(app.preset, Preset::Quick);
        assert!(app.banners.insecure);
        assert_eq!(app.banners.token, None);
        assert!(!app.scope_warning);
        let enabled = app.enabled_providers();
        assert_eq!(enabled.len(), 1);
        assert_eq!(enabled[0].as_str(), "ollama");
    }

    /// Sec M4: only `LLM_DISCOVERY_TOKEN_OLLAMA` is set, no explicit targets.
    #[test]
    fn a_provider_token_alone_never_auto_starts_and_shows_the_scope_warning() {
        let env = [("LLM_DISCOVERY_TOKEN_OLLAMA", "k")];
        for args in [&[][..], &["--scan"]] {
            let (app, start) = configured(args, &env);
            assert_eq!(start, Ok(Start::Manual), "{args:?}");
            assert!(app.scope_warning);
            assert_eq!(app.banners.token.as_deref(), Some("[TOKEN: 1 providers]"));
        }
        // Explicit targets lift the rule.
        let (app, start) = configured(&["10.0.0.0/24"], &env);
        assert_eq!(start, Ok(Start::Auto));
        assert!(!app.scope_warning);
    }

    #[test]
    fn configure_rejects_bad_input_with_a_message() {
        let (_, start) = configured(&["--provider", "ollma"], &[]);
        assert!(
            start.expect_err("unknown provider").contains("ollama"),
            "did you mean"
        );
        let (_, start) = configured(&["10.0.0.0/99"], &[]);
        assert!(start.is_err());
        for bad in ["ollama", "ollama=0", "ollama=70000", "ollama=x", "ollma=5"] {
            let (_, start) = configured(&["--add-port", bad], &[]);
            assert!(start.is_err(), "{bad}");
        }
    }

    #[test]
    fn add_port_is_kept_for_the_providers_a_scan_uses() {
        let (app, start) = configured(
            &["--add-port", "ollama=11500", "--add-port", "vllm=8001"],
            &[],
        );
        assert_eq!(start, Ok(Start::Manual));
        assert_eq!(
            app.extra_ports,
            [(ProviderId::OLLAMA, 11500), (ProviderId::VLLM, 8001)]
        );
        let providers = crate::session::scan_providers(&app).expect("providers");
        let ollama = providers
            .enabled()
            .find(|d| d.id() == &ProviderId::OLLAMA)
            .expect("ollama");
        assert!(ollama.default_ports().contains(&11500));
    }

    #[test]
    fn scan_flag_starts_only_without_credentials() {
        let (_, start) = configured(&["--scan"], &[]);
        assert_eq!(start, Ok(Start::Auto));
        let (_, start) = configured(&[], &[]);
        assert_eq!(start, Ok(Start::Manual));
    }
}
