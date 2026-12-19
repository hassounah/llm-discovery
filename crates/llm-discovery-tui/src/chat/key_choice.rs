//! Which key the chat sends, and why it sometimes sends none (D34).
//!
//! The TUI sends exactly the key the scan used and nothing else. The decision is a pure function of the
//! record's `auth`, `credential_tier`, `tls` and provider, plus a lookup of one environment variable
//! whose name comes from [`credential_env_var`], the same helper the core's resolver is documented
//! against, so the notice, the key and the resolver cannot drift apart.
//!
//! A notice never shows a key value, its length, a prefix or a suffix. The key travels only in
//! [`ChatKey`], whose `Debug` is redacted.

use std::fmt;

use llm_discovery::{
    AuthStatus, CredentialTier, DiscoveredModel, ProviderId, TlsStatus, credential_env_var,
};

/// `{var}` in a notice is replaced by a variable name from [`credential_env_var`].
const VAR: &str = "{var}";
/// `{provider_var}` and `{global_var}` in the `Required` notice.
const PROVIDER_VAR: &str = "{provider_var}";
const GLOBAL_VAR: &str = "{global_var}";

/// First precedence: a key would be sent, but the server's certificate was not verified.
pub const NOTICE_UNVERIFIED_TLS: &str = "key not sent: this server's certificate was not verified. Pass --ca-file <file> to trust it, then reopen the chat.";
/// `Authenticated`, and the variable is unset or empty.
pub const NOTICE_UNSET: &str = "the scan used {var}, which is no longer set";
/// `Authenticated` with a tier that has no variable (set in code).
pub const NOTICE_PROGRAMMATIC: &str = "the scan used a programmatic key; the TUI cannot send it";
/// `Authenticated` or `Rejected` with no tier (an older cache).
pub const NOTICE_RESCAN: &str = "rescan with `s` to use a key";
/// `Required`, when the provider is known.
pub const NOTICE_REQUIRED: &str =
    "this server needs a key: set {provider_var} (or {global_var}) and press `s` to rescan";
/// `Required`, when the provider is not known.
pub const NOTICE_REQUIRED_NO_PROVIDER: &str =
    "this server needs a key: set {global_var} and press `s` to rescan";
/// `Rejected`, with a tier that has a variable.
pub const NOTICE_REJECTED: &str = "the key {var} was tried during the scan and refused";
/// `Rejected`, with a tier that has no variable.
pub const NOTICE_REJECTED_PROGRAMMATIC: &str =
    "the key given in code was tried during the scan and refused";

/// A key to send. `Debug` shows nothing of it.
#[derive(Clone, PartialEq, Eq)]
pub struct ChatKey(String);

impl ChatKey {
    /// The key, to hand to the backend.
    #[must_use]
    pub fn into_string(self) -> String {
        self.0
    }
}

impl fmt::Debug for ChatKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ChatKey(<redacted>)")
    }
}

/// The decision: the key to send, if any, and the notice to show, if any. Never both a key and a
/// notice.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct KeyChoice {
    /// The key to send.
    pub key: Option<ChatKey>,
    /// Why no key is sent, when the user needs to know.
    pub notice: Option<String>,
}

impl KeyChoice {
    fn none() -> Self {
        Self::default()
    }

    fn notice(text: String) -> Self {
        Self {
            key: None,
            notice: Some(text),
        }
    }
}

/// Decides the key for `model`. `env` looks one variable up; an unset or empty value is no value.
#[must_use]
pub fn choose(model: &DiscoveredModel, env: impl Fn(&str) -> Option<String>) -> KeyChoice {
    let endpoint = &model.endpoint;
    let provider = endpoint.provider.as_ref();
    match endpoint.auth {
        AuthStatus::Authenticated => match endpoint.credential_tier {
            None => KeyChoice::notice(NOTICE_RESCAN.to_owned()),
            Some(tier) => match credential_env_var(tier, provider) {
                None => KeyChoice::notice(NOTICE_PROGRAMMATIC.to_owned()),
                Some(var) => match env(&var).filter(|v| !v.is_empty()) {
                    None => KeyChoice::notice(NOTICE_UNSET.replace(VAR, &var)),
                    // The unverified-TLS row outranks the rest: a key is never sent over a connection
                    // whose certificate was not checked.
                    Some(_) if endpoint.tls == TlsStatus::Unverified => {
                        KeyChoice::notice(NOTICE_UNVERIFIED_TLS.to_owned())
                    }
                    Some(value) => KeyChoice {
                        key: Some(ChatKey(value)),
                        notice: None,
                    },
                },
            },
        },
        AuthStatus::Required => KeyChoice::notice(required_notice(provider)),
        AuthStatus::Rejected => match endpoint.credential_tier {
            None => KeyChoice::notice(NOTICE_RESCAN.to_owned()),
            Some(tier) => KeyChoice::notice(rejected_notice(tier, provider)),
        },
        // NotRequired and Unknown, which includes every hand-built record: no key, no notice. So does
        // any status added later: the safe answer to something unknown is to send nothing.
        _ => KeyChoice::none(),
    }
}

/// [`choose`] against the process environment. The loop reads the environment through its hooks
/// instead, so only a test asks for this.
#[cfg(test)]
#[must_use]
pub fn choose_from_env(model: &DiscoveredModel) -> KeyChoice {
    choose(model, |name| std::env::var(name).ok())
}

pub(super) fn required_notice(provider: Option<&ProviderId>) -> String {
    let global = credential_env_var(CredentialTier::Global, None).unwrap_or_default();
    match credential_env_var(CredentialTier::Provider, provider) {
        Some(provider_var) => NOTICE_REQUIRED
            .replace(PROVIDER_VAR, &provider_var)
            .replace(GLOBAL_VAR, &global),
        None => NOTICE_REQUIRED_NO_PROVIDER.replace(GLOBAL_VAR, &global),
    }
}

fn rejected_notice(tier: CredentialTier, provider: Option<&ProviderId>) -> String {
    match credential_env_var(tier, provider) {
        Some(var) => NOTICE_REJECTED.replace(VAR, &var),
        None => NOTICE_REJECTED_PROGRAMMATIC.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CANARY: &str = "s3cr3t-canary";

    fn model(
        auth: AuthStatus,
        tier: Option<CredentialTier>,
        tls: TlsStatus,
        provider: Option<&str>,
    ) -> DiscoveredModel {
        let mut m = DiscoveredModel::at("https://127.0.0.1:8443", "m").unwrap();
        m.endpoint.auth = auth;
        m.endpoint.credential_tier = tier;
        m.endpoint.tls = tls;
        m.endpoint.provider = provider.map(|p| p.parse().unwrap());
        m
    }

    fn env_with(name: &'static str, value: &'static str) -> impl Fn(&str) -> Option<String> {
        move |asked| (asked == name).then(|| value.to_owned())
    }

    fn no_env(_: &str) -> Option<String> {
        None
    }

    fn sent(choice: &KeyChoice) -> Option<&str> {
        choice.key.as_ref().map(|k| k.0.as_str())
    }

    #[test]
    fn provider_tier_with_the_variable_set_sends_its_value() {
        let m = model(
            AuthStatus::Authenticated,
            Some(CredentialTier::Provider),
            TlsStatus::Verified,
            Some("vllm"),
        );
        let c = choose(&m, env_with("LLM_DISCOVERY_TOKEN_VLLM", CANARY));
        assert_eq!(sent(&c), Some(CANARY));
        assert_eq!(c.notice, None);
    }

    #[test]
    fn global_tier_with_the_variable_set_sends_its_value() {
        let m = model(
            AuthStatus::Authenticated,
            Some(CredentialTier::Global),
            TlsStatus::Verified,
            Some("vllm"),
        );
        let c = choose(&m, env_with("LLM_DISCOVERY_TOKEN", CANARY));
        assert_eq!(sent(&c), Some(CANARY));
        assert_eq!(c.notice, None);
        // A provider variable does not stand in for the global one.
        let c = choose(&m, env_with("LLM_DISCOVERY_TOKEN_VLLM", CANARY));
        assert_eq!(c.key, None);
    }

    #[test]
    fn a_variable_that_is_unset_or_empty_sends_nothing_and_names_it() {
        let m = model(
            AuthStatus::Authenticated,
            Some(CredentialTier::Provider),
            TlsStatus::Verified,
            Some("vllm"),
        );
        let want = "the scan used LLM_DISCOVERY_TOKEN_VLLM, which is no longer set";
        for c in [
            choose(&m, no_env),
            choose(&m, env_with("LLM_DISCOVERY_TOKEN_VLLM", "")),
        ] {
            assert_eq!(c.key, None);
            assert_eq!(c.notice.as_deref(), Some(want));
        }
        let g = model(
            AuthStatus::Authenticated,
            Some(CredentialTier::Global),
            TlsStatus::Verified,
            None,
        );
        assert_eq!(
            choose(&g, no_env).notice.as_deref(),
            Some("the scan used LLM_DISCOVERY_TOKEN, which is no longer set")
        );
    }

    #[test]
    fn a_programmatic_tier_sends_nothing_even_when_a_variable_is_set() {
        for tier in [
            CredentialTier::Endpoint,
            CredentialTier::Host,
            CredentialTier::Net,
        ] {
            let m = model(
                AuthStatus::Authenticated,
                Some(tier),
                TlsStatus::Verified,
                Some("vllm"),
            );
            let c = choose(&m, |_| Some(CANARY.to_owned()));
            assert_eq!(c.key, None, "{tier:?}");
            assert_eq!(
                c.notice.as_deref(),
                Some("the scan used a programmatic key; the TUI cannot send it")
            );
        }
    }

    #[test]
    fn a_provider_tier_without_a_provider_is_programmatic() {
        let m = model(
            AuthStatus::Authenticated,
            Some(CredentialTier::Provider),
            TlsStatus::Verified,
            None,
        );
        let c = choose(&m, |_| Some(CANARY.to_owned()));
        assert_eq!(c.key, None);
        assert_eq!(c.notice.as_deref(), Some(NOTICE_PROGRAMMATIC));
    }

    #[test]
    fn authenticated_with_no_tier_asks_for_a_rescan() {
        let m = model(AuthStatus::Authenticated, None, TlsStatus::Verified, None);
        let c = choose(&m, |_| Some(CANARY.to_owned()));
        assert_eq!(c.key, None);
        assert_eq!(c.notice.as_deref(), Some("rescan with `s` to use a key"));
    }

    #[test]
    fn a_provider_but_no_tier_sends_no_key_even_if_the_provider_variable_is_set() {
        // What the scan records when a guessed provider's key found another provider: the tier is
        // withheld, and the TUI must not rebuild a variable from the final provider.
        let m = model(
            AuthStatus::Authenticated,
            None,
            TlsStatus::Verified,
            Some("litellm"),
        );
        let c = choose(&m, |_| Some(CANARY.to_owned()));
        assert_eq!(c.key, None);
        assert_eq!(c.notice.as_deref(), Some(NOTICE_RESCAN));
    }

    #[test]
    fn required_names_both_variables_from_the_helper() {
        let m = model(
            AuthStatus::Required,
            None,
            TlsStatus::Verified,
            Some("vllm"),
        );
        let c = choose(&m, |_| Some(CANARY.to_owned()));
        assert_eq!(c.key, None);
        assert_eq!(
            c.notice.as_deref(),
            Some(
                "this server needs a key: set LLM_DISCOVERY_TOKEN_VLLM (or LLM_DISCOVERY_TOKEN) and press `s` to rescan"
            )
        );
        // The tier does not matter.
        let m = model(
            AuthStatus::Required,
            Some(CredentialTier::Global),
            TlsStatus::Verified,
            Some("vllm"),
        );
        assert_eq!(
            choose(&m, no_env).notice.as_deref().map(str::len),
            c.notice.as_deref().map(str::len)
        );
    }

    #[test]
    fn required_without_a_provider_names_only_the_global_variable() {
        let m = model(AuthStatus::Required, None, TlsStatus::Verified, None);
        assert_eq!(
            choose(&m, no_env).notice.as_deref(),
            Some("this server needs a key: set LLM_DISCOVERY_TOKEN and press `s` to rescan")
        );
    }

    #[test]
    fn rejected_names_the_variable_that_was_refused() {
        let m = model(
            AuthStatus::Rejected,
            Some(CredentialTier::Provider),
            TlsStatus::Verified,
            Some("vllm"),
        );
        let c = choose(&m, |_| Some(CANARY.to_owned()));
        assert_eq!(c.key, None);
        assert_eq!(
            c.notice.as_deref(),
            Some("the key LLM_DISCOVERY_TOKEN_VLLM was tried during the scan and refused")
        );
        let g = model(
            AuthStatus::Rejected,
            Some(CredentialTier::Global),
            TlsStatus::Verified,
            None,
        );
        assert_eq!(
            choose(&g, no_env).notice.as_deref(),
            Some("the key LLM_DISCOVERY_TOKEN was tried during the scan and refused")
        );
    }

    #[test]
    fn rejected_with_a_programmatic_tier_names_no_variable() {
        let m = model(
            AuthStatus::Rejected,
            Some(CredentialTier::Host),
            TlsStatus::Verified,
            Some("vllm"),
        );
        assert_eq!(
            choose(&m, no_env).notice.as_deref(),
            Some("the key given in code was tried during the scan and refused")
        );
    }

    #[test]
    fn rejected_with_no_tier_names_no_variable() {
        let m = model(
            AuthStatus::Rejected,
            None,
            TlsStatus::Verified,
            Some("vllm"),
        );
        let c = choose(&m, |_| Some(CANARY.to_owned()));
        assert_eq!(c.key, None);
        assert_eq!(c.notice.as_deref(), Some("rescan with `s` to use a key"));
        assert!(!c.notice.unwrap().contains("LLM_DISCOVERY"));
    }

    #[test]
    fn not_required_and_unknown_send_nothing_and_say_nothing() {
        for auth in [AuthStatus::NotRequired, AuthStatus::Unknown] {
            for tier in [
                None,
                Some(CredentialTier::Global),
                Some(CredentialTier::Provider),
            ] {
                let m = model(auth, tier, TlsStatus::Verified, Some("vllm"));
                let c = choose(&m, |_| Some(CANARY.to_owned()));
                assert_eq!(c, KeyChoice::none(), "{auth:?} {tier:?}");
            }
        }
    }

    #[test]
    fn a_hand_built_record_never_gets_a_key() {
        let m = DiscoveredModel::at("http://127.0.0.1:11434", "m").unwrap();
        assert_eq!(m.endpoint.auth, AuthStatus::Unknown);
        assert_eq!(choose(&m, |_| Some(CANARY.to_owned())), KeyChoice::none());
    }

    #[test]
    fn unverified_tls_blocks_the_key_and_never_suggests_insecure() {
        for tier in [CredentialTier::Provider, CredentialTier::Global] {
            let m = model(
                AuthStatus::Authenticated,
                Some(tier),
                TlsStatus::Unverified,
                Some("vllm"),
            );
            let c = choose(&m, |_| Some(CANARY.to_owned()));
            assert_eq!(c.key, None, "{tier:?}");
            assert_eq!(
                c.notice.as_deref(),
                Some(
                    "key not sent: this server's certificate was not verified. Pass --ca-file <file> to trust it, then reopen the chat."
                )
            );
        }
        assert!(!NOTICE_UNVERIFIED_TLS.contains("insecure"));
    }

    #[test]
    fn the_tls_row_only_applies_when_a_key_would_have_been_sent() {
        // Nothing to send: the other row's notice wins, so the user is told the real first problem.
        let m = model(
            AuthStatus::Authenticated,
            Some(CredentialTier::Provider),
            TlsStatus::Unverified,
            Some("vllm"),
        );
        assert_eq!(
            choose(&m, no_env).notice.as_deref(),
            Some("the scan used LLM_DISCOVERY_TOKEN_VLLM, which is no longer set")
        );
        // And a server that wants no key is not told about keys.
        let m = model(AuthStatus::NotRequired, None, TlsStatus::Unverified, None);
        assert_eq!(choose(&m, |_| Some(CANARY.to_owned())), KeyChoice::none());
    }

    #[test]
    fn other_tls_states_do_not_block_the_key() {
        for tls in [TlsStatus::None, TlsStatus::Verified] {
            let m = model(
                AuthStatus::Authenticated,
                Some(CredentialTier::Global),
                tls,
                None,
            );
            let c = choose(&m, env_with("LLM_DISCOVERY_TOKEN", CANARY));
            assert_eq!(sent(&c), Some(CANARY));
        }
    }

    #[test]
    fn no_notice_or_debug_output_ever_contains_the_key() {
        let mut shown = vec![
            NOTICE_UNVERIFIED_TLS.to_owned(),
            NOTICE_UNSET.to_owned(),
            NOTICE_PROGRAMMATIC.to_owned(),
            NOTICE_RESCAN.to_owned(),
            NOTICE_REQUIRED.to_owned(),
            NOTICE_REQUIRED_NO_PROVIDER.to_owned(),
            NOTICE_REJECTED.to_owned(),
            NOTICE_REJECTED_PROGRAMMATIC.to_owned(),
        ];
        let auths = [
            AuthStatus::Authenticated,
            AuthStatus::Required,
            AuthStatus::Rejected,
            AuthStatus::NotRequired,
            AuthStatus::Unknown,
        ];
        let tiers = [
            None,
            Some(CredentialTier::Endpoint),
            Some(CredentialTier::Host),
            Some(CredentialTier::Net),
            Some(CredentialTier::Provider),
            Some(CredentialTier::Global),
        ];
        let tlses = [TlsStatus::None, TlsStatus::Verified, TlsStatus::Unverified];
        for auth in auths {
            for tier in tiers {
                for tls in &tlses {
                    for provider in [None, Some("vllm")] {
                        let m = model(auth, tier, tls.clone(), provider);
                        let c = choose(&m, |_| Some(CANARY.to_owned()));
                        shown.push(format!("{c:?}"));
                        shown.extend(c.notice);
                    }
                }
            }
        }
        for text in shown {
            assert!(!text.contains(CANARY), "{text}");
            assert!(!text.contains("s3cr3t"), "{text}");
        }
    }

    #[test]
    fn the_key_debug_is_redacted_and_the_value_round_trips() {
        let m = model(
            AuthStatus::Authenticated,
            Some(CredentialTier::Global),
            TlsStatus::Verified,
            None,
        );
        let c = choose(&m, env_with("LLM_DISCOVERY_TOKEN", CANARY));
        let key = c.key.clone().unwrap();
        assert_eq!(format!("{key:?}"), "ChatKey(<redacted>)");
        assert!(!format!("{c:?}").contains(CANARY));
        assert_eq!(key.into_string(), CANARY);
    }

    #[test]
    fn the_variable_names_come_from_the_core_helper() {
        let id: ProviderId = "vllm".parse().unwrap();
        let provider = credential_env_var(CredentialTier::Provider, Some(&id)).unwrap();
        let global = credential_env_var(CredentialTier::Global, None).unwrap();
        let notice = required_notice(Some(&id));
        assert!(
            notice.contains(&provider) && notice.contains(&global),
            "{notice}"
        );
        // No `{...}` placeholder is left in any notice.
        for text in [
            notice,
            required_notice(None),
            rejected_notice(CredentialTier::Provider, Some(&id)),
            rejected_notice(CredentialTier::Global, None),
            rejected_notice(CredentialTier::Net, None),
        ] {
            assert!(!text.contains('{') && !text.contains('}'), "{text}");
        }
    }

    #[test]
    fn choose_from_env_reads_the_process_environment_by_name() {
        // A variable name that cannot exist, so the real environment has nothing under it: the
        // programmatic and no-tier rows never look anything up, and an Endpoint tier is one of them.
        let m = model(
            AuthStatus::Authenticated,
            Some(CredentialTier::Endpoint),
            TlsStatus::Verified,
            None,
        );
        assert_eq!(choose_from_env(&m).key, None);
        let h = DiscoveredModel::at("http://127.0.0.1:11434", "m").unwrap();
        assert_eq!(choose_from_env(&h), KeyChoice::none());
    }
}
