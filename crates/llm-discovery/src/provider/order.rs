//! Candidate ordering and emulation-guard resolution (TRD 3.7 identification algorithm).
//!
//! Pure functions over the registry and over already-evaluated outcomes. The identify stage owns
//! the requests; this module decides in which order providers are tried and what a guard result
//! means.

use std::collections::BTreeSet;

use super::dsl::{Rule, Strength};
use super::eval::Outcome;
use super::{ProviderDef, ProviderId, Providers};
use crate::model::Confidence;

impl ProviderDef {
    /// The Strong rules, in declaration order.
    pub(crate) fn strong_rules(&self) -> impl Iterator<Item = &Rule> {
        self.rules()
            .iter()
            .filter(|r| r.strength == Strength::Strong)
    }

    /// The Weak rules, in declaration order.
    pub(crate) fn weak_rules(&self) -> impl Iterator<Item = &Rule> {
        self.rules().iter().filter(|r| r.strength == Strength::Weak)
    }
}

/// The providers to try on one port, in order.
#[derive(Debug)]
pub(crate) struct Candidates<'a> {
    /// Whether the port belongs to some enabled provider, or a hint names one. An affine port
    /// takes the fast path; an unclaimed port takes the two-pass path.
    pub(crate) affine: bool,
    /// The hint's provider, then providers on this port, then the other non-affine-only
    /// providers, each group by priority then id. The fallback is not in this list.
    pub(crate) ordered: Vec<&'a ProviderDef>,
    /// The fallback, when it is enabled. Tried after every candidate.
    pub(crate) fallback: Option<&'a ProviderDef>,
}

/// One guard's evaluation against the endpoint.
#[derive(Debug, Clone)]
pub(crate) struct GuardEval {
    /// The guard provider.
    pub(crate) id: ProviderId,
    /// Whether the guard is enabled. A disabled guard still guards.
    pub(crate) enabled: bool,
    /// The guard's priority.
    pub(crate) priority: u16,
    /// What its Strong rules evaluated to together.
    pub(crate) outcome: Outcome,
    /// The name of the rule that matched, when `outcome` is a match.
    pub(crate) rule: Option<String>,
}

/// What the guards say about a matched candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum GuardVerdict {
    /// An enabled guard matched: the endpoint is that provider, `Confirmed`.
    Replaced {
        /// The guard that matched.
        provider: ProviderId,
        /// The rule that matched.
        rule: String,
    },
    /// A disabled guard matched: the real provider was deselected, so there is no endpoint.
    Suppressed {
        /// The deselected provider.
        provider: ProviderId,
    },
    /// The candidate stands.
    Stands {
        /// `Confirmed` for a Strong rule and no doubt, otherwise `Probable`.
        confidence: Confidence,
        /// A guard was blocked or unknown, so another provider may be behind the endpoint.
        ambiguous: bool,
        /// The guards that could not be ruled out.
        alternatives: Vec<ProviderId>,
    },
}

/// Applies the guard results to a matched candidate.
///
/// The guards are examined by priority then id. The first match wins; otherwise any blocked or
/// unknown guard makes the identification `Probable` and `ambiguous`.
pub(crate) fn resolve_guards(matched: Strength, guards: &[GuardEval]) -> GuardVerdict {
    let mut sorted: Vec<&GuardEval> = guards.iter().collect();
    sorted.sort_by(|a, b| (a.priority, &a.id).cmp(&(b.priority, &b.id)));

    if let Some(hit) = sorted.iter().find(|g| g.outcome == Outcome::Match) {
        return if hit.enabled {
            GuardVerdict::Replaced {
                provider: hit.id.clone(),
                rule: hit.rule.clone().unwrap_or_default(),
            }
        } else {
            GuardVerdict::Suppressed {
                provider: hit.id.clone(),
            }
        };
    }
    let alternatives: Vec<ProviderId> = sorted
        .iter()
        .filter(|g| matches!(g.outcome, Outcome::Blocked | Outcome::Unknown))
        .map(|g| g.id.clone())
        .collect();
    let ambiguous = !alternatives.is_empty();
    let confidence = if matched == Strength::Strong && !ambiguous {
        Confidence::Confirmed
    } else {
        Confidence::Probable
    };
    GuardVerdict::Stands {
        confidence,
        ambiguous,
        alternatives,
    }
}

impl Providers {
    /// The enabled fallback, when there is one.
    pub(crate) fn fallback(&self) -> Option<&ProviderDef> {
        self.enabled()
            .find(|d| d.id() == &ProviderId::OPENAI_COMPATIBLE)
    }

    /// The candidates for `port`, in the order they are tried.
    ///
    /// Disabled providers are never candidates. A hint's provider goes first when it is enabled.
    pub(crate) fn candidates(&self, port: u16, hint: Option<&ProviderId>) -> Candidates<'_> {
        let mut pool: Vec<&ProviderDef> = self
            .enabled()
            .filter(|d| d.id() != &ProviderId::OPENAI_COMPATIBLE)
            .collect();
        pool.sort_by(|a, b| (a.priority(), a.id()).cmp(&(b.priority(), b.id())));

        let affine = pool.iter().any(|d| d.default_ports().contains(&port)) || hint.is_some();
        let mut ordered: Vec<&ProviderDef> = Vec::with_capacity(pool.len());
        if let Some(hinted) = hint.and_then(|id| pool.iter().find(|d| d.id() == id)) {
            ordered.push(hinted);
        }
        let taken =
            |ordered: &[&ProviderDef], d: &ProviderDef| ordered.iter().any(|o| o.id() == d.id());
        for d in &pool {
            if d.default_ports().contains(&port) && !taken(&ordered, d) {
                ordered.push(d);
            }
        }
        for d in &pool {
            if !d.affine_only() && !taken(&ordered, d) {
                ordered.push(d);
            }
        }
        Candidates {
            affine,
            ordered,
            fallback: self.fallback(),
        }
    }

    /// The definitions that guard `id`: every registered definition, enabled or not, that
    /// declares it emulates `id`. Ordered by priority then id.
    pub(crate) fn guards_of(&self, id: &ProviderId) -> Vec<(&ProviderDef, bool)> {
        let mut guards: Vec<(&ProviderDef, bool)> = self
            .entries
            .iter()
            .filter(|(def, _)| def.emulates().contains(id))
            .map(|(def, enabled)| (def.as_ref(), *enabled))
            .collect();
        guards.sort_by(|a, b| (a.0.priority(), a.0.id()).cmp(&(b.0.priority(), b.0.id())));
        guards
    }

    /// The provider to name on an auth-gated endpoint: the first candidate on this port (or the
    /// hint) that was blocked.
    pub(crate) fn auth_guess(
        &self,
        port: u16,
        hint: Option<&ProviderId>,
        blocked: &BTreeSet<ProviderId>,
    ) -> Option<ProviderId> {
        self.candidates(port, hint)
            .ordered
            .into_iter()
            .filter(|d| hint.is_some_and(|h| h == d.id()) || d.default_ports().contains(&port))
            .find(|d| blocked.contains(d.id()))
            .map(|d| d.id().clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(c: &Candidates<'_>) -> Vec<String> {
        c.ordered.iter().map(|d| d.id().to_string()).collect()
    }

    fn guard(id: &str, enabled: bool, priority: u16, outcome: Outcome) -> GuardEval {
        GuardEval {
            id: ProviderId::custom(id).unwrap(),
            enabled,
            priority,
            outcome,
            rule: (outcome == Outcome::Match).then(|| format!("{id}_rule")),
        }
    }

    #[test]
    fn port_plan_is_the_documented_set_with_affinity() {
        let plan = Providers::builtin().port_plan();
        assert_eq!(
            plan.ports(),
            [
                1234, 3000, 4000, 5000, 5001, 8000, 8080, 9931, 9997, 11434, 30000
            ]
        );
        let on = |p| {
            plan.providers_on(p)
                .iter()
                .map(ProviderId::to_string)
                .collect::<Vec<_>>()
        };
        assert_eq!(on(8080), ["localai", "tgi", "llama_cpp"]);
        assert_eq!(on(3000), ["tgi"]);
        assert_eq!(on(9931), ["llama_cpp"]);
        assert_eq!(on(11434), ["ollama"]);
        assert!(on(80).is_empty(), "TGI is not on port 80");
    }

    #[test]
    fn every_builtin_port_puts_its_own_providers_first() {
        let registry = Providers::builtin();
        for port in registry.port_plan().ports() {
            let c = registry.candidates(*port, None);
            assert!(c.affine, "port {port}");
            let owners = registry.port_plan().providers_on(*port).len();
            let (head, tail) = c.ordered.split_at(owners);
            assert!(
                head.iter().all(|d| d.default_ports().contains(port)),
                "port {port}"
            );
            assert!(
                tail.iter().all(|d| !d.default_ports().contains(port)),
                "port {port}"
            );
            // Each group is in priority order.
            for group in [head, tail] {
                assert!(group.is_sorted_by_key(|d| d.priority()), "port {port}");
            }
            // The fallback is never in the list and is always offered last.
            assert!(
                c.ordered
                    .iter()
                    .all(|d| d.id() != &ProviderId::OPENAI_COMPATIBLE)
            );
            assert_eq!(
                c.fallback.map(ProviderDef::id),
                Some(&ProviderId::OPENAI_COMPATIBLE)
            );
        }
    }

    #[test]
    fn candidate_order_on_shared_and_single_ports() {
        let registry = Providers::builtin();
        assert_eq!(
            ids(&registry.candidates(8080, None)),
            [
                "localai",
                "tgi",
                "llama_cpp",
                "tabby_api",
                "koboldcpp",
                "litellm",
                "xinference",
                "sglang",
                "vllm",
                "lm_studio",
                "ollama"
            ]
        );
        assert_eq!(
            ids(&registry.candidates(11434, None)),
            [
                "ollama",
                "tabby_api",
                "koboldcpp",
                "localai",
                "litellm",
                "xinference",
                "sglang",
                "tgi",
                "llama_cpp",
                "vllm",
                "lm_studio"
            ]
        );
    }

    #[test]
    fn an_unclaimed_port_is_not_affine_and_uses_priority_order() {
        let registry = Providers::builtin();
        let c = registry.candidates(9999, None);
        assert!(!c.affine);
        assert_eq!(c.ordered.len(), 11);
        // Priorities are distinct among the built-ins, so sorted means strictly ascending.
        assert!(c.ordered.is_sorted_by_key(|d| d.priority()));
        assert_eq!(
            c.ordered.first().map(|d| d.id().as_str()),
            Some("tabby_api")
        );
    }

    #[test]
    fn a_hint_goes_first_and_makes_any_port_affine() {
        let registry = Providers::builtin();
        let c = registry.candidates(9999, Some(&ProviderId::OLLAMA));
        assert!(c.affine);
        assert_eq!(ids(&c).first().map(String::as_str), Some("ollama"));
        assert_eq!(c.ordered.len(), 11, "no duplicates");
        // A hint that is also affine is not repeated.
        let c = registry.candidates(11434, Some(&ProviderId::VLLM));
        assert_eq!(ids(&c).first().map(String::as_str), Some("vllm"));
        assert_eq!(ids(&c).get(1).map(String::as_str), Some("ollama"));
        assert_eq!(c.ordered.len(), 11);
    }

    #[test]
    fn disabled_providers_are_not_candidates_but_still_guard() {
        let registry = Providers::builtin()
            .without(ProviderId::KOBOLDCPP)
            .unwrap()
            .without(ProviderId::OLLAMA)
            .unwrap();
        let c = registry.candidates(11434, Some(&ProviderId::OLLAMA));
        assert!(ids(&c).iter().all(|i| i != "koboldcpp" && i != "ollama"));
        assert!(c.affine, "a hint still makes the port affine");
        let guards = registry.guards_of(&ProviderId::OLLAMA);
        let seen: Vec<_> = guards
            .iter()
            .map(|(d, on)| (d.id().to_string(), *on))
            .collect();
        assert_eq!(
            seen,
            [("koboldcpp".to_owned(), false), ("sglang".to_owned(), true)]
        );
    }

    #[test]
    fn disabling_the_fallback_removes_it() {
        let registry = Providers::builtin()
            .without(ProviderId::OPENAI_COMPATIBLE)
            .unwrap();
        assert!(registry.candidates(8000, None).fallback.is_none());
        assert!(registry.fallback().is_none());
    }

    #[test]
    fn guard_sets_equal_the_trd_table() {
        let registry = Providers::builtin();
        let guards = |id: &ProviderId| -> Vec<String> {
            registry
                .guards_of(id)
                .iter()
                .map(|(d, _)| d.id().to_string())
                .collect()
        };
        assert_eq!(guards(&ProviderId::OLLAMA), ["koboldcpp", "sglang"]);
        assert_eq!(guards(&ProviderId::LLAMA_CPP), ["tabby_api", "koboldcpp"]);
        assert_eq!(guards(&ProviderId::KOBOLDCPP), ["tabby_api"]);
        assert_eq!(guards(&ProviderId::VLLM), ["localai"]);
        for id in [
            ProviderId::TABBY_API,
            ProviderId::LOCALAI,
            ProviderId::XINFERENCE,
            ProviderId::SGLANG,
            ProviderId::TGI,
            ProviderId::LITELLM,
            ProviderId::LM_STUDIO,
            ProviderId::OPENAI_COMPATIBLE,
        ] {
            assert!(guards(&id).is_empty(), "{id}");
        }
    }

    #[test]
    fn guards_are_strong_rule_based() {
        // Every guard needs a Strong rule, or it could never confirm itself.
        let registry = Providers::builtin();
        for id in [
            ProviderId::OLLAMA,
            ProviderId::LLAMA_CPP,
            ProviderId::KOBOLDCPP,
            ProviderId::VLLM,
        ] {
            for (guard, _) in registry.guards_of(&id) {
                assert!(guard.strong_rules().count() > 0, "{}", guard.id());
            }
        }
    }

    #[test]
    fn an_enabled_matching_guard_replaces_the_candidate() {
        let verdict = resolve_guards(
            Strength::Weak,
            &[
                guard("sglang", true, 60, Outcome::Match),
                guard("koboldcpp", true, 20, Outcome::Miss),
            ],
        );
        assert_eq!(
            verdict,
            GuardVerdict::Replaced {
                provider: ProviderId::custom("sglang").unwrap(),
                rule: "sglang_rule".into()
            }
        );
    }

    #[test]
    fn the_lowest_priority_matching_guard_wins() {
        let verdict = resolve_guards(
            Strength::Weak,
            &[
                guard("sglang", true, 60, Outcome::Match),
                guard("koboldcpp", false, 20, Outcome::Match),
            ],
        );
        assert_eq!(
            verdict,
            GuardVerdict::Suppressed {
                provider: ProviderId::custom("koboldcpp").unwrap()
            }
        );
    }

    #[test]
    fn a_disabled_matching_guard_suppresses() {
        let verdict = resolve_guards(
            Strength::Strong,
            &[guard("koboldcpp", false, 20, Outcome::Match)],
        );
        assert!(matches!(verdict, GuardVerdict::Suppressed { .. }));
    }

    #[test]
    fn blocked_or_unknown_guards_make_it_probable_and_ambiguous() {
        for doubt in [Outcome::Blocked, Outcome::Unknown] {
            let verdict = resolve_guards(
                Strength::Strong,
                &[
                    guard("koboldcpp", true, 20, doubt),
                    guard("sglang", false, 60, Outcome::Miss),
                ],
            );
            assert_eq!(
                verdict,
                GuardVerdict::Stands {
                    confidence: Confidence::Probable,
                    ambiguous: true,
                    alternatives: vec![ProviderId::custom("koboldcpp").unwrap()],
                }
            );
        }
    }

    #[test]
    fn clean_guards_keep_the_rule_strength() {
        let all_miss = [guard("koboldcpp", true, 20, Outcome::Miss)];
        assert_eq!(
            resolve_guards(Strength::Strong, &all_miss),
            GuardVerdict::Stands {
                confidence: Confidence::Confirmed,
                ambiguous: false,
                alternatives: vec![]
            }
        );
        assert_eq!(
            resolve_guards(Strength::Weak, &all_miss),
            GuardVerdict::Stands {
                confidence: Confidence::Probable,
                ambiguous: false,
                alternatives: vec![]
            }
        );
        // No guards at all: the rule strength decides.
        assert_eq!(
            resolve_guards(Strength::Strong, &[]),
            GuardVerdict::Stands {
                confidence: Confidence::Confirmed,
                ambiguous: false,
                alternatives: vec![]
            }
        );
    }

    #[test]
    fn the_auth_guess_is_the_first_affine_blocked_provider() {
        let registry = Providers::builtin();
        let blocked = |ids: &[ProviderId]| ids.iter().cloned().collect::<BTreeSet<_>>();
        // Port 8080: LocalAI, TGI and llama.cpp are affine, in that order.
        let all = blocked(&[ProviderId::TGI, ProviderId::LLAMA_CPP, ProviderId::OLLAMA]);
        assert_eq!(registry.auth_guess(8080, None, &all), Some(ProviderId::TGI));
        // A blocked provider that is not affine to the port is never the guess.
        assert_eq!(
            registry.auth_guess(8080, None, &blocked(&[ProviderId::OLLAMA])),
            None
        );
        // An unclaimed port has no guess, unless a hint names the provider.
        assert_eq!(
            registry.auth_guess(9999, None, &blocked(&[ProviderId::VLLM])),
            None
        );
        assert_eq!(
            registry.auth_guess(9999, Some(&ProviderId::VLLM), &blocked(&[ProviderId::VLLM])),
            Some(ProviderId::VLLM)
        );
    }
}
