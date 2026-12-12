//! T3 Identify: which provider answers on an open port (TRD 3.6.4).
//!
//! [`identify_endpoint`] runs the liveness gate, the scheme fallback, the candidate evaluation with
//! guard resolution, the credential path, and then the version and the model list. It is a plain
//! async function over a [`Transport`]: it returns the endpoint, its basic model cards and the
//! events in emission order, and leaves channels and permits to its caller. Every request goes
//! through one [`Fetcher`], so the deadline and the request budget cover all of them.

use std::collections::BTreeSet;
use std::net::IpAddr;
use std::sync::Arc;

use futures_util::future::join_all;
use serde_json::Value;
use tokio::sync::Semaphore;
use url::Url;

use super::fetcher::{Bounds, Counters, Failure, Fetcher, Resp};
use super::stage::HostCtx;
use crate::cancel::CancelToken;
use crate::capability::Capability;
use crate::credentials::{Credential, CredentialTier, EligibilityCtx, HintKind, resolve};
use crate::event::{CredentialOutcome, ScanEvent, ScanWarning};
use crate::http::transport::{
    BodyClass, Fetched, Method, Origin, RequestSpec, Scheme, TlsFailure, Transport,
};
use crate::model::{
    AuthStatus, Confidence, DiscoveredEndpoint, DiscoveredModel, Identification, LoadState,
    ModelCard, Source, TlsStatus,
};
use crate::options::ScanOptions;
use crate::provider::apply::apply_fields;
use crate::provider::dsl::{Check, Method as DslMethod, ModelListSpec, Request, Rule, Strength};
use crate::provider::eval::{Outcome, coerce_string, evaluate_check};
use crate::provider::order::{GuardEval, GuardVerdict, resolve_guards};
use crate::provider::{ProviderDef, ProviderId, Providers};
use crate::sanitize::{sanitize_display, valid_id};
use crate::target::HostRef;

/// What Identify and Enrich share.
pub(crate) struct Env<'a> {
    /// The transport.
    pub(crate) transport: &'a dyn Transport,
    /// The provider registry.
    pub(crate) providers: &'a Providers,
    /// The scan options.
    pub(crate) options: &'a ScanOptions,
    /// The scan's cancel token.
    pub(crate) cancel: &'a CancelToken,
    /// The global HTTP permit pool, when the driver supplies one.
    pub(crate) global_http: Option<Arc<Semaphore>>,
}

/// One open port to identify.
#[derive(Debug, Clone)]
pub(crate) struct Target {
    /// The host.
    pub(crate) host: HostRef,
    /// The port.
    pub(crate) port: u16,
    /// Every address the origin may connect to. Empty means just `host.ip`.
    pub(crate) pin: Vec<IpAddr>,
    /// An explicit scheme from a hint or probe URL. It disables the https fallback.
    pub(crate) scheme: Option<Scheme>,
    /// The hinted provider.
    pub(crate) provider_hint: Option<ProviderId>,
    /// How the endpoint reached the scan.
    pub(crate) hint_kind: HintKind,
    /// How it was found.
    pub(crate) source: Source,
    /// Covered by the targets (or probed directly) and past the address guard.
    pub(crate) in_scope: bool,
    /// A hint whose address lies outside the target intervals.
    pub(crate) out_of_target: bool,
}

/// An endpoint Identify reports, with what Enrich needs.
#[derive(Debug, Clone)]
pub(crate) struct Identified {
    /// The origin requests go to.
    pub(crate) origin: Origin,
    /// The endpoint.
    pub(crate) endpoint: DiscoveredEndpoint,
    /// The basic model cards.
    pub(crate) models: Vec<ModelCard>,
    /// The credential that was accepted, for Enrich to keep using.
    pub(crate) credential: Option<Credential>,
}

/// Why no endpoint is reported.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Ended {
    /// Nothing answered over http or https.
    NoResponse(Failure),
    /// HTTP answered but no provider matched.
    NotIdentified,
    /// A disabled provider's guard matched: the user deselected the real provider.
    Suppressed(ProviderId),
    /// The identify deadline passed before an endpoint could be reported.
    Deadline,
    /// The scan was cancelled.
    Cancelled,
}

/// What Identify did for one port.
#[derive(Debug)]
pub(crate) struct IdentifyReport {
    /// The endpoint, or why there is none.
    pub(crate) result: Result<Identified, Ended>,
    /// The events, in the order they are emitted.
    pub(crate) events: Vec<ScanEvent>,
    /// The request counters.
    pub(crate) counters: Counters,
    /// A request was given up because the scan's memory budget was full, so the result may be
    /// missing what a quieter moment would have found.
    pub(crate) memory_exhausted: bool,
}

/// Converts a DSL request into a transport request.
pub(crate) fn request_spec(req: &Request) -> RequestSpec {
    match req.method {
        DslMethod::Get => RequestSpec {
            method: Method::Get,
            path: req.path.clone(),
            body: None,
        },
        DslMethod::Post => RequestSpec {
            method: Method::PostJson,
            path: req.path.clone(),
            body: req.body.as_ref().and_then(|b| serde_json::to_vec(b).ok()),
        },
    }
}

/// The origin of a target for `scheme`.
pub(crate) fn origin_for(target: &Target, scheme: Scheme) -> Origin {
    let pin = if target.pin.is_empty() {
        vec![target.host.ip]
    } else {
        target.pin.clone()
    };
    Origin {
        scheme,
        host: target
            .host
            .hostname
            .clone()
            .unwrap_or_else(|| target.host.ip.to_string()),
        port: target.port,
        pin,
    }
}

/// The URL of an origin: `scheme://host[:port]/`. `None` when the host text is not a valid host.
pub(crate) fn origin_url(origin: &Origin) -> Option<Url> {
    let scheme = match origin.scheme {
        Scheme::Http => "http",
        Scheme::Https => "https",
    };
    let host = match origin.host.parse::<IpAddr>() {
        Ok(IpAddr::V6(v6)) => format!("[{v6}]"),
        _ => origin.host.clone(),
    };
    Url::parse(&format!("{scheme}://{host}:{}/", origin.port)).ok()
}

/// The URL an Identify task works on, for reports about it. `None` when the host is unusable.
pub(crate) fn target_url(target: &Target) -> Option<Url> {
    let scheme = target.scheme.unwrap_or(if target.port == 443 {
        Scheme::Https
    } else {
        Scheme::Http
    });
    origin_url(&origin_for(target, scheme))
}

/// The sanitized text of a TLS failure.
pub(crate) fn tls_reason(failure: &TlsFailure) -> String {
    match failure {
        TlsFailure::UnknownIssuer => "certificate issuer is not trusted".to_owned(),
        TlsFailure::NameMismatch => "certificate does not match the host name".to_owned(),
        TlsFailure::Expired => "certificate has expired or is not yet valid".to_owned(),
        TlsFailure::Other(text) => sanitize_display(text).into_owned(),
    }
}

/// Identifies the provider behind one open port and lists its models.
pub(crate) async fn identify_endpoint(
    env: &Env<'_>,
    target: &Target,
    host: Arc<HostCtx>,
) -> IdentifyReport {
    let limits = &env.options.limits;
    let bounds = Bounds {
        deadline: env.options.identify_deadline,
        budget: limits.identify_request_budget,
        timeout: env.options.identify_timeout,
        retries: limits.retries,
        cache_bytes: limits.endpoint_cache_bytes,
    };
    let first = target.scheme.unwrap_or(if target.port == 443 {
        Scheme::Https
    } else {
        Scheme::Http
    });
    let base = Fetcher::new(
        env.transport,
        origin_for(target, first),
        host,
        env.global_http.clone(),
        env.cancel,
        bounds,
    );
    let mut events = Vec::new();
    let result = run(env, target, &base, &mut events).await;
    let counters = base.counters();
    let result = match result {
        Ok(found) => Ok(found),
        Err(Ended::NoResponse(_)) if counters.deadline_hit => Err(Ended::Deadline),
        Err(other) => Err(other),
    };
    if let Some(url) = origin_url(base.origin()).filter(|_| counters.deadline_hit) {
        events.push(ScanEvent::Warning(
            ScanWarning::EndpointError {
                url,
                stage: Capability::Identify,
                message: "deadline".to_owned(),
            }
            .sanitized(),
        ));
    }
    if let Some(url) = origin_url(base.origin()) {
        events.extend(
            base.pressure_warnings(&url, Capability::Identify)
                .into_iter()
                .map(ScanEvent::Warning),
        );
    }
    IdentifyReport {
        result,
        events,
        counters,
        memory_exhausted: base.memory_exhausted(),
    }
}

enum Gate<'a> {
    Open {
        view: Fetcher<'a>,
        root: Arc<Fetched>,
    },
    TlsFailed {
        origin: Origin,
        failure: TlsFailure,
    },
    Closed(Failure),
    Halted(Resp),
}

/// The liveness gate and scheme selection (TRD 3.6.4, steps 1 to 5).
async fn gate<'a>(env: &Env<'a>, target: &Target, base: &Fetcher<'a>) -> Gate<'a> {
    let root = RequestSpec {
        method: Method::Get,
        path: "/".to_owned(),
        body: None,
    };
    let explicit = target.scheme.is_some();
    let first_plain = base.origin().scheme == Scheme::Http;
    let try_secure = !explicit && first_plain;
    let first = base.fetch(&root, BodyClass::Fingerprint, false).await;
    let kept_plain = match &first {
        // Plaintext to a TLS port: the answer is an HTTP status, but not one from the provider.
        Resp::Ok(f) if try_secure && matches!(f.status, 400 | 426) => Some(Arc::clone(f)),
        Resp::Ok(f) => {
            return Gate::Open {
                view: base.with_origin(base.origin().clone()),
                root: Arc::clone(f),
            };
        }
        Resp::Failed(Failure::Tls(t)) => {
            return Gate::TlsFailed {
                origin: base.origin().clone(),
                failure: t.clone(),
            };
        }
        Resp::Failed(Failure::Protocol) if try_secure => None,
        // Some TLS servers wait silently for a ClientHello; only worth a second attempt when the
        // deadline leaves room for it.
        Resp::Failed(Failure::Timeout)
            if try_secure && base.remaining() >= env.options.identify_timeout =>
        {
            None
        }
        Resp::Failed(f) => return Gate::Closed(f.clone()),
        other => return Gate::Halted(other.clone()),
    };
    let secure = base.with_origin(Origin {
        scheme: Scheme::Https,
        ..base.origin().clone()
    });
    match secure.fetch(&root, BodyClass::Fingerprint, false).await {
        Resp::Ok(f) => Gate::Open {
            view: secure,
            root: f,
        },
        Resp::Failed(Failure::Tls(t)) => Gate::TlsFailed {
            origin: secure.origin().clone(),
            failure: t,
        },
        other => match (kept_plain, other) {
            (Some(f), _) => Gate::Open {
                view: base.with_origin(base.origin().clone()),
                root: f,
            },
            (None, Resp::Failed(f)) => Gate::Closed(f),
            (None, halted) => Gate::Halted(halted),
        },
    }
}

fn halted(resp: &Resp) -> Ended {
    match resp {
        Resp::Cancelled => Ended::Cancelled,
        _ => Ended::Deadline,
    }
}

fn halt_reason(view: &Fetcher<'_>) -> Ended {
    if view.counters().deadline_hit {
        Ended::Deadline
    } else {
        Ended::Cancelled
    }
}

// ---- rule evaluation -------------------------------------------------------------------------

/// The body cap class of a check's request. A check that reads one of the provider's model-list
/// paths, or the OpenAI `/models` path, gets the model-list cap: a long list would otherwise be
/// refused at the fingerprint cap and the server not identified (PR #18 review M2). It is also the
/// class of the later list fetch of the same request, so the fetcher's cache answers that one and the
/// path is requested once.
fn check_class(def: &ProviderDef, request: &Request) -> BodyClass {
    let openai_models = format!("{}/models", def.openai_base_path());
    let is_list = request.method == DslMethod::Get
        && (request.path == openai_models
            || def
                .model_lists()
                .iter()
                .any(|l| l.request.method == DslMethod::Get && l.request.path == request.path));
    if is_list {
        BodyClass::List
    } else {
        BodyClass::Fingerprint
    }
}

async fn check_outcome(view: &Fetcher<'_>, def: &ProviderDef, check: &Check) -> Outcome {
    let class = check_class(def, &check.request);
    match view.fetch(&request_spec(&check.request), class, true).await {
        Resp::Ok(response) => evaluate_check(check, &response),
        _ => Outcome::Unknown,
    }
}

/// A rule's checks, ANDed. A `Miss` stops the evaluation, so a non-matching server is not asked
/// more than it has to be.
async fn rule_outcome(view: &Fetcher<'_>, def: &ProviderDef, rule: &Rule) -> Outcome {
    let mut seen = Vec::with_capacity(rule.checks.len());
    for check in &rule.checks {
        let outcome = check_outcome(view, def, check).await;
        if outcome == Outcome::Miss {
            return Outcome::Miss;
        }
        seen.push(outcome);
    }
    Outcome::all_of(seen)
}

/// A provider's rules, ORed, stopping at the first match.
async fn rules_outcome<'d>(
    view: &Fetcher<'_>,
    def: &ProviderDef,
    rules: impl Iterator<Item = &'d Rule>,
) -> (Outcome, Option<&'d Rule>) {
    let mut seen = Vec::new();
    for rule in rules {
        let outcome = rule_outcome(view, def, rule).await;
        if outcome == Outcome::Match {
            return (outcome, Some(rule));
        }
        seen.push(outcome);
    }
    (Outcome::any_of(seen), None)
}

struct Matched<'d> {
    def: &'d ProviderDef,
    rule: &'d Rule,
}

#[derive(Default)]
struct Search<'d> {
    found: Option<Matched<'d>>,
    blocked: BTreeSet<ProviderId>,
}

impl<'d> Search<'d> {
    /// Records one evaluation. Returns `true` when it matched, which ends the search.
    fn absorb(&mut self, def: &'d ProviderDef, outcome: Outcome, rule: Option<&'d Rule>) -> bool {
        match outcome {
            Outcome::Match => {
                self.found = rule.map(|rule| Matched { def, rule });
                self.found.is_some()
            }
            Outcome::Blocked => {
                self.blocked.insert(def.id().clone());
                false
            }
            Outcome::Miss | Outcome::Unknown => false,
        }
    }
}

/// Evaluates `defs` in order. On an affine port each provider's Strong rules and then its Weak
/// rules run before the next provider; on an unclaimed port every Strong rule runs first, then
/// every Weak rule (TRD 3.6.4, "Algorithm").
async fn search<'d>(view: &Fetcher<'_>, defs: &[&'d ProviderDef], two_pass: bool) -> Search<'d> {
    let mut found = Search::default();
    if two_pass {
        'passes: for strength in [Strength::Strong, Strength::Weak] {
            for def in defs {
                if view.halted() {
                    break 'passes;
                }
                let rules = def.rules().iter().filter(|r| r.strength == strength);
                let (outcome, rule) = rules_outcome(view, def, rules).await;
                if found.absorb(def, outcome, rule) {
                    break 'passes;
                }
            }
        }
    } else {
        for def in defs {
            if view.halted() {
                break;
            }
            let (strong, rule) = rules_outcome(view, def, def.strong_rules()).await;
            if found.absorb(def, strong, rule) {
                break;
            }
            let (weak, rule) = rules_outcome(view, def, def.weak_rules()).await;
            if found.absorb(def, weak, rule) {
                break;
            }
        }
    }
    found
}

/// The guards of the matched provider, evaluated concurrently on their Strong rules.
async fn guard_evals(
    view: &Fetcher<'_>,
    providers: &Providers,
    provider: &ProviderDef,
) -> Vec<GuardEval> {
    let guards = providers.guards_of(provider.id());
    join_all(guards.iter().map(|(def, enabled)| async move {
        let (outcome, rule) = rules_outcome(view, def, def.strong_rules()).await;
        GuardEval {
            id: def.id().clone(),
            enabled: *enabled,
            priority: def.priority(),
            outcome,
            rule: rule.map(|r| r.name.clone()),
        }
    }))
    .await
}

/// A matched provider after guard resolution.
struct Settled<'d> {
    def: &'d ProviderDef,
    rule: String,
    public: bool,
    confidence: Confidence,
    ambiguous: bool,
    alternatives: Vec<ProviderId>,
}

enum Settle<'d> {
    Endpoint(Settled<'d>),
    Suppressed(ProviderId),
}

async fn settle<'d>(
    view: &Fetcher<'_>,
    providers: &'d Providers,
    matched: Matched<'d>,
) -> Settle<'d> {
    let evals = guard_evals(view, providers, matched.def).await;
    match resolve_guards(matched.rule.strength, &evals) {
        GuardVerdict::Suppressed { provider } => Settle::Suppressed(provider),
        GuardVerdict::Replaced { provider, rule } => {
            let def = providers.get(&provider).unwrap_or(matched.def);
            let public = def.rules().iter().any(|r| r.name == rule && r.public);
            Settle::Endpoint(Settled {
                def,
                rule,
                public,
                confidence: Confidence::Confirmed,
                ambiguous: false,
                alternatives: Vec::new(),
            })
        }
        GuardVerdict::Stands {
            confidence,
            ambiguous,
            alternatives,
        } => Settle::Endpoint(Settled {
            def: matched.def,
            rule: matched.rule.name.clone(),
            public: matched.rule.public,
            confidence,
            ambiguous,
            alternatives,
        }),
    }
}

// ---- the endpoint ----------------------------------------------------------------------------

struct Facts<'t> {
    target: &'t Target,
    origin: Origin,
    url: Url,
    tls: TlsStatus,
}

impl<'t> Facts<'t> {
    fn new(target: &'t Target, origin: Origin, tls: TlsStatus) -> Option<Self> {
        let url = origin_url(&origin)?;
        Some(Self {
            target,
            origin,
            url,
            tls,
        })
    }

    fn endpoint(
        &self,
        def: Option<&ProviderDef>,
        identification: Identification,
        auth: AuthStatus,
    ) -> DiscoveredEndpoint {
        let base_url = self.url.clone();
        let openai_base_url = def.map(|d| {
            let mut url = base_url.clone();
            url.set_path(d.openai_base_path());
            url
        });
        DiscoveredEndpoint {
            base_url,
            openai_base_url,
            host: self.target.host.clone(),
            port: self.target.port,
            provider: def.map(|d| d.id().clone()),
            provider_name: def.map(|d| sanitize_display(d.display_name()).into_owned()),
            version: None,
            identification,
            auth,
            tls: self.tls.clone(),
            source: self.target.source,
            credential_tier: None,
            also_reachable_at: Vec::new(),
        }
    }

    fn eligibility<'e>(
        &'e self,
        provider: Option<&'e ProviderId>,
        confidence: Confidence,
        public: bool,
        ambiguous: bool,
        allow_unverified_tls: bool,
    ) -> EligibilityCtx<'e> {
        EligibilityCtx {
            hostname: self.target.host.hostname.as_deref(),
            ip: self.target.host.ip,
            port: self.target.port,
            in_scope: self.target.in_scope,
            hint_kind: self.target.hint_kind,
            out_of_target: self.target.out_of_target,
            provider,
            confidence,
            public,
            ambiguous,
            tls: &self.tls,
            allow_unverified_tls,
        }
    }
}

fn identification(
    confidence: Confidence,
    rule: Option<String>,
    ambiguous: bool,
    alternatives: Vec<ProviderId>,
) -> Identification {
    Identification {
        confidence,
        rule,
        ambiguous,
        alternatives,
    }
}

/// The audit record of a credential being presented: the `CredentialPresented` warning, and the
/// always-on log line in the fixed format `credential presented: tier=<tier> plaintext=<bool>
/// outcome=<..>`. The line names the tier and outcome only; the URL is a structured field and the
/// credential itself is never passed to the logger.
fn presented(facts: &Facts<'_>, tier: CredentialTier, outcome: CredentialOutcome) -> ScanEvent {
    let plaintext = facts.origin.scheme == Scheme::Http;
    let tier_name = match tier {
        CredentialTier::Endpoint => "endpoint",
        CredentialTier::Host => "host",
        CredentialTier::Net => "net",
        CredentialTier::Provider => "provider",
        CredentialTier::Global => "global",
    };
    let outcome_name = match outcome {
        CredentialOutcome::Authenticated => "authenticated",
        CredentialOutcome::Rejected => "rejected",
    };
    tracing::warn!(
        url = %facts.url,
        "credential presented: tier={tier_name} plaintext={plaintext} outcome={outcome_name}"
    );
    ScanEvent::Warning(
        ScanWarning::CredentialPresented {
            url: facts.url.clone(),
            tier,
            plaintext,
            outcome,
        }
        .sanitized(),
    )
}

async fn run<'a>(
    env: &Env<'a>,
    target: &Target,
    base: &Fetcher<'a>,
    events: &mut Vec<ScanEvent>,
) -> Result<Identified, Ended> {
    let (view, root) = match gate(env, target, base).await {
        Gate::Open { view, root } => (view, root),
        Gate::TlsFailed { origin, failure } => {
            let reason = tls_reason(&failure);
            let tls = TlsStatus::Failed {
                reason: reason.clone(),
            };
            let facts = Facts::new(target, origin, tls).ok_or(Ended::NotIdentified)?;
            let endpoint = facts.endpoint(
                None,
                identification(Confidence::Unidentified, None, false, Vec::new()),
                AuthStatus::Unknown,
            );
            events.push(ScanEvent::ProviderIdentified {
                endpoint: endpoint.clone(),
            });
            events.push(ScanEvent::Warning(
                ScanWarning::TlsFailed {
                    url: endpoint.base_url.clone(),
                    reason,
                }
                .sanitized(),
            ));
            return Ok(Identified {
                origin: facts.origin,
                endpoint,
                models: Vec::new(),
                credential: None,
            });
        }
        Gate::Closed(failure) => return Err(Ended::NoResponse(failure)),
        Gate::Halted(resp) => return Err(halted(&resp)),
    };
    let facts =
        Facts::new(target, view.origin().clone(), root.tls.clone()).ok_or(Ended::NotIdentified)?;

    let providers = env.providers;
    let options = env.options;
    let candidates = providers.candidates(target.port, target.provider_hint.as_ref());
    let mut defs: Vec<&ProviderDef> = candidates.ordered.clone();
    defs.extend(candidates.fallback);
    let first = search(&view, &defs, !candidates.affine).await;
    if first.found.is_none() && view.halted() {
        return Err(halt_reason(&view));
    }

    // The fetcher in use and the credential behind it, once one was accepted.
    let mut work = view.with_origin(view.origin().clone());
    let mut session: Option<(CredentialTier, &Credential)> = None;
    // The tier behind the final `Authenticated` or `Rejected` (D57); `None` for any other outcome.
    let mut recorded_tier: Option<CredentialTier> = None;
    let mut pre_events = Vec::new();

    let settled = match first.found {
        Some(matched) => match settle(&work, providers, matched).await {
            Settle::Endpoint(s) => (s, AuthStatus::NotRequired),
            Settle::Suppressed(id) => return Err(Ended::Suppressed(id)),
        },
        None if first.blocked.is_empty() => return Err(Ended::NotIdentified),
        None => {
            // The auth path: nothing matched, but something answered 401 or 403.
            let guess_id =
                providers.auth_guess(target.port, target.provider_hint.as_ref(), &first.blocked);
            let guess = guess_id.as_ref().and_then(|id| providers.get(id));
            let ctx = facts.eligibility(
                guess_id.as_ref(),
                Confidence::PortGuess,
                false,
                false,
                options.send_credentials_over_unverified_tls,
            );
            let guess_confidence = if guess.is_some() {
                Confidence::PortGuess
            } else {
                Confidence::Unidentified
            };
            let Some((tier, credential)) = resolve(&options.credentials, &ctx) else {
                return Ok(finish_bare(
                    &facts,
                    guess,
                    guess_confidence,
                    (AuthStatus::Required, None),
                    events,
                    pre_events,
                    None,
                ));
            };
            let authed = work.with_auth(credential);
            let blocked_defs: Vec<&ProviderDef> = defs
                .iter()
                .copied()
                .filter(|d| first.blocked.contains(d.id()))
                .collect();
            let again = search(&authed, &blocked_defs, false).await;
            match again.found {
                Some(matched) => {
                    pre_events.push(presented(&facts, tier, CredentialOutcome::Authenticated));
                    session = Some((tier, credential));
                    recorded_tier = Some(tier);
                    work = authed;
                    match settle(&work, providers, matched).await {
                        Settle::Endpoint(mut s) => {
                            // A rule that matched only with credentials is not public.
                            s.public = false;
                            // A provider key was picked for the guess. If the search settled on
                            // another provider, the record's tier would name that provider's
                            // variable, a key the scan never sent here, so no tier is recorded.
                            if tier == CredentialTier::Provider
                                && guess_id.as_ref() != Some(s.def.id())
                            {
                                recorded_tier = None;
                            }
                            (s, AuthStatus::Authenticated)
                        }
                        Settle::Suppressed(id) => return Err(Ended::Suppressed(id)),
                    }
                }
                None if !again.blocked.is_empty() => {
                    pre_events.push(presented(&facts, tier, CredentialOutcome::Rejected));
                    return Ok(finish_bare(
                        &facts,
                        guess,
                        guess_confidence,
                        (AuthStatus::Rejected, Some(tier)),
                        events,
                        pre_events,
                        None,
                    ));
                }
                None => {
                    // The credential may have gone out even though no endpoint is reported, and
                    // every presentation is reported once.
                    if authed.counters().authenticated > 0 {
                        events.push(presented(&facts, tier, CredentialOutcome::Rejected));
                    }
                    return Err(if authed.halted() {
                        halt_reason(&authed)
                    } else {
                        Ended::NotIdentified
                    });
                }
            }
        }
    };
    let (settled, mut auth) = settled;
    let def = settled.def;

    // The version comes before the event, within the same budget and deadline.
    let version = read_version(&work, def).await;

    // Model lists, with the credential rules for a 401 or 403.
    let mut cards: Vec<ModelCard> = Vec::new();
    let mut post_events: Vec<ScanEvent> = Vec::new();
    let url = facts.url.clone();
    // A credential is presented to the model lists at most once per endpoint, whatever comes back.
    let mut list_presented = false;
    for spec in def.model_lists() {
        let request = request_spec(&spec.request);
        let mut resp = work.fetch(&request, BodyClass::List, true).await;
        if resp.is_challenge() && !work.authenticated() {
            if list_presented {
                auth = AuthStatus::Required;
                break;
            }
            let ctx = facts.eligibility(
                Some(def.id()),
                settled.confidence,
                settled.public,
                settled.ambiguous,
                options.send_credentials_over_unverified_tls,
            );
            match resolve(&options.credentials, &ctx) {
                Some((tier, credential)) => {
                    let authed = work.with_auth(credential);
                    resp = authed.fetch(&request, BodyClass::List, true).await;
                    list_presented = authed.counters().authenticated > 0;
                    if resp.success().is_some() {
                        pre_events.push(presented(&facts, tier, CredentialOutcome::Authenticated));
                        session = Some((tier, credential));
                        recorded_tier = Some(tier);
                        auth = AuthStatus::Authenticated;
                        work = authed;
                    } else if resp.is_challenge() {
                        pre_events.push(presented(&facts, tier, CredentialOutcome::Rejected));
                        auth = AuthStatus::Rejected;
                        recorded_tier = Some(tier);
                        break;
                    } else if list_presented {
                        // An inconclusive answer (a 500, a timeout) is reported as Rejected and
                        // the credential is not sent again; the endpoint stays auth-gated.
                        pre_events.push(presented(&facts, tier, CredentialOutcome::Rejected));
                        auth = AuthStatus::Required;
                    }
                }
                None => {
                    auth = AuthStatus::Required;
                    break;
                }
            }
        } else if resp.is_challenge() {
            auth = AuthStatus::Rejected;
            break;
        }
        let Some(doc) = resp.success().and_then(|f| json_of(f)) else {
            if resp.is_terminal() {
                break;
            }
            continue;
        };
        let Some(built) = build_cards(spec, doc, options.limits.max_models_per_endpoint) else {
            continue;
        };
        if built.truncated {
            post_events.push(ScanEvent::Warning(
                ScanWarning::ModelsTruncated {
                    url: url.clone(),
                    kept: built.cards.len(),
                }
                .sanitized(),
            ));
        }
        if built.dropped > 0 {
            post_events.push(ScanEvent::Warning(
                ScanWarning::ModelsDropped {
                    url: url.clone(),
                    count: built.dropped,
                    reason: "invalid model id".to_owned(),
                }
                .sanitized(),
            ));
        }
        cards = built.cards;
        break;
    }

    // Some servers answer every GET with 200 and still want credentials.
    if auth == AuthStatus::NotRequired {
        for hint in def.auth_hints() {
            let resp = work
                .fetch(&request_spec(&hint.request), BodyClass::Fingerprint, true)
                .await;
            if resp.is_challenge() {
                // The hint request itself wants credentials.
                auth = AuthStatus::Required;
                break;
            }
            let protected = resp
                .success()
                .and_then(|f| json_of(f))
                .and_then(|doc| doc.pointer(&hint.pointer))
                .is_some_and(|v| *v == hint.equals);
            if protected {
                auth = AuthStatus::Required;
                break;
            }
        }
    }

    let mut endpoint = facts.endpoint(
        Some(def),
        identification(
            settled.confidence,
            Some(settled.rule),
            settled.ambiguous,
            settled.alternatives,
        ),
        auth,
    );
    endpoint.version = version;
    endpoint.credential_tier = match auth {
        AuthStatus::Authenticated | AuthStatus::Rejected => recorded_tier,
        _ => None,
    };

    events.push(ScanEvent::ProviderIdentified {
        endpoint: endpoint.clone(),
    });
    events.extend(pre_events);
    for card in &cards {
        events.push(ScanEvent::ModelFound {
            model: DiscoveredModel {
                schema_version: 1,
                endpoint: endpoint.clone(),
                card: card.clone(),
            },
        });
    }
    events.extend(post_events);

    Ok(Identified {
        origin: facts.origin,
        endpoint,
        models: cards,
        credential: session.map(|(_, c)| c.clone()),
    })
}

/// Reports an endpoint that nothing matched: a port guess behind authentication.
fn finish_bare(
    facts: &Facts<'_>,
    guess: Option<&ProviderDef>,
    confidence: Confidence,
    (auth, tier): (AuthStatus, Option<CredentialTier>),
    events: &mut Vec<ScanEvent>,
    pre_events: Vec<ScanEvent>,
    credential: Option<Credential>,
) -> Identified {
    let mut endpoint = facts.endpoint(
        guess,
        identification(confidence, None, false, Vec::new()),
        auth,
    );
    endpoint.credential_tier = tier;
    events.push(ScanEvent::ProviderIdentified {
        endpoint: endpoint.clone(),
    });
    events.extend(pre_events);
    Identified {
        origin: facts.origin.clone(),
        endpoint,
        models: Vec::new(),
        credential,
    }
}

fn json_of(fetched: &Fetched) -> Option<&Value> {
    match fetched.body.as_ref() {
        crate::http::transport::ParsedBody::Json(v) => Some(v),
        _ => None,
    }
}

/// The server version, from the first source that has one.
async fn read_version(view: &Fetcher<'_>, def: &ProviderDef) -> Option<String> {
    for source in def.version_sources() {
        let resp = view
            .fetch(&request_spec(&source.request), BodyClass::Fingerprint, true)
            .await;
        if let Some(text) = resp
            .success()
            .and_then(|f| json_of(f))
            .and_then(|doc| doc.pointer(&source.pointer))
            .and_then(coerce_string)
            .filter(|v| !v.is_empty())
        {
            return Some(text);
        }
        if resp.is_terminal() {
            break;
        }
    }
    None
}

/// The cards of one model list.
pub(crate) struct Built {
    pub(crate) cards: Vec<ModelCard>,
    pub(crate) dropped: usize,
    pub(crate) truncated: bool,
}

/// Reads a model list: `None` when there is no array at `items`.
pub(crate) fn build_cards(spec: &ModelListSpec, doc: &Value, max: usize) -> Option<Built> {
    let items = doc.pointer(&spec.items)?.as_array()?;
    let initial = spec.fields.default_state.unwrap_or(LoadState::Unknown);
    let mut seen = BTreeSet::new();
    let mut cards = Vec::new();
    let mut dropped = 0;
    let mut truncated = false;
    for item in items {
        let Some(id) = item
            .pointer(&spec.id)
            .and_then(Value::as_str)
            .and_then(valid_id)
        else {
            dropped += 1;
            continue;
        };
        if !seen.insert(id.to_owned()) {
            continue;
        }
        if cards.len() >= max {
            truncated = true;
            break;
        }
        let mut card = ModelCard::basic(id.to_owned(), initial);
        apply_fields(&mut card, &spec.fields, item);
        cards.push(card);
    }
    Some(Built {
        cards,
        dropped,
        truncated,
    })
}

#[cfg(test)]
mod tests;
