//! The Identify and Enrich stage bodies, the host x port expander and their shared state.
//!
//! Each stage reads its input, spawns one task per item and joins them all before it returns. A
//! task acquires its slot before it is spawned (rule P4), and it holds no permit and no slot while
//! it sends on a channel (rule P1): the endpoint is fully identified, the fetcher and its cache
//! are gone, and only then is the context handed on.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::future::{Future, pending};
use std::net::IpAddr;
use std::sync::{Arc, Mutex, PoisonError};

use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};
use tokio::task::JoinSet;
use url::Url;

use super::enrich::enrich_endpoint;
use super::fetcher::Counters;
use super::identify::{Ended, Env, IdentifyReport, Target, identify_endpoint, target_url};
use super::stage::{EndpointCtx, EventSink, HostMap, StageCtx, StageStatsHandle};
use crate::cancel::CancelToken;
use crate::capability::Capability;
use crate::credentials::HintKind;
use crate::event::{INTERNAL_ERROR, ScanEvent, ScanWarning};
use crate::http::transport::Transport;
use crate::model::{DiscoveredEndpoint, Source};
use crate::options::ScanOptions;
use crate::outcome::{OpenPort, canonical_rank};
use crate::provider::Providers;
use crate::target::HostRef;

/// What every task of a scan shares. Tasks build their `Env` from it.
pub(crate) struct Shared {
    pub(crate) transport: Arc<dyn Transport>,
    pub(crate) providers: Providers,
    pub(crate) options: ScanOptions,
    /// The global HTTP permit pool, sized from the fd budget.
    pub(crate) global_http: Arc<Semaphore>,
}

impl Shared {
    /// The environment of one task.
    pub(crate) fn env<'a>(&'a self, cancel: &'a CancelToken) -> Env<'a> {
        Env {
            transport: self.transport.as_ref(),
            providers: &self.providers,
            options: &self.options,
            cancel,
            global_http: Some(Arc::clone(&self.global_http)),
        }
    }
}

/// Adds a step's counters to a stage's statistics.
pub(crate) fn add_counters(stats: &StageStatsHandle, c: &Counters) {
    stats.update(|s| {
        s.requests += c.requests;
        s.retries += c.retries;
        s.errors += c.errors;
        s.timed_out += c.timed_out;
        s.emfile += c.emfile;
        s.deadline_hits += u64::from(c.deadline_hit);
        s.budget_exhausted += u64::from(c.budget_exhausted);
    });
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum SeenKey {
    Ip(IpAddr, u16),
    Name(String, u16),
}

/// The endpoints admitted to Identify, so each is identified once (OI-2).
///
/// Dual keys: `(ip, port)` for every endpoint, and `(name, port)` as well when the origin has a
/// hostname. An endpoint is admitted only when neither key is present, and both are inserted on
/// admission. A hint by name plus a sweep of the same address is therefore one endpoint, and so are
/// `localhost` at `127.0.0.1` and at `::1`. One mutex covers both keys.
///
/// Every hint endpoint that reaches the hint lane is **reserved** before the network stages start. A
/// sweep hit is refused at a reserved endpoint, so the hint, and the trust tag it carries (a cached
/// hint never gets credentials), always wins the race against the sweep finding the same address
/// and port. Only the hint lane may admit a reserved endpoint. A cached hint the sweep also covers
/// is not reserved: it waits until the sweep lane has ended and is then admitted only if the sweep
/// did not find the endpoint (PR #18 review M8).
#[derive(Debug, Default)]
pub(crate) struct Seen(Mutex<SeenState>);

#[derive(Debug, Default)]
struct SeenState {
    admitted: HashSet<SeenKey>,
    reserved: HashSet<SeenKey>,
}

fn keys_of(host: &HostRef, port: u16) -> Vec<SeenKey> {
    let mut keys = vec![SeenKey::Ip(host.ip.to_canonical(), port)];
    if let Some(name) = &host.hostname {
        keys.push(SeenKey::Name(name.to_ascii_lowercase(), port));
    }
    keys
}

impl Seen {
    /// Admits `(host, port)` from the sweep lane when it is new and no hint holds it.
    pub(crate) fn admit(&self, host: &HostRef, port: u16) -> bool {
        self.admit_from(host, port, false)
    }

    /// Admits `(host, port)` from the hint lane when it is new. A reservation is its own.
    pub(crate) fn admit_hint(&self, host: &HostRef, port: u16) -> bool {
        self.admit_from(host, port, true)
    }

    /// Holds `(host, port)` for the hint lane before any sweep result can arrive.
    pub(crate) fn reserve(&self, host: &HostRef, port: u16) {
        let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        state.reserved.extend(keys_of(host, port));
    }

    fn admit_from(&self, host: &HostRef, port: u16, hint: bool) -> bool {
        let keys = keys_of(host, port);
        let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let taken = keys.iter().any(|k| state.admitted.contains(k));
        let held = !hint && keys.iter().any(|k| state.reserved.contains(k));
        if taken || held {
            return false;
        }
        state.admitted.extend(keys);
        true
    }
}

type AliasKey = (u16, Option<String>, Option<String>, BTreeSet<String>);

/// Notices the same server reached at several of this machine's addresses (TRD 3.6.8).
///
/// The stream reports each extra address as `EndpointAliased`. The collectors collapse the results
/// themselves, so a consumer of the raw stream may see an alias's models before this event.
#[derive(Debug)]
pub(crate) struct AliasTable {
    own: BTreeSet<IpAddr>,
    groups: Mutex<HashMap<AliasKey, (IpAddr, Url)>>,
}

impl AliasTable {
    /// A table for a machine with the interface addresses `own`.
    pub(crate) fn new(own: BTreeSet<IpAddr>) -> Self {
        Self {
            own,
            groups: Mutex::new(HashMap::new()),
        }
    }

    /// Records `endpoint` and returns `(canonical, alias)` when it is another address of a server
    /// seen before. The canonical one is `127.0.0.1`, then `::1`, then the lowest address.
    pub(crate) fn observe(
        &self,
        endpoint: &DiscoveredEndpoint,
        model_ids: BTreeSet<String>,
    ) -> Option<(Url, Url)> {
        let ip = endpoint.host.ip.to_canonical();
        if !(ip.is_loopback() || self.own.contains(&ip)) {
            return None;
        }
        let key = (
            endpoint.port,
            endpoint.provider.as_ref().map(|p| p.as_str().to_owned()),
            endpoint.version.clone(),
            model_ids,
        );
        let mut groups = self.groups.lock().unwrap_or_else(PoisonError::into_inner);
        let Some((known_ip, known_url)) = groups.get(&key).cloned() else {
            groups.insert(key, (ip, endpoint.base_url.clone()));
            return None;
        };
        if canonical_rank(ip) < canonical_rank(known_ip) {
            groups.insert(key, (ip, endpoint.base_url.clone()));
            Some((endpoint.base_url.clone(), known_url))
        } else {
            Some((known_url, endpoint.base_url.clone()))
        }
    }
}

/// What the Identify stage needs besides its context.
pub(crate) struct IdentifyParts {
    pub(crate) shared: Arc<Shared>,
    /// The hint lane, read before the sweep lane.
    pub(crate) hints: Option<mpsc::Receiver<Target>>,
    /// Cached hints the sweep covers (M8). They wait until the sweep lane has ended, so every
    /// endpoint the sweep found is already in `seen`; a hint whose endpoint is there was found by
    /// the sweep and is dropped, and the rest run as hints.
    pub(crate) deferred: Vec<Target>,
    pub(crate) seen: Arc<Seen>,
    pub(crate) aliases: Arc<AliasTable>,
    /// Endpoints go on to Enrich (it is enabled).
    pub(crate) forward: bool,
    /// The most endpoints identified at once.
    pub(crate) slots: usize,
}

/// The target for an open port the sweep (or the expander) found.
fn target_of(open: &OpenPort) -> Target {
    Target {
        host: open.host.clone(),
        port: open.port,
        pin: Vec::new(),
        scheme: None,
        provider_hint: None,
        hint_kind: HintKind::None,
        source: Source::Target,
        in_scope: true,
        out_of_target: false,
    }
}

async fn recv_hint(lane: &mut Option<mpsc::Receiver<Target>>) -> Option<Target> {
    match lane {
        Some(rx) => rx.recv().await,
        None => pending().await,
    }
}

async fn slot(slots: &Arc<Semaphore>, cancel: &CancelToken) -> Option<OwnedSemaphorePermit> {
    tokio::select! {
        permit = Arc::clone(slots).acquire_owned() => permit.ok(),
        () = cancel.cancelled() => None,
    }
}

/// T3: fingerprints the provider behind each open port and each hint.
pub(crate) async fn run_identify(mut ctx: StageCtx<OpenPort, EndpointCtx>, parts: IdentifyParts) {
    let IdentifyParts {
        shared,
        mut hints,
        deferred,
        seen,
        aliases,
        forward,
        slots,
    } = parts;
    let mut deferred = Some(deferred);
    // Deferred hints released by the end of the sweep lane, run ahead of anything else.
    let mut released: VecDeque<Target> = VecDeque::new();
    let retry_slots = Arc::new(Semaphore::new(slots.clamp(1, RETRY_WAVE)));
    let slots = Arc::new(Semaphore::new(slots.max(1)));
    let mut hints_open = hints.is_some();
    let mut sweep_open = true;
    let mut tasks = Supervised::new(Capability::Identify, ctx.events.clone());
    let deferrals = Arc::new(Deferrals::default());
    let make_job = || Identify {
        shared: Arc::clone(&shared),
        hosts: Arc::clone(&ctx.hosts),
        stats: ctx.stats.clone(),
        events: ctx.events.clone(),
        cancel: ctx.cancel.clone(),
        aliases: Arc::clone(&aliases),
        output: forward.then(|| ctx.output.clone()),
        deferrals: Arc::clone(&deferrals),
    };
    loop {
        // The cancel branch below is always enabled, so `else` could never fire: end here.
        if !hints_open && !sweep_open && released.is_empty() {
            break;
        }
        let (target, from_hint) = if let Some(target) = released.pop_front() {
            if ctx.cancel.is_cancelled() {
                break;
            }
            (target, true)
        } else {
            tokio::select! {
            biased;
            () = ctx.cancel.cancelled() => break,
            hint = recv_hint(&mut hints), if hints_open => match hint {
                Some(target) => (target, true),
                None => {
                    hints_open = false;
                    continue;
                }
            },
            open = ctx.input.recv(), if sweep_open => match open {
                Some(open) => (target_of(&open), false),
                None => {
                    sweep_open = false;
                    released.extend(deferred.take().unwrap_or_default());
                    continue;
                }
            },
            }
        };
        let admitted = if from_hint {
            seen.admit_hint(&target.host, target.port)
        } else {
            seen.admit(&target.host, target.port)
        };
        if !admitted {
            continue;
        }
        ctx.stats.update(|s| s.items_in += 1);
        let Some(permit) = slot(&slots, &ctx.cancel).await else {
            break;
        };
        let job = make_job();
        let url = target_url(&target);
        tasks.spawn(url, async move {
            job.run(target).await;
            drop(permit);
        });
        tasks.reap().await;
    }
    tasks.finish().await;

    // The one retry of the endpoints that gave up on the memory budget. Nothing waits for memory:
    // the first pass is over, so the budget is as free as it will get, and each endpoint is tried
    // once more, at most `RETRY_WAVE` at a time.
    for deferred in deferrals.take() {
        let Some(permit) = slot(&retry_slots, &ctx.cancel).await else {
            // Cancelled: report what the first attempt found.
            make_job().retry(deferred).await;
            continue;
        };
        let job = make_job();
        let url = target_url(&deferred.target);
        tasks.spawn(url, async move {
            job.retry(deferred).await;
            drop(permit);
        });
        tasks.reap().await;
    }
    tasks.finish().await;
}

/// The per-endpoint tasks of a stage. A task that panics is reported instead of swallowed: the
/// endpoint gets an "internal error" warning (which the summary counts), so a bug cannot turn into
/// a scan that quietly reports success with missing endpoints.
struct Supervised {
    tasks: JoinSet<()>,
    urls: HashMap<tokio::task::Id, Url>,
    stage: Capability,
    events: EventSink,
}

impl Supervised {
    fn new(stage: Capability, events: EventSink) -> Self {
        Self {
            tasks: JoinSet::new(),
            urls: HashMap::new(),
            stage,
            events,
        }
    }

    /// Starts `task` for the endpoint at `url`.
    fn spawn(&mut self, url: Option<Url>, task: impl Future<Output = ()> + Send + 'static) {
        let id = self.tasks.spawn(task).id();
        if let Some(url) = url {
            self.urls.insert(id, url);
        }
    }

    /// Settles the tasks that have already finished.
    async fn reap(&mut self) {
        while let Some(done) = self.tasks.try_join_next_with_id() {
            self.settle(done).await;
        }
    }

    /// Waits for every task.
    async fn finish(&mut self) {
        while let Some(done) = self.tasks.join_next_with_id().await {
            self.settle(done).await;
        }
    }

    async fn settle(&mut self, done: Result<(tokio::task::Id, ()), tokio::task::JoinError>) {
        match done {
            Ok((id, ())) => {
                self.urls.remove(&id);
            }
            Err(error) if error.is_panic() => {
                let url = self.urls.remove(&error.id());
                tracing::error!(stage = ?self.stage, ?url, "a stage task panicked");
                if let Some(url) = url {
                    let warning = ScanWarning::EndpointError {
                        url,
                        stage: self.stage,
                        message: INTERNAL_ERROR.to_owned(),
                    };
                    let _ = self.events.send(ScanEvent::Warning(warning)).await;
                }
            }
            // Cancelled: the task was aborted, which is how a scan is stopped.
            Err(error) => {
                self.urls.remove(&error.id());
            }
        }
    }
}

/// The most endpoints that wait for the end-of-stage retry (PR #18 review M4). Past it a
/// memory-exhausted endpoint is reported as it is, so the wait set stays bounded.
const MAX_DEFERRED: usize = 1024;

/// The most deferred endpoints retried at once. The first pass has already filled and freed the
/// memory budget, and glibc leaves that memory in the per-thread arenas that freed it. A retry wave
/// as wide as the first pass then allocates a second full budget of bodies elsewhere, and the peak
/// resident size stacks (PR #18 review M4: about +25 MiB in the 64-endpoint RSS test). A narrow
/// wave keeps its live set small and reuses the freed chunks.
const RETRY_WAVE: usize = 4;

/// An endpoint whose first attempt gave up on the memory budget, waiting for the retry.
struct Deferred {
    target: Target,
    /// The first attempt's report, used as it is when the retry cannot run.
    report: IdentifyReport,
}

/// The endpoints that wait for the end-of-stage retry.
#[derive(Default)]
struct Deferrals(Mutex<Vec<Deferred>>);

impl Deferrals {
    /// Queues `deferred`, or gives it back when the queue is full.
    fn push(&self, deferred: Deferred) -> Result<(), Box<Deferred>> {
        let mut queue = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if queue.len() >= MAX_DEFERRED {
            return Err(Box::new(deferred));
        }
        queue.push(deferred);
        Ok(())
    }

    fn take(&self) -> Vec<Deferred> {
        std::mem::take(&mut *self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

fn credential_url(event: &ScanEvent) -> Option<&Url> {
    match event {
        ScanEvent::Warning(ScanWarning::CredentialPresented { url, .. }) => Some(url),
        _ => None,
    }
}

/// Keeps the audit line of every credential the first attempt put on the wire: a line the retry
/// did not repeat is added to the retry's events.
fn keep_audit(first: &[ScanEvent], second: &mut Vec<ScanEvent>) {
    let have: HashSet<Url> = second.iter().filter_map(credential_url).cloned().collect();
    let missing = first
        .iter()
        .filter(|e| credential_url(e).is_some_and(|u| !have.contains(u)))
        .cloned();
    second.extend(missing);
}

/// The counters of a report that is replaced by a retry: everything but the memory-pressure flag,
/// so the requests it made still count and the endpoint is not counted as exhausted when the retry
/// got through.
fn without_pressure(c: &Counters) -> Counters {
    Counters {
        budget_exhausted: false,
        ..*c
    }
}

/// One endpoint's Identify task.
struct Identify {
    shared: Arc<Shared>,
    hosts: Arc<HostMap>,
    stats: StageStatsHandle,
    events: EventSink,
    cancel: CancelToken,
    aliases: Arc<AliasTable>,
    output: Option<mpsc::Sender<EndpointCtx>>,
    deferrals: Arc<Deferrals>,
}

impl Identify {
    /// One attempt at `target`.
    async fn attempt(&self, target: &Target) -> IdentifyReport {
        let host = self
            .hosts
            .get_or_create(target.host.ip, self.shared.options.per_host_concurrency);
        let env = self.shared.env(&self.cancel);
        identify_endpoint(&env, target, host).await
    }

    /// The first attempt. An endpoint that gave up on the memory budget is not reported yet: it
    /// is retried once, without waiting, after the stage has drained and the budget is free.
    async fn run(self, target: Target) {
        let report = self.attempt(&target).await;
        if !report.memory_exhausted || self.cancel.is_cancelled() {
            self.finish(&target, report).await;
            return;
        }
        add_counters(&self.stats, &without_pressure(&report.counters));
        let deferred = Deferred { target, report };
        if let Err(full) = self.deferrals.push(deferred) {
            let Deferred { target, report } = *full;
            // The requests are already counted; only the pressure flag is left.
            let pressure = Counters {
                budget_exhausted: report.counters.budget_exhausted,
                ..Counters::default()
            };
            self.finish_with(&target, report, &pressure).await;
        }
    }

    /// The retry of a deferred endpoint, run once at the end of the stage.
    async fn retry(self, deferred: Deferred) {
        let Deferred {
            target,
            report: first,
        } = deferred;
        if self.cancel.is_cancelled() {
            let pressure = Counters {
                budget_exhausted: first.counters.budget_exhausted,
                ..Counters::default()
            };
            self.finish_with(&target, first, &pressure).await;
            return;
        }
        let mut second = self.attempt(&target).await;
        keep_audit(&first.events, &mut second.events);
        self.finish(&target, second).await;
    }

    async fn finish(&self, target: &Target, report: IdentifyReport) {
        let counters = report.counters;
        self.finish_with(target, report, &counters).await;
    }

    /// Reports `report`, adding `counters` to the stage statistics.
    async fn finish_with(&self, target: &Target, report: IdentifyReport, counters: &Counters) {
        let host = self
            .hosts
            .get_or_create(target.host.ip, self.shared.options.per_host_concurrency);
        add_counters(&self.stats, counters);
        for event in report.events {
            if !self.events.send(event).await {
                return;
            }
        }
        let found = match report.result {
            Ok(found) => found,
            Err(Ended::Suppressed(_)) => {
                self.stats.update(|s| s.suppressed += 1);
                return;
            }
            Err(_) => return,
        };
        self.stats.update(|s| s.items_out += 1);
        let ids = found.models.iter().map(|m| m.id.clone()).collect();
        if let Some((canonical, alias)) = self.aliases.observe(&found.endpoint, ids) {
            let aliased = ScanEvent::EndpointAliased { canonical, alias };
            if !self.events.send(aliased).await {
                return;
            }
        }
        let Some(output) = &self.output else {
            return;
        };
        let next = EndpointCtx {
            origin: found.origin,
            endpoint: found.endpoint,
            models: found.models,
            host,
            credential: found.credential,
        };
        tokio::select! {
            _ = output.send(next) => {}
            () = self.cancel.cancelled() => {}
        }
    }
}

/// T4: fetches richer model details. It is the last stage, so it has no downstream output.
pub(crate) async fn run_enrich(
    mut ctx: StageCtx<EndpointCtx, ()>,
    shared: Arc<Shared>,
    slots: usize,
) {
    let slots = Arc::new(Semaphore::new(slots.max(1)));
    let mut tasks = Supervised::new(Capability::Enrich, ctx.events.clone());
    loop {
        let next = tokio::select! {
            biased;
            () = ctx.cancel.cancelled() => break,
            next = ctx.input.recv() => next,
        };
        let Some(endpoint) = next else {
            break;
        };
        ctx.stats.update(|s| s.items_in += 1);
        let Some(permit) = slot(&slots, &ctx.cancel).await else {
            break;
        };
        let shared = Arc::clone(&shared);
        let stats = ctx.stats.clone();
        let events = ctx.events.clone();
        let cancel = ctx.cancel.clone();
        let url = Some(endpoint.endpoint.base_url.clone());
        tasks.spawn(url, async move {
            let report = {
                let env = shared.env(&cancel);
                enrich_endpoint(&env, &endpoint).await
            };
            drop(endpoint);
            add_counters(&stats, &report.counters);
            for event in report.events {
                if !events.send(event).await {
                    return;
                }
            }
            stats.update(|s| s.items_out += 1);
            drop(permit);
        });
        tasks.reap().await;
    }
    tasks.finish().await;
}

/// The host x port-plan expander, used when PortSweep is off and Identify is on.
///
/// Nothing here is known to be open, so no `PortOpen` is emitted. Identify's `seen` set applies
/// to what the expander sends, as it does to the sweep.
pub(crate) async fn run_expander(mut ctx: StageCtx<HostRef, OpenPort>, ports: Vec<u16>) {
    loop {
        let host = tokio::select! {
            biased;
            () = ctx.cancel.cancelled() => return,
            next = ctx.input.recv() => match next {
                Some(host) => host,
                None => return,
            },
        };
        ctx.stats.update(|s| s.items_in += 1);
        for port in &ports {
            let open = OpenPort {
                host: host.clone(),
                port: *port,
                rtt_ms: 0,
            };
            let sent = tokio::select! {
                sent = ctx.output.send(open) => sent.is_ok(),
                () = ctx.cancel.cancelled() => false,
            };
            if !sent {
                return;
            }
            ctx.stats.update(|s| s.items_out += 1);
        }
    }
}

/// Reads and drops everything until the channel closes. A stage with no enabled successor sends
/// into one of these, so it never blocks.
pub(crate) async fn drain<T>(mut rx: mpsc::Receiver<T>, cancel: CancelToken) {
    loop {
        tokio::select! {
            item = rx.recv() => if item.is_none() { return; },
            () = cancel.cancelled() => return,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::tests::sample_model;

    fn host(ip: &str, name: Option<&str>) -> HostRef {
        HostRef {
            ip: ip.parse().unwrap(),
            hostname: name.map(str::to_owned),
        }
    }

    #[test]
    fn seen_admits_each_endpoint_once_by_address_and_by_name() {
        let seen = Seen::default();
        assert!(seen.admit(&host("10.0.0.5", None), 11434));
        assert!(!seen.admit(&host("10.0.0.5", None), 11434));
        assert!(seen.admit(&host("10.0.0.5", None), 8080), "another port");

        // A hint by name, then a sweep of the same address: one endpoint (OI-2).
        assert!(seen.admit(&host("10.0.0.9", Some("Box.LAN")), 80));
        assert!(!seen.admit(&host("10.0.0.9", None), 80));

        // localhost at two addresses is one endpoint, whichever comes first.
        assert!(seen.admit(&host("127.0.0.1", Some("localhost")), 3000));
        assert!(!seen.admit(&host("::1", Some("LOCALHOST")), 3000));
        // The same name on another port is another endpoint.
        assert!(seen.admit(&host("::1", Some("localhost")), 3001));
    }

    #[test]
    fn a_reserved_endpoint_goes_to_the_hint_lane_not_the_sweep() {
        let seen = Seen::default();
        seen.reserve(&host("10.0.0.5", Some("Box.LAN")), 11434);
        // The sweep finds the same address first, by address or by name: refused.
        assert!(!seen.admit(&host("10.0.0.5", None), 11434));
        assert!(!seen.admit(&host("10.0.0.5", Some("box.lan")), 11434));
        // The hint lane takes it once; a second try (or the sweep afterwards) is refused.
        assert!(seen.admit_hint(&host("10.0.0.5", Some("Box.LAN")), 11434));
        assert!(!seen.admit_hint(&host("10.0.0.5", Some("Box.LAN")), 11434));
        assert!(!seen.admit(&host("10.0.0.5", None), 11434));
        // Another port is not reserved.
        assert!(seen.admit(&host("10.0.0.5", None), 8080));
    }

    #[test]
    fn a_reservation_matches_an_ipv4_mapped_address() {
        let seen = Seen::default();
        seen.reserve(&host("10.0.0.5", None), 80);
        assert!(!seen.admit(&host("::ffff:10.0.0.5", None), 80));
    }

    #[test]
    fn seen_treats_an_ipv4_mapped_address_as_the_ipv4_address() {
        let seen = Seen::default();
        assert!(seen.admit(&host("10.0.0.5", None), 80));
        assert!(!seen.admit(&host("::ffff:10.0.0.5", None), 80));
    }

    fn endpoint(ip: &str, port: u16) -> DiscoveredEndpoint {
        let mut e = sample_model().endpoint;
        e.host = host(ip, None);
        e.port = port;
        let literal = if ip.contains(':') {
            format!("[{ip}]")
        } else {
            ip.to_owned()
        };
        e.base_url = Url::parse(&format!("http://{literal}:{port}/")).unwrap();
        e
    }

    fn ids(list: &[&str]) -> BTreeSet<String> {
        list.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn aliases_prefer_loopback_and_ignore_other_machines() {
        let own: BTreeSet<IpAddr> = ["192.168.1.10".parse().unwrap()].into();
        let table = AliasTable::new(own);

        let lan = endpoint("192.168.1.10", 11434);
        assert!(table.observe(&lan, ids(&["m"])).is_none(), "first sighting");

        // Loopback shows up second and wins the canonical spot.
        let lo = endpoint("127.0.0.1", 11434);
        let (canonical, alias) = table.observe(&lo, ids(&["m"])).unwrap();
        assert_eq!(canonical, lo.base_url);
        assert_eq!(alias, lan.base_url);

        // A different model set or port is a different server.
        assert!(
            table
                .observe(&endpoint("::1", 11434), ids(&["other"]))
                .is_none()
        );
        assert!(table.observe(&endpoint("::1", 9999), ids(&["m"])).is_none());

        // A remote machine with identical models is never collapsed.
        let remote = endpoint("10.9.9.9", 11434);
        assert!(table.observe(&remote, ids(&["m"])).is_none());
        assert!(
            table
                .observe(&endpoint("10.9.9.8", 11434), ids(&["m"]))
                .is_none()
        );
    }

    #[test]
    fn a_later_address_of_a_known_server_is_the_alias_when_loopback_came_first() {
        let own: BTreeSet<IpAddr> = ["192.168.1.10".parse().unwrap()].into();
        let table = AliasTable::new(own);
        let lo = endpoint("127.0.0.1", 8000);
        let lan = endpoint("192.168.1.10", 8000);
        assert!(table.observe(&lo, ids(&["m"])).is_none());
        let (canonical, alias) = table.observe(&lan, ids(&["m"])).unwrap();
        assert_eq!((canonical, alias), (lo.base_url, lan.base_url));
    }

    #[test]
    fn counters_add_up_in_the_stage_stats() {
        let stats = StageStatsHandle::new();
        let c = Counters {
            requests: 5,
            authenticated: 0,
            retries: 1,
            errors: 2,
            timed_out: 1,
            emfile: 3,
            budget_exhausted: true,
            too_large: false,
            deadline_hit: true,
        };
        add_counters(&stats, &c);
        add_counters(&stats, &c);
        let s = stats.snapshot();
        assert_eq!(
            (s.requests, s.retries, s.errors, s.timed_out, s.emfile),
            (10, 2, 4, 2, 6)
        );
        assert_eq!((s.deadline_hits, s.budget_exhausted), (2, 2));
    }
}
