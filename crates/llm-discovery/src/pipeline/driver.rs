//! The scan driver (TRD 3.6.6, plan step 3.3a).
//!
//! [`run_scan`] runs one scan to the end:
//!
//! 1. **Before `Started`.** Targets are resolved (DNS, scope guard, union, host cap), hints are
//!    prepared, and the fd budget is measured. A failure here emits no `Started`: the typed error
//!    and a summary carrying it are stored in [`SummaryState`], and the channel closes.
//! 2. **`Started`**, then the resolution warnings.
//! 3. **Hints.** T0 emits every `HintFound` before any network stage starts.
//! 4. **The network stages**, wired by [`caps::wiring`](super::caps::wiring), each owning a
//!    `JoinSet`, all joined here. Every stage's events go through one tapped sink, so the retained
//!    cap, the progress limit and the summary totals hold whichever stage produced them.
//! 5. The final [`ScanSummary`] goes into `SummaryState`, and every sender is dropped. The stream
//!    yields `Finished` from that state.
//!
//! Cancellation and `scan_deadline` act through the one cancel token, and every send races it.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, RandomState};
use std::net::IpAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use tokio::sync::{Semaphore, mpsc};
use tokio::task::JoinSet;
use tracing::Instrument;
use url::{Host, Url};

use super::alive::{AliveConfig, ECHO_SPACING, PingBackend, run_alive};
use super::caps::{HintLane, Wiring, wiring};
use super::hints::run_hints;
use super::ledger::{Ledger, PROGRESS_INTERVAL};
use super::limits::{open_fd_count, plan as plan_pools, raise_fd_limit, soft_fd_limit};
use super::rtt::RttTable;
use super::stage::{
    ENDPOINT_CHANNEL, EndpointCtx, EventSink, HOST_CHANNEL, HostMap, PORT_CHANNEL, StageCtx,
    StageStatsHandle, report_join_error,
};
use super::stages::{
    AliasTable, IdentifyParts, Seen, Shared, drain, run_enrich, run_expander, run_identify,
};
use super::sweep::{Connector, SweepConfig, SweepShared, run_sweep};
use super::{SummaryState, identify::Target};
use crate::cancel::CancelToken;
use crate::capability::Capability;
use crate::credentials::HintKind;
use crate::error::ScanError;
use crate::event::{Permits, Progress, ScanEvent, ScanFailure, ScanSummary, ScanWarning};
use crate::http::transport::{Scheme, Transport};
use crate::model::Source;
use crate::options::{ConnectTimeout, ScanOptions};
use crate::outcome::OpenPort;
use crate::provider::Providers;
use crate::target::expand::HostPlan;
use crate::target::prepare::prepare;
use crate::target::resolve::{Resolve, resolve_all};
use crate::target::scope::is_in_scope;
use crate::target::{Hint, HostRef, Targets};

/// T0, replaceable so the driver can be tested before the real stage exists.
pub(crate) type HintsFn = Arc<dyn Fn(StageCtx<Hint, Hint>) -> BoxFuture<'static, ()> + Send + Sync>;
/// T1, replaceable like [`HintsFn`]. The driver builds the [`AliveConfig`].
pub(crate) type AliveFn =
    Arc<dyn Fn(StageCtx<IpAddr, HostRef>, AliveConfig) -> BoxFuture<'static, ()> + Send + Sync>;

/// What a scan runs against. Tests put fakes here.
pub(crate) struct Backends {
    pub(crate) transport: Arc<dyn Transport>,
    pub(crate) connector: Arc<dyn Connector>,
    pub(crate) hints: HintsFn,
    pub(crate) alive: AliveFn,
    /// ICMP for HostAlive. `None` runs it TCP-only, with an `IcmpUnavailable` warning.
    pub(crate) ping: Option<Arc<dyn PingBackend>>,
    /// How long the hint lane waits before it sends its first target to Identify. Zero in a real
    /// scan; a test sets it to let the sweep get there first.
    pub(crate) hint_lane_delay: Duration,
}

impl Backends {
    /// The real stages and connector over `transport`.
    pub(crate) fn real(transport: Arc<dyn Transport>) -> Self {
        Self {
            transport,
            connector: Arc::new(super::sweep::TcpConnector),
            hints: Arc::new(|ctx| Box::pin(run_hints(ctx))),
            alive: Arc::new(|ctx, config| Box::pin(run_alive(ctx, config))),
            ping: real_ping(),
            hint_lane_delay: Duration::ZERO,
        }
    }
}

/// The ICMP backend of this build.
#[cfg(feature = "ping")]
fn real_ping() -> Option<Arc<dyn PingBackend>> {
    Some(Arc::new(super::alive::icmp::SurgeBackend::new()))
}

/// Without the `ping` feature there is no ICMP, and HostAlive is TCP-only.
#[cfg(not(feature = "ping"))]
fn real_ping() -> Option<Arc<dyn PingBackend>> {
    None
}

/// The caller's side of a scan.
pub(crate) struct ScanInput {
    pub(crate) providers: Providers,
    pub(crate) options: ScanOptions,
    pub(crate) targets: Targets,
}

/// A fresh 16-hex-digit scan id. It is for correlating logs and events, not for security.
fn new_scan_id() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    format!("{:016x}", RandomState::new().hash_one(nanos))
}

fn count(n: u128) -> u64 {
    u64::try_from(n).unwrap_or(u64::MAX)
}

/// The hints of a scan, ready for the network stages.
#[derive(Debug, Default)]
pub(crate) struct PreparedHints {
    /// Each distinct accepted origin once, in the order supplied, for T0. A hint the scope guard
    /// refused, or whose name did not resolve, is not here (its warning is in `warnings`).
    pub(crate) feed: Vec<Hint>,
    /// The target for each origin that passed the guard, by origin.
    pub(crate) targets: HashMap<Url, Target>,
    /// Warnings raised while preparing, in order.
    pub(crate) warnings: Vec<ScanWarning>,
}

/// Prepares the hints: merges `hints` and `cached_hints`, resolves names, applies the scope guard.
///
/// Where an origin is in both lists, the cached tag wins (least trust, OI-29). A hint host outside
/// the target intervals is kept and marked `out_of_target`. `resolve` is false when no stage will
/// connect to a hint, so no lookup is made for nothing.
///
/// # Errors
///
/// `TooManyHosts` when `hints` and `cached_hints` together hold more than `max_hosts` entries (checked
/// before any lookup), or when the hosts the hints add to the targets push the total over
/// `max_hosts` (hints count toward the cap, TRD 3.6.1).
pub(crate) async fn prepare_hints<R: Resolve>(
    options: &ScanOptions,
    plan: &HostPlan,
    resolver: &R,
    resolve: bool,
) -> Result<PreparedHints, ScanError> {
    let max = options.max_hosts();
    let listed = options
        .hints
        .len()
        .saturating_add(options.cached_hints.len());
    if u128::try_from(listed).unwrap_or(u128::MAX) > u128::from(max) {
        return Err(ScanError::TooManyHosts {
            requested: plan
                .unique()
                .saturating_add(u128::try_from(listed).unwrap_or(u128::MAX)),
            max,
        });
    }
    let mut feed: Vec<Hint> = Vec::new();
    let mut kinds: HashMap<Url, HintKind> = HashMap::new();
    for hint in &options.hints {
        if kinds
            .insert(hint.origin().clone(), HintKind::Explicit)
            .is_none()
        {
            feed.push(hint.clone());
        }
    }
    for hint in &options.cached_hints {
        if kinds
            .insert(hint.origin().clone(), HintKind::Cached)
            .is_none()
        {
            feed.push(hint.clone());
        }
    }
    let mut out = PreparedHints {
        feed,
        ..PreparedHints::default()
    };
    let allow_public = options.allow_public_targets();
    if !resolve {
        // Nothing connects, so names are not looked up. An address literal is still checked, and a
        // hint the guard refuses is neither reported nor kept (TRD 3.6.1).
        out.feed.retain(|hint| {
            let literal = match hint.origin().host() {
                Some(Host::Ipv4(ip)) => Some(IpAddr::V4(ip).to_canonical()),
                Some(Host::Ipv6(ip)) => Some(IpAddr::V6(ip).to_canonical()),
                _ => None,
            };
            match literal {
                Some(ip) if !is_in_scope(ip, allow_public) => {
                    out.warnings.push(ScanWarning::OutOfScope {
                        target: hint.origin().to_string(),
                        count: 1,
                    });
                    false
                }
                _ => true,
            }
        });
        return Ok(out);
    }

    // Names the targets did not already resolve are looked up once each.
    let mut unknown: Vec<String> = Vec::new();
    let mut queued: HashSet<String> = HashSet::new();
    for hint in &out.feed {
        if let Some(Host::Domain(name)) = hint.origin().host() {
            let name = name.to_ascii_lowercase();
            if !plan.pins.contains_key(&name) && queued.insert(name.clone()) {
                unknown.push(name);
            }
        }
    }
    let mut looked_up: HashMap<String, Result<Vec<IpAddr>, String>> = HashMap::new();
    for r in resolve_all(resolver, &unknown).await {
        looked_up.insert(r.name, r.result);
    }

    for hint in &out.feed {
        let origin = hint.origin();
        let kind = kinds.get(origin).copied().unwrap_or(HintKind::Explicit);
        let (name, ips) = match origin.host() {
            Some(Host::Ipv4(ip)) => (None, vec![IpAddr::V4(ip).to_canonical()]),
            Some(Host::Ipv6(ip)) => (None, vec![IpAddr::V6(ip).to_canonical()]),
            Some(Host::Domain(name)) => {
                let name = name.to_ascii_lowercase();
                let ips = match plan.pins.get(&name) {
                    Some(ips) => ips.clone(),
                    None => match looked_up.get(&name) {
                        Some(Ok(ips)) => ips.clone(),
                        Some(Err(reason)) => {
                            out.warnings.push(ScanWarning::DnsFailed {
                                name: name.clone(),
                                reason: reason.clone(),
                            });
                            continue;
                        }
                        None => continue,
                    },
                };
                (Some(name), ips)
            }
            None => continue,
        };
        let kept: Vec<IpAddr> = ips
            .iter()
            .copied()
            .filter(|ip| is_in_scope(*ip, allow_public))
            .collect();
        let Some(first) = kept.first().copied() else {
            out.warnings.push(ScanWarning::OutOfScope {
                target: origin.to_string(),
                count: ips.len().max(1) as u64,
            });
            continue;
        };
        // A name that resolves partly inside the targets is pinned to the covered addresses only,
        // so a hint can never reach an address the user did not target. One that resolves wholly
        // outside them keeps its in-scope addresses and is marked out of target.
        let covered_ips: Vec<IpAddr> = kept
            .iter()
            .copied()
            .filter(|ip| plan.set.contains(*ip))
            .collect();
        let covered = !covered_ips.is_empty();
        let (first, kept) = match covered_ips.first().copied() {
            Some(c) => (c, covered_ips),
            None => (first, kept),
        };
        let Some(port) = origin.port_or_known_default() else {
            continue;
        };
        out.targets.insert(
            origin.clone(),
            Target {
                host: HostRef {
                    ip: first,
                    hostname: name,
                },
                port,
                pin: kept,
                scheme: Some(if origin.scheme() == "https" {
                    Scheme::Https
                } else {
                    Scheme::Http
                }),
                provider_hint: hint.provider().cloned(),
                hint_kind: kind,
                source: Source::Hint,
                in_scope: covered,
                out_of_target: !covered,
            },
        );
    }
    // Only a hint that was accepted is reported and forwarded. The others raised a warning above.
    out.feed
        .retain(|hint| out.targets.contains_key(hint.origin()));

    // Hints count toward `max_hosts`: the addresses they add to the targets are connected to too.
    let mut added: HashSet<IpAddr> = HashSet::new();
    for target in out.targets.values().filter(|t| t.out_of_target) {
        added.extend(
            target
                .pin
                .iter()
                .copied()
                .filter(|ip| !plan.set.contains(*ip)),
        );
    }
    let total = plan
        .unique()
        .saturating_add(u128::try_from(added.len()).unwrap_or(u128::MAX));
    if total > u128::from(max) {
        return Err(ScanError::TooManyHosts {
            requested: total,
            max,
        });
    }
    Ok(out)
}

/// Whether the sweep covers `target` (PR #18 review M8).
///
/// That is a cached hint whose address is inside the targets and whose port is in the sweep's port
/// plan, when PortSweep is on. Such a hint waits in Identify until the sweep has finished. If the
/// sweep found the endpoint, the sweep lane owns it, with its credential tiers and https fallback,
/// exactly as in a scan with no cache, and the hint is discarded. If it did not (HostAlive dropped
/// the host, ICMP-silent hosts, timeouts), the hint runs as it always did: no credentials, its own
/// scheme, no fallback. A cached hint outside the coverage is not held back and keeps the rule (D3).
fn sweep_covers(sweep: bool, plan_ports: &[u16], target: &Target) -> bool {
    sweep
        && target.hint_kind == HintKind::Cached
        && !target.out_of_target
        && plan_ports.contains(&target.port)
}

/// The `RttTable` for a connect-timeout policy.
fn rtt_table(policy: ConnectTimeout) -> RttTable {
    match policy {
        ConnectTimeout::Fixed(d) => RttTable::new(d, d, d),
        ConnectTimeout::Adaptive { initial, min, max } => RttTable::new(initial, min, max),
    }
}

/// Everything the stage tasks are built from.
struct Wired {
    wiring: Wiring,
    shared: Arc<Shared>,
    plan: Arc<HostPlan>,
    hosts: Arc<HostMap>,
    sink: EventSink,
    cancel: CancelToken,
    ports: Vec<u16>,
    pool: Arc<Semaphore>,
    pool_size: Arc<AtomicUsize>,
    rtt: Arc<RttTable>,
    connector: Arc<dyn Connector>,
    soft_limit: u64,
    open_fds: u64,
    http_slots: usize,
    stats: Vec<(Capability, StageStatsHandle)>,
}

impl Wired {
    fn stats(&self, stage: Capability) -> StageStatsHandle {
        self.stats
            .iter()
            .find(|(c, _)| *c == stage)
            .map_or_else(StageStatsHandle::new, |(_, s)| s.clone())
    }

    fn ctx<In, Out>(
        &self,
        stage: Capability,
        input: mpsc::Receiver<In>,
        output: mpsc::Sender<Out>,
    ) -> StageCtx<In, Out> {
        StageCtx {
            input,
            output,
            stats: self.stats(stage),
            hosts: Arc::clone(&self.hosts),
            cancel: self.cancel.clone(),
            events: self.sink.clone(),
        }
    }

    /// Sends `StageComplete` for `stage`, after its last item.
    async fn complete(&self, stage: Capability) {
        let stats = self.stats(stage).snapshot();
        let _ = self
            .sink
            .send(ScanEvent::StageComplete { stage, stats })
            .await;
    }
}

/// Sends every host (or address) of the plan into `tx`, in scan order.
async fn feed_hosts<T: Send + 'static>(
    plan: Arc<HostPlan>,
    order: crate::options::HostOrder,
    tx: mpsc::Sender<T>,
    map: fn(HostRef) -> T,
    cancel: CancelToken,
) {
    for host in plan.hosts(order) {
        let sent = tokio::select! {
            sent = tx.send(map(host)) => sent.is_ok(),
            () = cancel.cancelled() => false,
        };
        if !sent {
            return;
        }
    }
}

/// Copies hosts on, filling in the hostname the plan knows for an address.
async fn relabel(
    plan: Arc<HostPlan>,
    mut rx: mpsc::Receiver<HostRef>,
    tx: mpsc::Sender<HostRef>,
    cancel: CancelToken,
) {
    loop {
        let host = tokio::select! {
            next = rx.recv() => match next {
                Some(host) => host,
                None => return,
            },
            () = cancel.cancelled() => return,
        };
        let host = HostRef {
            hostname: host
                .hostname
                .or_else(|| plan.hostnames.get(&host.ip).cloned()),
            ip: host.ip,
        };
        let sent = tokio::select! {
            sent = tx.send(host) => sent.is_ok(),
            () = cancel.cancelled() => false,
        };
        if !sent {
            return;
        }
    }
}

/// Emits `Progress` for the running stages about every 100 ms, while something changed.
async fn tick_progress(
    stages: Vec<(Capability, StageStatsHandle, Option<u64>)>,
    sink: EventSink,
    stop: CancelToken,
) {
    let mut last: HashMap<Capability, u64> = HashMap::new();
    loop {
        tokio::select! {
            () = stop.cancelled() => return,
            () = tokio::time::sleep(PROGRESS_INTERVAL) => {}
        }
        // Nobody is listening any more (the stream was dropped): stop instead of ticking forever.
        if sink.is_closed() {
            return;
        }
        for (stage, stats, total) in &stages {
            let s = stats.snapshot();
            let done = match stage {
                Capability::Identify | Capability::Enrich => s.items_out,
                _ => s.items_in,
            };
            if last.get(stage) == Some(&done) {
                continue;
            }
            last.insert(*stage, done);
            let progress = Progress {
                stage: *stage,
                done,
                total: *total,
            };
            if !sink.send(ScanEvent::Progress(progress)).await {
                return;
            }
        }
    }
}

/// The network stages, wired for `w.wiring`. Every stage task goes into `set`.
fn spawn_stages(
    w: &Arc<Wired>,
    set: &mut JoinSet<()>,
    backends: &Backends,
    hint_targets: Vec<Target>,
) {
    let wire = w.wiring;
    let order = w.shared.options.limits.host_order;

    // Hosts: from the feeder, through HostAlive when it is on.
    let mut hosts_rx: Option<mpsc::Receiver<HostRef>> = None;
    if wire.alive {
        let (ip_tx, ip_rx) = mpsc::channel::<IpAddr>(HOST_CHANNEL);
        set.spawn(feed_hosts(
            Arc::clone(&w.plan),
            order,
            ip_tx,
            |h| h.ip,
            w.cancel.clone(),
        ));
        let (alive_tx, alive_rx) = mpsc::channel::<HostRef>(HOST_CHANNEL);
        let (host_tx, host_rx) = mpsc::channel::<HostRef>(HOST_CHANNEL);
        let ctx = w.ctx(Capability::HostAlive, ip_rx, alive_tx);
        let stage = Arc::clone(&backends.alive);
        let options = &w.shared.options;
        let config = AliveConfig {
            ports: options.limits.alive_ports.clone(),
            ping_timeout: options.ping_timeout,
            ping_concurrency: options.limits.ping_concurrency,
            ping_rate_per_sec: options.limits.ping_rate_per_sec,
            echo_spacing: ECHO_SPACING,
            rtt: Arc::clone(&w.rtt),
            pool: Arc::clone(&w.pool),
            connector: Arc::clone(&w.connector),
            ping: backends.ping.clone(),
        };
        let w2 = Arc::clone(w);
        set.spawn(async move {
            stage(ctx, config).await;
            w2.complete(Capability::HostAlive).await;
        });
        set.spawn(relabel(
            Arc::clone(&w.plan),
            alive_rx,
            host_tx,
            w.cancel.clone(),
        ));
        hosts_rx = Some(host_rx);
    } else if wire.consumes_hosts() {
        let (tx, rx) = mpsc::channel::<HostRef>(HOST_CHANNEL);
        set.spawn(feed_hosts(
            Arc::clone(&w.plan),
            order,
            tx,
            |h| h,
            w.cancel.clone(),
        ));
        hosts_rx = Some(rx);
    }

    // Open ports: from the sweep or the expander.
    let mut ports_rx: Option<mpsc::Receiver<OpenPort>> = None;
    if wire.sweep {
        let (tx, rx) = mpsc::channel::<OpenPort>(PORT_CHANNEL);
        let input = hosts_rx.take().unwrap_or_else(|| mpsc::channel(1).1);
        let config = || SweepConfig {
            ports: w.ports.clone(),
            rtt: Arc::clone(&w.rtt),
            pool: Arc::clone(&w.pool),
            pool_size: Arc::clone(&w.pool_size),
            connector: Arc::clone(&w.connector),
            hosts_known_alive: wire.alive,
            requested: w.shared.options.connect_concurrency,
            soft_limit: w.soft_limit,
            open_fds: w.open_fds,
        };
        let ctx = w.ctx(Capability::PortSweep, input, tx.clone());
        let main = run_sweep(ctx, config());
        // Hints go to the sweep as single-port jobs when Identify is off.
        let hint_ctx = w.ctx(Capability::PortSweep, mpsc::channel::<HostRef>(1).1, tx);
        let hint_jobs = SweepShared::new(&hint_ctx, config());
        let jobs = if wire.hint_lane == Some(HintLane::Sweep) {
            hint_targets.clone()
        } else {
            Vec::new()
        };
        let cancel = w.cancel.clone();
        let w2 = Arc::clone(w);
        set.spawn(async move {
            let hints = async {
                let hint_jobs = Arc::new(hint_jobs);
                for target in jobs {
                    if cancel.is_cancelled() {
                        break;
                    }
                    hint_jobs.sweep_port(&target.host, target.port).await;
                }
                drop(hint_ctx);
            };
            tokio::join!(main, hints);
            w2.complete(Capability::PortSweep).await;
        });
        ports_rx = Some(rx);
    } else if wire.expand {
        let (tx, rx) = mpsc::channel::<OpenPort>(PORT_CHANNEL);
        let input = hosts_rx.take().unwrap_or_else(|| mpsc::channel(1).1);
        let ctx = StageCtx {
            input,
            output: tx,
            stats: StageStatsHandle::new(),
            hosts: Arc::clone(&w.hosts),
            cancel: w.cancel.clone(),
            events: w.sink.clone(),
        };
        set.spawn(run_expander(ctx, w.ports.clone()));
        ports_rx = Some(rx);
    }
    // Hosts that no later stage takes (HostAlive alone) are read and dropped.
    if let Some(rx) = hosts_rx.take() {
        set.spawn(drain(rx, w.cancel.clone()));
    }

    // Identify and Enrich.
    if wire.identify {
        let input = ports_rx.take().unwrap_or_else(|| mpsc::channel(1).1);
        let (ep_tx, ep_rx) = mpsc::channel::<EndpointCtx>(ENDPOINT_CHANNEL);
        let seen = Arc::new(Seen::default());
        let mut deferred = Vec::new();
        let hints = (wire.hint_lane == Some(HintLane::Identify)).then(|| {
            // A cached hint the sweep covers waits in Identify for the sweep to finish (see
            // `sweep_covers`); it is not held in `seen`, so the sweep can claim it.
            let (covered, hint_targets): (Vec<Target>, Vec<Target>) = hint_targets
                .into_iter()
                .partition(|t| sweep_covers(wire.sweep, &w.ports, t));
            deferred = covered;
            // Every other hint endpoint is held for the lane before the sweep can find it, so a
            // cached hint keeps its tag (and so its no-credentials rule) whoever is faster.
            for target in &hint_targets {
                seen.reserve(&target.host, target.port);
            }
            let (tx, rx) = mpsc::channel::<Target>(HOST_CHANNEL);
            let cancel = w.cancel.clone();
            let targets = hint_targets;
            let delay = backends.hint_lane_delay;
            set.spawn(async move {
                if !delay.is_zero() {
                    tokio::select! {
                        () = tokio::time::sleep(delay) => {}
                        () = cancel.cancelled() => return,
                    }
                }
                for target in targets {
                    let sent = tokio::select! {
                        sent = tx.send(target) => sent.is_ok(),
                        () = cancel.cancelled() => false,
                    };
                    if !sent {
                        return;
                    }
                }
            });
            rx
        });
        let parts = IdentifyParts {
            shared: Arc::clone(&w.shared),
            hints,
            deferred,
            seen,
            aliases: Arc::new(AliasTable::new(w.plan.own_addrs.clone())),
            forward: wire.enrich,
            slots: w.http_slots,
        };
        let ctx = w.ctx(Capability::Identify, input, ep_tx);
        let w2 = Arc::clone(w);
        set.spawn(async move {
            run_identify(ctx, parts).await;
            w2.complete(Capability::Identify).await;
        });
        if wire.enrich {
            let (unit_tx, _unit_rx) = mpsc::channel::<()>(1);
            let ctx = w.ctx(Capability::Enrich, ep_rx, unit_tx);
            let shared = Arc::clone(&w.shared);
            let slots = w.shared.options.enrich_concurrency;
            let w2 = Arc::clone(w);
            set.spawn(async move {
                run_enrich(ctx, shared, slots).await;
                w2.complete(Capability::Enrich).await;
            });
        }
    } else if let Some(rx) = ports_rx.take() {
        // PortSweep without Identify: the open ports are the result.
        set.spawn(drain(rx, w.cancel.clone()));
    }
}

/// Collects the hints T0 forwards, after it has emitted `HintFound` for every hint.
async fn run_hint_stage(w: &Arc<Wired>, backends: &Backends, feed: Vec<Hint>) -> Vec<Hint> {
    let (in_tx, in_rx) = mpsc::channel::<Hint>(HOST_CHANNEL);
    let (out_tx, mut out_rx) = mpsc::channel::<Hint>(HOST_CHANNEL);
    let ctx = w.ctx(Capability::Hints, in_rx, out_tx);
    let stage = Arc::clone(&backends.hints);
    let cancel = w.cancel.clone();
    let feeder = async move {
        for hint in feed {
            let sent = tokio::select! {
                sent = in_tx.send(hint) => sent.is_ok(),
                () = cancel.cancelled() => false,
            };
            if !sent {
                return;
            }
        }
    };
    let collector = async {
        let mut forwarded = Vec::new();
        while let Some(hint) = out_rx.recv().await {
            forwarded.push(hint);
        }
        forwarded
    };
    let (_, (), forwarded) = tokio::join!(feeder, stage(ctx), collector);
    w.complete(Capability::Hints).await;
    forwarded
}

fn failure_of(error: &ScanError) -> ScanFailure {
    ScanFailure {
        code: error.code().to_owned(),
        message: error.to_string(),
    }
}

pub(crate) fn empty_summary(
    scan_id: String,
    started: Instant,
    error: Option<ScanFailure>,
) -> ScanSummary {
    ScanSummary {
        scan_id,
        duration_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        hosts: 0,
        hosts_alive: None,
        ports_probed: 0,
        ports_open: 0,
        endpoints: 0,
        endpoints_auth_required: 0,
        endpoints_tls_failed: 0,
        models: 0,
        warnings: 0,
        internal_errors: 0,
        cancelled: false,
        deadline_exceeded: false,
        permits: Permits {
            connect: 0,
            http: 0,
        },
        error,
    }
}

/// Runs one scan to the end. See the module docs.
pub(crate) async fn run_scan<R: Resolve>(
    input: ScanInput,
    backends: Backends,
    resolver: &R,
    tx: mpsc::Sender<ScanEvent>,
    cancel: CancelToken,
    state: Arc<SummaryState>,
) {
    let scan_id = new_scan_id();
    let span = tracing::debug_span!("scan", %scan_id);
    run(input, backends, resolver, tx, cancel, state, scan_id)
        .instrument(span)
        .await;
}

async fn run<R: Resolve>(
    input: ScanInput,
    backends: Backends,
    resolver: &R,
    tx: mpsc::Sender<ScanEvent>,
    cancel: CancelToken,
    state: Arc<SummaryState>,
    scan_id: String,
) {
    let started = Instant::now();
    let ScanInput {
        providers,
        options,
        targets,
    } = input;
    let wire = wiring(options.capabilities);

    // The scan deadline starts with the scan, before any name is resolved, and fires the token.
    let deadline_hit = Arc::new(AtomicBool::new(false));
    let deadline_task = options.scan_deadline.map(|limit| {
        let flag = Arc::clone(&deadline_hit);
        let token = cancel.clone();
        tokio::spawn(async move {
            tokio::select! {
                () = tokio::time::sleep(limit) => {
                    flag.store(true, Ordering::Release);
                    token.cancel();
                }
                () = token.cancelled() => {}
            }
        })
    });

    // 1. Everything that can fail before `Started`. Name resolution is raced against the token, so
    //    a cancel or the deadline ends the scan instead of waiting for a slow resolver.
    let hint_lane_connects = matches!(wire.hint_lane, Some(HintLane::Identify | HintLane::Sweep));
    let preparing = async {
        match prepare(&targets, &options, resolver).await {
            Ok(plan) => prepare_hints(&options, &plan, resolver, hint_lane_connects)
                .await
                .map(|hints| (plan, hints)),
            Err(error) => Err(error),
        }
    };
    let prepared = tokio::select! {
        biased;
        () = cancel.cancelled() => {
            let deadline = deadline_hit.load(Ordering::Acquire);
            let (models, warnings) = (Vec::new(), Vec::new());
            Err(if deadline {
                ScanError::DeadlineExceeded { models, warnings }
            } else {
                ScanError::Cancelled { models, warnings }
            })
        }
        prepared = preparing => prepared,
    };
    let (plan, hints) = match prepared {
        Ok(both) => both,
        Err(error) => {
            tracing::debug!(code = error.code(), "scan failed before Started");
            if let Some(task) = deadline_task {
                task.abort();
            }
            let mut summary = empty_summary(scan_id, started, Some(failure_of(&error)));
            match &error {
                ScanError::Cancelled { .. } => summary.cancelled = true,
                ScanError::DeadlineExceeded { .. } => summary.deadline_exceeded = true,
                _ => {}
            }
            state.set_error(error);
            state.set_summary(summary);
            return;
        }
    };
    let soft = if options.raise_fd_limit {
        raise_fd_limit().or_else(soft_fd_limit)
    } else {
        soft_fd_limit()
    };
    let open_fds = open_fd_count();
    let pools = plan_pools(
        soft,
        open_fds,
        options.connect_concurrency,
        options.identify_concurrency,
    );

    // 2. `Started`, then the resolution warnings.
    let ledger = Ledger::new(options.limits.max_retained_bytes);
    let sink = EventSink::tapped(tx.clone(), cancel.clone(), ledger.clone());
    let port_plan = providers.port_plan();
    let ports: Vec<u16> = port_plan.ports().to_vec();
    let permits = Permits {
        connect: pools.connect,
        http: pools.http,
    };
    let hosts = plan.unique();
    let started_event = ScanEvent::Started {
        scan_id: scan_id.clone(),
        targets: targets.iter().map(ToString::to_string).collect(),
        hosts: count(hosts),
        ports: if wire.sweep || wire.expand {
            ports.clone()
        } else {
            Vec::new()
        },
        capabilities: options.capabilities,
        permits,
    };
    let mut ok = sink.send(started_event).await;
    let mut warnings = plan.warnings.clone();
    warnings.extend(hints.warnings.iter().cloned());
    if pools.clamped {
        warnings.push(ScanWarning::FdLimitClamped {
            requested: options.connect_concurrency,
            effective: pools.connect,
            soft_limit: soft.unwrap_or(0),
            open_fds: open_fds.unwrap_or(0),
        });
    }
    if !wire.hints {
        let ignored = options.hints.len() + options.cached_hints.len();
        if ignored > 0 {
            warnings.push(ScanWarning::HintsIgnored { count: ignored });
        }
    }
    for warning in warnings {
        ok = ok && sink.send(ScanEvent::Warning(warning)).await;
    }

    let stats: Vec<(Capability, StageStatsHandle)> = [
        Capability::Hints,
        Capability::HostAlive,
        Capability::PortSweep,
        Capability::Identify,
        Capability::Enrich,
    ]
    .into_iter()
    .map(|c| (c, StageStatsHandle::new()))
    .collect();
    let shared = Arc::new(Shared {
        transport: backends.transport.clone(),
        providers,
        options,
        global_http: Arc::new(Semaphore::new(pools.http.max(1))),
    });
    let wired = Arc::new(Wired {
        wiring: wire,
        shared: Arc::clone(&shared),
        plan: Arc::new(plan),
        hosts: Arc::new(HostMap::default()),
        sink: sink.clone(),
        cancel: cancel.clone(),
        ports,
        pool: Arc::new(Semaphore::new(pools.connect.max(1))),
        pool_size: Arc::new(AtomicUsize::new(pools.connect.max(1))),
        rtt: Arc::new(rtt_table(shared.options.connect_timeout)),
        connector: Arc::clone(&backends.connector),
        soft_limit: soft.unwrap_or(0),
        open_fds: open_fds.unwrap_or(0),
        http_slots: pools.http,
        stats,
    });

    // 3. Hints: every `HintFound` before any network stage starts.
    let mut hint_targets: Vec<Target> = Vec::new();
    if ok && wire.hints {
        let forwarded = run_hint_stage(&wired, &backends, hints.feed.clone()).await;
        hint_targets = forwarded
            .iter()
            .filter_map(|h| hints.targets.get(h.origin()).cloned())
            .collect();
    }

    // 4. The network stages.
    let mut set: JoinSet<()> = JoinSet::new();
    let ticker = (ok && !cancel.is_cancelled()).then(|| {
        let mut watched = Vec::new();
        let hosts_total = Some(count(hosts));
        if wire.alive {
            watched.push((
                Capability::HostAlive,
                wired.stats(Capability::HostAlive),
                hosts_total,
            ));
        }
        if wire.sweep {
            let per_host = u128::try_from(wired.ports.len()).unwrap_or(u128::MAX);
            let total = (!wire.alive).then(|| count(hosts.saturating_mul(per_host)));
            watched.push((
                Capability::PortSweep,
                wired.stats(Capability::PortSweep),
                total,
            ));
        }
        for (on, stage) in [
            (wire.identify, Capability::Identify),
            (wire.enrich, Capability::Enrich),
        ] {
            if on {
                watched.push((stage, wired.stats(stage), None));
            }
        }
        // A child of the scan token: when the scan is cancelled or dropped the ticker ends with it,
        // and the driver ending its stages first stops it by cancelling just this child.
        let stop = cancel.child();
        let handle = tokio::spawn(tick_progress(watched, sink.clone(), stop.clone()));
        (stop, handle)
    });
    if ok && !cancel.is_cancelled() {
        spawn_stages(&wired, &mut set, &backends, hint_targets);
    }
    // A stage or plumbing task that panicked is an internal error, not a quiet end (M5). The task
    // is not mapped back to its stage, so it is attributed to the last stage that is switched on.
    let last_stage = [
        (wire.enrich, Capability::Enrich),
        (wire.identify, Capability::Identify),
        (wire.sweep, Capability::PortSweep),
        (wire.alive, Capability::HostAlive),
    ]
    .into_iter()
    .find_map(|(on, stage)| on.then_some(stage))
    .unwrap_or(Capability::Hints);
    while let Some(done) = set.join_next().await {
        if let Err(error) = done {
            report_join_error(&sink, last_stage, None, &error).await;
        }
    }
    if let Some((stop, handle)) = ticker {
        stop.cancel();
        let _ = handle.await;
    }
    if let Some(task) = deadline_task {
        task.abort();
    }

    // 5. The summary.
    let totals = ledger.totals();
    let deadline_exceeded = deadline_hit.load(Ordering::Acquire);
    let sweep = wired.stats(Capability::PortSweep).snapshot();
    let summary = ScanSummary {
        scan_id,
        duration_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        hosts: count(hosts),
        hosts_alive: wire
            .alive
            .then(|| wired.stats(Capability::HostAlive).snapshot().items_out),
        ports_probed: if wire.sweep { sweep.items_in } else { 0 },
        ports_open: if wire.sweep { sweep.items_out } else { 0 },
        endpoints: totals.endpoints,
        endpoints_auth_required: totals.auth_required,
        endpoints_tls_failed: totals.tls_failed,
        models: totals.models,
        warnings: totals.warnings,
        internal_errors: totals.internal_errors,
        cancelled: cancel.is_cancelled() && !deadline_exceeded,
        deadline_exceeded,
        permits,
        error: None,
    };
    tracing::debug!(
        endpoints = summary.endpoints,
        models = summary.models,
        cancelled = summary.cancelled,
        "scan finished"
    );
    state.set_summary(summary);
}

#[cfg(test)]
mod tests;
