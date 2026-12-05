//! Capability-set wiring (TRD 3.6.6, OI-8).
//!
//! [`wiring`] is the one place that decides which stages run and how they connect for a capability
//! set. It is pure and total: every one of the 32 subsets gets an answer, including the two sets
//! that options validation rejects (`NONE`, and `Enrich` without `Identify`), so no wiring bug can
//! open a connection that a set does not authorise.
//!
//! Chain, with each stage present only when enabled:
//!
//! ```text
//! hosts -> [HostAlive] -> [PortSweep | expander] -> [Identify] -> [Enrich]
//! ```
//!
//! A stage with no enabled successor drains: its events are the result.

use crate::capability::{Capabilities, Capability};

/// Where the hints go once `HintFound` has been emitted for them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HintLane {
    /// Into Identify's hint lane.
    Identify,
    /// Into PortSweep as single-port jobs (Identify is off).
    Sweep,
    /// Nowhere: the hint is only reported, and no connection is made.
    Terminal,
}

/// Which stages run for a capability set, and how they connect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Wiring {
    /// T0 runs: `HintFound` is emitted for every hint. When off, supplied hints are ignored.
    pub(crate) hints: bool,
    /// T1 runs.
    pub(crate) alive: bool,
    /// T2 runs.
    pub(crate) sweep: bool,
    /// A host x port-plan expander feeds Identify (Identify is on and PortSweep is off).
    pub(crate) expand: bool,
    /// T3 runs.
    pub(crate) identify: bool,
    /// T4 runs. Never set without `identify`.
    pub(crate) enrich: bool,
    /// Where hints go. `None` when `hints` is off.
    pub(crate) hint_lane: Option<HintLane>,
}

impl Wiring {
    /// Whether any stage consumes hosts. When none does, the host iterator is not even started.
    pub(crate) fn consumes_hosts(&self) -> bool {
        self.alive || self.sweep || self.expand
    }

    /// The enabled stages in pipeline order, for `StageComplete`.
    pub(crate) fn stages(&self) -> Vec<Capability> {
        [
            (self.hints, Capability::Hints),
            (self.alive, Capability::HostAlive),
            (self.sweep, Capability::PortSweep),
            (self.identify, Capability::Identify),
            (self.enrich, Capability::Enrich),
        ]
        .into_iter()
        .filter_map(|(on, c)| on.then_some(c))
        .collect()
    }
}

/// The wiring for `caps`.
pub(crate) fn wiring(caps: Capabilities) -> Wiring {
    let hints = caps.contains(Capability::Hints);
    let alive = caps.contains(Capability::HostAlive);
    let sweep = caps.contains(Capability::PortSweep);
    let identify = caps.contains(Capability::Identify);
    // Enrich needs the endpoints Identify finds; without Identify it has nothing to work on.
    let enrich = identify && caps.contains(Capability::Enrich);
    let hint_lane = hints.then(|| {
        if identify {
            HintLane::Identify
        } else if sweep {
            HintLane::Sweep
        } else {
            HintLane::Terminal
        }
    });
    Wiring {
        hints,
        alive,
        sweep,
        expand: identify && !sweep,
        identify,
        enrich,
        hint_lane,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Capability; 5] = [
        Capability::Hints,
        Capability::HostAlive,
        Capability::PortSweep,
        Capability::Identify,
        Capability::Enrich,
    ];

    fn subset(mask: u8) -> Capabilities {
        ALL.iter()
            .enumerate()
            .filter(|(i, _)| mask & (1 << i) != 0)
            .map(|(_, c)| *c)
            .collect()
    }

    #[test]
    fn every_one_of_the_32_subsets_is_wired_consistently() {
        for mask in 0u8..32 {
            let caps = subset(mask);
            let w = wiring(caps);
            let has = |c| caps.contains(c);

            assert_eq!(w.hints, has(Capability::Hints), "{mask:05b}");
            assert_eq!(w.alive, has(Capability::HostAlive), "{mask:05b}");
            assert_eq!(w.sweep, has(Capability::PortSweep), "{mask:05b}");
            assert_eq!(w.identify, has(Capability::Identify), "{mask:05b}");
            // Enrich never runs without Identify.
            assert_eq!(
                w.enrich,
                has(Capability::Enrich) && has(Capability::Identify),
                "{mask:05b}"
            );
            // The expander exists exactly when Identify has no sweep in front of it.
            assert_eq!(w.expand, w.identify && !w.sweep, "{mask:05b}");
            assert!(!(w.expand && w.sweep), "{mask:05b}");

            // Rule 1: the hint lane is the first enabled of Identify, PortSweep, else terminal.
            let lane = match (w.hints, w.identify, w.sweep) {
                (false, _, _) => None,
                (true, true, _) => Some(HintLane::Identify),
                (true, false, true) => Some(HintLane::Sweep),
                (true, false, false) => Some(HintLane::Terminal),
            };
            assert_eq!(w.hint_lane, lane, "{mask:05b}");

            // Rule 5: StageComplete is for enabled stages only, in pipeline order.
            let stages = w.stages();
            let want: Vec<Capability> = ALL
                .iter()
                .copied()
                .filter(|c| match c {
                    Capability::Enrich => w.enrich,
                    other => has(*other),
                })
                .collect();
            assert_eq!(stages, want, "{mask:05b}");
        }
    }

    #[test]
    fn rule_3_host_alive_alone_touches_nothing_downstream() {
        let w = wiring(Capabilities::NONE.with(Capability::HostAlive));
        assert!(w.alive && !w.sweep && !w.expand && !w.identify && !w.enrich);
        assert!(w.consumes_hosts());
        let w = wiring(
            Capabilities::NONE
                .with(Capability::Hints)
                .with(Capability::HostAlive),
        );
        assert_eq!(w.hint_lane, Some(HintLane::Terminal));
        assert!(!w.sweep && !w.identify);
    }

    #[test]
    fn rule_4_sweep_or_expander_feeds_identify() {
        let quick = wiring(Capabilities::QUICK);
        assert!(quick.sweep && !quick.expand && quick.identify);
        let no_sweep = wiring(Capabilities::QUICK.without(Capability::PortSweep));
        assert!(!no_sweep.sweep && no_sweep.expand && no_sweep.identify);
    }

    #[test]
    fn only_hints_consumes_no_hosts() {
        let w = wiring(Capabilities::NONE.with(Capability::Hints));
        assert!(!w.consumes_hosts());
        assert_eq!(w.hint_lane, Some(HintLane::Terminal));
    }

    #[test]
    fn the_presets_wire_as_documented() {
        let all = wiring(Capabilities::ALL);
        assert_eq!(
            all.stages(),
            vec![
                Capability::Hints,
                Capability::HostAlive,
                Capability::PortSweep,
                Capability::Identify,
                Capability::Enrich
            ]
        );
        assert_eq!(all.hint_lane, Some(HintLane::Identify));
        let standard = wiring(Capabilities::STANDARD);
        assert_eq!(
            standard.stages(),
            vec![
                Capability::PortSweep,
                Capability::Identify,
                Capability::Enrich
            ]
        );
        assert_eq!(standard.hint_lane, None);
    }
}
