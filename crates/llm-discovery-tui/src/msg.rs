//! Messages from background tasks to the event loop.

use llm_discovery::{Progress, ScanEvent};

/// Capacity of the `AppMsg` channel (TRD 3.7.5).
pub const CHANNEL_CAPACITY: usize = 256;

/// What the forwarder tells the event loop.
#[derive(Debug)]
pub enum AppMsg {
    /// Any scan event other than `Progress`.
    Event(Box<ScanEvent>),
    /// The latest progress of one stage; older values were coalesced away.
    Progress(Progress),
    /// The event source ended.
    Closed,
}
