//! Messages from background tasks to the event loop.

use llm_discovery::{Progress, ScanEvent};

/// Capacity of the `AppMsg` channel (TRD 3.7.5).
pub const CHANNEL_CAPACITY: usize = 256;

/// A message tagged with the scan that produced it. The app drops messages whose generation is
/// not the current scan's, so a late `Closed` from a finished scan cannot fail a restarted one.
#[derive(Debug)]
pub struct Envelope {
    /// The scan generation the sender was started with.
    pub generation: u64,
    /// The message.
    pub msg: AppMsg,
}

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
