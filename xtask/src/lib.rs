//! Library half of `xtask`: the fixture recorder and scrubber (plan step 0.3a), kept in a library so
//! the integration tests can reach them.

#![forbid(unsafe_code)]

pub mod docs;
pub mod manifest;
pub mod record;
pub mod scrub;
