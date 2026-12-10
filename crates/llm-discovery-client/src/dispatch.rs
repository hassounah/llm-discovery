//! Choosing the backend for a record: the resolved target of a client (D15, D16, D25).
//!
//! Step 2.2b only needs the `Target` that the rig backend is built from; `resolve` arrives in 2.3a-1.

use url::Origin;

use crate::options::Protocol;

/// Where a client sends, and what it asks for.
#[derive(Debug, Clone)]
pub(crate) struct Target {
    /// The wire protocol, never `Protocol::Auto` once resolved.
    pub(crate) protocol: Protocol,
    /// The origin every request goes to (D24).
    pub(crate) origin: Origin,
    /// The base URL the wire resolves its paths against, without a trailing slash.
    pub(crate) base: String,
    /// The model id.
    pub(crate) model: String,
}
