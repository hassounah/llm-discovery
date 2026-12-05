//! The HTTP layer. Everything here is `pub(crate)`; the rest of the library sees only the
//! [`transport`] contract and never touches reqwest or hyper types.

#![deny(clippy::indexing_slicing)]

pub(crate) mod cache;
pub(crate) mod classify;
pub(crate) mod client;
pub(crate) mod fetch;
pub(crate) mod tls;
pub(crate) mod transport;

#[cfg(test)]
mod tests;
