//! Gate 0 transport spike. Throwaway: deleted at step 0.6.
//!
//! `raw` and `tls` depend only on std, tokio, tokio-rustls, rustls and rcgen so they can be promoted
//! unchanged into the library's `test_support`.

pub mod classify;
pub mod option_a;
pub mod raw;
pub mod tls;
pub mod tls_config;
