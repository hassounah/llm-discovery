//! A scripted [`Transport`] for in-crate tests.
//!
//! The type is declared here so later steps can depend on it. Its scripting and recording
//! implementation lands in plan step 1.6.

use std::time::Duration;

use crate::credentials::Credential;
use crate::http::transport::{BodyClass, FetchFuture, Origin, RequestSpec, Transport};

/// A transport that answers from a script instead of the network.
#[derive(Debug, Default)]
pub(crate) struct FakeTransport {
    _private: (),
}

impl FakeTransport {
    pub(crate) fn new() -> Self {
        Self::default()
    }
}

impl Transport for FakeTransport {
    fn fetch<'a>(
        &'a self,
        origin: &'a Origin,
        req: &'a RequestSpec,
        class: BodyClass,
        auth: Option<&'a Credential>,
        timeout: Duration,
    ) -> FetchFuture<'a> {
        let _ = (origin, req, class, auth, timeout);
        unimplemented!("FakeTransport scripting lands in plan step 1.6")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use static_assertions::assert_impl_all;

    assert_impl_all!(FakeTransport: Send, Sync);

    #[test]
    fn can_be_used_as_a_transport_object() {
        let _transport: Box<dyn Transport> = Box::new(FakeTransport::new());
    }
}
