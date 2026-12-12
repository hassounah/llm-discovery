//! `impl HttpClientExt for Transport` (F3): rig sends through the crate's own transport, so the origin
//! gate, the key header, the timers and the limits apply to every rig call.
//!
//! A transport failure travels inside rig's boxed HTTP error (`Transient` or `Permanent`), and
//! `map_error` recovers it with a downcast. A non-2xx reply becomes
//! `InvalidStatusCodeWithDetails` carrying at most 64 KiB of body (D27), as rig's own client does.
//!
//! The transport's own log records are wanted even though rig polls these futures with its own records
//! dropped (see `quiet`): each send runs under the caller's dispatcher.

use std::future::Future;

use futures_util::StreamExt;
use rig_core::http_client::{
    Bytes, Error, HttpClientExt, LazyBody, MultipartForm, Request, Response, StatusCode,
    StreamingResponse,
};

use super::quiet::audible;
use crate::transport::{Body, BodyStream, Transport, TransportError};

/// Which transport failures a retry may fix: a failed connection, a stall, a connection that broke
/// mid-reply. The rest fail the same way again; the total deadline too, because it expires again unless
/// the caller raises it.
pub(crate) fn to_http_error(error: TransportError) -> Error {
    match error {
        TransportError::Connect { .. }
        | TransportError::Stalled { .. }
        | TransportError::BodyReset
        | TransportError::Request { .. } => Error::transient(error),
        _ => Error::permanent(error),
    }
}

/// The error for a non-success reply, with the (truncated) body read as lossy text.
fn non_success(
    status: StatusCode,
    headers: http::HeaderMap,
    body: Result<Bytes, TransportError>,
) -> Error {
    match body {
        Ok(bytes) => Error::non_success_with_details(
            status,
            headers,
            String::from_utf8_lossy(&bytes).into_owned(),
        ),
        Err(e) => to_http_error(e),
    }
}

async fn drain(mut stream: BodyStream) -> Result<Bytes, TransportError> {
    let mut body = Vec::new();
    while let Some(chunk) = stream.next().await {
        body.extend_from_slice(&chunk?);
    }
    Ok(Bytes::from(body))
}

impl HttpClientExt for Transport {
    fn send(
        &self,
        req: Request<Bytes>,
    ) -> impl Future<Output = Result<Response<LazyBody>, Error>> + Send + 'static {
        let transport = self.clone();
        async move {
            let reply = audible(Transport::send(&transport, req))
                .await
                .map_err(to_http_error)?;
            if !reply.status.is_success() {
                let body = Body::bytes(reply.body).await;
                return Err(non_success(reply.status, reply.headers, body));
            }
            let lazy: LazyBody =
                Box::pin(async move { reply.body.bytes().await.map_err(to_http_error) });
            let mut response = Response::new(lazy);
            *response.status_mut() = reply.status;
            *response.headers_mut() = reply.headers;
            Ok(response)
        }
    }

    fn send_multipart(
        &self,
        _req: Request<MultipartForm>,
    ) -> impl Future<Output = Result<Response<LazyBody>, Error>> + Send + 'static {
        std::future::ready(Err(to_http_error(TransportError::InvalidRequest {
            reason: "multipart requests are not supported".to_owned(),
        })))
    }

    fn send_streaming(
        &self,
        req: Request<Bytes>,
    ) -> impl Future<Output = Result<StreamingResponse, Error>> + Send {
        let transport = self.clone();
        async move {
            let reply = audible(Transport::send_streaming(&transport, req))
                .await
                .map_err(to_http_error)?;
            if !reply.status.is_success() {
                let body = drain(reply.stream).await;
                return Err(non_success(reply.status, reply.headers, body));
            }
            let stream = reply.stream.map(|chunk| chunk.map_err(to_http_error));
            let mut response = Response::new(Box::pin(stream) as _);
            *response.status_mut() = reply.status;
            *response.headers_mut() = reply.headers;
            Ok(response)
        }
    }
}
