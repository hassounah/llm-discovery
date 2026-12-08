//! Raw-socket test servers. Every listener keeps an accept log (peer addresses) and a request log
//! (request heads). Promoted from the Gate 0 spike.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;

/// A function from a request head to the raw response.
pub(crate) type Reply = Arc<dyn Fn(&str) -> Vec<u8> + Send + Sync>;

/// Builds the response to one request from its head (the request line and headers).
#[derive(Clone)]
pub(crate) struct Responder(pub(crate) Reply);

impl Responder {
    pub(crate) fn new(f: impl Fn(&str) -> Vec<u8> + Send + Sync + 'static) -> Self {
        Self(Arc::new(f))
    }
}

impl std::fmt::Debug for Responder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Responder(..)")
    }
}

/// What the listener does with an accepted connection.
#[derive(Clone, Debug)]
pub(crate) enum Behaviour {
    /// Accept, read nothing useful, never answer.
    AcceptNeverAnswer,
    /// Accept and close immediately.
    CloseImmediately,
    /// Answer with bytes that are not HTTP.
    Garbage,
    /// Answer with a TLS alert record (TLS bytes on a plaintext connection).
    TlsBytesOnPlain,
    /// Answer with a valid response, one byte at a time with a delay between bytes.
    DripFeed { delay: Duration },
    /// Declare more `Content-Length` than is sent, then close.
    LyingContentLength,
    /// Send a chunked response and close in the middle of a chunk.
    TruncatedChunked,
    /// Answer `400 Bad Request` to whatever arrives (a plaintext server hit by a TLS client).
    Http400,
    /// Answer with a fixed, complete response. The connection is kept alive for further requests.
    Static(Vec<u8>),
    /// Answer with a different fixed response for each successive request on any connection. The
    /// last one repeats.
    Sequence(Vec<Vec<u8>>),
    /// Send headers declaring a huge body, then send nothing.
    HugeContentLengthHeadersOnly,
    /// Send headers declaring a body of this many bytes, then send nothing.
    DeclaredLengthHeadersOnly(usize),
    /// Send a chunked 200 and stream chunks forever.
    EndlessChunked,
    /// Send a response head with a header value of the given size.
    HugeHeader(usize),
    /// Answer by request path (the query is ignored). Unlisted paths get an empty `404`.
    Routes(Vec<(String, Vec<u8>)>),
    /// Like `Routes`, with bodies shared between servers, so many servers can serve one large
    /// response without each holding a copy.
    SharedRoutes(Vec<(String, Arc<Vec<u8>>)>),
    /// Answer every request with whatever the responder builds from its head, so a response can
    /// depend on a header (such as `Authorization`).
    Respond(Responder),
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A running raw listener.
pub(crate) struct RawServer {
    /// Bound address.
    pub(crate) addr: SocketAddr,
    accepts: Arc<Mutex<Vec<SocketAddr>>>,
    requests: Arc<Mutex<Vec<String>>>,
    task: JoinHandle<()>,
}

impl RawServer {
    /// Starts on `127.0.0.1` with an ephemeral port.
    pub(crate) async fn start(behaviour: Behaviour) -> Self {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.expect("bind");
        Self::start_on(listener, behaviour)
    }

    /// Starts on an already bound listener.
    pub(crate) fn start_on(listener: TcpListener, behaviour: Behaviour) -> Self {
        let addr = listener.local_addr().expect("local_addr");
        let accepts = Arc::new(Mutex::new(Vec::new()));
        let requests = Arc::new(Mutex::new(Vec::new()));
        let counter = Arc::new(Mutex::new(0usize));
        let task = tokio::spawn({
            let accepts = Arc::clone(&accepts);
            let requests = Arc::clone(&requests);
            async move {
                loop {
                    let Ok((stream, peer)) = listener.accept().await else {
                        return;
                    };
                    lock(&accepts).push(peer);
                    tokio::spawn(serve(
                        stream,
                        behaviour.clone(),
                        Arc::clone(&requests),
                        Arc::clone(&counter),
                    ));
                }
            }
        });
        Self {
            addr,
            accepts,
            requests,
            task,
        }
    }

    /// Peer addresses of every accepted connection, in order.
    pub(crate) fn accepts(&self) -> Vec<SocketAddr> {
        lock(&self.accepts).clone()
    }

    /// Request heads (everything up to the blank line) received so far.
    pub(crate) fn requests(&self) -> Vec<String> {
        lock(&self.requests).clone()
    }
}

impl Drop for RawServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// Builds a complete HTTP/1.1 response.
pub(crate) fn http_response(status: &str, headers: &[(&str, &str)], body: &[u8]) -> Vec<u8> {
    let mut out = format!("HTTP/1.1 {status}\r\n").into_bytes();
    for (k, v) in headers {
        out.extend_from_slice(format!("{k}: {v}\r\n").as_bytes());
    }
    out.extend_from_slice(format!("Content-Length: {}\r\n\r\n", body.len()).as_bytes());
    out.extend_from_slice(body);
    out
}

/// Reads until the end of the request head. `None` on EOF or error before a complete head.
pub(crate) async fn read_head<S: AsyncReadExt + Unpin>(stream: &mut S) -> Option<String> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 1024];
    loop {
        let n = stream.read(&mut tmp).await.ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(tmp.get(..n)?);
        if buf.windows(4).any(|w| w == b"\r\n\r\n") {
            return Some(String::from_utf8_lossy(&buf).into_owned());
        }
        if buf.len() > 64 * 1024 {
            return None;
        }
    }
}

async fn drain(stream: &mut TcpStream) {
    let mut sink = [0u8; 256];
    while matches!(stream.read(&mut sink).await, Ok(n) if n > 0) {}
}

async fn serve(
    mut stream: TcpStream,
    behaviour: Behaviour,
    requests: Arc<Mutex<Vec<String>>>,
    counter: Arc<Mutex<usize>>,
) {
    match behaviour {
        Behaviour::CloseImmediately => {}
        Behaviour::AcceptNeverAnswer => drain(&mut stream).await,
        Behaviour::Garbage => {
            let _ = read_head(&mut stream).await;
            let _ = stream
                .write_all(b"\x00\x01\x02 not http at all \xff\xfe\r\n\r\n")
                .await;
        }
        Behaviour::TlsBytesOnPlain => {
            let _ = read_head(&mut stream).await;
            // A fatal handshake_failure alert record.
            let _ = stream
                .write_all(&[0x15, 0x03, 0x03, 0x00, 0x02, 0x02, 0x28])
                .await;
        }
        Behaviour::Http400 => {
            // Do not wait for a complete head: a TLS ClientHello has no CRLFCRLF.
            let mut tmp = [0u8; 2048];
            let _ = stream.read(&mut tmp).await;
            let _ = stream
                .write_all(&http_response(
                    "400 Bad Request",
                    &[("Connection", "close")],
                    b"bad",
                ))
                .await;
        }
        Behaviour::DripFeed { delay } => {
            if let Some(head) = read_head(&mut stream).await {
                lock(&requests).push(head);
                let resp = http_response("200 OK", &[], b"drip");
                for byte in resp {
                    if stream.write_all(&[byte]).await.is_err() {
                        return;
                    }
                    let _ = stream.flush().await;
                    tokio::time::sleep(delay).await;
                }
            }
        }
        Behaviour::LyingContentLength => {
            if let Some(head) = read_head(&mut stream).await {
                lock(&requests).push(head);
                let _ = stream
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\nshort")
                    .await;
            }
        }
        Behaviour::TruncatedChunked => {
            if let Some(head) = read_head(&mut stream).await {
                lock(&requests).push(head);
                let _ = stream
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n10\r\nonly-part",
                    )
                    .await;
            }
        }
        Behaviour::HugeContentLengthHeadersOnly => {
            if let Some(head) = read_head(&mut stream).await {
                lock(&requests).push(head);
                let _ = stream
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 1000000000\r\n\r\n")
                    .await;
                drain(&mut stream).await;
            }
        }
        Behaviour::DeclaredLengthHeadersOnly(len) => {
            if let Some(head) = read_head(&mut stream).await {
                lock(&requests).push(head);
                let _ = stream
                    .write_all(
                        format!("HTTP/1.1 200 OK\r\nContent-Length: {len}\r\n\r\n").as_bytes(),
                    )
                    .await;
                drain(&mut stream).await;
            }
        }
        Behaviour::EndlessChunked => {
            if let Some(head) = read_head(&mut stream).await {
                lock(&requests).push(head);
                if stream
                    .write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
                    .await
                    .is_err()
                {
                    return;
                }
                let chunk = format!("400\r\n{}\r\n", "a".repeat(0x400));
                while stream.write_all(chunk.as_bytes()).await.is_ok() {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            }
        }
        Behaviour::HugeHeader(size) => {
            if let Some(head) = read_head(&mut stream).await {
                lock(&requests).push(head);
                let mut resp = b"HTTP/1.1 200 OK\r\nX-Big: ".to_vec();
                resp.extend(std::iter::repeat_n(b'a', size));
                resp.extend_from_slice(b"\r\nContent-Length: 0\r\n\r\n");
                let _ = stream.write_all(&resp).await;
                drain(&mut stream).await;
            }
        }
        Behaviour::Static(resp) => {
            while let Some(head) = read_head(&mut stream).await {
                lock(&requests).push(head);
                if stream.write_all(&resp).await.is_err() {
                    return;
                }
            }
        }
        Behaviour::Routes(routes) => {
            let not_found = http_response("404 Not Found", &[], b"");
            while let Some(head) = read_head(&mut stream).await {
                let path = head
                    .split_whitespace()
                    .nth(1)
                    .and_then(|target| target.split('?').next())
                    .unwrap_or("")
                    .to_owned();
                lock(&requests).push(head);
                let resp = routes
                    .iter()
                    .find(|(p, _)| *p == path)
                    .map_or(&not_found, |(_, r)| r);
                if stream.write_all(resp).await.is_err() {
                    return;
                }
            }
        }
        Behaviour::SharedRoutes(routes) => {
            let not_found = Arc::new(http_response("404 Not Found", &[], b""));
            while let Some(head) = read_head(&mut stream).await {
                let path = head
                    .split_whitespace()
                    .nth(1)
                    .and_then(|target| target.split('?').next())
                    .unwrap_or("")
                    .to_owned();
                lock(&requests).push(head);
                let resp = routes
                    .iter()
                    .find(|(p, _)| *p == path)
                    .map_or(&not_found, |(_, r)| r);
                if stream.write_all(resp).await.is_err() {
                    return;
                }
            }
        }
        Behaviour::Respond(responder) => {
            while let Some(head) = read_head(&mut stream).await {
                let resp = (responder.0)(&head);
                lock(&requests).push(head);
                if stream.write_all(&resp).await.is_err() {
                    return;
                }
            }
        }
        Behaviour::Sequence(list) => {
            while let Some(head) = read_head(&mut stream).await {
                lock(&requests).push(head);
                let idx = {
                    let mut c = lock(&counter);
                    let i = *c;
                    *c += 1;
                    i
                };
                let Some(resp) = list.get(idx).or_else(|| list.last()) else {
                    return;
                };
                if stream.write_all(resp).await.is_err() {
                    return;
                }
            }
        }
    }
}
