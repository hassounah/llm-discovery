//! The real ICMP backend: `surge-ping` over an unprivileged DGRAM socket (TRD 3.6.2).
//!
//! **Never RAW.** `surge-ping` quietly tries a RAW socket when the DGRAM one cannot be opened. To
//! keep that from happening, a DGRAM socket is opened (and dropped) here first; only when that works
//! is a `Client` built, and its socket type is checked again.
//!
//! **Unavailable only for good reason.** Where DGRAM is refused with `EPERM` or `EACCES` (Linux
//! `ping_group_range`, Windows without elevation) the backend reports [`EchoOutcome::Unavailable`]
//! once and remembers it, and the stage runs TCP-only. Any other failure to open the socket
//! (running out of file descriptors, buffers) is passing: that echo is [`EchoOutcome::Silent`], it
//! is not remembered, and the next host tries again. A send that is refused (a firewall rule for one
//! destination) is silence for that host, not the end of ICMP.
//!
//! Replies are matched on identifier (where the kernel leaves it to us), sequence and source by
//! [`is_reply_to`], on top of what `surge-ping` already does.

use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::io;
use std::net::IpAddr;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use socket2::{Domain, Protocol, Socket, Type};
use surge_ping::{Client, Config, ICMP, IcmpPacket, PingIdentifier, PingSequence};

use super::{EchoFuture, EchoOutcome, EchoReply, PingBackend, is_reply_to};

/// The ICMP type of an IPv4 echo reply.
const ICMP4_ECHO_REPLY: u8 = 0;
/// The ICMP type of an IPv6 echo reply.
const ICMP6_ECHO_REPLY: u8 = 129;
/// The echo payload. Eight bytes, no meaning.
const PAYLOAD: [u8; 8] = *b"lldisc01";

/// Why a client could not be opened.
#[derive(Debug, Clone, PartialEq, Eq)]
enum OpenError {
    /// The system refuses unprivileged ICMP sockets. Permanent for this process.
    Denied(String),
    /// Anything else. It may pass, so it is not remembered.
    Passing,
}

/// Why there is no client for this echo.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Unusable {
    /// ICMP is not available, and will not become so.
    Never(String),
    /// Not now.
    Later,
}

/// What is remembered about one address family.
enum Slot<T> {
    Ready(T),
    Never(String),
}

/// A value made on first use, remembered when it is made or refused for good, and made again
/// otherwise.
struct Cached<T>(Mutex<Option<Slot<T>>>);

impl<T> Default for Cached<T> {
    fn default() -> Self {
        Self(Mutex::new(None))
    }
}

impl<T: Clone> Cached<T> {
    fn get(&self, open: impl FnOnce() -> Result<T, OpenError>) -> Result<T, Unusable> {
        let mut slot = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        match slot.as_ref() {
            Some(Slot::Ready(value)) => return Ok(value.clone()),
            Some(Slot::Never(reason)) => return Err(Unusable::Never(reason.clone())),
            None => {}
        }
        match open() {
            Ok(value) => {
                *slot = Some(Slot::Ready(value.clone()));
                Ok(value)
            }
            Err(OpenError::Denied(reason)) => {
                *slot = Some(Slot::Never(reason.clone()));
                Err(Unusable::Never(reason))
            }
            Err(OpenError::Passing) => Err(Unusable::Later),
        }
    }
}

/// `surge-ping` behind the [`PingBackend`] seam. One client per address family, made on first use.
#[derive(Default)]
pub(crate) struct SurgeBackend {
    v4: Cached<Client>,
    v6: Cached<Client>,
}

impl SurgeBackend {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn client(&self, v6: bool) -> Result<Client, Unusable> {
        let cached = if v6 { &self.v6 } else { &self.v4 };
        cached.get(|| open(v6))
    }
}

/// Whether the system refused the socket for lack of permission (`EPERM` or `EACCES`).
fn is_denied(e: &io::Error) -> bool {
    e.kind() == io::ErrorKind::PermissionDenied
}

/// Opens the DGRAM ICMP client for one address family.
fn open(v6: bool) -> Result<Client, OpenError> {
    let (domain, protocol, kind, family) = if v6 {
        (Domain::IPV6, Protocol::ICMPV6, ICMP::V6, "IPv6")
    } else {
        (Domain::IPV4, Protocol::ICMPV4, ICMP::V4, "IPv4")
    };
    // `surge-ping` would fall back to a RAW socket by itself, so DGRAM is proven available first.
    let probe = Socket::new(domain, Type::DGRAM, Some(protocol)).map_err(|e| {
        if is_denied(&e) {
            OpenError::Denied(format!("{family} ICMP datagram socket: {e}"))
        } else {
            OpenError::Passing
        }
    })?;
    drop(probe);
    let config = Config::builder()
        .sock_type_hint(Type::DGRAM)
        .kind(kind)
        .build();
    let client = Client::new(&config).map_err(|_| OpenError::Passing)?;
    if client.get_socket().get_type() != Type::DGRAM {
        return Err(OpenError::Passing);
    }
    Ok(client)
}

/// The identifier of a new pinger. Random, so concurrent scans do not share one.
fn ident() -> u16 {
    let hash = RandomState::new().hash_one(std::time::Instant::now());
    u16::try_from(hash & 0xffff).unwrap_or(0)
}

/// What the wire gave, in the shape [`is_reply_to`] takes.
fn reply_of(packet: &IcmpPacket) -> EchoReply {
    match packet {
        IcmpPacket::V4(p) => EchoReply {
            source: IpAddr::V4(p.get_source()),
            ident: p.get_identifier().into_u16(),
            seq: p.get_sequence().into_u16(),
            is_echo_reply: p.get_icmp_type().0 == ICMP4_ECHO_REPLY,
        },
        IcmpPacket::V6(p) => EchoReply {
            source: IpAddr::V6(p.get_source()),
            ident: p.get_identifier().into_u16(),
            seq: p.get_sequence().into_u16(),
            is_echo_reply: p.get_icmpv6_type().0 == ICMP6_ECHO_REPLY,
        },
    }
}

impl PingBackend for SurgeBackend {
    fn echo(&self, target: IpAddr, seq: u16, timeout: Duration) -> EchoFuture<'_> {
        Box::pin(async move {
            let client = match self.client(target.to_canonical().is_ipv6()) {
                Ok(client) => client,
                Err(Unusable::Never(reason)) => return EchoOutcome::Unavailable(reason),
                Err(Unusable::Later) => return EchoOutcome::Silent,
            };
            let mut pinger = client.pinger(target, PingIdentifier(ident())).await;
            pinger.timeout(timeout);
            // On a Linux DGRAM socket the kernel owns the identifier, so `ident` is `None` there.
            let ident = pinger.ident.map(PingIdentifier::into_u16);
            match pinger.ping(PingSequence(seq), &PAYLOAD).await {
                Ok((packet, _)) => {
                    if is_reply_to(target, ident, seq, &reply_of(&packet)) {
                        EchoOutcome::Reply
                    } else {
                        EchoOutcome::Silent
                    }
                }
                Err(_) => EchoOutcome::Silent,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    fn io_error(kind: io::ErrorKind) -> io::Error {
        io::Error::from(kind)
    }

    #[test]
    fn only_a_permission_error_means_icmp_is_unavailable() {
        assert!(is_denied(&io_error(io::ErrorKind::PermissionDenied)));
        for kind in [
            io::ErrorKind::OutOfMemory,
            io::ErrorKind::WouldBlock,
            io::ErrorKind::Interrupted,
            io::ErrorKind::AddrNotAvailable,
            io::ErrorKind::Unsupported,
            io::ErrorKind::Other,
        ] {
            assert!(!is_denied(&io_error(kind)), "{kind:?}");
        }
        // EMFILE has no kind of its own on stable, so it arrives as an OS error.
        #[cfg(unix)]
        assert!(!is_denied(&io::Error::from_raw_os_error(libc::EMFILE)));
        #[cfg(unix)]
        assert!(is_denied(&io::Error::from_raw_os_error(libc::EPERM)));
        #[cfg(unix)]
        assert!(is_denied(&io::Error::from_raw_os_error(libc::EACCES)));
    }

    #[test]
    fn a_made_client_is_made_once() {
        let cached: Cached<u32> = Cached::default();
        let calls = Cell::new(0);
        let open = || {
            calls.set(calls.get() + 1);
            Ok(7)
        };
        assert_eq!(cached.get(open), Ok(7));
        assert_eq!(cached.get(|| Err(OpenError::Passing)), Ok(7));
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn a_refusal_is_remembered() {
        let cached: Cached<u32> = Cached::default();
        let denied = || Err(OpenError::Denied("no".to_owned()));
        assert_eq!(cached.get(denied), Err(Unusable::Never("no".to_owned())));
        // The opener is not asked again, and would have succeeded.
        assert_eq!(cached.get(|| Ok(1)), Err(Unusable::Never("no".to_owned())));
    }

    #[test]
    fn a_passing_failure_is_not_remembered() {
        let cached: Cached<u32> = Cached::default();
        assert_eq!(cached.get(|| Err(OpenError::Passing)), Err(Unusable::Later));
        assert_eq!(cached.get(|| Err(OpenError::Passing)), Err(Unusable::Later));
        // Once the pressure is gone, ICMP is used again.
        assert_eq!(cached.get(|| Ok(3)), Ok(3));
    }
}
