//! The real ICMP backend: `surge-ping` over an unprivileged DGRAM socket (TRD 3.6.2).
//!
//! **Never RAW.** `surge-ping` quietly tries a RAW socket when the DGRAM one cannot be opened. To
//! keep that from happening, a DGRAM socket is opened (and dropped) here first; only when that works
//! is a `Client` built, and its socket type is checked again. Where DGRAM is refused (`EPERM` or
//! `EACCES`: Linux `ping_group_range`, Windows without elevation) the backend reports
//! [`EchoOutcome::Unavailable`] and the stage runs TCP-only.
//!
//! Replies are matched on identifier (where the kernel leaves it to us), sequence and source by
//! [`is_reply_to`], on top of what `surge-ping` already does.

use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::net::IpAddr;
use std::sync::OnceLock;
use std::time::Duration;

use socket2::{Domain, Protocol, Socket, Type};
use surge_ping::{Client, Config, ICMP, IcmpPacket, PingIdentifier, PingSequence, SurgeError};

use super::{EchoFuture, EchoOutcome, EchoReply, PingBackend, is_reply_to};

/// The ICMP type of an IPv4 echo reply.
const ICMP4_ECHO_REPLY: u8 = 0;
/// The ICMP type of an IPv6 echo reply.
const ICMP6_ECHO_REPLY: u8 = 129;
/// The echo payload. Eight bytes, no meaning.
const PAYLOAD: [u8; 8] = *b"lldisc01";

/// `surge-ping` behind the [`PingBackend`] seam. One client per address family, made on first use.
#[derive(Default)]
pub(crate) struct SurgeBackend {
    v4: OnceLock<Result<Client, String>>,
    v6: OnceLock<Result<Client, String>>,
}

impl SurgeBackend {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn client(&self, v6: bool) -> Result<&Client, String> {
        let slot = if v6 { &self.v6 } else { &self.v4 };
        slot.get_or_init(|| open(v6)).as_ref().map_err(Clone::clone)
    }
}

/// Opens the DGRAM ICMP client for one address family.
fn open(v6: bool) -> Result<Client, String> {
    let (domain, protocol, kind, family) = if v6 {
        (Domain::IPV6, Protocol::ICMPV6, ICMP::V6, "IPv6")
    } else {
        (Domain::IPV4, Protocol::ICMPV4, ICMP::V4, "IPv4")
    };
    // `surge-ping` would fall back to a RAW socket by itself, so DGRAM is proven available first.
    drop(
        Socket::new(domain, Type::DGRAM, Some(protocol))
            .map_err(|e| format!("{family} ICMP datagram socket: {e}"))?,
    );
    let config = Config::builder()
        .sock_type_hint(Type::DGRAM)
        .kind(kind)
        .build();
    let client = Client::new(&config).map_err(|e| format!("{family} ICMP client: {e}"))?;
    if client.get_socket().get_type() != Type::DGRAM {
        return Err(format!("{family} ICMP is only available on a raw socket"));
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
                Err(reason) => return EchoOutcome::Unavailable(reason),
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
                Err(SurgeError::IOError(e)) if e.kind() == std::io::ErrorKind::PermissionDenied => {
                    EchoOutcome::Unavailable(e.to_string())
                }
                Err(_) => EchoOutcome::Silent,
            }
        })
    }
}
