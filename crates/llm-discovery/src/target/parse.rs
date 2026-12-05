//! Parsing of targets and target lists.
//!
//! Every error text is built from input with userinfo replaced by `***`, so a pasted
//! `user:pass@host` never reaches an error message or a log line.

use std::net::{IpAddr, Ipv4Addr};

use ipnet::IpNet;
use url::Url;

use super::{Target, redact_userinfo};
use crate::error::TargetParseError;

/// Replaces anything before the last `@` with `***@`, with or without a scheme.
pub(crate) fn redact(input: &str) -> String {
    if input.contains("://") {
        return redact_userinfo(input);
    }
    match input.rsplit_once('@') {
        Some((_, host)) => format!("***@{host}"),
        None => input.to_owned(),
    }
}

fn bad_host(input: &str, reason: impl Into<String>) -> TargetParseError {
    TargetParseError::BadHostname {
        input: redact(input),
        reason: reason.into(),
        suggestion: None,
    }
}

/// Splits a list on commas and whitespace.
pub(crate) fn split_list(s: &str) -> impl Iterator<Item = &str> {
    s.split(|c: char| c == ',' || c.is_whitespace())
        .filter(|t| !t.is_empty())
}

/// Parses one target.
///
/// Accepted forms: `192.168.1.0/24`, `fd00::/120`, `10.0.0.10-10.0.0.40`, `10.0.0.10-40`,
/// `192.168.1.5`, `::1`, `[::1]`, `gpu1.lan`, `@local` and `@localnet`.
pub(crate) fn parse_target(raw: &str) -> Result<Target, TargetParseError> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(bad_host(s, "empty target"));
    }
    if s.contains(',') || s.chars().any(char::is_whitespace) {
        return Err(TargetParseError::UseTargetsForLists { input: redact(s) });
    }
    if s.eq_ignore_ascii_case("@local") || s.eq_ignore_ascii_case("@localnet") {
        return Ok(Target::LocalSubnets);
    }
    if s.contains("://") {
        return Err(TargetParseError::BadHostname {
            input: redact(s),
            reason: "this is a URL; targets are hosts. To check one URL use probe(url)".to_owned(),
            suggestion: Url::parse(s)
                .ok()
                .and_then(|u| u.host_str().map(str::to_owned)),
        });
    }
    if s.contains('@') {
        return Err(bad_host(s, "userinfo is not allowed in a target"));
    }
    if let Ok(ip) = s.parse::<IpAddr>() {
        return Ok(Target::Ip(ip));
    }
    if s.starts_with('[') {
        return parse_bracketed(s);
    }
    if let Some(net) = wildcard_suggestion(s) {
        return Err(TargetParseError::BadCidr {
            input: redact(s),
            reason: "wildcards are not supported; write a CIDR block".to_owned(),
            suggestion: Some(net),
        });
    }
    if s.contains('/') {
        return parse_cidr(s);
    }
    if let Some((left, right)) = s.split_once('-') {
        if let Ok(start) = left.parse::<IpAddr>() {
            return parse_range(s, start, right);
        }
    }
    if looks_numeric(s) && s.contains('-') {
        return Err(TargetParseError::BadRange {
            input: redact(s),
            reason: "a range is written start-end, for example 10.0.0.10-10.0.0.40".to_owned(),
            suggestion: None,
        });
    }
    if s.contains(':') {
        return parse_with_colon(s);
    }
    parse_hostname(s)
}

/// `10.0.0.x` and `10.0.0.*` mean the /24, so suggest it.
fn wildcard_suggestion(s: &str) -> Option<String> {
    let prefix = s
        .strip_suffix(".x")
        .or_else(|| s.strip_suffix(".X"))
        .or_else(|| s.strip_suffix(".*"))?;
    let base = format!("{prefix}.0");
    base.parse::<Ipv4Addr>().ok()?;
    Some(format!("{base}/24"))
}

fn looks_numeric(s: &str) -> bool {
    s.chars()
        .all(|c| c.is_ascii_digit() || c == '.' || c == '-')
}

fn parse_bracketed(s: &str) -> Result<Target, TargetParseError> {
    let Some(end) = s.find(']') else {
        return Err(bad_host(s, "missing closing ']'"));
    };
    let inner = &s[1..end];
    let rest = &s[end + 1..];
    let Ok(ip) = inner.parse::<IpAddr>() else {
        return Err(bad_host(s, "not an IPv6 address inside brackets"));
    };
    match rest {
        "" => Ok(Target::Ip(ip)),
        r if r
            .strip_prefix(':')
            .is_some_and(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit())) =>
        {
            Err(TargetParseError::PortNotAllowed { input: redact(s) })
        }
        _ => Err(bad_host(s, "unexpected text after ']'")),
    }
}

fn parse_with_colon(s: &str) -> Result<Target, TargetParseError> {
    if s.matches(':').count() == 1 {
        let (host, port) = s.split_once(':').unwrap_or((s, ""));
        if !host.is_empty() && !port.is_empty() && port.chars().all(|c| c.is_ascii_digit()) {
            return Err(TargetParseError::PortNotAllowed { input: redact(s) });
        }
    }
    if s.contains('%') {
        return Err(bad_host(
            s,
            "scoped IPv6 addresses (with %zone) are not supported",
        ));
    }
    Err(bad_host(s, "not a valid IP address or hostname"))
}

fn parse_cidr(s: &str) -> Result<Target, TargetParseError> {
    let bad = |reason: String, suggestion: Option<String>| TargetParseError::BadCidr {
        input: redact(s),
        reason,
        suggestion,
    };
    let Some((addr, prefix)) = s.split_once('/') else {
        return Err(bad("missing '/'".to_owned(), None));
    };
    let Ok(ip) = addr.parse::<IpAddr>() else {
        return Err(bad(
            format!("'{}' is not an IP address", redact(addr)),
            None,
        ));
    };
    let max: u8 = if ip.is_ipv4() { 32 } else { 128 };
    if let Ok(mask) = prefix.parse::<Ipv4Addr>() {
        let bits = u32::from(mask);
        // A contiguous mask is ones followed by zeros.
        let suggestion = (ip.is_ipv4() && bits.leading_ones() + bits.trailing_zeros() == 32)
            .then(|| format!("{addr}/{}", bits.leading_ones()));
        return Err(bad(
            "netmasks are not supported; use a prefix length".to_owned(),
            suggestion,
        ));
    }
    let Ok(len) = prefix.parse::<u8>() else {
        return Err(bad(
            format!("'{prefix}' is not a prefix length (0 to {max})"),
            None,
        ));
    };
    if len > max {
        return Err(bad(
            format!("prefix length {len} is larger than {max}"),
            Some(format!("{addr}/{max}")),
        ));
    }
    match IpNet::new(ip, len) {
        Ok(net) => Ok(Target::Cidr(net)),
        Err(e) => Err(bad(e.to_string(), None)),
    }
}

fn parse_range(whole: &str, start: IpAddr, right: &str) -> Result<Target, TargetParseError> {
    let bad = |reason: &str, suggestion: Option<String>| TargetParseError::BadRange {
        input: redact(whole),
        reason: reason.to_owned(),
        suggestion,
    };
    let end = match right.parse::<IpAddr>() {
        Ok(ip) => ip,
        Err(_) => match (start, right.parse::<u8>()) {
            // Short form: 10.0.0.10-40 means 10.0.0.10-10.0.0.40.
            (IpAddr::V4(a), Ok(last)) if right.chars().all(|c| c.is_ascii_digit()) => {
                let o = a.octets();
                IpAddr::V4(Ipv4Addr::new(o[0], o[1], o[2], last))
            }
            _ => return Err(bad("the end is not an IP address", None)),
        },
    };
    if start.is_ipv4() != end.is_ipv4() {
        return Err(bad(
            "the start and end are different address families",
            None,
        ));
    }
    if start.to_canonical() > end.to_canonical() {
        return Err(bad(
            "the start is after the end",
            Some(format!("{end}-{start}")),
        ));
    }
    Ok(Target::Range { start, end })
}

fn parse_hostname(s: &str) -> Result<Target, TargetParseError> {
    let name = s.strip_suffix('.').unwrap_or(s);
    if name.is_empty() {
        return Err(bad_host(s, "empty host name"));
    }
    if !name.is_ascii() {
        return Err(bad_host(
            s,
            "contains non-ASCII characters; use the punycode (xn--) form",
        ));
    }
    if name.len() > 253 {
        return Err(bad_host(s, "longer than 253 characters"));
    }
    for label in name.split('.') {
        if label.is_empty() {
            return Err(bad_host(
                s,
                "empty label (two dots in a row, or a leading dot)",
            ));
        }
        if label.len() > 63 {
            return Err(bad_host(s, "a label is longer than 63 characters"));
        }
        if label.starts_with('-') || label.ends_with('-') {
            return Err(bad_host(s, "a label may not start or end with '-'"));
        }
        if !label
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return Err(bad_host(
                s,
                "only letters, digits, '-' and '_' are allowed in a host name",
            ));
        }
    }
    // A numeric last label means someone mistyped an IPv4 address ("10.0.0.256", "10.0.0").
    if name
        .rsplit('.')
        .next()
        .is_some_and(|last| last.chars().all(|c| c.is_ascii_digit()))
    {
        return Err(bad_host(
            s,
            "looks like an IPv4 address but is not a valid one",
        ));
    }
    Ok(Target::Hostname(name.to_ascii_lowercase()))
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use super::*;
    use crate::target::{Hint, Targets};

    fn ok(s: &str) -> Target {
        parse_target(s).unwrap_or_else(|e| panic!("{s}: {e}"))
    }

    fn err(s: &str) -> TargetParseError {
        parse_target(s).expect_err(s)
    }

    #[test]
    fn parses_every_accepted_form() {
        assert_eq!(
            ok("192.168.1.0/24"),
            Target::Cidr("192.168.1.0/24".parse().unwrap())
        );
        assert_eq!(
            ok("fd00::/120"),
            Target::Cidr("fd00::/120".parse().unwrap())
        );
        assert_eq!(ok("10.0.0.5"), Target::Ip("10.0.0.5".parse().unwrap()));
        assert_eq!(ok("::1"), Target::Ip("::1".parse().unwrap()));
        assert_eq!(ok("[::1]"), Target::Ip("::1".parse().unwrap()));
        assert_eq!(ok("fe80::1"), Target::Ip("fe80::1".parse().unwrap()));
        assert_eq!(
            ok("10.0.0.10-10.0.0.40"),
            Target::Range {
                start: "10.0.0.10".parse().unwrap(),
                end: "10.0.0.40".parse().unwrap()
            }
        );
        assert_eq!(
            ok("10.0.0.10-40"),
            Target::Range {
                start: "10.0.0.10".parse().unwrap(),
                end: "10.0.0.40".parse().unwrap()
            }
        );
        assert_eq!(ok("@local"), Target::LocalSubnets);
        assert_eq!(ok("@LocalNet"), Target::LocalSubnets);
        assert_eq!(ok("GPU1.Lan"), Target::Hostname("gpu1.lan".into()));
        assert_eq!(ok("gpu-1."), Target::Hostname("gpu-1".into()));
        assert_eq!(ok("a_b.example"), Target::Hostname("a_b.example".into()));
        assert_eq!(ok("  10.0.0.5  "), Target::Ip("10.0.0.5".parse().unwrap()));
    }

    #[test]
    fn display_round_trips_for_literal_targets() {
        for s in [
            "192.168.1.0/24",
            "fd00::/120",
            "10.0.0.10-10.0.0.40",
            "10.0.0.5",
            "::1",
            "@local",
            "gpu1.lan",
        ] {
            assert_eq!(ok(s).to_string().parse::<Target>().unwrap(), ok(s), "{s}");
        }
    }

    #[test]
    fn host_bits_in_a_cidr_are_accepted() {
        assert!(matches!(ok("192.168.1.77/24"), Target::Cidr(_)));
    }

    #[test]
    fn lists_are_redirected_to_targets_parse() {
        for s in ["a,b", "10.0.0.1 10.0.0.2", "10.0.0.1, 10.0.0.2"] {
            assert!(
                matches!(err(s), TargetParseError::UseTargetsForLists { .. }),
                "{s}"
            );
        }
    }

    #[test]
    fn ports_are_refused_with_the_probe_hint() {
        for s in ["192.168.1.20:11434", "gpu1:8000", "[::1]:11434"] {
            let e = err(s);
            assert!(
                matches!(e, TargetParseError::PortNotAllowed { .. }),
                "{s}: {e}"
            );
            assert!(e.to_string().contains("probe("), "{e}");
        }
    }

    #[test]
    fn bad_cidrs_explain_and_sometimes_suggest() {
        let e = err("10.0.0.0/33");
        assert!(matches!(
            &e,
            TargetParseError::BadCidr { suggestion: Some(s), .. } if s == "10.0.0.0/32"
        ));
        let e = err("fd00::/129");
        assert!(e.to_string().contains("fd00::/128"), "{e}");
        assert!(matches!(
            err("10.0.0.0/x"),
            TargetParseError::BadCidr { .. }
        ));
        assert!(matches!(err("gpu1/24"), TargetParseError::BadCidr { .. }));
        assert!(matches!(err("/24"), TargetParseError::BadCidr { .. }));
        assert!(matches!(err("10.0.0.0/"), TargetParseError::BadCidr { .. }));
    }

    #[test]
    fn bad_ranges_explain_and_sometimes_suggest() {
        let e = err("10.0.0.40-10.0.0.10");
        assert!(e.to_string().contains("10.0.0.10-10.0.0.40"), "{e}");
        assert!(matches!(
            err("10.0.0.1-x"),
            TargetParseError::BadRange { .. }
        ));
        assert!(matches!(
            err("10.0.0.1-"),
            TargetParseError::BadRange { .. }
        ));
        assert!(matches!(
            err("10.0.0.1-300"),
            TargetParseError::BadRange { .. }
        ));
        assert!(matches!(
            err("10.0.0.1-::2"),
            TargetParseError::BadRange { .. }
        ));
        assert!(matches!(err("10.0.0-5"), TargetParseError::BadRange { .. }));
        // A dash inside a host name is not a range.
        assert_eq!(ok("gpu-1-a"), Target::Hostname("gpu-1-a".into()));
    }

    #[test]
    fn bad_hosts_are_rejected() {
        for s in [
            "",
            "   ",
            "-gpu",
            "gpu-",
            "a..b",
            ".a",
            "ex ample",
            "gp!u",
            "10.0.0.256",
            "10.0.0",
            "123",
            "caf\u{e9}.example",
            "fe80::1%eth0",
            "a:b",
            "gpu1:",
            "[::1",
            "[zzz]",
            "[::1]x",
        ] {
            assert!(parse_target(s).is_err(), "{s:?} should be rejected");
        }
        let long = format!("{}.example", "a".repeat(64));
        assert!(parse_target(&long).is_err());
        let too_long = vec!["a".repeat(60); 5].join(".");
        assert!(parse_target(&too_long).is_err());
    }

    #[test]
    fn urls_and_userinfo_are_rejected_without_leaking_the_password() {
        for s in [
            "http://user:canary-pass@10.0.0.1:8000/",
            "user:canary-pass@10.0.0.1",
            "https://gpu1",
        ] {
            let e = err(s);
            let shown = format!("{e} {e:?}");
            assert!(!shown.contains("canary-pass"), "{shown}");
        }
        assert!(err("https://gpu1").to_string().contains("probe("));
    }

    #[test]
    fn list_splitting_and_list_errors_name_the_element() {
        let tokens: Vec<&str> = split_list("a, b\tc,,  d\n").collect();
        assert_eq!(tokens, ["a", "b", "c", "d"]);
        assert_eq!(split_list("  ,, ").count(), 0);
    }

    fn suggestion_of(e: &TargetParseError) -> Option<&str> {
        match e {
            TargetParseError::BadCidr { suggestion, .. }
            | TargetParseError::BadRange { suggestion, .. }
            | TargetParseError::BadHostname { suggestion, .. } => suggestion.as_deref(),
            _ => None,
        }
    }

    #[test]
    fn common_mistakes_get_a_suggestion() {
        assert_eq!(suggestion_of(&err("10.0.0.x")), Some("10.0.0.0/24"));
        assert_eq!(suggestion_of(&err("10.0.0.X")), Some("10.0.0.0/24"));
        assert_eq!(suggestion_of(&err("10.0.0.*")), Some("10.0.0.0/24"));
        assert_eq!(
            suggestion_of(&err("192.168.1.0/255.255.255.0")),
            Some("192.168.1.0/24")
        );
        assert_eq!(
            suggestion_of(&err("10.0.0.0/255.0.0.0")),
            Some("10.0.0.0/8")
        );
        // A non-contiguous mask has no honest suggestion.
        assert_eq!(suggestion_of(&err("10.0.0.0/255.0.255.0")), None);
        assert_eq!(
            suggestion_of(&err("http://10.0.0.1:8000/v1")),
            Some("10.0.0.1")
        );
        assert_eq!(
            suggestion_of(&err("https://user:canary-pass@gpu1.lan/")),
            Some("gpu1.lan")
        );
    }

    /// Every `TargetParseError` shape, rendered, so a wording change shows up in review.
    #[test]
    fn snapshot_every_target_parse_error_message() {
        let from_list =
            Targets::parse("10.0.0.0/24 192.168.1.20:11434").expect_err("list element with a port");
        let rows: Vec<String> = [
            err("10.0.0.0/33"),
            err("10.0.0.x"),
            err("192.168.1.0/255.255.255.0"),
            err("gpu1/24"),
            err("10.0.0.40-10.0.0.10"),
            err("10.0.0.1-x"),
            err("10.0.0.1-::2"),
            err("10.0.0-5"),
            err("-gpu"),
            err("10.0.0.256"),
            err("caf\u{e9}.example"),
            err("fe80::1%eth0"),
            err("gpu1:"),
            err("http://user:canary-pass@10.0.0.1:8000/v1"),
            err("user:canary-pass@10.0.0.1"),
            err("192.168.1.20:11434"),
            err("[::1]:11434"),
            err("a,b"),
            err(""),
            from_list,
            Hint::from_str("ftp://10.0.0.1:21").expect_err("scheme"),
            Hint::from_str("http://user:canary-pass@10.0.0.1:8000").expect_err("userinfo"),
            Hint::from_str("http://10.0.0.1:8000/?a=b").expect_err("query"),
            Target::host("10.0.0.0/24").expect_err("not a host"),
        ]
        .iter()
        .map(|e| format!("{e}"))
        .collect();
        let joined = rows.join("\n");
        assert!(!joined.contains("canary-pass"));
        insta::assert_snapshot!("target_parse_errors", joined);
    }

    #[test]
    fn list_errors_name_the_failing_element_and_redact_its_token() {
        let e = Targets::parse("10.0.0.1, gpu1:8000, 10.0.0.3").unwrap_err();
        match &e {
            TargetParseError::InList {
                index,
                token,
                source,
            } => {
                assert_eq!(*index, 1);
                assert_eq!(token, "gpu1:8000");
                assert!(matches!(**source, TargetParseError::PortNotAllowed { .. }));
            }
            other => panic!("unexpected {other}"),
        }
        let e = Targets::parse("10.0.0.1 user:canary-pass@gpu1").unwrap_err();
        let shown = format!("{e} {e:?}");
        assert!(!shown.contains("canary-pass"), "{shown}");
        assert!(shown.contains("***"), "{shown}");
        assert!(Targets::parse("").unwrap().is_empty());
        assert_eq!(Targets::parse("a, b c").unwrap().iter().count(), 3);
    }

    #[test]
    fn target_host_accepts_only_an_address_or_a_name() {
        assert_eq!(
            Target::host("gpu1").unwrap(),
            Target::Hostname("gpu1".into())
        );
        assert_eq!(
            Target::host("::1").unwrap(),
            Target::Ip("::1".parse().unwrap())
        );
        for bad in ["10.0.0.0/24", "10.0.0.1-5", "@local", "a b", "gpu1:80"] {
            assert!(Target::host(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn host_count_matches_the_expansion_rules() {
        assert_eq!(ok("192.168.1.0/24").host_count(), Some(254));
        assert_eq!(ok("192.168.1.0/31").host_count(), Some(2));
        assert_eq!(ok("10.0.0.10-40").host_count(), Some(31));
        assert_eq!(ok("10.0.0.1").host_count(), Some(1));
        assert_eq!(ok("::/0").host_count(), Some(u128::MAX));
        assert_eq!(ok("gpu1").host_count(), None);
        assert_eq!(ok("@local").host_count(), None);
    }
}
