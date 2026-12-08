# Security policy

## Supported versions

Security fixes go into the latest 0.x minor release. Older minors do not get backports.

## Reporting a vulnerability

Report privately through GitHub Security Advisories: open the repository's Security tab and choose
"Report a vulnerability". Do not open a public issue for a vulnerability.

Please include:

- the version of `llm-discovery` or `llm-discovery-tui`,
- the Cargo features you enabled,
- the target type (for example localhost, a network range, or a named endpoint),
- a minimal reproduction.

Never include real API keys. Use made-up values.

## How reports are handled

Handling is best effort. Disclosure is coordinated through a GitHub security advisory. Fixes ship
as patch releases (see "Problems after a release" in [RELEASING.md](RELEASING.md)).

## In scope

- Credentials: a key sent to an origin, tier or address other than the documented rules allow
  (across a redirect, to an unsolicited hint, to a cloud-metadata or non-allowed public address,
  or over unverified TLS without opt-in), or a key appearing in logs, `Debug` output, JSON output,
  events, the TUI clipboard or the hint cache.
- Bypass of the target-scope rules.
- TLS verification disabled without opt-in.
- Terminal or prompt injection through server-supplied text.
- Unbounded memory or time caused by a malicious server.
- TUI cache file permission or ownership flaws.

## Out of scope

- Documented behaviour: keys sent over `http://` cross the network in cleartext to whatever
  answered; endpoint, host and network keys go wherever their matcher matches; the
  `accept_invalid_certs` opt-in.
- Dependency advisories with no reachable path in this project. Report those upstream.
- The consequences of scanning networks you are not authorised to scan.
