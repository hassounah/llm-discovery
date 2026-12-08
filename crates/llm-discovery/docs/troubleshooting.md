# Troubleshooting

Find what you saw, then read the section. The `###` headings in the first four sections are the
exact messages the terminal UI shows, so a search for what is on screen finds the explanation. A
test in `llm-discovery-tui` keeps them identical. `<ID>` is the provider id in upper case, and
`<NAME>` is its display name. The last section has one `##` heading for each error code that
`ScanError::code()` and `ProbeError` produce, and a test keeps that list complete. The terminal UI
adds two more, `usage` and `io`, at the end.

Contents: [an endpoint answered but lists no models](#an-endpoint-answered-but-lists-no-models) ·
[open ports](#open-ports) · [nothing found](#nothing-found) · [slow scans and timeouts](#slow-scans-and-timeouts) ·
[warnings](#warnings) · [error codes](#error-codes)

## An endpoint answered but lists no models

### requires API key · set LLM_DISCOVERY_TOKEN_<ID> and press s

The server wants a key. Export `LLM_DISCOVERY_TOKEN_<ID>` (for example `LLM_DISCOVERY_TOKEN_SGLANG`),
or `LLM_DISCOVERY_TOKEN` for every provider, and scan again.

### TLS certificate rejected · use --ca-file PATH (or --insecure)

The server's certificate did not verify. Pass the CA that signed it with `--ca-file PATH`. Use
`--insecure` only on a network you trust.

### credentials rejected

The server refused the key it was offered. Check the key and which provider it was meant for.

### probably <NAME> (auth required) · set LLM_DISCOVERY_TOKEN_<ID> and press s

Only the port number suggested this provider, and the server wants a key on every path, so it could
not be identified. Export `LLM_DISCOVERY_TOKEN_<ID>` for that provider (for example
`LLM_DISCOVERY_TOKEN_SGLANG`) and scan again. The terminal interface treats that variable as a
request to try the key on this guess: it is offered only to servers in the scan's scope that
listen on that provider's ports and ask for authentication, and never to a guess for another
provider. (`LLM_DISCOVERY_TOKEN` is offered to any in-scope server that asks, guess or not.) A
program using the library calls
`Credentials::allow_provider_key_on_port_guess` to opt in; by default it does not.

### no models reported

The server answered but listed no models. Load one in the server and scan again.

## Open ports

### port open, not identified (Identify is off)

The scan was told not to identify servers. Press `1`, `2` or `3` to choose a preset that includes
Identify.

## Nothing found

### Try: add a target, press 3 for All, check the server binds 0.0.0.0 (LM Studio binds 127.0.0.1 unless 'Serve on Local Network' is on; Ollama needs OLLAMA_HOST=0.0.0.0)

Add the machine's address as a target, press `3` to run every stage, and check that the server
listens on all interfaces rather than only on loopback.

The usual causes, most likely first:

- **The server listens on 127.0.0.1 only.** A scan of another machine's address cannot reach it.
  LM Studio does this unless "Serve on Local Network" is on, and Ollama does it unless
  `OLLAMA_HOST=0.0.0.0` is set. Scan the machine itself (`127.0.0.1`) to confirm the server is up.
- **A firewall drops the connection.** A dropped packet looks like silence, not a refusal, so the
  port is reported as timed out and nothing is found. Allow the port from the scanning machine and
  scan again.
- **The server is on a port the provider does not use by default.** The table in
  [provider table](https://docs.rs/llm-discovery/latest/llm_discovery/providers/index.html) lists the
  default ports. To check another one, add it:
  `Providers::builtin().add_ports(ProviderId::OLLAMA, [8080])?`. A target is a host, so
  `192.168.1.20:8080` is refused with a message saying so; to look at one URL use `probe`.
- **The server wants a key.** It is listed, with no models, and its row says so. See
  [an endpoint answered but lists no models](#an-endpoint-answered-but-lists-no-models).
- **The address is not in scope.** Public addresses are not scanned unless the scan is told to.
  See [out_of_scope](#out_of_scope).
- **HostAlive found nothing.** A host that answers neither a ping nor a connection on one of the
  alive ports is skipped. Without permission to send unprivileged pings the scan warns once
  (`IcmpUnavailable`) and uses TCP only. On Linux, ping needs the group to be in
  `net.ipv4.ping_group_range` (and `net.ipv6.ping_group_range` for IPv6). Turn HostAlive off to
  try every port of every host.

## Slow scans and timeouts

Every stage reports counters when it ends, in the `StageComplete` event's `stats`
(`StageStats`). They say where the time went:

- `timed_out` is high on the port sweep: many hosts did not answer. That is normal on a large,
  mostly empty network. Fewer hosts, a shorter `connect_timeout`, or HostAlive on (which skips the
  silent ones) make it faster.
- `emfile` is not zero: the process ran out of file descriptors. The scan slowed itself down and
  warns with `FdLimitClamped`. Raise the limit (`ulimit -n`), or set `raise_fd_limit(true)` (the
  terminal UI does this by default).
- `errors` or `retries` is high on Identify: the servers answer badly or drop connections.
- `deadline_hits` or `budget_exhausted` is not zero: an endpoint took too long, or sent more than
  the per-endpoint request budget, and was cut short. Its models may be missing.

A whole-scan limit is `scan_deadline`. When it passes, the scan ends with
[`deadline_exceeded`](#deadline_exceeded) and keeps the models found so far.

## Warnings

Each warning has a `kind` (`ScanWarning::kind()`), shown as `warning[<kind>]` by the terminal UI and
on its standard error.

### memory_budget_exhausted

The scan's memory budget was full while it examined an endpoint, so that endpoint was cut short and
its result is inconclusive: it may show no models, or no provider, although the server has them. The
warning is raised once per endpoint and stage. Raise `ScanOptions::builder().memory_budget_bytes(..)`,
lower `identify_concurrency(..)` so fewer responses are held at once, or scan that host again on its
own. The scan as a whole keeps going.

## Error codes

Every error has a stable code: `ScanError::code()` for a scan, and the variant name in snake case
for a probe. Both are shown as `error[<code>]` by the terminal UI and in the `code` field of a
`finished` event.

## options

The options did not validate (a value out of range, or settings that contradict each other). The
message names the setting. Fix it and build the options again.

## target

A target could not be parsed. The message names the text and, when it can, suggests the likely
intent. A target is a host, a range or a name, never a URL or an `address:port`.

An address with a port, such as `192.168.1.20:11434`, is refused with the message "targets are hosts".
To sweep a port that a provider does not use by default, add it to the provider
(`Providers::builtin().add_ports(ProviderId::OLLAMA, [11434])?`, or `--add-port ollama=11434` in the
terminal UI). To look at one URL, use `probe("http://192.168.1.20:11434")`.

## no_hosts

There was nothing to scan: no targets, every hostname failed to resolve, or this machine has no
usable network interface. Pass `Target::local()` for the local networks, or a range such as
`192.168.1.0/24`. For names that do not resolve, check the spelling and the resolver.

## out_of_scope

Every target is outside the private and local address ranges. Scans stay on the local network
unless you opt in: build options with `ScanOptions::builder().allow_public_targets(true)` and pass
them to `scan_with` (the terminal UI has `--allow-public`). Only scan networks you are allowed to scan. For a probe, the URL's host is the
address that was outside the ranges.

## too_many_hosts

The deduplicated number of hosts (hints included) is over `max_hosts`, 4096 by default. A /20 fits;
a /16 does not. List specific addresses or use a longer prefix. An IPv6 prefix needs to be /116 or
longer. To scan more on purpose, raise `max_hosts`.

## identify_required

`scan()` returns models, and models come from the Identify stage, so it needs Identify in the
capability set. Use `scan_stream()` for sets without it (a sweep alone, for example).

## http_client

The HTTP or TLS client could not be built, for instance because the root store or the CA file could
not be loaded. The message carries the cause. Check the `ca_file` path and its contents.

## cancelled

The scan was cancelled. The error holds the models and warnings found up to then, so nothing seen
is lost.

## deadline_exceeded

The scan ran past `scan_deadline` (or the probe past its deadline). For a scan the error holds the
models and warnings found so far. Raise the deadline, shrink the scan, or see
[slow scans and timeouts](#slow-scans-and-timeouts).

## no_runtime

An async entry point was called outside a tokio runtime. Call it from inside one, or use the
blocking functions (the `blocking` feature).

## invalid_url

(Probe.) The URL was rejected. Use `http://host:port` or `https://host:port`, or `host:port`. Any
path is ignored. A password in the URL is shown as `***` in the message.

## unreachable

(Probe.) The connection failed. The message says how: refused (nothing listens there, or the
server is on another interface), timed out (a firewall or a wrong address), DNS failed, or no
route. See [nothing found](#nothing-found).

## tls

(Probe.) The TLS certificate did not verify. Pass the CA that signed it with `ca_pem` or `ca_file`
(best), or `accept_invalid_certs` on a network you trust. The same message is given when the TLS
client itself cannot be set up.

## auth_required

(Probe.) The server wants credentials. Pass them with
`ScanOptions::builder().credentials(Credentials::from_env())` and call `probe_with` (`scan_with`
for a scan), with `LLM_DISCOVERY_TOKEN_<ID>` set. The message says which provider it
looks like, when it can tell.

## credentials_rejected

(Probe.) The server refused the credentials it was given. Check the key, and that it was meant for
this provider.

## not_identified

(Probe.) Something answered over HTTP, but nothing matched a known provider. If it is a server you
expect, it may be a newer version, behind a proxy that rewrites paths, or not an LLM server.

## usage

(Terminal UI.) The command line was wrong, so no scan ran and nothing was written to standard output.
The message says what: an unknown option or provider id (with a "did you mean"), a target or
`--add-port` that does not parse, or credentials in the environment with no targets and no `--yes`
(the key would be offered to every local network; name the targets, or pass `--yes` if you mean it).
The exit code is 2.

## io

(Terminal UI, headless mode.) The output could not be written, for example because the disk is full
or the output file is unwritable. The scan is cancelled and the exit code is 1. A pipe closed by the
reader (`| head`) is not an error and is silent.
