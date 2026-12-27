# llm-discovery

Discover self-hosted LLM providers (Ollama, vLLM, SGLang, llama.cpp, LM Studio, and more) on localhost
or across a network range, and list the models they serve.

- Semver: the crate is 0.x. Minor releases may contain breaking changes. JSON-shape and provider-table
  changes count as behavioural changes (see the changelog).
- MSRV: Rust 1.85.
- To chat with the models this crate finds, see [`llm-discovery-client`](https://crates.io/crates/llm-discovery-client);
  to run an agent loop over them, see [`llm-discovery-agent`](https://crates.io/crates/llm-discovery-agent).

## Quick start

```sh
cargo add llm-discovery
cargo add tokio --features macros,rt-multi-thread
```

```rust,no_run
use llm_discovery::{Providers, Target, scan};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Sweep every network this machine is attached to (loopback and each local subnet) with every
    // built-in provider. For this machine only, use `Target::host("127.0.0.1")?` instead.
    let models = scan(&Providers::builtin(), Target::local()).await?;
    for model in &models {
        println!("{model}");
    }
    if models.is_empty() {
        eprintln!("no models found (see the troubleshooting page if you expected some)");
    }
    Ok(())
}
```

`Target::local()` sweeps every network this machine is attached to, not only the machine itself. To look
at this machine only, scan `Target::host("127.0.0.1")?` instead.

Each line is `provider  OpenAI-compatible base URL  model id`:

```text
ollama  http://127.0.0.1:11434/v1  llama3.2:latest
llama_cpp  http://192.168.1.20:8080/v1  qwen2.5-7b-instruct-q4_k_m.gguf
```

Without an async runtime, enable the `blocking` feature and call the same functions from
`llm_discovery::blocking`:

```rust,ignore
use llm_discovery::{Providers, Target, blocking};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    for model in blocking::scan(&Providers::builtin(), Target::local())? {
        println!("{model}");
    }
    Ok(())
}
```

The library scans only the targets you give it. An empty list is an error, and `Target::local()` asks for
this machine's networks explicitly.

## Scan a range with options

```rust,no_run
use llm_discovery::{Providers, ScanOptions, Targets, scan_with};

# async fn run() -> Result<(), Box<dyn std::error::Error>> {
// A range and a host name, with only the port sweep and identification.
let targets = Targets::parse("192.168.1.0/24,gpu1")?;
let models = scan_with(&Providers::builtin(), targets, &ScanOptions::quick()).await?;
println!("{} models", models.len());
# Ok(())
# }
```

## Which entry point?

- `scan` / `scan_with`: you want the list of models and nothing else. Simplest.
- `scan_stream` / `scan_stream_with`: you want events as they happen (progress, each server found), the
  endpoints that have no models, or the warnings. See [Streaming events](#streaming-events).
- `probe` / `probe_with`: you already know the URL and want to know what runs there and which models it lists.
- `Scanner`: the same, with a client and its connection pools reused across several scans.
- `llm_discovery::blocking`: the same functions for code without an async runtime.

```rust,no_run
use llm_discovery::probe;

# async fn run() -> Result<(), Box<dyn std::error::Error>> {
let report = probe("http://127.0.0.1:11434").await?;
println!("{} models", report.models.len());
# Ok(())
# }
```

## What `scan()` returns, and what it does not

Returns the models found. An empty vector does not mean "nothing is there": servers that require credentials, or whose TLS certificate was rejected, have no models and are not in this list. Use `scan_stream(..).collect_all()` to get those endpoints and the warnings, or enable a `tracing` subscriber: such cases are always logged at WARN.

`scan()` requires the Identify capability (`ScanError::IdentifyRequired` otherwise). Results are
deduplicated, collapsed across the same machine's addresses and sorted by (host IP, port, model id).

A cancelled scan or one that passes its `scan_deadline` is an error, `ScanError::Cancelled` or
`ScanError::DeadlineExceeded`, but it is not empty-handed: both carry the `models` and `warnings` found
so far. With a stream, the final `Finished` event says the same through its `cancelled` and
`deadline_exceeded` fields.

## Capabilities and presets

A scan is a fixed pipeline of stages you can switch on and off: **Hints**, **HostAlive**, **PortSweep**,
**Identify** and **Enrich**. `ScanOptions::quick()` is PortSweep and Identify, `ScanOptions::standard()`
(the default) adds Enrich, and `ScanOptions::all()` runs everything. Enrich needs Identify.

## Streaming events

```rust,no_run
use llm_discovery::{ModelAccumulator, Providers, ScanEvent, Target, scan_stream};

# async fn run() -> Result<(), Box<dyn std::error::Error>> {
let mut stream = scan_stream(&Providers::builtin(), Target::local())?;
let mut models = ModelAccumulator::default();
while let Some(event) = stream.next_event().await {
    if models.push(&event) {
        println!("{} models so far", models.models().len());
    }
    if let ScanEvent::Finished(summary) = event {
        println!("done in {} ms", summary.duration_ms);
    }
}
# Ok(())
# }
```

**Poll the stream, or the scan pauses**: events are back-pressured, and dropping the stream cancels the
scan. `collect_models()` and `collect_all()` consume a stream for you; `collect_all()` also returns the
endpoints with no models, the open ports and the warnings.

## Treat results as untrusted

Everything a scanned server says is untrusted input: model ids, names, versions and error strings can
carry text meant to confuse a terminal or to inject instructions into an LLM that reads them. The
library drops ids containing control or format characters and strips them from other strings, and caps
lengths, but it cannot make the content trustworthy. Escape what you render, and never paste model
metadata into a prompt as instructions. `sanitize_display` is the same sanitizer, for text you render.

## Cargo features

| Feature | Default | What it does |
| --- | --- | --- |
| `ping` | yes | Unprivileged ICMP echo for the HostAlive stage. Without it HostAlive uses TCP probes only. |
| `local-subnets` | yes | Reads this machine's own interface addresses. Without it `Target::local()` scans loopback only and the scan warns with `ScanWarning::LocalSubnetsUnavailable`. With the feature a scan also recognises this machine's own addresses; without it the same machine may appear under more than one address (for example `127.0.0.1` and a LAN address), because the results cannot be collapsed into one with `also_reachable_at`. |
| `blocking` | no | The `llm_discovery::blocking` module, for callers without an async runtime. |
| `unstable-provider-dsl` | no | The provider DSL types. Outside the semver promise. |

## Memory limits

Response bodies are the large thing a scan holds, and `Limits` bounds them. Each body is charged
against `memory_budget_bytes` (default 64 MiB): a body with a declared length when its headers arrive,
one without as its chunks arrive (never past `max_response_bytes`), and again while it is
parsed. No single endpoint keeps more than `endpoint_cache_bytes` (default 8 MiB) of cached
responses. Charges never wait: when the budget is full, that request ends as inconclusive instead
of queuing, and the endpoint is not reported as absent. Identify tries such an endpoint once more
after the other endpoints are done, and if that finds no room the scan raises one
`memory_budget_exhausted` warning for it. A scan of many large endpoints therefore reads fewer of them
at once, and says so,
rather than using more memory. Peak memory is about the budget plus connection buffers and the
retained results (`max_retained_bytes`).

## Responsible use

Scan only networks you own or are authorised to test. Sweeps, and the HostAlive probes on ports 22 and
445, may trigger IDS or EDR alerts. Hosts are scanned in shuffled order, a host cap (`max_hosts`)
prevents accidents, and public addresses are refused unless you opt in with `allow_public_targets`. Five
cloud metadata addresses are never scanned, even with that opt-in: `169.254.169.254`, `169.254.170.2`, `169.254.170.23`, `fd00:ec2::254`, `fd00:ec2::23`, `fd20:ce::254` (Google Compute Engine) and `fd00:c1::a9fe:a9fe` (Oracle Cloud) (the IPv4 ones are also excluded when embedded in an IPv4-mapped address or in a NAT64 prefix, `64:ff9b::/96` or `64:ff9b:1::/48`). Other metadata endpoints are not excluded. Those inside private or link-local ranges, such as Alibaba's `100.100.100.200`, can be scanned if you target them, and public ones are blocked only by the scope rule above. The User-Agent identifies this crate. Never install a program
that uses it setuid or with `cap_net_raw`: ICMP is only ever sent through unprivileged sockets.

## Credentials

```rust,no_run
use llm_discovery::{Credential, Credentials, HostMatcher, ScanOptions};

# fn options() -> Result<ScanOptions, Box<dyn std::error::Error>> {
// `LLM_DISCOVERY_TOKEN` (global) and `LLM_DISCOVERY_TOKEN_<ID>` (per provider).
let from_env = Credentials::from_env();

// Or for one endpoint, by IP address, which is what to prefer on a network you do not fully trust.
let creds = Credentials::new().for_host(
    HostMatcher::Endpoint { host: "192.168.1.20".into(), port: 8000 },
    Credential::bearer("sk-example"),
);
Ok(ScanOptions::builder().credentials(creds).build()?)
# }
```

Credentials are tried from the most to the least specific tier: endpoint, host, network, provider, then
global. Every presentation raises a `CredentialPresented` warning, so it can be audited.

Keys are sent only after a server answers `401` or `403`, only to that origin, and never across a
redirect. Over `http://` they cross the network **in cleartext**, to whichever device answered. Global and
provider keys go only to hosts inside your targets, and not over unverified TLS unless you opt in. Keys you
attach to an endpoint, host or network go wherever that matcher matches, including hints outside your
targets. No key is ever sent to a cached hint (`cached_hints`) that the port sweep did not find itself
(one it finds is treated as in a scan with no cache), a cloud-metadata
address, or a public address you did not allow. A provider key is also withheld when the identification is ambiguous, and when
the provider was only a port guess.

On networks you don't fully trust, scope keys with `HostMatcher::Endpoint` on an IP address, or use https
with a verified certificate. A host-name matcher trusts name resolution, which other devices on a LAN can
answer (mDNS, LLMNR), and a network matcher offers the key to every host in that range. Hint lookups by
name use the same system resolver.

## TLS

Certificates are verified by default. To trust a private CA, pass it with `ScanOptions::builder().ca_pem(..)`
(or `ca_file`). That is the recommended fix for a self-signed server. `accept_invalid_certs` exists, is
marked on every result it affects, and restricts credentials.

## Custom providers

```rust
use llm_discovery::{ProviderDef, ProviderId, Providers};

# fn main() -> Result<(), Box<dyn std::error::Error>> {
// A gateway that speaks the OpenAI API on port 9000.
let gateway = ProviderDef::openai_compatible(ProviderId::custom("my-gateway")?, "My gateway", [9000])?;
let providers = Providers::builtin()
    .with(gateway)
    // TGI is not swept on port 80 by default.
    .add_ports(ProviderId::TGI, [80])?;
assert!(providers.port_plan().ports().contains(&9000));
# Ok(())
# }
```

## Supported providers

The table is generated from the built-in provider definitions by `cargo xtask docs`.

<!-- xtask:providers:begin -->
| Id | Name | Default ports | Public fingerprint |
| --- | --- | --- | --- |
| `ollama` | Ollama | 11434 | `GET /`, `GET /api/version` |
| `vllm` | vLLM | 8000 | `GET /health`, `GET /version` |
| `sglang` | SGLang | 30000 | `GET /` |
| `llama_cpp` | llama.cpp | 8080, 9931 | `GET /health` |
| `lm_studio` | LM Studio | 1234 | none: needs credentials |
| `koboldcpp` | KoboldCpp | 5001 | `GET /.well-known/serviceinfo`, `GET /api/extra/version` |
| `tabby_api` | TabbyAPI | 5000 | `GET /.well-known/serviceinfo` |
| `localai` | LocalAI | 8080 | `GET /.well-known/localai.json` |
| `xinference` | Xinference | 9997 | `GET /v1/cluster/auth` |
| `tgi` | Text Generation Inference | 3000, 8080 | `GET /info` |
| `litellm` | LiteLLM | 4000 | `GET /health/liveliness` |
| `openai_compatible` | OpenAI-compatible | none (fallback) | none: needs credentials |
<!-- xtask:providers:end -->

Anything else that answers `/v1/models` is reported as the generic OpenAI-compatible provider.

Tools signal (when a model is reported with `ModelFeature::Tools`):

- Ollama, LM Studio, LiteLLM and Xinference report it per model from their own capability fields.
- SGLang reports it when `tool_call_parser` is non-empty in `/model_info`, `/server_info` or
  `/get_server_info` (the first reports it from 0.5.18, the second from 0.5.6, the last on every version).
  A server that hides these routes behind a credential the scan does not hold reports no tools.
- llama.cpp reports it when `/props` has `chat_template_caps.supports_tool_calls` set to true, on builds
  recent enough to report the template's capabilities. The flag belongs to the whole server, so every
  model on that endpoint gets it. A server started with `--no-jinja` can still report it and then reject
  tools.
- Other providers expose no tools signal that a scan can read, so a model on them is reported without
  `Tools`: vLLM, TGI, TabbyAPI, KoboldCpp, LocalAI and the generic OpenAI-compatible fallback.

A missing `Tools` means *not reported*, not *unsupported*. The TUI's `/tools` lets a user turn the file tools
on anyway.

## Glossary

| Term | Meaning |
| --- | --- |
| **Target** | Where to look: a CIDR, range, IP, hostname or `Target::local()`. Targets are hosts, not endpoints. |
| **Hint** | A previously known endpoint origin (`scheme://host:port`) supplied by the caller. The library never persists hints. |
| **Endpoint** | A discovered server origin (host and port) that has been identified, or at least reported because it needs auth or failed TLS. |
| **Model** | One model served by an endpoint. Its descriptive data is the model card. |
| **Capability** | A scan stage: Hints, HostAlive, PortSweep, Identify or Enrich. |
| **Preset** | A named capability set: quick, standard or all. |
| **Feature** (model) | What a model can do (`ModelFeature`): chat, vision, tools and so on. Unrelated to Cargo features. |
| **In-scope** | An address covered by the caller's targets that also passes the address-class guard. Hints outside the targets are probed but get no credentials beyond endpoint, host and network keys. |
| **Provider** | A server software family (Ollama, vLLM, ...) described by a `ProviderDef`. |

## Troubleshooting

Nothing found? The `troubleshooting` module of the API documentation (the same text as
`docs/troubleshooting.md`) has one section per error code and covers servers bound to `127.0.0.1`,
firewalls, authentication, ports, TLS, scope and timeouts.

## Packaging

The published `.crate` holds the sources, examples, docs and licences only. It leaves out `tests/`
and the test fixtures and snapshots, so `cargo test` cannot run the full test suite from the
unpacked tarball. Distro packagers and anyone who wants to run the tests should build from the git
tag for the release (`v<version>`), which has everything.

## License

Licensed under either of Apache License, Version 2.0 or MIT license at your option.
