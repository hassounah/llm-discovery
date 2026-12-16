# llm-discovery

Discover self-hosted LLM providers (Ollama, vLLM, SGLang, llama.cpp, LM Studio, and more) on localhost
or across a network range, and list the models they serve.

- **Library**: the `llm-discovery` crate, for use in agent harnesses and other tools
- **Client**: the `llm-discovery-client` crate, which chats with, streams from and embeds through the servers
  the library finds; see its [README](crates/llm-discovery-client/README.md)
- **Agent**: the `llm-discovery-agent` crate, a typed agent loop (tools, skills, approvals, budgets, sessions)
  over the models the library finds; see its [README](crates/llm-discovery-agent/README.md)
- **Demo**: a terminal UI (`llm-discovery-tui`) that scans and shows the discovered models as cards you can copy

## Supported providers

The table is generated from the built-in provider definitions by `cargo xtask docs`; see
[providers.md](crates/llm-discovery/docs/providers.md).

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

## Versioning

The crates are 0.x: minor releases may contain breaking changes. JSON-shape and provider-table changes
are treated as behavioural changes and recorded in [CHANGELOG.md](CHANGELOG.md).

## Minimum supported Rust version

- The library (`llm-discovery`) needs Rust 1.85.
- The client (`llm-discovery-client`) needs Rust 1.97.1.
- The agent (`llm-discovery-agent`) needs Rust 1.97.1.
- The TUI (`cargo install --locked llm-discovery-tui`) needs Rust 1.97.1.

## Contributing and releasing

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to build, test and title a pull request, and
[RELEASING.md](RELEASING.md) for how releases are made.

## Security

To report a vulnerability, see [SECURITY.md](SECURITY.md).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT)
at your option.
