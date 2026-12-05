# llm-discovery

Discover self-hosted LLM providers (Ollama, vLLM, SGLang, llama.cpp, LM Studio, and more) on localhost
or across a network range, and list the models they serve.

- **Library**: the `llm-discovery` crate, for use in agent harnesses and other tools
- **Demo**: a terminal UI (`llm-discovery-tui`) that scans and shows the discovered models as cards you can copy

> Status: early development.

## Versioning

The crates are 0.x: minor releases may contain breaking changes. JSON-shape and provider-table changes
are treated as behavioural changes and recorded in [CHANGELOG.md](CHANGELOG.md).

## Minimum supported Rust version

- The library (`llm-discovery`) needs Rust 1.85.
- The demo (`cargo install --locked llm-discovery-tui`) needs Rust 1.88.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT)
at your option.
