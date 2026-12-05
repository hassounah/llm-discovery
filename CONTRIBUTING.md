# Contributing

This file is a skeleton and is completed in a later step.

## Development

- Toolchain: stable Rust. The library supports Rust 1.85 and the TUI supports Rust 1.88.
- Before opening a pull request run `cargo fmt --check`, `cargo clippy --workspace --all-targets
  --all-features -- -D warnings` and `cargo test --workspace`.
- Tests use loopback listeners only. Never point tests at a real network.
