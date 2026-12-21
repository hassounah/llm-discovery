// cargo run -p llm-discovery-agent --features fs-tools --example fs_tools -- <base-url> <model> <directory>
//! The fs toolkit: an agent that lists, finds, searches, reads and edits files inside one allowed directory.
//!
//! STUB(0008): C1b writes the example. Until then it only prints its usage and exits with 2, as every example
//! does when it is run with no arguments.

fn main() {
    eprintln!(
        "usage: cargo run -p llm-discovery-agent --features fs-tools --example fs_tools -- <base-url> <model> <directory>"
    );
    std::process::exit(2);
}
