//! Scans a range and prints each finding as it arrives instead of waiting for the end.
//!
//! Run: `cargo run --example scan_cidr_stream -- 192.168.1.0/24`. The range defaults to
//! 127.0.0.0/30, so a bare run touches only this machine. Expected output for a range with one
//! Ollama server:
//!
//! ```text
//! found Ollama at http://192.168.1.20:11434
//! model ollama  http://192.168.1.20:11434/v1  llama3.2:latest
//! done: 254 hosts, 1 endpoints, 3 models in 2310 ms
//! ```
//!
//! With nothing listening it prints only the `done:` line. Only scan networks you are allowed to
//! scan.

use llm_discovery::{Providers, ScanEvent, ScanOptions, Targets, scan_stream_with};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let range = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "127.0.0.0/30".to_owned());
    let targets = Targets::parse(&range)?;
    let mut stream = scan_stream_with(&Providers::builtin(), targets, &ScanOptions::default())?;

    // Poll the stream, or the scan pauses.
    while let Some(event) = stream.next_event().await {
        match event {
            ScanEvent::ProviderIdentified { endpoint } => {
                let name = endpoint.provider_name.as_deref().unwrap_or("unknown");
                println!("found {name} at {}", endpoint.base_url);
            }
            ScanEvent::ModelFound { model } => println!("model {model}"),
            ScanEvent::Warning(warning) => eprintln!("warning[{}]: {warning}", warning.kind()),
            ScanEvent::Finished(summary) => {
                if let Some(failure) = &summary.error {
                    eprintln!("scan failed: {}", failure.message);
                } else {
                    println!(
                        "done: {} hosts, {} endpoints, {} models in {} ms",
                        summary.hosts, summary.endpoints, summary.models, summary.duration_ms
                    );
                }
            }
            // Other events (progress, stage counters) are not needed here, and new kinds may be
            // added later.
            _ => {}
        }
    }
    Ok(())
}
