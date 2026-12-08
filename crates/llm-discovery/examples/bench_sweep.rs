//! Times a port sweep of a range, to check the performance target (a /24 with 11 ports in under 5 s
//! on a wired LAN, under 15 s on Wi-Fi). Unix only: it needs a file-descriptor limit it can raise.
//!
//! Run: `cargo run --release --example bench_sweep -- 192.168.1.0/24` (the range defaults to
//! 127.0.0.0/30 so a bare run touches only this machine). Expected output:
//!
//! ```text
//! swept 254 hosts, 2794 ports probed, 1 open, in 3120 ms
//! ```
//!
//! Only scan networks you are allowed to scan.

#[cfg(unix)]
mod bench {
    use llm_discovery::{
        Capabilities, Providers, ScanEvent, ScanOptions, Targets, scan_stream_with,
    };

    pub async fn run() -> Result<(), Box<dyn std::error::Error>> {
        let range = std::env::args()
            .nth(1)
            .unwrap_or_else(|| "127.0.0.0/30".to_owned());
        // The sweep alone: no identification, so only the network is measured.
        let options = ScanOptions::builder()
            .capabilities(Capabilities::NONE.with(llm_discovery::Capability::PortSweep))
            .raise_fd_limit(true)
            .build()?;
        let mut stream =
            scan_stream_with(&Providers::builtin(), Targets::parse(&range)?, &options)?;
        while let Some(event) = stream.next_event().await {
            if let ScanEvent::Finished(summary) = event {
                if let Some(failure) = &summary.error {
                    return Err(failure.message.clone().into());
                }
                println!(
                    "swept {} hosts, {} ports probed, {} open, in {} ms",
                    summary.hosts, summary.ports_probed, summary.ports_open, summary.duration_ms
                );
            }
        }
        Ok(())
    }
}

#[cfg(unix)]
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    bench::run().await
}

#[cfg(not(unix))]
fn main() {
    eprintln!("bench_sweep runs on unix only");
}
