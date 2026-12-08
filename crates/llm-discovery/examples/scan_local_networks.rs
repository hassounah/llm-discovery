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
