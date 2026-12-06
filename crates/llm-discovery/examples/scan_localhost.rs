use llm_discovery::{Providers, Target, scan};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Scan this machine's own networks with every built-in provider.
    let models = scan(&Providers::builtin(), Target::local()).await?;
    for model in &models {
        println!("{model}");
    }
    if models.is_empty() {
        eprintln!("no models found (see the troubleshooting page if you expected some)");
    }
    Ok(())
}
