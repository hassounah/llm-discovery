// cargo run -p llm-discovery-agent --example pool -- <host> [api-key-env-var]
//! A model pool built from a scan: find the models on a host, pick one that can call tools, fall back to another
//! when it fails, and re-probe the scanned hosts when every model has failed.

use std::time::Duration;

use llm_discovery::{Providers, Target, scan};
use llm_discovery_agent::{
    Agent, AgentConfig, ApiKey, BoxFuture, DiscoveredModel, FallbackPolicy, ModelFeature,
    ModelInfo, ModelPool, ModelRequirements, RecordSource, RefreshPolicy, RefreshScope,
};

/// Re-probes the hosts the first scan covered. It is asked only when every model in the pool has failed.
struct Reprobe {
    hosts: Vec<String>,
}

impl RecordSource for Reprobe {
    fn refresh<'a>(
        &'a self,
        _exhausted: &'a [ModelInfo],
    ) -> BoxFuture<'a, Vec<(DiscoveredModel, Option<ApiKey>)>> {
        Box::pin(async move {
            let mut found = Vec::new();
            for host in &self.hosts {
                if let Ok(target) = Target::host(host)
                    && let Ok(models) = scan(&Providers::builtin(), target).await
                {
                    // No key: a refreshed record gets a key only when this code binds one to its origin.
                    found.extend(models.into_iter().map(|model| (model, None)));
                }
            }
            found
        })
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [host, rest @ ..] = args.as_slice() else {
        eprintln!(
            "usage: cargo run -p llm-discovery-agent --example pool -- <host> [api-key-env-var]"
        );
        std::process::exit(2);
    };
    let records = scan(&Providers::builtin(), Target::host(host)?).await?;
    if records.is_empty() {
        eprintln!("no models found on {host}");
        std::process::exit(1);
    }

    // A key is sent only to the one origin it belongs to. The closure gets the origin the client will send to:
    // compare the whole origin, never the record's `base_url`, which a hostile record can set to anything.
    let key = rest
        .first()
        .and_then(|var| std::env::var(var).ok())
        .and_then(|secret| ApiKey::new(secret).ok());
    let trusted = ModelPool::send_origin(&records[0])?;
    let pool = ModelPool::builder()
        .records(&records, |_record, origin| {
            if origin.origin() == trusted.origin() {
                key.clone()
            } else {
                None
            }
        })?
        .record_source(Reprobe {
            hosts: vec![host.clone()],
        })
        // Only origins the pool already knows may be added by a refresh. Widening this lets a source name any
        // server, so it stays at the default.
        .refresh(RefreshPolicy::new().with_scope(RefreshScope::KnownOrigins))
        .build()?;
    eprintln!("{} model(s) in the pool", pool.slots().len());

    let agent = Agent::builder(pool)
        // A turn only uses models that can call tools.
        .requirements(ModelRequirements::new().with_feature(ModelFeature::Tools))
        // Move to the next model on an error, and rest a failed one for a minute.
        .config(
            AgentConfig::new()
                .with_fallback(FallbackPolicy::new().with_cooldown(Duration::from_secs(60))),
        )
        .build()?;

    let outcome = agent.ask("Say hello in five words.").outcome().await;
    match outcome {
        Ok(outcome) => {
            if let Some(reply) = &outcome.reply {
                println!("{}", reply.text);
            }
            println!("{}", outcome.stop);
        }
        // No model met the requirements: nothing was tried.
        Err(error) => eprintln!("{error}"),
    }
    Ok(())
}
