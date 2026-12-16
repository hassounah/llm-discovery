# llm-discovery-client (Rust 1.97.1 or newer)

One typed client for the LLM servers that [`llm-discovery`](https://crates.io/crates/llm-discovery) finds:
chat, streaming, tool calls, structured output and embeddings, over Ollama's native API and the
OpenAI-compatible API that vLLM, llama.cpp, SGLang, LM Studio and others serve. The backend is private: no
third-party type appears in this crate's public API.

- To run an agent loop (tools, skills, approvals, sessions) over these models, see
  [`llm-discovery-agent`](https://crates.io/crates/llm-discovery-agent).
- Semver: the crate is 0.x. Minor releases may contain breaking changes (see the
  [changelog](https://github.com/hassounah/llm-discovery/blob/main/crates/llm-discovery-client/CHANGELOG.md)).
- Except the
  [`mock` example](https://github.com/hassounah/llm-discovery/blob/main/crates/llm-discovery-client/examples/mock.rs),
  which needs no server, every example takes a base URL and a model id:
  `cargo run -p llm-discovery-client --example chat -- <base-url> <model-id>`.

## Install

```text
cargo add llm-discovery llm-discovery-client
cargo add tokio --features rt-multi-thread,macros
```

`llm-discovery` finds the servers and their models; this crate talks to them. You can also build a record by
hand and skip the scan. `DiscoveredModel::at(url, model_id)` names no provider, and the client needs the
wire, so name the provider for an Ollama server, or give the OpenAI-compatible base URL for any other.
Without one of them, `chat_model` fails with `NoUsableEndpoint`:

```text
let mut ollama = DiscoveredModel::at("http://127.0.0.1:11434", "llama3")?;
ollama.endpoint = ollama.endpoint.with_provider(ProviderId::OLLAMA);

let mut other = DiscoveredModel::at("http://127.0.0.1:8000", "my-model")?;
other.endpoint = other.endpoint.with_openai_base_url(Url::parse("http://127.0.0.1:8000/v1")?);
```

The crate docs run this as a test.

## Quick start

<!-- mirrors examples/chat.rs -->
```rust,no_run
use llm_discovery_client::{ChatRequest, Message, chat_model};
# use llm_discovery_client::DiscoveredModel;
# async fn run(record: DiscoveredModel) -> Result<(), Box<dyn std::error::Error>> {
# let client = chat_model(&record, None)?;

let request = ChatRequest::new(vec![
    Message::system("Answer in one short sentence."),
    Message::human("Why is the sky blue?"),
])
.max_tokens(200);
let reply = client.chat(request).await?;
println!("{}", reply.text());
println!("(finished: {:?})", reply.finish_reason);
# Ok(())
# }
```

`chat_model(&record, api_key)` does no network I/O: it picks the wire from the record (Ollama native, or
OpenAI-compatible) and builds a client bound to one request origin. Pass `Some(ApiKey::new(..)?)` when the
server wants a key; `ApiKey::from_env("NAME")?` reads one from the environment. Use `.stream(request)` for a
streamed reply; with `collect_with` it prints the text as it arrives:

<!-- mirrors examples/stream.rs -->
```rust,no_run
use std::io::Write;

use llm_discovery_client::{ChatEvent, ChatRequest, Message, chat_model};
# use llm_discovery_client::DiscoveredModel;
# async fn run(record: DiscoveredModel) -> Result<(), Box<dyn std::error::Error>> {
# let client = chat_model(&record, None)?;
# let history = vec![Message::human("Count from one to five, in words.")];

let reply = client
    .stream(ChatRequest::new(history.clone()).max_tokens(200))
    .collect_with(|event| {
        if let ChatEvent::TextDelta(piece) = event {
            print!("{piece}");
            let _ = std::io::stdout().flush();
        }
    })
    .await?;
println!();
# Ok(())
# }
```

## Tools: the caller runs tools

The client never runs a tool. The model asks for a call; you run it, put the result in the history and ask
again.

<!-- mirrors examples/tools.rs -->
```rust,no_run
use llm_discovery_client::{
    ChatModelExt, ChatRequest, Message, ToolChoice, ToolOutput, ToolSpec, chat_model,
};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct Weather {
    city: String,
}
# use llm_discovery_client::DiscoveredModel;
# async fn run(record: DiscoveredModel) -> Result<(), Box<dyn std::error::Error>> {
# let client = chat_model(&record, None)?;

let weather = ToolSpec::new(
    "get_weather",
    "The current weather in a city.",
    json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}),
);
let mut history = vec![Message::human("What is the weather in Oslo? Use the tool.")];
let request = ChatRequest::new(history.clone())
    .tool(weather.clone())
    .tool_choice(ToolChoice::Auto)
    .max_tokens(200);
let reply = client.chat(request).await?;

if reply.tool_calls().is_empty() {
    println!("the model answered directly: {}", reply.text());
    return Ok(());
}
history.push(Message::Ai(reply.message.clone()));
for call in reply.tool_calls() {
    // Arguments are model output: decode them as a type, and handle the error.
    let args: Weather = client.tool_arguments(call)?;
    println!("the model called {}({})", call.name, args.city);
    let output =
        ToolOutput::json(json!({"city": args.city, "forecast": "light rain", "celsius": 7}));
    history.push(Message::tool(call, output));
}
let reply = client
    .chat(ChatRequest::new(history).tool(weather).max_tokens(200))
    .await?;
println!("{}", reply.text());
# Ok(())
# }
```

Whether to offer tools at all is a question for the card: `client.supports(&ModelFeature::Tools)` is a
`Support`; use `maybe()` to decide whether to offer a feature and `is_reported()` to rely on it.

## Structured output and embeddings

`ChatModelExt::structured` asks for JSON that matches a schema and returns it as your type (the
[`structured` example](https://github.com/hassounah/llm-discovery/blob/main/crates/llm-discovery-client/examples/structured.rs)).
`embedding_model(&record, key)?.embed(EmbeddingRequest::new(texts)).await?` returns one vector per input (the
[`embeddings` example](https://github.com/hassounah/llm-discovery/blob/main/crates/llm-discovery-client/examples/embeddings.rs)).
`endpoint_client(&endpoint, key)?` is one client for a whole server: `list_models()` is a single request, and
`chat_model(id)` hands out chat clients on the same connection.

## Features

| Feature | Default | What it adds |
| --- | --- | --- |
| `blocking` | off | The `blocking` module: the same names without async. Dropping a stream iterator cancels the request. Adds `tokio`'s multi-thread runtime. |
| `schemars` | off | `structured_typed` and `ToolSpec::from_type`, which derive the JSON schema from a type, and the `schemars` re-export so your derive uses the same version. |

## Providers

Ollama records use the native API; every other provider, a custom id and a record with no provider use the
OpenAI-compatible API. The client refuses a request before sending it only when the wire cannot carry
something (an image URL to Ollama native, audio by URL, video to llama.cpp); everything else is sent as it is
and the server answers. The full table is the
[providers page](https://docs.rs/llm-discovery-client/latest/llm_discovery_client/providers/index.html).

## Security

- **The client connects to whatever the record names; checking that a record comes from a source you trust is
  the caller's job.** It applies no address rules.
- An API key goes only to the request origin the client is bound to, never to another host, never in a URL,
  and it is removed from every error text. A client never follows a redirect and never reads proxy settings
  from the environment. A key over plain `http` is sent in clear text: use `https` away from your own
  machine. `accept_invalid_certs(true)` with a key is refused unless you also call
  `send_key_over_unverified_tls(true)`.
- Default timers: 10 s to connect, 600 s to the first byte of a reply, 300 s between chunks, and no total
  deadline. Setting `first_byte_timeout` or `stream_idle_timeout` to `None` lets a stalled server hold the
  connection forever.
- Logging: this crate logs at `debug` only: the operation, the origin, the path (never the query), the status
  and the latency, never a body or a key. The records of the backend library are **off by default**: they are
  dropped before they reach your `tracing` subscriber, whatever your filter says.
  - **Why.** That library writes what the server sent word for word, before this crate can scrub it: the
    message of an error event in a stream, an unknown finish reason, the ids of tool calls, and the id and
    model of a reply, at `WARN` and `INFO`. A server, or a gateway in front of one, can put your API key
    in such text ("invalid key sk-..."), so it can reach your logs at any level, including `info`, and it can
    carry control characters that a terminal acts on. The errors you get back are scrubbed; those records
    are not. At `TRACE` the library also logs whole request and reply bodies, which include your prompts.
  - **Turning them on.** `ClientOptions::builder().backend_logs(true)`, to debug a call against a server
    you trust, in a log you keep private. They appear under the targets `rig` (for example `rig::completions`)
    and `rig_core`; set both. `EnvFilter::new("info,rig=warn,rig_core=warn")` shows its warnings, and
    `rig=trace,rig_core=trace` adds the bodies. Leave the option off in production.
  - **A side effect.** While a reply body is being read, the records of the HTTP libraries underneath
    (`hyper`, `reqwest`) are dropped too; this crate's own records, including its request records, still
    appear. `backend_logs(true)` brings them back, for servers you trust only.

## Troubleshooting

- A big model times out on its first request: raise `first_byte_timeout`, or use `stream()`.
- llama.cpp ignores tools: start `llama-server` with `--jinja`. Images need `--mmproj`, and image URLs on a
  private address need `--media-allow-private-urls`.
- Ollama forgets the start of a long prompt: raise `num_ctx` for the request.
- vLLM answers 400 to tools: start it with `--enable-auto-tool-choice`.

The [errors page](https://github.com/hassounah/llm-discovery/blob/main/crates/llm-discovery-client/docs/errors.md)
has a row for every `ErrorKind` and says which option to raise.

## License

Licensed under either of Apache License 2.0 or MIT at your option.
