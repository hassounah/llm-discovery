# Errors and what to do

Every call returns `ClientError`. Branch on `error.kind()` (an `ErrorKind`) when you only need the class, and
on the variant when you need the detail. `error.is_transient()` says whether trying again may succeed (HTTP
408, 425, 429 and 5xx, a failed connection, a stalled server, a reply cut short; the total deadline is not on
that list); the client never retries by itself. Messages
carry the request origin (`scheme://host:port`) and the model id, never the key or a query string. Text the
server sent back (the start of an error body, a structured reply's raw text) is scrubbed of the key and capped.

## Branching on `ErrorKind`

| `ErrorKind` | Meaning | What to do |
| --- | --- | --- |
| `Config` | Your setup is wrong: the record, an option, the key or the request. | Fix the call; retrying cannot help. `NoUsableEndpoint` says which URL the record lacks. `KeyOverUnverifiedTls` says a key was given together with `accept_invalid_certs`; pass a CA with `ca_file` or `ca_pem` instead, or set `send_key_over_unverified_tls(true)` if you accept the risk. |
| `Auth` | The server refused the credentials or wants some (`Unauthorized`). | `key_sent: false` means pass an `ApiKey` to the factory; `key_sent: true` means the key was rejected. |
| `Connect` | The connection could not be made. | Check the address and that the server is up. Transient. To wait longer, raise `connect_timeout`. |
| `Tls` | The TLS handshake failed. | Give the CA that signed the certificate with `ca_file` or `ca_pem`. `accept_invalid_certs(true)` skips verification and is for networks you trust only. |
| `Timeout` | A timer or the total deadline expired (see the next table). | Raise the named option, or use `stream()`. A stall is transient; the total deadline (`Timeout`) is not, so raise `request_timeout` rather than retry as it is. |
| `Server` | The server answered with an error status (`Status`). | Read `status` and the scrubbed `message`. 429 and 5xx are transient. |
| `Protocol` | The reply broke the protocol: a redirect (never followed), a cut-off stream (`Truncated`), an unreadable reply (`Decode`) or another backend failure. | Check that the URL is the API root and that the provider is right; try `Protocol::OpenAiCompatible` or `OllamaNative`. `Truncated` (the connection closed mid-reply, including a reset while the reply was being read) is transient: ask again. |
| `Unsupported` | The request uses something the wire cannot carry (`UnencodablePart`, `UnsupportedOption`). | The message gives the advice, for example send an image as base64, or omit `tool_choice` for Ollama native. Nothing was sent. |
| `Limit` | A size limit was exceeded (`TooLarge`). | Raise `max_response_bytes` or `max_stream_bytes`, or ask for less. |
| `Output` | The reply is not the requested output (`StructuredOutput`). | Read `raw` (scrubbed, capped at 4 KiB); loosen the schema or the prompt. |

## Timeouts: which option to raise

| What happened | Error | Option to raise |
| --- | --- | --- |
| No connection within the limit | `Connect` | `connect_timeout` (default 10 s) |
| Nothing came back after the request was sent: `StallPhase::FirstByte`. A big model loading for its first request does this. | `Stalled` | `first_byte_timeout` (default 600 s), or use `stream()` so the first token ends the wait |
| The reply stopped part-way: `StallPhase::BetweenChunks` | `Stalled` | `stream_idle_timeout` (default 300 s) for slow models |
| The whole request took too long | `Timeout` (not transient) | `request_timeout` (off by default); raise it, a retry as it is runs into the same deadline |

## Troubleshooting

- **llama.cpp: tools are ignored or the server says tools need a template.** Start `llama-server` with
  `--jinja`. Without it the chat template cannot carry tool calls.
- **llama.cpp: images are not understood.** Start with `--mmproj <file>` for a vision model. An image **URL**
  that points at a private address (a LAN host, `localhost`) is refused by the server unless you start it with
  `--media-allow-private-urls`; or send the image as base64.
- **Ollama: the model forgets the start of a long prompt.** Ollama truncates to `num_ctx` (a small default)
  without an error. Raise it per request on the native wire, see the recipe below.
- **vLLM: `tool_choice` or tools give a 400.** Start `vllm serve` with `--enable-auto-tool-choice` and a
  `--tool-call-parser` for the model.
- **The model asked for a tool but nothing ran.** The caller runs tools. The client returns the model's tool
  calls in `ChatResponse::tool_calls()`; run them, add a `Message::tool(call, output)` for each, and call the
  model again.
- **A big model times out on its first request.** Raise `first_byte_timeout`, or use `stream()`.
- **The HTTP and model library behind the client shows nothing in my logs.** Its log records are off by
  default, because it writes server text unscrubbed and a server can echo your API key into it. The client's
  own `debug` records, including its request records, still appear, but the records of the HTTP libraries
  underneath (hyper, reqwest) emitted while a reply body is read are dropped too. To see them all, build the options with `backend_logs(true)`, only
  against a server you trust, and filter its targets as the README's Security section says.

### Ollama `num_ctx` recipe

On the native wire, put `num_ctx` in the request's extra fields; the client places it inside Ollama's
`options` object:

```rust,ignore
let request = ChatRequest::from("Summarise this long text ...").extra("num_ctx", serde_json::json!(16384));
let reply = client.chat(request).await?;
```

The `/v1` wire cannot carry `num_ctx`; use the native wire (the default for an Ollama record) for this.
