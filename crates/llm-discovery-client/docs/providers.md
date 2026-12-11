# Providers: what the client sends and what it refuses

The client talks to a server in one of two wires: **Ollama native** (`/api/chat`, `/api/embed`) and the
**OpenAI-compatible** wire (`<base>/v1/chat/completions`, `<base>/v1/embeddings`). A record from a scan
carries the provider id and the URLs; the client picks the wire from them (`Protocol::Auto`). Ollama
records go native; every other provider, a custom id and a record with no provider use the
OpenAI-compatible wire. To make an Ollama record use its `/v1` endpoint, set
`ClientOptions::protocol(Protocol::OpenAiCompatible)`.

| Provider id | Wire | Base URL used |
| --- | --- | --- |
| `ollama` | Ollama native (`/v1` on request) | the endpoint's `base_url` (native), or its `openai_base_url` (`/v1`) |
| `vllm`, `sglang`, `llama_cpp`, `lm_studio`, `koboldcpp`, `tabby_api`, `localai`, `xinference`, `tgi`, `litellm` | OpenAI-compatible | the endpoint's `openai_base_url` |
| `openai_compatible`, a custom id, no provider | OpenAI-compatible | the endpoint's `openai_base_url` |

## What each server accepts

This table says what the **server** is documented to take. The client sends a part as it is whenever the wire
can carry it, so a model that cannot see images still gets the image and answers with its own error.

- **Y**: documented as accepted. In a row not marked "(unverified)" the wire format is also tested here
  against a synthetic fixture.
- **M**: depends on the model or the server version; sent as it is.
- **N (ours)**: refused by the client before any request, because the wire cannot express it (see the
  second table). A test checks that these cells and the refusals in that table are the same set.
- **N (server)**: the server's documentation says it is unsupported; the part is still sent, and the
  server's error comes back. This is a documented fact about the server, not something this crate tests.
- **(unverified)**: every cell in the row, `Y` and `N (server)` included, is from the server's
  documentation only; the nightly live job runs against llama.cpp alone. A wrong cell here cannot make
  the client refuse something the server takes, because only the `N (ours)` cells are enforced.

| Server | Image (base64) | Image (URL) | Audio | Video | PDF | Text document |
| --- | --- | --- | --- | --- | --- | --- |
| Ollama (native) | Y | **N (ours)** | **N (ours)** | **N (ours)** | **N (ours)** | Y (inlined) |
| Ollama via `/v1` | Y | N (server) | N (server) | N (server) | N (server) | Y |
| vLLM | Y | Y | M (`input_audio`, audio models) | M (`video_url`, video models) | N (server) | Y |
| SGLang (unverified) | Y | Y | M | M | N (server) | Y |
| llama.cpp | Y (`--mmproj`) | M (private URLs need `--media-allow-private-urls`) | M (`input_audio`) | **N (ours)** (the server expects `input_video`) | N (server) | Y |
| LM Studio (unverified) | Y | N (server) | N (server) | N (server) | N (server) | Y |
| KoboldCpp (unverified) | M | N (server) | N (server) | N (server) | N (server) | Y |
| TabbyAPI (unverified) | M | M | N (server) | N (server) | N (server) | Y |
| LocalAI (unverified) | M | M | M | M | N (server) | Y |
| Xinference (unverified) | M | M | N (server) | M | N (server) | Y |
| TGI | M | M | N (server) | N (server) | N (server) | Y |
| LiteLLM | M | M | M | M | M | Y |
| Generic fallback | M | M | M | M | M | Y |

Two choices are made on purpose and stay until a real server shows otherwise:

- **KoboldCpp** streams are expected to end with a finish chunk and `[DONE]`. A stream that ends in `[DONE]`
  alone is reported as `Truncated` rather than guessed complete.
- **TGI** is sent `response_format` like any other server. If your TGI version rejects it, the server's own
  error comes back as `Status`.

## What the client refuses before sending

Generated from the checks the client runs before a request (`precheck`); do not edit by hand. A test fails
when this table and the code differ, and prints the command that rewrites it. A cell says **refused** when
the request fails at once with `UnencodablePart` or `UnsupportedOption`, and `sent` when the client puts it
on the wire (whether the server then accepts it is the table above).

<!-- generated:begin -->

| Server | Image (base64) | Image (URL) | Audio (base64) | Audio (URL) | Video | PDF | Text document | Tools | `tool_choice` | `response_format` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ollama` (native) | sent | **refused** | **refused** | **refused** | **refused** | **refused** | sent | sent | **refused** | sent |
| `ollama` via `/v1` | sent | sent | sent | **refused** | sent | sent | sent | sent | sent | sent |
| `vllm` | sent | sent | sent | **refused** | sent | sent | sent | sent | sent | sent |
| `sglang` | sent | sent | sent | **refused** | sent | sent | sent | sent | sent | sent |
| `llama_cpp` | sent | sent | sent | **refused** | **refused** | sent | sent | sent | sent | sent |
| `lm_studio` | sent | sent | sent | **refused** | sent | sent | sent | sent | sent | sent |
| `koboldcpp` | sent | sent | sent | **refused** | sent | sent | sent | sent | sent | sent |
| `tabby_api` | sent | sent | sent | **refused** | sent | sent | sent | sent | sent | sent |
| `localai` | sent | sent | sent | **refused** | sent | sent | sent | sent | sent | sent |
| `xinference` | sent | sent | sent | **refused** | sent | sent | sent | sent | sent | sent |
| `tgi` | sent | sent | sent | **refused** | sent | sent | sent | sent | sent | sent |
| `litellm` | sent | sent | sent | **refused** | sent | sent | sent | sent | sent | sent |
| `openai_compatible` | sent | sent | sent | **refused** | sent | sent | sent | sent | sent | sent |
| a custom id, or none | sent | sent | sent | **refused** | sent | sent | sent | sent | sent | sent |

<!-- generated:end -->

Other things the client refuses on every wire: a base64 part over 8 MiB, a system message with a part that is
not text, a document that is not a PDF and not UTF-8 text, an image, audio or video with no MIME type the
wire can name, and an `extra_body` key that is the request itself (`model`, `messages`, `tools`,
`tool_choice`, `stream`, `stream_options`, `response_format`, `functions`, `function_call`).
