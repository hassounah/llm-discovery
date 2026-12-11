# Chat fixtures for T7 (`tests/providers.rs`)

`<provider>/chat/replies.json` holds what one server of that kind sends back for the five calls the provider
test makes: a chat reply, a stream, a tool call, the answer after the tool result, and an embedding.

**All of them are synthetic.** None is a recording. Each follows the documented reply shape of its server and
adds the extra fields that server is known to put in replies (timings, stats, stop reasons), so the decoder is
shown fields it must ignore. The core's scan fixtures (`../llm-discovery/tests/fixtures`) are synthetic in the
same way. The nightly live job (`tests/live.rs`) is the check against a real server.

`openai_compatible` has no core fixture directory; its entry is the generic OpenAI-shaped reply set, used for
hand-built records only.

Fields:

| Field | Meaning |
|---|---|
| `synthetic` | always `true` |
| `shape` | the documented reply shape the file follows |
| `text`, `stream_text`, `final_text` | what the client must return for the chat, stream and tool-answer calls |
| `reasoning` | the reasoning text the client must return for the chat call, when the server sends one |
| `tool_call` | the name and arguments of the tool call the client must return |
| `embed_width` | the width of the one embedding vector |
| `chat`, `stream`, `tool_call_reply`, `tool_final`, `embed` | the wire bodies; `stream` is a list of chunks (server-sent `data:` lines for OpenAI-compatible servers, NDJSON lines for Ollama) |
