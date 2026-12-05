# Troubleshooting

This guide is extended in plan step 5.1b. The lines below are the exact messages the terminal UI
shows, so a search for what you see on screen finds the explanation. A test in `llm-discovery-tui`
keeps them identical. `<ID>` is the provider id in upper case, and `<NAME>` is its display name.

## An endpoint answered but lists no models

### requires API key · set LLM_DISCOVERY_TOKEN_<ID> and press s

The server wants a key. Export `LLM_DISCOVERY_TOKEN_<ID>` (for example `LLM_DISCOVERY_TOKEN_SGLANG`),
or `LLM_DISCOVERY_TOKEN` for every provider, and scan again.

### TLS certificate rejected · use --ca-file PATH (or --insecure)

The server's certificate did not verify. Pass the CA that signed it with `--ca-file PATH`. Use
`--insecure` only on a network you trust.

### credentials rejected

The server refused the key it was offered. Check the key and which provider it was meant for.

### probably <NAME> (auth required)

Only the port number suggested this provider, and the server wants a key, so it could not be
identified. Set the key for that provider and scan again.

### no models reported

The server answered but listed no models. Load one in the server and scan again.

## Open ports

### port open, not identified (Identify is off)

The scan was told not to identify servers. Press `1`, `2` or `3` to choose a preset that includes
Identify.

## Nothing found

### Try: add a target, press 3 for All, check the server binds 0.0.0.0 (LM Studio binds 127.0.0.1 unless 'Serve on Local Network' is on; Ollama needs OLLAMA_HOST=0.0.0.0)

Add the machine's address as a target, press `3` to run every stage, and check that the server
listens on all interfaces rather than only on loopback.
