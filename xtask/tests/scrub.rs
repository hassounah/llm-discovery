//! One canary test per scrubber bypass (plan step 0.3a, Fix #92), the rule table, and a fail-closed
//! self-check test per rule. Every test asserts which rule fired, not only that text is gone.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use xtask::manifest::{Entry, Headers, Manifest};
use xtask::scrub::{
    LOCAL_PLACEHOLDER, MAX_BODY_BYTES, OPENAI_PLACEHOLDER, REDACTED, Report, ScrubError, Scrubber,
    redaction_diff,
};

const TOKEN: &str = "tok-Zq81xYvPq7TnK2";
/// Contains reserved characters, so its percent-encoded forms differ from the plain token.
const RESERVED: &str = "tok/Zq81+xYv=Pq7T";

fn scrubber_for(token: &str) -> Scrubber {
    Scrubber::new(Some(token), &["Box.Internal:11434", "Box.Internal"]).unwrap()
}

fn scrubber() -> Scrubber {
    scrubber_for(TOKEN)
}

fn run(s: &Scrubber, body: &str) -> (String, Report) {
    let mut report = Report::default();
    let out = s.scrub_body(body, &mut report);
    (out, report)
}

fn fired(report: &Report, rule: &str) -> bool {
    report.hits().get(rule).copied().unwrap_or(0) > 0
}

/// Scrubs `body`, asserts `rule` fired, each `gone` is absent, and the output passes the check.
fn expect(s: &Scrubber, body: &str, rule: &str, gone: &[&str]) -> String {
    let (out, report) = run(s, body);
    assert!(
        fired(&report, rule),
        "{rule} did not fire: {:?}",
        report.hits()
    );
    for g in gone {
        assert!(!out.contains(g), "{g:?} survived in {out}");
    }
    s.self_check(&out)
        .unwrap_or_else(|e| panic!("self-check failed after scrub of {body}: {e}"));
    out
}

fn percent_all(text: &str, upper: bool) -> String {
    text.bytes()
        .map(|b| {
            if upper {
                format!("%{b:02X}")
            } else {
                format!("%{b:02x}")
            }
        })
        .collect()
}

fn leak_rules(result: Result<(), ScrubError>) -> Vec<&'static str> {
    match result {
        Err(ScrubError::Leak(rules)) => rules,
        other => panic!("expected a leak, got {other:?}"),
    }
}

// ---- item 1: token encodings --------------------------------------------------------------------

#[test]
fn token_in_every_percent_encoding_is_removed() {
    let s = scrubber_for(RESERVED);
    let forms = [
        "tok%2FZq81%2BxYv%3DPq7T".to_owned(),
        "tok%2fZq81%2bxYv%3dPq7T".to_owned(),
        "TOK%2FZQ81%2BXYV%3DPQ7T".to_owned(),
        percent_all(RESERVED, true),
        percent_all(RESERVED, false),
        "tok%252FZq81%252BxYv%253DPq7T".to_owned(),
    ];
    for form in forms {
        expect(
            &s,
            &format!(r#"{{"note":"/v1?x={form}&y=1"}}"#),
            "token",
            &[form.as_str()],
        );
    }
}

#[test]
fn token_with_plus_for_space_is_removed() {
    let s = scrubber_for("my secret phrase");
    expect(
        &s,
        r#"{"note":"q=my+secret+phrase"}"#,
        "token",
        &["secret+phrase"],
    );
}

#[test]
fn token_inside_nested_json_text_is_removed() {
    let token = r#"tok"Zq81\xYvPq7T"#;
    let s = scrubber_for(token);
    // The value is itself JSON text, so the token appears with its JSON escapes.
    let inner = r#"{"a":"tok\"Zq81\\xYvPq7T"}"#;
    let body = serde_json::json!({ "echo": inner }).to_string();
    expect(&s, &body, "token", &["Zq81"]);
    // And as \uXXXX escapes of the punctuation.
    let escaped = r#"{"note":"tok\u0022Zq81\u005cxYvPq7T"}"#;
    expect(&s, escaped, "token", &["Zq81"]);
}

#[test]
fn token_case_changes_and_hex_are_removed() {
    let s = scrubber();
    expect(
        &s,
        &format!(r#"{{"n":"{}"}}"#, TOKEN.to_uppercase()),
        "token",
        &["ZQ81"],
    );
    let hex: String = TOKEN.bytes().map(|b| format!("{b:02x}")).collect();
    expect(&s, &format!(r#"{{"n":"{hex}"}}"#), "token", &[hex.as_str()]);
    let upper_hex = hex.to_uppercase();
    expect(
        &s,
        &format!(r#"{{"n":"{upper_hex}"}}"#),
        "token",
        &[upper_hex.as_str()],
    );
}

#[test]
fn token_in_url_safe_and_standard_base64_is_removed() {
    let token = "ab>>??cd>>??ef";
    let s = scrubber_for(token);
    for form in [
        "YWI+Pj8/Y2Q+Pj8/ZWY=",
        "YWI-Pj8_Y2Q-Pj8_ZWY=",
        "YWI+Pj8/Y2Q+Pj8/ZWY",
    ] {
        expect(&s, &format!(r#"{{"n":"x{form}x"}}"#), "token", &[form]);
    }
}

#[test]
fn token_inside_basic_credentials_is_removed_at_every_alignment() {
    let s = scrubber();
    // base64("user:TOKEN") and base64("usr:TOKEN"): different alignments of the token's base64.
    for creds in [
        "dXNlcjp0b2stWnE4MXhZdlBxN1RuSzI=",
        "dXNyOnRvay1acTgxeFl2UHE3VG5LMg==",
    ] {
        let out = expect(
            &s,
            &format!(r#"{{"n":"sent Basic {creds} twice"}}"#),
            "token",
            &["Zq81", "MXhZdl", "xYvPq7"],
        );
        assert!(!out.contains(creds), "{out}");
    }
}

#[test]
fn token_with_separators_is_caught_by_the_self_check_only() {
    let s = scrubber();
    let spaced: String = TOKEN.chars().flat_map(|c| [c, '_']).collect();
    let (out, report) = run(&s, &format!(r#"{{"n":"{spaced}"}}"#));
    assert!(!fired(&report, "token"));
    assert_eq!(leak_rules(s.self_check(&out)), vec!["token-separated"]);
}

// ---- items 2 and 3: text keys -------------------------------------------------------------------

#[test]
fn text_keys_with_prefixes_and_suffixes_are_redacted() {
    let s = scrubber();
    for (body, gone) in [
        ("access_token=CANARYAA11", "CANARYAA11"),
        ("client_secret: CANARYBB22", "CANARYBB22"),
        ("OPENAI_API_KEY=CANARYCC33", "CANARYCC33"),
        ("hf_token=CANARYDD44", "CANARYDD44"),
        ("x-api-key: CANARYEE55", "CANARYEE55"),
        ("db.password = CANARYFF66", "CANARYFF66"),
        ("apikey=CANARYGG77", "CANARYGG77"),
    ] {
        expect(&s, body, "secret-key-in-text", &[gone]);
    }
}

#[test]
fn text_key_values_in_quotes_with_spaces_are_redacted_whole() {
    let s = scrubber();
    expect(
        &s,
        r#"password="correct horse battery staple" and more"#,
        "secret-key-in-text",
        &["horse", "staple", "correct"],
    );
    expect(
        &s,
        "secret: 'two words'\nnext",
        "secret-key-in-text",
        &["words"],
    );
}

#[test]
fn ndjson_is_parsed_line_by_line() {
    let s = scrubber();
    let body = "{\"api_key\":\"CANARYNDJSON1\"}\n{\"note\":\"password=CANARYNDJSON2\",\"ok\":1}\n";
    let (out, report) = run(&s, body);
    assert!(fired(&report, "secret-key"));
    assert!(fired(&report, "secret-key-in-text"));
    assert!(!out.contains("CANARYNDJSON"), "{out}");
    assert_eq!(out.lines().count(), 2);
    for line in out.lines() {
        serde_json::from_str::<serde_json::Value>(line).unwrap();
    }
}

#[test]
fn text_key_rules_apply_inside_json_string_values() {
    let s = scrubber();
    expect(
        &s,
        r#"{"note":"password=CANARYJSON11"}"#,
        "secret-key-in-text",
        &["CANARYJSON11"],
    );
    expect(
        &s,
        r#"{"msg":"Authorization: Bearer CANARYJSON22xx"}"#,
        "secret-key-in-text",
        &["CANARYJSON22"],
    );
}

#[test]
fn numeric_token_counts_survive_in_text_and_json() {
    let s = scrubber();
    let (out, _) = run(&s, r#"{"max_total_tokens":4096,"prompt_token_count":3}"#);
    assert!(
        out.contains("4096") && out.contains("\"prompt_token_count\":3"),
        "{out}"
    );
    let (out, _) = run(&s, "max_total_tokens=4096");
    assert_eq!(out, "max_total_tokens=4096");
}

#[test]
fn json_keys_get_the_host_and_ip_rules() {
    let s = scrubber();
    let out = expect(
        &s,
        r#"{"10.77.88.99":1,"box.internal:11434":{"ok":true},"general.architecture":"x"}"#,
        "ipv4",
        &["10.77.88.99", "box.internal"],
    );
    // Dotted metadata keys are not host names.
    assert!(out.contains("general.architecture"), "{out}");
}

#[test]
fn throughput_and_tokenizer_numbers_survive() {
    let s = scrubber();
    let (out, _) = run(
        &s,
        r#"{"tokens_per_second":42.5,"tokenizer.ggml.bos_token_id":1,"token":"abcdefgh"}"#,
    );
    assert!(out.contains("42.5"), "{out}");
    assert!(out.contains("\"tokenizer.ggml.bos_token_id\":1"), "{out}");
    assert!(!out.contains("abcdefgh"), "{out}");
}

#[test]
fn secret_keys_with_tokenizer_or_throughput_names_stay_redacted() {
    let s = scrubber();
    let (out, _) = run(
        &s,
        r#"{"tokenizer_api_key":12345678,"tokenizer.auth_token":87654321,"tokens_per_secret":1122334455,"tokens_per_second":42.5,"tokenizer.eos_token_id":2}"#,
    );
    for leaked in ["12345678", "87654321", "1122334455"] {
        assert!(!out.contains(leaked), "{leaked} survived in {out}");
    }
    assert!(out.contains("\"tokens_per_second\":42.5"), "{out}");
    assert!(out.contains("\"tokenizer.eos_token_id\":2"), "{out}");
}

#[test]
fn only_real_media_types_exempt_vnd_subtypes() {
    let s = scrubber();
    for hostile in [
        "http://vnd.internal.corp/x",
        "https://user@vnd.corp.example/x",
        "see //vnd.corp.example now",
    ] {
        let (out, _) = run(&s, hostile);
        assert!(!out.contains("vnd."), "{hostile} -> {out}");
    }
    let (out, _) = run(&s, "Accept: Application/vnd.api+json, text/vnd.example");
    assert!(out.contains("Application/vnd.api+json"), "{out}");
}

#[test]
fn the_token_minimum_counts_characters_not_bytes() {
    // Three characters, nine bytes.
    let result = Scrubber::new(Some("日本語"), &[]);
    assert!(matches!(result, Err(ScrubError::TokenTooShort)));
}

#[test]
fn dotted_macs_and_non_ascii_emails_are_replaced() {
    let s = scrubber();
    expect(&s, "nic 0011.2233.4455 up", "mac", &["0011.2233.4455"]);
    expect(
        &s,
        "contact jörg.müller@bücher.example.de",
        "email",
        &["jörg"],
    );
}

#[test]
fn vendor_media_types_are_not_hosts_but_hosts_still_are() {
    let s = scrubber();
    let (out, _) = run(&s, "content-type application/vnd.api+json");
    assert!(out.contains("application/vnd.api+json"), "{out}");
    let (out, _) = run(&s, "see vnd.corp.example.com now");
    assert!(!out.contains("corp.example.com"), "{out}");
}

// ---- item 4: Bearer and Basic -------------------------------------------------------------------

#[test]
fn letters_only_bearer_and_basic_values_are_redacted() {
    let s = scrubber();
    let out = expect(
        &s,
        "got Bearer abcdefghijklmnop here",
        "bearer",
        &["abcdefghij"],
    );
    assert!(out.contains("Bearer <redacted>"), "{out}");
    expect(&s, "got Basic ZGVmZ2hpamts here", "basic", &["ZGVmZ2hp"]);
    expect(
        &s,
        r#"{"n":"Basic QWxhZGRpbjpvcGVu"}"#,
        "basic",
        &["QWxhZGRpbjpvcGVu"],
    );
}

#[test]
fn prose_after_bearer_is_kept() {
    let s = scrubber();
    let (out, report) = run(
        &s,
        "Bearer authentication is required; Bearer token expected",
    );
    assert!(!fired(&report, "bearer"));
    assert!(out.contains("Bearer authentication"));
    assert!(s.self_check(&out).is_ok());
}

// ---- item 5: IP addresses -----------------------------------------------------------------------

#[test]
fn ip_addresses_next_to_non_delimiters_are_replaced() {
    let s = scrubber();
    let out = expect(
        &s,
        r#"{"a":"addr:fe80::1","b":"host_192.168.1.5"}"#,
        "ipv6",
        &["fe80"],
    );
    assert!(!out.contains("192.168"), "{out}");
    expect(&s, r#"{"a":"host_192.168.1.5"}"#, "ipv4", &["192.168"]);
    expect(&s, r#"{"a":"id10.0.0.7x"}"#, "ipv4", &["10.0.0.7"]);
    expect(&s, r#"{"a":"fe80::1%eth0"}"#, "ipv6", &["eth0", "fe80"]);
    expect(&s, r#"{"a":"[2001:db8::1]:8080"}"#, "ipv6", &["2001"]);
}

#[test]
fn version_numbers_and_code_paths_are_not_addresses() {
    let s = scrubber();
    let (out, report) = run(&s, r#"{"a":"1.2.3.4.5","b":"std::vector","c":"12:30:45"}"#);
    assert!(!fired(&report, "ipv4") && !fired(&report, "ipv6"), "{out}");
}

// ---- item 6: host names -------------------------------------------------------------------------

#[test]
fn py_pt_and_md_names_are_hostnames_but_gguf_is_not() {
    let s = scrubber();
    expect(
        &s,
        r#"{"a":"evil.py","b":"x.md","c":"model.pt"}"#,
        "hostname",
        &["evil.py", "x.md", "model.pt"],
    );
    let (out, _) = run(&s, r#"{"a":"m.gguf","b":"llama.cpp"}"#);
    assert!(out.contains("m.gguf") && out.contains("llama.cpp"));
}

#[test]
fn host_valued_keys_are_redacted_whatever_the_value() {
    let s = scrubber();
    for key in [
        "host",
        "hostname",
        "node",
        "machine",
        "fqdn",
        "Hostname",
        "node_name_host",
    ] {
        let out = expect(&s, &format!(r#"{{"{key}":"gpu7"}}"#), "host-key", &["gpu7"]);
        assert!(out.contains("<host>"), "{out}");
    }
    let (out, _) = run(&s, r#"{"nodes":"gpu7","hosting":"x"}"#);
    assert!(out.contains("gpu7"), "unrelated keys are kept: {out}");
}

#[test]
fn origin_host_matches_in_any_case() {
    let s = scrubber();
    for text in ["box.internal:11434", "BOX.INTERNAL", "Box.Internal:11434"] {
        expect(
            &s,
            &format!(r#"{{"a":"see {text} now"}}"#),
            "origin-host",
            &["nternal", "NTERNAL"],
        );
    }
}

// ---- item 7: paths ------------------------------------------------------------------------------

#[test]
fn any_absolute_path_is_replaced_but_api_paths_stay() {
    let s = scrubber();
    for path in [
        "/srv/models/x.gguf",
        "/opt/ai/data",
        "/var/lib/ollama",
        "/tmp/x",
        "/data/models",
        "/workspace/m",
        "~/models/x",
    ] {
        let out = expect(&s, &format!(r#"{{"p":"{path}"}}"#), "path", &[path]);
        assert!(out.contains("<path>"), "{out}");
    }
    let (out, report) = run(
        &s,
        r#"{"a":"GET /v1/models","b":"/api/tags","c":"/health"}"#,
    );
    assert!(!fired(&report, "path"), "{out}");
    assert!(out.contains("/v1/models") && out.contains("/api/tags"));
}

#[test]
fn paths_end_at_the_closing_quote_so_spaces_do_not_leak() {
    let s = scrubber();
    expect(
        &s,
        r#"{"p":"/home/alice smith/My Models/x.gguf","q":"keep"}"#,
        "path",
        &["alice", "Models", "smith"],
    );
    let out = expect(
        &s,
        r#"{"p":"C:\\Program Files\\My Tool\\m.gguf","q":"keep"}"#,
        "path",
        &["Program", "My Tool"],
    );
    assert!(out.contains("keep"), "{out}");
    expect(
        &s,
        r#"{"p":"\\\\srv01\\share name\\a b\\m"}"#,
        "path",
        &["srv01", "share name"],
    );
    expect(&s, r#"{"p":"D:/data/my models/x"}"#, "path", &["my models"]);
}

// ---- remaining table rows -----------------------------------------------------------------------

#[test]
fn secret_keys_and_value_patterns_each_fire_their_own_rule() {
    let s = scrubber();
    expect(
        &s,
        r#"{"api_key":"abc","Secret":"s","x-authorization":"a","vertex_project":"v"}"#,
        "secret-key",
        &["\"abc\"", "\"vertex_project\":\"v\""],
    );
    expect(
        &s,
        r#"{"n":"use sk-proj-ABCDEFGH12345 now"}"#,
        "sk-key",
        &["ABCDEFGH12345"],
    );
    expect(&s, r#"{"n":"hf_AbCdEfGhIjKlMn"}"#, "hf-token", &["AbCdEf"]);
    expect(
        &s,
        r#"{"n":"eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMiJ9.sig-nature_1"}"#,
        "jwt",
        &["eyJhbGci", "sig-nature"],
    );
    expect(
        &s,
        r#"{"n":"see http://admin:hunter2pw@files.example.net/x"}"#,
        "url-userinfo",
        &["hunter2pw"],
    );
    expect(
        &s,
        r#"{"n":"/v1?key=AAA111&token=BBB222&api_key=CCC333&x=1"}"#,
        "query-secret",
        &["AAA111", "BBB222", "CCC333"],
    );
    expect(&s, r#"{"n":"aa:bb:cc:dd:ee:ff"}"#, "mac", &["aa:bb"]);
    expect(
        &s,
        r#"{"n":"Jane.Doe+x@corp.example.org"}"#,
        "email",
        &["Jane"],
    );
    expect(&s, r#"{"n":"gpu-box.lan"}"#, "hostname", &["gpu-box"]);
    expect(&s, r#"{"n":"10.1.2.3"}"#, "ipv4", &["10.1.2.3"]);
}

#[test]
fn litellm_params_become_a_synthetic_object() {
    let s = scrubber();
    let public = r#"{"litellm_params":{"api_base":"https://real.example.com/v1","model":"gpt"}}"#;
    let out = expect(&s, public, "litellm_params", &["real.example.com", "gpt"]);
    assert!(out.contains(OPENAI_PLACEHOLDER));
    let local = r#"{"litellm_params":{"api_base":"http://gpu7:8000"}}"#;
    assert!(expect(&s, local, "litellm_params", &["gpu7"]).contains(LOCAL_PLACEHOLDER));
}

#[test]
fn ollama_fields_are_cut_and_scrubbed() {
    let s = scrubber();
    let a = "a".repeat(300);
    let body =
        format!(r#"{{"modelfile":"password=CANARYMF {a}","template":"{a}","name":"short"}}"#);
    let (out, report) = run(&s, &body);
    assert!(fired(&report, "truncate-field"));
    assert!(
        !out.contains(&"a".repeat(201)) && !out.contains("CANARYMF"),
        "{out}"
    );
    assert!(out.contains("\"name\":\"short\""));
}

#[test]
fn bodies_are_capped_at_64_kib() {
    let big = format!(r#"{{"a":"{}"}}"#, "x".repeat(MAX_BODY_BYTES * 2));
    let (out, report) = run(&scrubber(), &big);
    assert_eq!(out.len(), MAX_BODY_BYTES);
    assert!(fired(&report, "body-cap"));
}

#[test]
fn headers_get_the_host_ip_email_and_text_key_rules() {
    let s = scrubber();
    let mut report = Report::default();
    let out = s.scrub_header(
        "srv box.internal 10.0.0.9 ops@corp.example.org token=ABCDEFGH1",
        &mut report,
    );
    assert_eq!(out, "srv <host> <ip> <email> token=<redacted>");
    assert_eq!(s.scrub_header("llama.cpp", &mut report), "llama.cpp");
}

#[test]
fn the_report_holds_counts_and_never_values() {
    let (_, report) = run(&scrubber(), &format!(r#"{{"note":"{TOKEN}"}}"#));
    let rendered = report.render();
    assert!(rendered.contains("token: 1"), "{rendered}");
    assert!(!rendered.contains(TOKEN) && !rendered.contains(REDACTED));
}

// ---- item 10: one fail-closed self-check test per rule, no shared exemptions --------------------

#[test]
fn self_check_fails_closed_for_every_text_rule() {
    let s = scrubber();
    let cases: [(&str, String); 14] = [
        ("token", TOKEN.to_owned()),
        ("token", TOKEN.to_uppercase()),
        ("token", TOKEN.bytes().map(|b| format!("{b:02x}")).collect()),
        ("secret-key-in-text", "access_token=CANARYAA11".to_owned()),
        ("sk-key", "sk-ABCDEFGH12345678".to_owned()),
        ("hf-token", "hf_AbCdEfGhIjKl".to_owned()),
        (
            "jwt",
            "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMiJ9.sig".to_owned(),
        ),
        ("bearer", "Bearer abcdefghijkl".to_owned()),
        ("basic", "Basic QWxhZGRpbjpvcGVu".to_owned()),
        ("url-userinfo", "http://u:p@h/".to_owned()),
        ("query-secret", "/x?key=ZZZZ1".to_owned()),
        ("path", "/srv/models/x".to_owned()),
        ("mac", "aa:bb:cc:dd:ee:ff".to_owned()),
        ("email", "me@example.org".to_owned()),
    ];
    for (rule, text) in cases {
        let rules = leak_rules(s.self_check(&text));
        assert!(
            rules.contains(&rule),
            "{rule} not reported for {text}: {rules:?}"
        );
    }
}

#[test]
fn self_check_fails_closed_for_windows_and_unc_paths_and_spaces() {
    let s = scrubber();
    for text in [
        r"C:\Program Files\x",
        r"\\srv\share\m",
        "D:/data/x",
        "~/models",
        "/home/a b/c",
    ] {
        assert!(leak_rules(s.self_check(text)).contains(&"path"), "{text}");
    }
}

fn manifest_with(body: &str, path: &str, server: Option<&str>) -> Manifest {
    Manifest {
        expected_provider: "ollama".into(),
        expected_confidence: "Confirmed".into(),
        synthetic: false,
        recorded_at: "2026-12-05T00:00:00Z".into(),
        entries: vec![Entry {
            method: "GET".into(),
            path: path.into(),
            req_body: None,
            status: 200,
            headers: Headers {
                server: server.map(str::to_owned),
                content_type: None,
                www_authenticate: None,
            },
            body: body.into(),
        }],
    }
}

fn manifest_leaks(manifest: &Manifest) -> Vec<&'static str> {
    let text = serde_json::to_string_pretty(manifest).unwrap();
    leak_rules(scrubber().self_check_manifest(manifest, &text))
}

#[test]
fn manifest_check_fails_closed_for_hosts_ips_and_host_keys() {
    let cases = [
        (
            "hostname",
            manifest_with(r#"{"a":"gpu-box.lan"}"#, "/", None),
        ),
        ("ipv4", manifest_with(r#"{"a":"host_10.1.2.3"}"#, "/", None)),
        ("ipv6", manifest_with(r#"{"a":"addr:fe80::1"}"#, "/", None)),
        ("host-key", manifest_with(r#"{"host":"gpu7"}"#, "/", None)),
        (
            "origin-host",
            manifest_with("{}", "/", Some("BOX.INTERNAL")),
        ),
        ("hostname", manifest_with("{}", "/x", Some("evil.py"))),
        ("ipv4", manifest_with("{}", "/x?a=10.9.8.7", None)),
    ];
    for (rule, manifest) in cases {
        let rules = manifest_leaks(&manifest);
        assert!(rules.contains(&rule), "{rule} not in {rules:?}");
    }
}

#[test]
fn manifest_check_passes_on_scrubbed_output_and_allows_litellm_placeholders() {
    let s = scrubber();
    let (body, _) = run(
        &s,
        r#"{"host":"x","a":"10.1.2.3","litellm_params":{"api_base":"http://gpu:1"},"n":"/home/a/b"}"#,
    );
    let manifest = manifest_with(&body, "/api/tags", Some("llama.cpp"));
    let text = serde_json::to_string_pretty(&manifest).unwrap();
    s.self_check_manifest(&manifest, &text).unwrap();
    assert!(body.contains(LOCAL_PLACEHOLDER));
}

// ---- item 12: redaction diff --------------------------------------------------------------------

#[test]
fn the_diff_shows_scrubbed_text_and_masks_originals() {
    let s = scrubber();
    let before = r#"{"note":"password=CANARYDIFF99","ip":"10.1.2.3","keep":"same"}"#;
    let (after, _) = run(&s, before);
    let diff = redaction_diff(before, &after).join("\n");
    assert!(diff.contains("/note") && diff.contains("/ip"), "{diff}");
    assert!(
        diff.contains("<redacted>") && diff.contains("<ip>"),
        "{diff}"
    );
    assert!(
        !diff.contains("CANARYDIFF99") && !diff.contains("10.1.2.3"),
        "{diff}"
    );
    assert!(
        !diff.contains("keep"),
        "unchanged fields are not listed: {diff}"
    );
    let text = redaction_diff("a\nsk-ABCDEFGH12345\nb", "a\n<redacted>\nb");
    assert_eq!(text, ["- line 2: sk-*************", "+ line 2: <redacted>"]);
}

// ---- scan findings: truncated keys, api-key spelling, fail-closed self_check -------------------

#[test]
fn nested_secret_keys_inside_truncated_fields_are_redacted() {
    let s = scrubber();
    let body = r#"{"parameters":{"inner":{"api_key":"CANARYNEST1","x-api-key":"CANARYNEST2"}},"system":["a",{"password":"CANARYNEST3"}]}"#;
    let (out, report) = run(&s, body);
    assert!(fired(&report, "secret-key"), "{:?}", report.hits());
    assert!(!out.contains("CANARYNEST"), "{out}");
}

#[test]
fn hyphenated_api_key_spellings_are_redacted_everywhere() {
    let s = scrubber();
    expect(
        &s,
        r#"{"x-api-key":"CANARYHY1"}"#,
        "secret-key",
        &["CANARYHY1"],
    );
    expect(
        &s,
        "x-api-key: CANARYHY2",
        "secret-key-in-text",
        &["CANARYHY2"],
    );
    expect(
        &s,
        "/v1?api-key=CANARYHY3&a=1",
        "secret-key-in-text",
        &["CANARYHY3"],
    );
    expect(&s, "/v1?a=1&key=CANARYHY4", "query-secret", &["CANARYHY4"]);
}

#[test]
fn self_check_fails_closed_on_origin_and_unredacted_json_keys() {
    let s = scrubber();
    for text in ["see BOX.INTERNAL:11434", "box.internal"] {
        assert!(
            leak_rules(s.self_check(text)).contains(&"origin-host"),
            "{text}"
        );
    }
    for text in [
        r#"{"x-api-key":"CANARYSC1"}"#,
        r#"{"a":{"Authorization":["CANARYSC2"]}}"#,
        r#"{"client_secret":{"k":"v"}}"#,
    ] {
        assert!(
            leak_rules(s.self_check(text)).contains(&"secret-key"),
            "{text}"
        );
    }
    assert!(
        s.self_check(r#"{"api_key":"<redacted>","max_total_tokens":4096}"#)
            .is_ok()
    );
}
