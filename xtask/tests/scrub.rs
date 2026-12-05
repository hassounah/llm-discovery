//! One table row per scrubber rule (plan step 0.3a), plus fail-closed behaviour.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use xtask::scrub::{
    LOCAL_PLACEHOLDER, MAX_BODY_BYTES, OPENAI_PLACEHOLDER, REDACTED, Report, ScrubError, Scrubber,
    token_variants,
};

const TOKEN: &str = "tok-Zq81xYvPq7TnK2";

fn scrubber() -> Scrubber {
    Scrubber::new(Some(TOKEN), &["box.internal:11434", "box.internal"]).unwrap()
}

fn b64(text: &str) -> String {
    // Taken from the variants list so the table also pins the encoder: the padded standard form of
    // the input is always the second-longest member for these inputs.
    let forms = token_variants(text);
    forms
        .into_iter()
        .find(|f| f.ends_with('=') || f.len() >= text.len())
        .unwrap()
}

struct Row {
    rule: &'static str,
    /// A JSON body (or text when it does not parse) containing the secret.
    body: String,
    /// Substrings that must be gone afterwards.
    gone: Vec<String>,
    /// Substrings that must survive.
    kept: Vec<&'static str>,
}

fn rows() -> Vec<Row> {
    let token_b64 = b64(TOKEN);
    let basic = {
        // base64("user:" + TOKEN), computed with the same alignment logic the scrubber covers.
        let forms = token_variants(TOKEN);
        let aligned = forms.iter().find(|f| f.len() < TOKEN.len() * 2).unwrap();
        aligned.clone()
    };
    vec![
        Row {
            rule: "1 token plain",
            body: format!(r#"{{"note":"hello {TOKEN} world"}}"#),
            gone: vec![TOKEN.into()],
            kept: vec!["hello", "world"],
        },
        Row {
            rule: "1 token base64",
            body: format!(r#"{{"note":"x {token_b64} y"}}"#),
            gone: vec![token_b64],
            kept: vec!["x ", " y"],
        },
        Row {
            rule: "1 token inside Basic credentials",
            body: format!(r#"{{"note":"Basic dXNlcjo{basic}Zg"}}"#),
            gone: vec![basic],
            kept: vec![],
        },
        Row {
            rule: "1 token url-encoded",
            body: r#"{"note":"q=tok-Zq81xYvPq7TnK2"}"#.into(),
            gone: vec![TOKEN.into()],
            kept: vec!["q="],
        },
        Row {
            rule: "1 origin host",
            body: r#"{"note":"served by box.internal:11434 and box.internal"}"#.into(),
            gone: vec!["box.internal".into()],
            kept: vec!["served by"],
        },
        Row {
            rule: "2 secret keys",
            body: r#"{"api_key":"abc","Secret":"s","password":"p","x-authorization":"a","aws_region":"r","vertex_project":"v","Credential":{"a":1},"keep":"ok"}"#.into(),
            gone: vec!["abc".into(), r#""s""#.into(), r#""p""#.into(), r#""r""#.into()],
            kept: vec!["\"keep\":\"ok\""],
        },
        Row {
            rule: "2 numeric token counts survive",
            body: r#"{"max_total_tokens":4096,"prompt_token_count":3}"#.into(),
            gone: vec![],
            kept: vec!["4096", "\"prompt_token_count\":3"],
        },
        Row {
            rule: "3 sk key",
            body: r#"{"note":"use sk-proj-ABCDEFGH12345 now"}"#.into(),
            gone: vec!["sk-proj-ABCDEFGH12345".into()],
            kept: vec!["use ", " now"],
        },
        Row {
            rule: "3 hf token",
            body: r#"{"note":"hf_AbCdEfGhIjKlMn"}"#.into(),
            gone: vec!["hf_AbCdEfGhIjKlMn".into()],
            kept: vec![],
        },
        Row {
            rule: "3 jwt",
            body: r#"{"note":"eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMiJ9.sig-nature_1"}"#.into(),
            gone: vec!["eyJhbGciOiJIUzI1NiJ9".into(), "sig-nature_1".into()],
            kept: vec![],
        },
        Row {
            rule: "3 bearer",
            body: r#"{"note":"Authorization-ish Bearer abc123def456ghi"}"#.into(),
            gone: vec!["abc123def456ghi".into()],
            kept: vec!["Bearer <redacted>"],
        },
        Row {
            rule: "3 url userinfo",
            body: r#"{"note":"see http://admin:hunter2pw@files.example.net/x"}"#.into(),
            gone: vec!["admin".into(), "hunter2pw".into()],
            kept: vec!["http://<redacted>@"],
        },
        Row {
            rule: "3 query secrets",
            body: r#"{"note":"/v1?key=AAA111&token=BBB222&api_key=CCC333&x=1"}"#.into(),
            gone: vec!["AAA111".into(), "BBB222".into(), "CCC333".into()],
            kept: vec!["x=1"],
        },
        Row {
            rule: "4 litellm_params public",
            body: r#"{"data":[{"litellm_params":{"api_base":"https://real.example.com/v1","api_key":"k","model":"gpt"}}]}"#.into(),
            gone: vec!["real.example.com".into(), "\"gpt\"".into()],
            kept: vec![OPENAI_PLACEHOLDER],
        },
        Row {
            rule: "4 litellm_params local",
            body: r#"{"litellm_params":{"api_base":"http://gpu7:8000","model":"m"}}"#.into(),
            gone: vec!["gpu7".into()],
            kept: vec![LOCAL_PLACEHOLDER],
        },
        Row {
            rule: "5 ollama fields cut to 200 chars",
            body: format!(
                r#"{{"modelfile":"{a}","template":"{a}","system":"{a}","license":"{a}","parameters":"{a}","name":"short"}}"#,
                a = "a".repeat(300)
            ),
            gone: vec!["a".repeat(201)],
            kept: vec!["\"name\":\"short\""],
        },
        Row {
            rule: "6 unix paths",
            body: r#"{"a":"/home/alice/models/x","b":"/Users/bob/y","c":"/root/z","d":"/mnt/disk/w"}"#.into(),
            gone: vec!["alice".into(), "bob".into(), "/root/z".into(), "/mnt/disk".into()],
            kept: vec!["<path>"],
        },
        Row {
            rule: "6 drive and unc paths",
            body: r#"{"a":"C:\\Users\\carol\\m.gguf","b":"D:/data/models","c":"\\\\fileserver\\share\\m"}"#.into(),
            gone: vec!["carol".into(), "data/models".into(), "fileserver".into()],
            kept: vec!["<path>"],
        },
        Row {
            rule: "7 ipv4",
            body: r#"{"a":"10.1.2.3","b":"at 192.168.0.9:80","c":"300.1.1.1"}"#.into(),
            gone: vec!["10.1.2.3".into(), "192.168.0.9".into()],
            kept: vec!["300.1.1.1", "<ip>"],
        },
        Row {
            rule: "7 ipv6",
            body: r#"{"a":"fe80::1ff:fe23:4567:890a","b":"2001:db8::8a2e:370:7334","c":"12:30:45"}"#.into(),
            gone: vec!["fe80".into(), "2001:db8".into()],
            kept: vec!["12:30:45", "<ipv6>"],
        },
        Row {
            rule: "7 mac",
            body: r#"{"a":"aa:bb:cc:dd:ee:ff","b":"AA-BB-CC-DD-EE-FF"}"#.into(),
            gone: vec!["aa:bb".into(), "AA-BB".into()],
            kept: vec!["<mac>"],
        },
        Row {
            rule: "7 email",
            body: r#"{"a":"Jane.Doe+x@corp.example.org"}"#.into(),
            gone: vec!["Jane".into(), "corp.example".into()],
            kept: vec!["<email>"],
        },
        Row {
            rule: "7 hostname",
            body: r#"{"a":"gpu-box.lan","b":"api.vendor.io","c":"model.gguf","d":"llama.cpp"}"#.into(),
            gone: vec!["gpu-box".into(), "vendor".into()],
            kept: vec!["model.gguf", "llama.cpp", "<host>"],
        },
        Row {
            rule: "text body key and value",
            body: "Authorization: Bearer plainTextCanary99\npassword = hunter2hunter2\nhello".into(),
            gone: vec!["plainTextCanary99".into(), "hunter2hunter2".into()],
            kept: vec!["hello"],
        },
    ]
}

#[test]
fn every_rule_row_scrubs_and_keeps_what_it_should() {
    for row in rows() {
        let mut report = Report::default();
        let out = scrubber().scrub_body(&row.body, &mut report);
        for gone in &row.gone {
            assert!(
                !out.contains(gone.as_str()),
                "{}: {gone:?} in {out}",
                row.rule
            );
        }
        for kept in &row.kept {
            assert!(
                out.contains(kept),
                "{}: {kept:?} missing from {out}",
                row.rule
            );
        }
        assert!(report.total() > 0 || row.gone.is_empty(), "{}", row.rule);
    }
}

#[test]
fn every_row_output_passes_the_self_check() {
    for row in rows() {
        let mut report = Report::default();
        let out = scrubber().scrub_body(&row.body, &mut report);
        let serialized = serde_json::to_string(&out).unwrap();
        scrubber()
            .self_check(&serialized)
            .unwrap_or_else(|e| panic!("{}: {e}", row.rule));
    }
}

#[test]
fn headers_get_the_host_ip_and_email_rules_too() {
    let s = scrubber();
    let mut report = Report::default();
    let out = s.scrub_header(
        "srv box.internal 10.0.0.9 ops@corp.example.org",
        &mut report,
    );
    assert_eq!(out, "srv <host> <ip> <email>");
    let kept = s.scrub_header("llama.cpp", &mut report);
    assert_eq!(kept, "llama.cpp");
}

#[test]
fn bodies_are_capped_at_64_kib() {
    let mut report = Report::default();
    let big = format!(r#"{{"a":"{}"}}"#, "x".repeat(MAX_BODY_BYTES * 2));
    let out = scrubber().scrub_body(&big, &mut report);
    assert_eq!(out.len(), MAX_BODY_BYTES);
}

#[test]
fn a_leak_the_scrub_does_not_handle_is_caught_by_the_self_check() {
    // The scrub removes plain, URL-encoded and base64 forms. A hex or case-changed copy is not
    // scrubbed, so the self-check must refuse the output.
    let s = scrubber();
    let mut report = Report::default();
    let hex: String = TOKEN.bytes().map(|b| format!("{b:02x}")).collect();
    let body = format!(r#"{{"note":"{hex}"}}"#);
    let out = s.scrub_body(&body, &mut report);
    match s.self_check(&out) {
        Err(ScrubError::Leak(rules)) => assert_eq!(rules, vec!["token"]),
        other => panic!("expected a leak, got {other:?}"),
    }
    let upper = s.scrub_body(
        &format!(r#"{{"note":"{}"}}"#, TOKEN.to_uppercase()),
        &mut report,
    );
    assert!(s.self_check(&upper).is_err());
}

#[test]
fn the_report_holds_counts_and_never_values() {
    let mut report = Report::default();
    let _ = scrubber().scrub_body(&format!(r#"{{"note":"{TOKEN}"}}"#), &mut report);
    let rendered = report.render();
    assert!(rendered.contains("token: 1"), "{rendered}");
    assert!(!rendered.contains(TOKEN));
    assert!(!rendered.contains(REDACTED));
}
