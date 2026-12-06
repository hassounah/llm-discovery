//! The three-valued evaluator and the value coercion table (TRD 3.3.5, 3.6.4).
//!
//! An [`Outcome`] follows Kleene logic extended with `Blocked` (401 or 403) and `Unknown` (the
//! request could not be judged). A transport error is never a `Miss`, so negation cannot turn a
//! network failure into a match.

use std::net::IpAddr;

use serde_json::{Number, Value};
use url::{Host, Url};

use super::dsl::{Check, Expect, FieldMap, Transform};
use crate::http::transport::{Fetched, ParsedBody};
use crate::sanitize::sanitize_display;
use crate::target::scope::is_in_scope;

/// The largest integer a JSON number can carry exactly (2^53).
const MAX_SAFE_INT: u64 = 1 << 53;
/// The longest numeric string accepted as a number.
const MAX_NUMERIC_STRING: usize = 16;
/// Context lengths outside `1..=MAX_CONTEXT` are treated as absent.
const MAX_CONTEXT: u64 = 16_777_216;
/// Sizes above 2^50 bytes are treated as absent.
const MAX_SIZE_BYTES: u64 = 1 << 50;

/// The result of evaluating a check, a rule or a provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Outcome {
    /// A response arrived and the expectation held.
    Match,
    /// A response arrived and the expectation did not hold.
    Miss,
    /// The server answered 401 or 403.
    Blocked,
    /// No judgement was possible: transport error, timeout, budget or deadline.
    Unknown,
}

impl Outcome {
    /// Conjunction (a rule's checks): `Miss` if any is `Miss`, else `Unknown` if any is `Unknown`,
    /// else `Blocked` if any is `Blocked`, else `Match`. An empty list is `Match`.
    pub(crate) fn all_of(items: impl IntoIterator<Item = Outcome>) -> Outcome {
        let (mut unknown, mut blocked) = (false, false);
        for item in items {
            match item {
                Outcome::Miss => return Outcome::Miss,
                Outcome::Unknown => unknown = true,
                Outcome::Blocked => blocked = true,
                Outcome::Match => {}
            }
        }
        if unknown {
            Outcome::Unknown
        } else if blocked {
            Outcome::Blocked
        } else {
            Outcome::Match
        }
    }

    /// Disjunction (a provider's rules): `Match` if any is `Match`, else `Blocked` if any is
    /// `Blocked`, else `Unknown` if any is `Unknown`, else `Miss`. An empty list is `Miss`.
    pub(crate) fn any_of(items: impl IntoIterator<Item = Outcome>) -> Outcome {
        let (mut unknown, mut blocked) = (false, false);
        for item in items {
            match item {
                Outcome::Match => return Outcome::Match,
                Outcome::Blocked => blocked = true,
                Outcome::Unknown => unknown = true,
                Outcome::Miss => {}
            }
        }
        if blocked {
            Outcome::Blocked
        } else if unknown {
            Outcome::Unknown
        } else {
            Outcome::Miss
        }
    }

    /// Negation: `Match` and `Miss` swap; `Blocked` and `Unknown` stay.
    pub(crate) fn not(self) -> Outcome {
        match self {
            Outcome::Match => Outcome::Miss,
            Outcome::Miss => Outcome::Match,
            other => other,
        }
    }
}

/// Evaluates a check against its response. 401 and 403 are `Blocked` before the expectation runs.
pub(crate) fn evaluate_check(check: &Check, response: &Fetched) -> Outcome {
    evaluate_response(&check.expect, response)
}

/// Evaluates an expectation against a response: `Blocked` for 401 and 403, otherwise `Match` or
/// `Miss`.
pub(crate) fn evaluate_response(expect: &Expect, response: &Fetched) -> Outcome {
    if matches!(response.status, 401 | 403) {
        return Outcome::Blocked;
    }
    let json = match response.body.as_ref() {
        ParsedBody::Json(value) => Some(value),
        ParsedBody::Empty | ParsedBody::Text(_) => None,
    };
    if holds(expect, response, json) {
        Outcome::Match
    } else {
        Outcome::Miss
    }
}

fn pointer<'a>(doc: Option<&'a Value>, pointer: &str) -> Option<&'a Value> {
    doc.and_then(|d| d.pointer(pointer))
}

fn holds(expect: &Expect, response: &Fetched, json: Option<&Value>) -> bool {
    match expect {
        Expect::Status(code) => response.status == *code,
        Expect::Success => (200..300).contains(&response.status),
        Expect::BodyEquals(text) => match response.body.as_ref() {
            ParsedBody::Empty => text.is_empty(),
            ParsedBody::Text(body) => body == text,
            // A JSON body is compared as the text it was parsed from only when that text is a
            // JSON string literal of the expected text; the fingerprints never need more.
            ParsedBody::Json(value) => value.as_str() == Some(text.as_str()),
        },
        Expect::HeaderEquals { name, value } => response
            .headers
            .iter()
            .any(|(n, v)| n.eq_ignore_ascii_case(name) && v == value),
        Expect::JsonExists(p) => pointer(json, p).is_some_and(|v| !v.is_null()),
        Expect::JsonIsString(p) => pointer(json, p).is_some_and(Value::is_string),
        Expect::JsonIsBool(p) => pointer(json, p).is_some_and(Value::is_boolean),
        Expect::JsonEquals { pointer: p, value } => pointer(json, p) == Some(value),
        Expect::JsonKeysExactly(keys) => json
            .and_then(Value::as_object)
            .is_some_and(|map| map.len() == keys.len() && keys.iter().all(|k| map.contains_key(k))),
        Expect::JsonArrayAny { pointer: p, each } => array_at(json, p)
            .is_some_and(|items| items.iter().any(|e| holds(each, response, Some(e)))),
        Expect::JsonArrayAll { pointer: p, each } => array_at(json, p).is_some_and(|items| {
            !items.is_empty() && items.iter().all(|e| holds(each, response, Some(e)))
        }),
        Expect::AllOf(all) => all.iter().all(|e| holds(e, response, json)),
        Expect::AnyOf(any) => any.iter().any(|e| holds(e, response, json)),
        Expect::Not(inner) => !holds(inner, response, json),
    }
}

fn array_at<'a>(json: Option<&'a Value>, p: &str) -> Option<&'a Vec<Value>> {
    pointer(json, p).and_then(Value::as_array)
}

// ---- coercion --------------------------------------------------------------------------------

/// A JSON number as a non-negative integer no larger than 2^53: integers as is, floats with a zero
/// fraction truncated. Everything else is `None`.
fn number_as_u64(n: &Number) -> Option<u64> {
    if let Some(v) = n.as_u64() {
        return (v <= MAX_SAFE_INT).then_some(v);
    }
    if n.as_i64().is_some() {
        return None;
    }
    let f = n.as_f64()?;
    if f.is_finite() && f >= 0.0 && f.fract() == 0.0 && f <= 9_007_199_254_740_992.0 {
        // Exact: the value is an integer in [0, 2^53].
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        return Some(f as u64);
    }
    None
}

/// Coerces a value to `u64` per the table: a non-negative integer or integral float up to 2^53, or
/// a string of at most 16 ASCII digits that parses to a value up to 2^53.
pub(crate) fn coerce_u64(value: &Value) -> Option<u64> {
    match value {
        Value::Number(n) => number_as_u64(n),
        Value::String(s) => {
            let digits = !s.is_empty()
                && s.len() <= MAX_NUMERIC_STRING
                && s.bytes().all(|b| b.is_ascii_digit());
            let parsed = digits.then(|| s.parse::<u64>().ok()).flatten()?;
            (parsed <= MAX_SAFE_INT).then_some(parsed)
        }
        _ => None,
    }
}

/// Coerces a value to a string per the table: numbers become decimal strings (an integral float
/// has no `.0`), strings are sanitised and capped, everything else is `None`.
pub(crate) fn coerce_string(value: &Value) -> Option<String> {
    match value {
        Value::Number(n) => Some(number_as_u64(n).map_or_else(|| n.to_string(), |v| v.to_string())),
        Value::String(s) => Some(sanitize_display(s).into_owned()),
        _ => None,
    }
}

/// The key a `StateMap` looks up: strings and numbers as in [`coerce_string`], and booleans as
/// `"true"` or `"false"`, so `is_sleeping` and "has loaded instances" fit the same shape.
pub(crate) fn coerce_state_key(value: &Value) -> Option<String> {
    match value {
        Value::Bool(b) => Some(b.to_string()),
        other => coerce_string(other),
    }
}

/// Hostnames that always mean this machine or its container host.
const LOCAL_NAMES: [&str; 2] = ["localhost", "host.docker.internal"];

/// Whether an upstream base URL points at a remote service: `Some(false)` for loopback, private
/// and link-local addresses and local names, `Some(true)` for a public address or any other host
/// name, and `None` when the text is not an `http(s)` URL with a host.
///
/// The URL is read for this one decision. Callers keep only the answer, never the text.
pub(crate) fn classify_remote(value: &Value) -> Option<bool> {
    let text = value.as_str()?;
    let url = Url::parse(text.trim()).ok()?;
    if !matches!(url.scheme(), "http" | "https") {
        return None;
    }
    match url.host()? {
        Host::Ipv4(ip) => Some(!is_in_scope(IpAddr::V4(ip), false)),
        Host::Ipv6(ip) => Some(!is_in_scope(IpAddr::V6(ip), false)),
        Host::Domain(name) => {
            let name = name.trim_end_matches('.').to_ascii_lowercase();
            let local = LOCAL_NAMES.contains(&name.as_str())
                || name.ends_with(".localhost")
                || name.ends_with(".local");
            Some(!local)
        }
    }
}

/// A context length: coerced, then kept only inside `1..=16_777_216`.
pub(crate) fn coerce_context_length(value: &Value) -> Option<u64> {
    coerce_u64(value).filter(|v| (1..=MAX_CONTEXT).contains(v))
}

/// A size in bytes: coerced, then kept only up to 2^50.
pub(crate) fn coerce_size_bytes(value: &Value) -> Option<u64> {
    coerce_u64(value).filter(|v| *v <= MAX_SIZE_BYTES)
}

/// Applies a transform. `None` means "no value".
fn transform(value: &Value, t: &Transform) -> Option<Value> {
    match t {
        Transform::ToString => coerce_string(value).map(Value::String),
        Transform::Billions => billions(value).map(Value::String),
        Transform::NonEmpty => Some(Value::Bool(non_empty(value))),
        Transform::KeySuffix(suffix) => {
            let map = value.as_object()?;
            map.iter()
                .filter(|(k, _)| k.ends_with(suffix.as_str()))
                .min_by(|a, b| a.0.cmp(b.0))
                .map(|(_, v)| v.clone())
        }
    }
}

fn non_empty(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// `7` gives `"7B"`, `"1_8"` and `1.8` give `"1.8B"`. Anything that is not a short plain decimal
/// is `None`.
fn billions(value: &Value) -> Option<String> {
    let text = match value {
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.replace('_', "."),
        _ => return None,
    };
    let (whole, frac) = match text.split_once('.') {
        Some((w, f)) => (w, Some(f)),
        None => (text.as_str(), None),
    };
    let plain = |part: &str, max: usize| {
        !part.is_empty() && part.len() <= max && part.bytes().all(|b| b.is_ascii_digit())
    };
    if !plain(whole, 6) || frac.is_some_and(|f| !plain(f, 3)) {
        return None;
    }
    Some(match frac {
        Some(f) if f.bytes().all(|b| b == b'0') => format!("{whole}B"),
        Some(f) => format!("{whole}.{f}B"),
        None => format!("{whole}B"),
    })
}

impl FieldMap {
    /// Reads the field from `doc` and applies its transform. A missing pointer, a null or a failed
    /// transform gives `None`.
    pub(crate) fn extract(&self, doc: &Value) -> Option<Value> {
        let value = doc.pointer(&self.pointer)?;
        match &self.transform {
            None => (!value.is_null()).then(|| value.clone()),
            Some(t) => transform(value, t),
        }
    }

    /// The field as a sanitised string.
    pub(crate) fn extract_string(&self, doc: &Value) -> Option<String> {
        self.extract(doc).as_ref().and_then(coerce_string)
    }

    /// The field as an unsigned integer.
    pub(crate) fn extract_u64(&self, doc: &Value) -> Option<u64> {
        self.extract(doc).as_ref().and_then(coerce_u64)
    }

    /// The field as a context length.
    pub(crate) fn extract_context_length(&self, doc: &Value) -> Option<u64> {
        self.extract(doc).as_ref().and_then(coerce_context_length)
    }

    /// The field as a size in bytes.
    pub(crate) fn extract_size_bytes(&self, doc: &Value) -> Option<u64> {
        self.extract(doc).as_ref().and_then(coerce_size_bytes)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use serde_json::json;

    use super::*;
    use crate::model::TlsStatus;
    use crate::provider::dsl::{Check, Expect};

    const ALL: [Outcome; 4] = [
        Outcome::Match,
        Outcome::Miss,
        Outcome::Blocked,
        Outcome::Unknown,
    ];

    fn fetched(status: u16, body: ParsedBody) -> Fetched {
        Fetched {
            status,
            headers: vec![("server".into(), "llama.cpp".into())],
            body: Arc::new(body),
            charge: None,
            tls: TlsStatus::None,
        }
    }

    fn json_resp(value: Value) -> Fetched {
        fetched(200, ParsedBody::Json(value))
    }

    #[test]
    fn all_of_truth_table_is_exhaustive() {
        use Outcome::{Blocked, Match, Miss, Unknown};
        for a in ALL {
            for b in ALL {
                let expected = if a == Miss || b == Miss {
                    Miss
                } else if a == Unknown || b == Unknown {
                    Unknown
                } else if a == Blocked || b == Blocked {
                    Blocked
                } else {
                    Match
                };
                assert_eq!(Outcome::all_of([a, b]), expected, "{a:?} and {b:?}");
                assert_eq!(Outcome::all_of([b, a]), expected, "commutative");
            }
        }
        assert_eq!(Outcome::all_of([]), Match);
    }

    #[test]
    fn any_of_truth_table_is_exhaustive() {
        use Outcome::{Blocked, Match, Miss, Unknown};
        for a in ALL {
            for b in ALL {
                let expected = if a == Match || b == Match {
                    Match
                } else if a == Blocked || b == Blocked {
                    Blocked
                } else if a == Unknown || b == Unknown {
                    Unknown
                } else {
                    Miss
                };
                assert_eq!(Outcome::any_of([a, b]), expected, "{a:?} or {b:?}");
                assert_eq!(Outcome::any_of([b, a]), expected, "commutative");
            }
        }
        assert_eq!(Outcome::any_of([]), Miss);
    }

    #[test]
    fn not_table_never_turns_an_error_into_a_miss() {
        assert_eq!(Outcome::Match.not(), Outcome::Miss);
        assert_eq!(Outcome::Miss.not(), Outcome::Match);
        assert_eq!(Outcome::Blocked.not(), Outcome::Blocked);
        assert_eq!(Outcome::Unknown.not(), Outcome::Unknown);
    }

    #[test]
    fn blocked_statuses_win_over_any_expectation() {
        let check = Check::get("/x", Expect::negate(Expect::Success));
        for status in [401, 403] {
            let r = fetched(status, ParsedBody::Empty);
            assert_eq!(evaluate_check(&check, &r), Outcome::Blocked);
        }
        let ok = fetched(404, ParsedBody::Empty);
        assert_eq!(evaluate_check(&check, &ok), Outcome::Match);
        let status = Check::get("/x", Expect::Status(401));
        assert_eq!(
            evaluate_check(&status, &fetched(401, ParsedBody::Empty)),
            Outcome::Blocked
        );
    }

    #[test]
    fn status_and_success() {
        let r = fetched(204, ParsedBody::Empty);
        assert_eq!(evaluate_response(&Expect::Status(204), &r), Outcome::Match);
        assert_eq!(evaluate_response(&Expect::Status(200), &r), Outcome::Miss);
        assert_eq!(evaluate_response(&Expect::Success, &r), Outcome::Match);
        let e = fetched(500, ParsedBody::Empty);
        assert_eq!(evaluate_response(&Expect::Success, &e), Outcome::Miss);
    }

    #[test]
    fn body_and_header_expectations() {
        let text = fetched(200, ParsedBody::Text("Ollama is running".into()));
        let yes = Expect::BodyEquals("Ollama is running".into());
        assert_eq!(evaluate_response(&yes, &text), Outcome::Match);
        assert_eq!(
            evaluate_response(&Expect::BodyEquals("ollama is running".into()), &text),
            Outcome::Miss
        );
        let empty = fetched(200, ParsedBody::Empty);
        assert_eq!(
            evaluate_response(&Expect::BodyEquals(String::new()), &empty),
            Outcome::Match
        );
        assert_eq!(evaluate_response(&yes, &empty), Outcome::Miss);
        let h = Expect::header_equals("Server", "llama.cpp");
        assert_eq!(evaluate_response(&h, &text), Outcome::Match);
        let wrong = Expect::header_equals("server", "LLAMA.CPP");
        assert_eq!(evaluate_response(&wrong, &text), Outcome::Miss);
        let missing = Expect::header_equals("x-none", "llama.cpp");
        assert_eq!(evaluate_response(&missing, &text), Outcome::Miss);
    }

    #[test]
    fn json_expectations_miss_on_non_json_and_wrong_types() {
        let text = fetched(200, ParsedBody::Text("{\"a\":1}".into()));
        for e in [
            Expect::JsonExists("/a".into()),
            Expect::JsonIsString("/a".into()),
            Expect::JsonIsBool("/a".into()),
            Expect::json_equals("/a", json!(1)),
            Expect::JsonKeysExactly(vec!["a".into()]),
        ] {
            assert_eq!(evaluate_response(&e, &text), Outcome::Miss, "{e:?}");
        }
        let doc = json_resp(json!({"s": "x", "b": true, "n": null, "k": 1}));
        let m = |e: Expect| evaluate_response(&e, &doc);
        assert_eq!(m(Expect::JsonIsString("/s".into())), Outcome::Match);
        assert_eq!(m(Expect::JsonIsString("/k".into())), Outcome::Miss);
        assert_eq!(m(Expect::JsonIsBool("/b".into())), Outcome::Match);
        assert_eq!(m(Expect::JsonIsBool("/s".into())), Outcome::Miss);
        assert_eq!(m(Expect::JsonExists("/s".into())), Outcome::Match);
        assert_eq!(m(Expect::JsonExists("/n".into())), Outcome::Miss);
        assert_eq!(m(Expect::JsonExists("/missing".into())), Outcome::Miss);
    }

    #[test]
    fn json_equals_is_strict() {
        let doc = json_resp(json!({"i": 1, "f": 1.0, "s": "1", "root": "I'm alive!"}));
        let eq = |p: &str, v: Value| evaluate_response(&Expect::json_equals(p, v), &doc);
        assert_eq!(eq("/i", json!(1)), Outcome::Match);
        assert_eq!(eq("/i", json!("1")), Outcome::Miss);
        assert_eq!(eq("/i", json!(1.0)), Outcome::Miss);
        assert_eq!(eq("/f", json!(1)), Outcome::Miss);
        assert_eq!(eq("/s", json!(1)), Outcome::Miss);
        let whole = json_resp(json!("I'm alive!"));
        let e = Expect::json_equals("", json!("I'm alive!"));
        assert_eq!(evaluate_response(&e, &whole), Outcome::Match);
    }

    #[test]
    fn keys_exactly_requires_the_same_key_set() {
        let doc = json_resp(json!({"version": "1"}));
        let keys = |k: &[&str]| {
            let e = Expect::JsonKeysExactly(k.iter().map(|s| (*s).to_owned()).collect());
            evaluate_response(&e, &doc)
        };
        assert_eq!(keys(&["version"]), Outcome::Match);
        assert_eq!(keys(&["version", "extra"]), Outcome::Miss);
        assert_eq!(keys(&[]), Outcome::Miss);
        let two = json_resp(json!({"version": "1", "x": 2}));
        let e = Expect::JsonKeysExactly(vec!["version".into()]);
        assert_eq!(evaluate_response(&e, &two), Outcome::Miss);
    }

    #[test]
    fn array_any_and_all_with_empty_and_wrong_shapes() {
        let each = Expect::json_equals("/owned_by", json!("vllm"));
        let doc = json_resp(json!({"data": [{"owned_by": "x"}, {"owned_by": "vllm"}]}));
        assert_eq!(
            evaluate_response(&Expect::array_any("/data", each.clone()), &doc),
            Outcome::Match
        );
        assert_eq!(
            evaluate_response(&Expect::array_all("/data", each.clone()), &doc),
            Outcome::Miss
        );
        for body in [json!({"data": []}), json!({"data": "x"}), json!({})] {
            let r = json_resp(body);
            assert_eq!(
                evaluate_response(&Expect::array_any("/data", each.clone()), &r),
                Outcome::Miss
            );
            assert_eq!(
                evaluate_response(&Expect::array_all("/data", each.clone()), &r),
                Outcome::Miss,
                "an empty array is a miss"
            );
        }
        let ids = Expect::array_all("/data", Expect::JsonIsString("/id".into()));
        let good = json_resp(json!({"data": [{"id": "a"}, {"id": "b"}]}));
        assert_eq!(evaluate_response(&ids, &good), Outcome::Match);
        let bad = json_resp(json!({"data": [{"id": "a"}, {"id": 2}]}));
        assert_eq!(evaluate_response(&ids, &bad), Outcome::Miss);
    }

    #[test]
    fn boolean_combinators_inside_one_response() {
        let doc = json_resp(json!({"a": "x"}));
        let yes = Expect::JsonIsString("/a".into());
        let no = Expect::JsonIsBool("/a".into());
        let run = |e: Expect| evaluate_response(&e, &doc);
        assert_eq!(
            run(Expect::AllOf(vec![yes.clone(), no.clone()])),
            Outcome::Miss
        );
        assert_eq!(
            run(Expect::AnyOf(vec![yes.clone(), no.clone()])),
            Outcome::Match
        );
        assert_eq!(run(Expect::negate(no)), Outcome::Match);
        assert_eq!(run(Expect::negate(yes)), Outcome::Miss);
    }

    #[test]
    fn u64_coercion_table() {
        let cases: [(Value, Option<u64>); 17] = [
            (json!(8192), Some(8192)),
            (json!(0), Some(0)),
            (json!(9_007_199_254_740_992_u64), Some(1 << 53)),
            (json!(9_007_199_254_740_993_u64), None),
            (json!(8192.0), Some(8192)),
            (json!(8192.5), None),
            (json!(-1), None),
            (json!(-1.0), None),
            (json!(1e308), None),
            (json!("8192"), Some(8192)),
            (json!("0008192"), Some(8192)),
            (json!("NaN"), None),
            (json!("1_8"), None),
            (json!("-1"), None),
            (json!("12345678901234567"), None),
            (json!("9999999999999999"), None),
            (json!(true), None),
        ];
        for (value, expected) in cases {
            assert_eq!(coerce_u64(&value), expected, "{value}");
        }
        for v in [json!(null), json!([1]), json!({"a": 1}), json!("")] {
            assert_eq!(coerce_u64(&v), None, "{v}");
        }
    }

    #[test]
    fn string_coercion_table() {
        assert_eq!(coerce_string(&json!(8192)).as_deref(), Some("8192"));
        assert_eq!(coerce_string(&json!(8192.0)).as_deref(), Some("8192"));
        assert_eq!(coerce_string(&json!(8192.5)).as_deref(), Some("8192.5"));
        assert_eq!(coerce_string(&json!(-3)).as_deref(), Some("-3"));
        assert_eq!(coerce_string(&json!(1e308)).as_deref(), Some("1e+308"));
        assert_eq!(coerce_string(&json!("as is")).as_deref(), Some("as is"));
        for v in [json!(true), json!(null), json!([]), json!({})] {
            assert_eq!(coerce_string(&v), None, "{v}");
        }
        let long = json!("a".repeat(5000));
        assert!(coerce_string(&long).is_some_and(|s| s.len() <= 1024));
        let hidden = json!("a\u{202e}b\u{0007}c");
        assert_eq!(coerce_string(&hidden).as_deref(), Some("abc"));
    }

    #[test]
    fn plausibility_bounds() {
        assert_eq!(coerce_context_length(&json!(0)), None);
        assert_eq!(coerce_context_length(&json!(1)), Some(1));
        assert_eq!(coerce_context_length(&json!(16_777_216)), Some(16_777_216));
        assert_eq!(coerce_context_length(&json!(16_777_217)), None);
        assert_eq!(coerce_context_length(&json!("131072")), Some(131_072));
        assert_eq!(coerce_size_bytes(&json!(1_u64 << 50)), Some(1 << 50));
        assert_eq!(coerce_size_bytes(&json!((1_u64 << 50) + 1)), None);
        assert_eq!(coerce_size_bytes(&json!(0)), Some(0));
    }

    #[test]
    fn billions_transform() {
        let b = |v: Value| {
            FieldMap::ptr("/x")
                .transform(Transform::Billions)
                .extract(&json!({"x": v}))
        };
        assert_eq!(b(json!(7)), Some(json!("7B")));
        assert_eq!(b(json!(7.0)), Some(json!("7B")));
        assert_eq!(b(json!(1.8)), Some(json!("1.8B")));
        assert_eq!(b(json!("1_8")), Some(json!("1.8B")));
        assert_eq!(b(json!("70")), Some(json!("70B")));
        assert_eq!(b(json!("0_5")), Some(json!("0.5B")));
        for bad in [
            json!("x"),
            json!("1_2_3"),
            json!(""),
            json!(-1),
            json!(true),
            json!("1_2345"),
            json!("1234567"),
        ] {
            assert_eq!(b(bad.clone()), None, "{bad}");
        }
    }

    #[test]
    fn to_string_non_empty_and_key_suffix_transforms() {
        let doc = json!({
            "n": 4096, "e": [], "f": [1], "s": "", "z": 0,
            "info": {"llama.context_length": 8192, "general.name": "x", "a.context_length": 1}
        });
        let ts = FieldMap::ptr("/n").transform(Transform::ToString);
        assert_eq!(ts.extract(&doc), Some(json!("4096")));
        let ne = |p: &str| {
            FieldMap::ptr(p)
                .transform(Transform::NonEmpty)
                .extract(&doc)
        };
        assert_eq!(ne("/f"), Some(json!(true)));
        assert_eq!(ne("/e"), Some(json!(false)));
        assert_eq!(ne("/s"), Some(json!(false)));
        assert_eq!(ne("/z"), Some(json!(false)));
        assert_eq!(ne("/missing"), None);
        let ks = FieldMap::ptr("/info").transform(Transform::KeySuffix(".context_length".into()));
        // Sorted order picks "a.context_length", deterministically.
        assert_eq!(ks.extract(&doc), Some(json!(1)));
        let none = FieldMap::ptr("/info").transform(Transform::KeySuffix(".nothing".into()));
        assert_eq!(none.extract(&doc), None);
        assert_eq!(ks.extract(&json!({"info": 3})), None);
    }

    #[test]
    fn typed_extractors_apply_the_bounds() {
        let doc = json!({"ctx": "131072", "huge": 1e308, "size": 5, "name": "m"});
        assert_eq!(
            FieldMap::ptr("/ctx").extract_context_length(&doc),
            Some(131_072)
        );
        assert_eq!(FieldMap::ptr("/huge").extract_context_length(&doc), None);
        assert_eq!(FieldMap::ptr("/size").extract_size_bytes(&doc), Some(5));
        assert_eq!(FieldMap::ptr("/size").extract_u64(&doc), Some(5));
        assert_eq!(
            FieldMap::ptr("/name").extract_string(&doc).as_deref(),
            Some("m")
        );
        assert_eq!(FieldMap::ptr("/nope").extract_string(&doc), None);
    }
}
