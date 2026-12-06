use serde_json::json;

use super::*;

const NOW: u64 = 1_800_000_000;
const DAY: u64 = 24 * 60 * 60;

fn hint(s: &str) -> Hint {
    s.parse().unwrap()
}

fn entry(origin: &str, age_days: u64) -> CacheEntry {
    CacheEntry {
        hint: hint(origin),
        last_seen_unix: NOW - age_days * DAY,
        model_ids: vec!["llama3:8b".to_owned()],
    }
}

fn open(dir: &tempfile::TempDir) -> Cache {
    Cache::open(&dir.path().join("cache")).unwrap()
}

/// Writes `value` as the cache file of `cache`.
fn put(cache: &Cache, value: &serde_json::Value) {
    fs::write(cache.path(), serde_json::to_vec(value).unwrap()).unwrap();
    #[cfg(unix)]
    fs::set_permissions(cache.path(), fs::Permissions::from_mode(0o600)).unwrap();
}

fn file(entries: Vec<serde_json::Value>) -> serde_json::Value {
    json!({"version": 1, "entries": entries})
}

fn raw(origin: &str, last_seen: u64) -> serde_json::Value {
    json!({"origin": origin, "last_seen": last_seen, "model_ids": ["m"]})
}

// ---- round trip ------------------------------------------------------------------------------

#[test]
fn what_is_saved_is_loaded_back() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(&dir);
    let mut with_provider = entry("http://10.0.0.5:11434", 1);
    with_provider.hint = with_provider.hint.with_provider(ProviderId::OLLAMA);
    with_provider.model_ids = vec!["a".to_owned(), "b".to_owned()];
    let entries = vec![with_provider, entry("https://10.0.0.6:8443", 3)];
    cache.save(&entries).unwrap();
    let loaded = cache.load(NOW);
    assert_eq!(loaded.notice, None);
    assert_eq!(loaded.entries, entries);
}

#[test]
fn a_missing_file_is_an_empty_cache_without_a_notice() {
    let dir = tempfile::tempdir().unwrap();
    assert_eq!(open(&dir).load(NOW), Loaded::default());
}

#[test]
fn a_second_save_replaces_the_first() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(&dir);
    cache.save(&[entry("http://10.0.0.5:1", 0)]).unwrap();
    cache.save(&[entry("http://10.0.0.6:2", 0)]).unwrap();
    let loaded = cache.load(NOW);
    assert_eq!(loaded.entries, [entry("http://10.0.0.6:2", 0)]);
    // No temporary file is left behind.
    let names: Vec<_> = fs::read_dir(cache.dir())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names, [FILE]);
}

#[test]
fn the_file_holds_only_origins_providers_times_and_model_ids() {
    // The cache never contains a credential: there is no field for one.
    let dir = tempfile::tempdir().unwrap();
    let cache = open(&dir);
    let mut e = entry("http://10.0.0.5:11434", 0);
    e.hint = e.hint.with_provider(ProviderId::OLLAMA);
    cache.save(&[e]).unwrap();
    let text = fs::read_to_string(cache.path()).unwrap();
    let value: serde_json::Value = serde_json::from_str(&text).unwrap();
    let mut keys: Vec<&str> = value
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    assert_eq!(keys, ["entries", "version"]);
    let mut entry_keys: Vec<&str> = value["entries"][0]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    entry_keys.sort_unstable();
    assert_eq!(entry_keys, ["last_seen", "model_ids", "origin", "provider"]);
}

// ---- modes and links (unix) ------------------------------------------------------------------

#[cfg(unix)]
#[test]
fn the_directory_is_0700_and_the_file_is_0600() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(&dir);
    cache.save(&[entry("http://10.0.0.5:1", 0)]).unwrap();
    let mode = |p: &Path| fs::metadata(p).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode(cache.dir()), 0o700);
    assert_eq!(mode(&cache.path()), 0o600);
}

#[cfg(unix)]
#[test]
fn an_existing_0755_directory_is_tightened() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cache");
    fs::create_dir(&path).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
    let cache = Cache::open(&path).unwrap();
    assert_eq!(
        fs::metadata(cache.dir()).unwrap().permissions().mode() & 0o777,
        0o700
    );
}

#[cfg(unix)]
#[test]
fn a_symlinked_directory_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let real = dir.path().join("real");
    fs::create_dir(&real).unwrap();
    let link = dir.path().join("link");
    std::os::unix::fs::symlink(&real, &link).unwrap();
    let err = Cache::open(&link).unwrap_err();
    assert!(matches!(err, Notice::UnsafeDirectory(_)), "{err:?}");
    // Nothing was changed through the link.
    assert_ne!(
        fs::metadata(&real).unwrap().permissions().mode() & 0o777,
        0o700
    );
}

#[cfg(unix)]
#[test]
fn a_path_that_is_a_file_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cache");
    fs::write(&path, b"x").unwrap();
    assert!(matches!(
        Cache::open(&path).unwrap_err(),
        Notice::UnsafeDirectory(_)
    ));
}

#[cfg(unix)]
#[test]
fn a_symlinked_cache_file_is_not_followed() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(&dir);
    let target = dir.path().join("elsewhere.json");
    fs::write(
        &target,
        serde_json::to_vec(&file(vec![raw("http://10.0.0.9:1", NOW)])).unwrap(),
    )
    .unwrap();
    fs::set_permissions(&target, fs::Permissions::from_mode(0o600)).unwrap();
    std::os::unix::fs::symlink(&target, cache.path()).unwrap();
    let loaded = cache.load(NOW);
    assert!(loaded.entries.is_empty(), "the link target was read");
    assert!(matches!(loaded.notice, Some(Notice::UnsafeFile(_))));
}

#[cfg(unix)]
#[test]
fn saving_over_a_symlink_replaces_the_link_and_leaves_its_target_alone() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(&dir);
    let target = dir.path().join("precious");
    fs::write(&target, b"do not touch").unwrap();
    std::os::unix::fs::symlink(&target, cache.path()).unwrap();
    cache.save(&[entry("http://10.0.0.5:1", 0)]).unwrap();
    assert_eq!(fs::read(&target).unwrap(), b"do not touch");
    assert!(
        !fs::symlink_metadata(cache.path())
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert_eq!(cache.load(NOW).entries.len(), 1);
}

#[cfg(unix)]
#[test]
fn a_file_others_can_write_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(&dir);
    put(&cache, &file(vec![raw("http://10.0.0.5:1", NOW)]));
    fs::set_permissions(cache.path(), fs::Permissions::from_mode(0o666)).unwrap();
    let loaded = cache.load(NOW);
    assert!(loaded.entries.is_empty());
    assert!(matches!(loaded.notice, Some(Notice::UnsafeFile(_))));
}

#[cfg(unix)]
#[test]
fn a_directory_in_place_of_the_file_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(&dir);
    fs::create_dir(cache.path()).unwrap();
    let loaded = cache.load(NOW);
    assert!(matches!(loaded.notice, Some(Notice::UnsafeFile(_))));
}

// ---- size and format -------------------------------------------------------------------------

#[test]
fn a_file_over_one_mebibyte_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(&dir);
    let pad = "x".repeat(usize::try_from(MAX_BYTES).unwrap());
    put(
        &cache,
        &file(vec![
            json!({"origin": "http://10.0.0.5:1", "last_seen": NOW, "model_ids": [pad]}),
        ]),
    );
    let loaded = cache.load(NOW);
    assert!(loaded.entries.is_empty());
    assert!(matches!(loaded.notice, Some(Notice::UnsafeFile(_))));
}

#[test]
fn a_file_that_is_not_json_is_ignored_with_a_notice() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(&dir);
    fs::write(cache.path(), b"{ not json").unwrap();
    #[cfg(unix)]
    fs::set_permissions(cache.path(), fs::Permissions::from_mode(0o600)).unwrap();
    let loaded = cache.load(NOW);
    assert!(loaded.entries.is_empty());
    assert!(matches!(loaded.notice, Some(Notice::Ignored(_))));
}

#[test]
fn an_unknown_version_is_ignored() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(&dir);
    put(
        &cache,
        &json!({"version": 2, "entries": [raw("http://10.0.0.5:1", NOW)]}),
    );
    let loaded = cache.load(NOW);
    assert!(loaded.entries.is_empty());
    assert!(matches!(loaded.notice, Some(Notice::Ignored(_))));
}

// ---- entries ---------------------------------------------------------------------------------

#[test]
fn a_bad_entry_does_not_cost_the_good_ones() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(&dir);
    put(
        &cache,
        &file(vec![
            raw("http://10.0.0.5:1", NOW),
            json!("not an object"),
            json!({"origin": 5}),
            raw("ftp://10.0.0.6:21", NOW),
            raw("not a url", NOW),
            raw("http://10.0.0.7:2", NOW - DAY),
        ]),
    );
    let origins: Vec<String> = cache
        .load(NOW)
        .entries
        .iter()
        .map(|e| e.hint.origin().to_string())
        .collect();
    assert_eq!(origins, ["http://10.0.0.5:1/", "http://10.0.0.7:2/"]);
}

#[test]
fn an_origin_with_a_credential_is_dropped() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(&dir);
    put(
        &cache,
        &file(vec![
            raw("http://user:secret@10.0.0.5:1", NOW),
            raw("http://10.0.0.5:1/?token=secret", NOW),
            raw("http://10.0.0.5:1/#secret", NOW),
        ]),
    );
    let loaded = cache.load(NOW);
    let text = format!("{:?}", loaded.entries);
    assert!(!text.contains("secret"), "{text}");
}

#[test]
fn an_unknown_provider_is_dropped_and_the_entry_stays() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(&dir);
    put(
        &cache,
        &file(vec![
            json!({"origin": "http://10.0.0.5:1", "provider": "no-such-provider", "last_seen": NOW}),
            json!({"origin": "http://10.0.0.6:1", "provider": "Not Valid!", "last_seen": NOW}),
            json!({"origin": "http://10.0.0.7:1", "provider": "ollama", "last_seen": NOW}),
        ]),
    );
    let loaded = cache.load(NOW);
    let providers: Vec<_> = loaded
        .entries
        .iter()
        .map(|e| {
            (
                e.hint.origin().host_str().unwrap().to_owned(),
                e.hint.provider().cloned(),
            )
        })
        .collect();
    assert_eq!(providers.len(), 3);
    for (host, provider) in providers {
        match host.as_str() {
            "10.0.0.7" => assert_eq!(provider, Some(ProviderId::OLLAMA)),
            _ => assert_eq!(provider, None, "{host}"),
        }
    }
}

#[test]
fn model_ids_are_sanitized_and_limited() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(&dir);
    let many: Vec<String> = (0..100).map(|n| format!("m{n}")).collect();
    let mut ids = vec![
        "good".to_owned(),
        "\u{1b}[31mred\u{1b}[0m".to_owned(),
        "bidi\u{202e}evil".to_owned(),
        "line\u{2028}sep".to_owned(),
        "   ".to_owned(),
        "x".repeat(MAX_ID_BYTES + 1),
        "y".repeat(MAX_ID_BYTES),
    ];
    ids.extend(many);
    put(
        &cache,
        &file(vec![
            json!({"origin": "http://10.0.0.5:1", "last_seen": NOW, "model_ids": ids}),
        ]),
    );
    let loaded = cache.load(NOW);
    let got = &loaded.entries.first().unwrap().model_ids;
    assert_eq!(got.len(), MAX_MODEL_IDS);
    assert_eq!(got.first().map(String::as_str), Some("good"));
    for id in got {
        assert!(
            !id.chars()
                .any(|c| c.is_control() || c == '\u{202e}' || c == '\u{2028}'),
            "{id:?}"
        );
        assert!(id.len() <= MAX_ID_BYTES);
        assert!(!id.trim().is_empty());
    }
    assert!(got.iter().any(|i| i == "red" || i.contains("red")));
    assert!(got.iter().any(|i| *i == "y".repeat(MAX_ID_BYTES)));
    assert!(!got.iter().any(|i| i.len() > MAX_ID_BYTES));
}

#[test]
fn entries_older_than_thirty_days_or_from_the_future_are_dropped() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(&dir);
    put(
        &cache,
        &file(vec![
            raw("http://10.0.0.1:1", NOW - 29 * DAY),
            raw("http://10.0.0.2:1", NOW - 31 * DAY),
            raw("http://10.0.0.3:1", NOW + DAY / 2),
            raw("http://10.0.0.4:1", NOW + 2 * DAY),
            raw("http://10.0.0.5:1", 0),
            raw("http://10.0.0.6:1", u64::MAX),
        ]),
    );
    let hosts: Vec<String> = cache
        .load(NOW)
        .entries
        .iter()
        .map(|e| e.hint.origin().host_str().unwrap().to_owned())
        .collect();
    assert_eq!(hosts, ["10.0.0.3", "10.0.0.1"], "newest first");
}

#[test]
fn at_most_256_entries_are_kept_the_newest() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(&dir);
    let entries: Vec<_> = (0..300u64)
        .map(|n| raw(&format!("http://10.1.{}.{}:1", n / 200, n % 200), NOW - n))
        .collect();
    put(&cache, &file(entries));
    let loaded = cache.load(NOW);
    assert_eq!(loaded.entries.len(), MAX_ENTRIES);
    let oldest = loaded.entries.last().unwrap().last_seen_unix;
    assert_eq!(oldest, NOW - 255);
}

#[test]
fn one_entry_per_origin_the_newest() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(&dir);
    put(
        &cache,
        &file(vec![
            raw("http://10.0.0.5:1", NOW - 5 * DAY),
            raw("http://10.0.0.5:1/", NOW - DAY),
            raw("http://10.0.0.5:1", NOW - 9 * DAY),
        ]),
    );
    let loaded = cache.load(NOW);
    assert_eq!(loaded.entries.len(), 1);
    assert_eq!(loaded.entries.first().unwrap().last_seen_unix, NOW - DAY);
}

#[test]
fn a_save_too_big_for_the_limit_drops_the_oldest_entries() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(&dir);
    // 256 entries of 64 ids of 512 bytes would be about 8 MiB.
    let big = "z".repeat(MAX_ID_BYTES);
    let entries: Vec<CacheEntry> = (0..256u64)
        .map(|n| CacheEntry {
            hint: hint(&format!("http://10.2.{}.{}:1", n / 200, n % 200)),
            last_seen_unix: NOW - n,
            model_ids: vec![big.clone(); MAX_MODEL_IDS],
        })
        .collect();
    cache.save(&entries).unwrap();
    let size = fs::metadata(cache.path()).unwrap().len();
    assert!(size <= MAX_BYTES, "{size}");
    let loaded = cache.load(NOW);
    assert!(loaded.notice.is_none(), "{:?}", loaded.notice);
    assert!(!loaded.entries.is_empty() && loaded.entries.len() < 256);
    assert_eq!(
        loaded.entries.first().map(|e| e.last_seen_unix),
        Some(NOW),
        "the newest survived"
    );
}

// ---- merging ---------------------------------------------------------------------------------

#[test]
fn a_confirmed_endpoint_replaces_the_remembered_one() {
    let previous = vec![entry("http://10.0.0.5:1", 10)];
    let confirmed = vec![entry("http://10.0.0.5:1", 0)];
    let merged = merge(previous, confirmed.clone(), NOW);
    assert_eq!(merged, confirmed);
}

#[test]
fn an_endpoint_not_seen_again_is_kept_until_it_expires() {
    let previous = vec![
        entry("http://10.0.0.5:1", 10),
        entry("http://10.0.0.6:1", 31),
    ];
    let merged = merge(previous, vec![entry("http://10.0.0.7:1", 0)], NOW);
    let hosts: Vec<_> = merged
        .iter()
        .map(|e| e.hint.origin().host_str().unwrap().to_owned())
        .collect();
    assert_eq!(hosts, ["10.0.0.7", "10.0.0.5"]);
}

#[test]
fn merging_never_exceeds_the_entry_limit() {
    let previous: Vec<_> = (0..200u64)
        .map(|n| entry(&format!("http://10.3.0.{}:1", n % 250), 1 + n % 20))
        .collect();
    let confirmed: Vec<_> = (0..200u64)
        .map(|n| entry(&format!("http://10.4.0.{}:1", n % 250), 0))
        .collect();
    assert_eq!(merge(previous, confirmed, NOW).len(), MAX_ENTRIES);
}

// ---- clearing --------------------------------------------------------------------------------

#[test]
fn clear_removes_the_cache_and_the_last_copied_file_only() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(&dir);
    cache.save(&[entry("http://10.0.0.5:1", 0)]).unwrap();
    fs::write(cache.dir().join(COPIED), b"{}").unwrap();
    fs::write(cache.dir().join("other.txt"), b"keep").unwrap();
    clear(cache.dir()).unwrap();
    assert!(!cache.path().exists());
    assert!(!cache.dir().join(COPIED).exists());
    assert!(cache.dir().join("other.txt").exists());
}

#[test]
fn clearing_a_cache_that_is_not_there_is_fine() {
    let dir = tempfile::tempdir().unwrap();
    clear(&dir.path().join("never-created")).unwrap();
    clear(dir.path()).unwrap();
}

#[cfg(unix)]
#[test]
fn clearing_removes_a_symlink_and_leaves_its_target() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(&dir);
    let target = dir.path().join("target");
    fs::write(&target, b"keep").unwrap();
    std::os::unix::fs::symlink(&target, cache.path()).unwrap();
    clear(cache.dir()).unwrap();
    assert!(fs::symlink_metadata(cache.path()).is_err());
    assert_eq!(fs::read(&target).unwrap(), b"keep");
}

#[test]
fn the_default_directory_is_named_for_the_program() {
    if let Some(dir) = default_dir() {
        assert!(
            dir.to_string_lossy().contains("llm-discovery"),
            "{}",
            dir.display()
        );
    }
}

fn env_of(pairs: &[(&'static str, &'static str)]) -> impl Fn(&str) -> Option<OsString> {
    let pairs = pairs.to_vec();
    move |name| {
        pairs
            .iter()
            .find(|(k, _)| *k == name)
            .map(|(_, v)| OsString::from(*v))
    }
}

#[test]
fn the_cache_directory_follows_each_platforms_convention() {
    // An absolute path on every host ("/x" is not absolute on Windows).
    let base = std::env::temp_dir();
    let x = base.join("x");
    let home = base.join("home");
    assert_eq!(
        dir_for(
            Platform::Unix,
            env_with(&[("XDG_CACHE_HOME", &x), ("HOME", &home)])
        ),
        Some(x.join("llm-discovery"))
    );
    assert_eq!(
        dir_for(Platform::Unix, env_with(&[("HOME", &home)])),
        Some(home.join(".cache").join("llm-discovery"))
    );
    assert_eq!(
        dir_for(Platform::MacOs, env_with(&[("HOME", &home)])),
        Some(home.join("Library").join("Caches").join("llm-discovery"))
    );
    assert_eq!(
        dir_for(Platform::Windows, env_with(&[("LOCALAPPDATA", &base)])),
        Some(base.join("llm-discovery"))
    );
}

fn env_with(pairs: &[(&'static str, &Path)]) -> impl Fn(&str) -> Option<OsString> {
    let pairs: Vec<(&'static str, OsString)> = pairs
        .iter()
        .map(|(k, v)| (*k, v.as_os_str().to_owned()))
        .collect();
    move |name| {
        pairs
            .iter()
            .find(|(k, _)| *k == name)
            .map(|(_, v)| v.clone())
    }
}

#[test]
fn a_relative_or_missing_base_gives_no_cache_directory() {
    // A relative XDG_CACHE_HOME is ignored (the spec says so); HOME is then used.
    let home = std::env::temp_dir().join("h");
    assert_eq!(
        dir_for(Platform::Unix, |name: &str| match name {
            "XDG_CACHE_HOME" => Some(OsString::from("rel")),
            "HOME" => Some(home.clone().into_os_string()),
            _ => None,
        }),
        Some(home.join(".cache").join("llm-discovery"))
    );
    assert_eq!(dir_for(Platform::Unix, env_of(&[("HOME", "rel")])), None);
    assert_eq!(dir_for(Platform::Unix, env_of(&[])), None);
    assert_eq!(dir_for(Platform::MacOs, env_of(&[])), None);
    assert_eq!(
        dir_for(Platform::Windows, env_of(&[("LOCALAPPDATA", "x")])),
        None
    );
}
