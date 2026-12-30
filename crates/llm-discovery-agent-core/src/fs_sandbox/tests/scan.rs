//! Tests of the walker-independent scan rules (0012, D409): the depth, the deny-diff and dm42 (P0.4).
//!
//! dm42 compares an in-memory **full** oracle (every depth, the full `hits` sets compared) against the bounded
//! side, which is `scan_core::visit` itself run over the same in-memory tree. The generator is seeded, weighted
//! towards the cases that can break the depth argument, and counts what it built, so that a regression of the
//! generator fails the row (SP-H2, SP-M5).

use super::super::change::deny_diff;
use super::super::deny::{DenyHits, Matcher, ProtectedSet, RULES, hits, scan_depth};
use super::super::error::{DenyKind, Op, SandboxErrorKind};
use super::super::scan_core::{SCAN_OP, ScanCtx, Visit, visit};

/// The seed of dm42. A failure prints the seed of the case, so it replays alone.
const SEED: u64 = 0x0012_D409_D438_0042;
/// The number of generated cases.
const CASES: u64 = 2_000;

/// A splitmix64 generator: no dependency, and the same stream on every platform.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        usize::try_from(self.next() % n as u64).unwrap()
    }

    fn chance(&mut self, num: usize, den: usize) -> bool {
        self.below(den) < num
    }
}

/// The alphabet (section 10.1 of the TRD, plus `System`, `Volumes` and upper-cased variants).
const ALPHABET: &[&str] = &[
    "home",
    "u",
    "proj",
    "x",
    "y",
    "a",
    "b",
    "src",
    "cfg",
    "bin",
    "share",
    "keyrings",
    "gh",
    "hosts.yml",
    ".config",
    ".local",
    ".ssh",
    ".git",
    "hooks",
    ".claude",
    ".env",
    "credentials",
    "id_rsa",
    "notes.txt",
    "library",
    "keychains",
    "appdata",
    "roaming",
    "microsoft",
    "windows",
    "start menu",
    "programs",
    "startup",
    "local",
    "google",
    "chrome",
    "user data",
    "System",
    "Volumes",
    "Data",
    ".CONFIG",
    "Credentials",
    ".Git",
    "GH",
];

/// Names that a `Matcher::Final` rule hits.
const FINAL_NAMES: &[&str] = &[
    "credentials",
    ".env",
    "id_rsa",
    "Credentials",
    ".ENV",
    "key.pem",
];

/// One node of the in-memory tree.
#[derive(Debug, Default)]
struct Node {
    name: String,
    kids: Vec<Node>,
}

fn insert(kids: &mut Vec<Node>, path: &[String]) {
    let Some((first, rest)) = path.split_first() else {
        return;
    };
    let at = match kids.iter().position(|k| &k.name == first) {
        Some(at) => at,
        None => {
            kids.push(Node {
                name: first.clone(),
                kids: Vec::new(),
            });
            kids.len() - 1
        }
    };
    insert(&mut kids[at].kids, rest);
}

fn noise(rng: &mut Rng, left: usize, kids: &mut Vec<Node>) {
    if left == 0 {
        return;
    }
    for _ in 0..rng.below(4) {
        let mut node = Node {
            name: name(rng),
            kids: Vec::new(),
        };
        if rng.chance(3, 5) {
            noise(rng, left - 1, &mut node.kids);
        }
        kids.push(node);
    }
}

fn name(rng: &mut Rng) -> String {
    ALPHABET[rng.below(ALPHABET.len())].to_owned()
}

/// A name, upper-cased a quarter of the time (the fold matters then).
fn variant(rng: &mut Rng, text: &str, upper: &mut bool) -> String {
    if rng.chance(1, 4) {
        *upper = true;
        text.to_uppercase()
    } else {
        text.to_owned()
    }
}

/// What a case was built to exercise.
#[derive(Debug, Default, Clone, Copy)]
struct Tags {
    upper: bool,
    sysvol: bool,
    final_end: bool,
}

#[derive(Debug, Default)]
struct Case {
    old: Vec<String>,
    new: Vec<String>,
    forms: Vec<Vec<String>>,
    auto: Vec<Vec<String>>,
    tree: Vec<Node>,
    tags: Tags,
}

fn seqs() -> Vec<&'static [&'static str]> {
    RULES
        .iter()
        .filter_map(|r| match r.matcher {
            Matcher::Seq(parts) => Some(parts),
            _ => None,
        })
        .collect()
}

fn random_prefix(rng: &mut Rng) -> Vec<String> {
    (0..1 + rng.below(4)).map(|_| name(rng)).collect()
}

fn refs(v: &[String]) -> Vec<&str> {
    v.iter().map(String::as_str).collect()
}

fn set_of(case: &Case) -> ProtectedSet {
    ProtectedSet::new(case.forms.clone()).with_auto_run(case.auto.clone())
}

/// Whether a prefix hits by itself, which the front half of a move refuses before any scan (D409, step 1).
fn prefix_hits(case: &Case) -> bool {
    let set = set_of(case);
    !hits(&refs(&case.old), SCAN_OP, &set).is_empty()
        || !hits(&refs(&case.new), SCAN_OP, &set).is_empty()
}

/// Builds one case from its seed. Returns the case and the number of resamples.
fn generate(seed: u64) -> (Case, usize) {
    let mut rng = Rng(seed);
    let mut resamples = 0;
    loop {
        let case = build(&mut rng);
        if prefix_hits(&case) {
            resamples += 1;
            continue;
        }
        return (case, resamples);
    }
}

fn build(rng: &mut Rng) -> Case {
    let mut case = Case {
        old: random_prefix(rng),
        new: random_prefix(rng),
        ..Case::default()
    };
    let kind = rng.below(100);
    let mut upper = false;
    match kind {
        // A `Seq` window that crosses the prefix boundary.
        30..50 => {
            let all = seqs();
            let parts = all[rng.below(all.len())];
            let cut = 1 + rng.below(parts.len() - 1);
            let head: Vec<String> = parts[..cut]
                .iter()
                .map(|p| variant(rng, p, &mut upper))
                .collect();
            let tail: Vec<String> = parts[cut..]
                .iter()
                .map(|p| variant(rng, p, &mut upper))
                .collect();
            let side = if rng.chance(1, 2) {
                &mut case.old
            } else {
                &mut case.new
            };
            side.extend(head);
            insert(&mut case.tree, &tail);
        }
        // A `ProtectedSet` form below the prefix, up to 7 deep, sometimes ending in a `Final` name.
        50..65 => {
            let len = 1 + rng.below(7);
            let mut chain: Vec<String> = (0..len)
                .map(|_| {
                    let n = name(rng);
                    variant(rng, &n, &mut upper)
                })
                .collect();
            if rng.chance(1, 3) {
                let last = FINAL_NAMES[rng.below(FINAL_NAMES.len())];
                *chain.last_mut().unwrap() = last.to_owned();
                case.tags.final_end = true;
            }
            let base = if rng.chance(1, 2) {
                case.old.clone()
            } else {
                case.new.clone()
            };
            let mut form = base;
            form.extend(chain.iter().cloned());
            case.forms.push(form);
            insert(&mut case.tree, &chain);
        }
        // A random `auto_run` form, with the same shapes.
        65..80 => {
            let len = 1 + rng.below(7);
            let mut chain: Vec<String> = (0..len).map(|_| name(rng)).collect();
            if rng.chance(1, 3) {
                let last = FINAL_NAMES[rng.below(FINAL_NAMES.len())];
                *chain.last_mut().unwrap() = last.to_owned();
                case.tags.final_end = true;
            }
            let mut form = if rng.chance(1, 2) {
                case.old.clone()
            } else {
                case.new.clone()
            };
            form.extend(chain.iter().cloned());
            case.auto.push(form);
            insert(&mut case.tree, &chain);
        }
        // `System/Volumes`: one side is the folder `System`, so the other tree is `Volumes/...` below it.
        80..90 => {
            let sys = variant(rng, "System", &mut upper);
            let vol = variant(rng, "Volumes", &mut upper);
            let side = if rng.chance(1, 2) {
                &mut case.old
            } else {
                &mut case.new
            };
            *side = vec![sys];
            insert(&mut case.tree, &[vol, "Data".to_owned(), "u".to_owned()]);
            case.tags.sysvol = true;
        }
        _ => {}
    }
    noise(rng, 7, &mut case.tree);
    case.tags.upper = upper;
    case
}

/// The full oracle: every depth, the two `hits` sets compared in full. Returns the depth of the shallowest
/// difference.
fn full_first_diff(case: &Case, set: &ProtectedSet) -> Option<usize> {
    fn walk(
        kids: &[Node],
        rel: &mut Vec<String>,
        case: &Case,
        set: &ProtectedSet,
        best: &mut Option<usize>,
    ) {
        for kid in kids {
            rel.push(kid.name.clone());
            let mut old = case.old.clone();
            old.extend(rel.iter().cloned());
            let mut new = case.new.clone();
            new.extend(rel.iter().cloned());
            let (a, b): (DenyHits, DenyHits) = (
                hits(&refs(&old), SCAN_OP, set),
                hits(&refs(&new), SCAN_OP, set),
            );
            if a != b {
                *best = Some(best.map_or(rel.len(), |d| d.min(rel.len())));
            }
            walk(&kid.kids, rel, case, set, best);
            rel.pop();
        }
    }
    let mut best = None;
    walk(&case.tree, &mut Vec::new(), case, set, &mut best);
    best
}

/// The bounded side: `scan_core::visit` over the same tree, descending only where it says `Descend`.
fn bounded_refuses(case: &Case, set: &ProtectedSet) -> bool {
    fn walk(kids: &[Node], rel: &mut Vec<String>, ctx: &ScanCtx<'_>) -> bool {
        for kid in kids {
            rel.push(kid.name.clone());
            let depth = rel.len();
            let verdict = visit(ctx, &refs(rel), depth);
            let refused = match verdict {
                Err(kind) => {
                    assert!(matches!(kind, SandboxErrorKind::HoldsDenied(_)));
                    true
                }
                Ok(Visit::Descend) => walk(&kid.kids, rel, ctx),
                Ok(Visit::Leaf) => {
                    assert_eq!(depth, ctx.depth());
                    false
                }
                Ok(Visit::BelowDepth) => panic!("a walker below D"),
            };
            rel.pop();
            if refused {
                return true;
            }
        }
        false
    }
    let old = refs(&case.old);
    let new = refs(&case.new);
    let ctx = ScanCtx::new(&old, &new, set);
    walk(&case.tree, &mut Vec::new(), &ctx)
}

#[test]
fn dm42_the_bounded_scan_equals_the_full_scan() {
    let (mut refused, mut at_depth, mut masked, mut sysvol, mut fold, mut resampled) =
        (0, 0, 0, 0, 0, 0);
    for index in 0..CASES {
        let seed = SEED ^ index.wrapping_mul(0xA24B_AED4_963E_E407);
        let (case, resamples) = generate(seed);
        resampled += resamples;
        let set = set_of(&case);
        let depth = scan_depth(&refs(&case.old), &refs(&case.new), &set);
        let full = full_first_diff(&case, &set);
        let bounded = bounded_refuses(&case, &set);
        assert_eq!(
            full.is_some(),
            bounded,
            "dm42 disagrees: seed {seed:#x} (case {index}), D {depth}, first difference {full:?}, case {case:?}"
        );
        if full.is_some() {
            refused += 1;
            if full == Some(depth) {
                at_depth += 1;
            }
            if case.tags.final_end {
                masked += 1;
            }
            if case.tags.upper {
                fold += 1;
            }
        }
        if case.tags.sysvol {
            sysvol += 1;
        }
    }
    crate::obs::tests::note(&format!(
        "dm42: refused {refused}, at depth D {at_depth}, final-ending {masked}, system/volumes {sysvol}, fold {fold}, resampled {resampled}"
    ));
    assert!(refused >= 200, "refused {refused}");
    assert!(at_depth >= 20, "at depth D {at_depth}");
    assert!(masked >= 20, "final-ending {masked}");
    assert!(sysvol >= 100, "system/volumes {sysvol}");
    assert!(fold >= 40, "fold {fold}");
    assert!(resampled > 0, "the generator never resampled");
}

fn strs(path: &str) -> Vec<&str> {
    path.split('/').collect()
}

#[test]
fn a_protected_form_seven_below_the_new_prefix_raises_d_to_seven() {
    let set = ProtectedSet::new([strs("h/b/1/2/3/4/5/6/7")]);
    let (old, new) = (strs("h/a"), strs("h/b"));
    let ctx = ScanCtx::new(&old, &new, &set);
    assert_eq!(ctx.depth(), 7);
    for depth in 1..7 {
        let rel: Vec<&str> = ["1", "2", "3", "4", "5", "6"][..depth].to_vec();
        assert_eq!(
            visit(&ctx, &rel, depth),
            Ok(Visit::Descend),
            "depth {depth}"
        );
    }
    let rel = strs("1/2/3/4/5/6/7");
    assert_eq!(
        visit(&ctx, &rel, 7),
        Err(SandboxErrorKind::HoldsDenied(DenyKind::Protected))
    );
    let deeper = strs("1/2/3/4/5/6/7/8");
    assert_eq!(visit(&ctx, &deeper, 8), Ok(Visit::BelowDepth));
}

#[test]
fn a_final_hit_at_depth_d_does_not_mask_a_boundary_difference_below_it() {
    // Empty sets: D is the longest `Seq` minus one. A `credentials` node at depth D hits `Secret` on both sides,
    // so it is equal; the node below it is still equal, and the full oracle agrees (D409 steps 3 and 4).
    let set = ProtectedSet::default();
    let (old, new) = (strs("h/x"), strs("h/y"));
    let ctx = ScanCtx::new(&old, &new, &set);
    let d = ctx.depth();
    let mut chain: Vec<&str> = vec!["n"; d - 1];
    chain.push("credentials");
    assert_eq!(visit(&ctx, &chain, d), Ok(Visit::Leaf));
    let mut below = chain.clone();
    below.push("child");
    assert_eq!(visit(&ctx, &below, d + 1), Ok(Visit::BelowDepth));
    let same = |rel: &[&str]| {
        let mut o = old.clone();
        o.extend_from_slice(rel);
        let mut n = new.clone();
        n.extend_from_slice(rel);
        hits(&o, SCAN_OP, &set) == hits(&n, SCAN_OP, &set)
    };
    assert!(same(&chain) && same(&below));

    // A boundary difference at a `Final`-named node is still reported: `credentials` ends an auto-run form
    // that only the new side is under.
    let set = ProtectedSet::default().with_auto_run([strs("h/y/n/credentials")]);
    let ctx = ScanCtx::new(&old, &new, &set);
    assert_eq!(visit(&ctx, &["n"], 1), Ok(Visit::Descend));
    assert_eq!(
        visit(&ctx, &["n", "credentials"], 2),
        Err(SandboxErrorKind::HoldsDenied(DenyKind::AutoRun))
    );
}

#[test]
fn a_system_volumes_case() {
    let set = ProtectedSet::default();
    let (old, new) = (strs("h/u"), strs("System"));
    let ctx = ScanCtx::new(&old, &new, &set);
    assert!(ctx.depth() >= 1);
    let verdict = visit(&ctx, &["Volumes"], 1);
    if cfg!(target_vendor = "apple") {
        assert_eq!(
            verdict,
            Err(SandboxErrorKind::HoldsDenied(DenyKind::SystemDir))
        );
    } else {
        assert_eq!(verdict, Ok(Visit::Descend));
    }
}

#[test]
fn scan_depth_with_empty_sets_is_the_longest_seq_minus_one() {
    let longest = seqs().iter().map(|s| s.len()).max().unwrap();
    let set = ProtectedSet::default();
    let (old, new) = (strs("h/a"), strs("h/b"));
    assert_eq!(scan_depth(&old, &new, &set), longest - 1);
    assert_eq!(ScanCtx::new(&old, &new, &set).depth(), longest - 1);
}

#[test]
fn the_scan_compares_under_op_move_which_is_a_write() {
    assert_eq!(SCAN_OP, Op::Move);
    assert!(SCAN_OP.is_write());
    // An auto-run dir hits for writes only; the scan sees it, so it runs with `Op::Move`.
    let set = ProtectedSet::default().with_auto_run([strs("h/y/bin")]);
    let (old, new) = (strs("h/x"), strs("h/y"));
    let ctx = ScanCtx::new(&old, &new, &set);
    assert_eq!(
        visit(&ctx, &["bin"], 1),
        Err(SandboxErrorKind::HoldsDenied(DenyKind::AutoRun))
    );
    assert!(hits(&["h", "y", "bin"], Op::Read, &set).is_empty());
}

#[test]
fn deny_diff_is_the_comparator_of_visit() {
    // A smoke row for the link between `visit` and `deny_diff`: equal hits give no kind.
    let h = hits(&["h", ".git", "x"], Op::Move, &ProtectedSet::default());
    assert_eq!(deny_diff(h, h), None);
}
