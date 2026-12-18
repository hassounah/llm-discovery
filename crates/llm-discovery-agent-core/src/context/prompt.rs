//! Prompt assembly: the system text, the section budget (D42) and catalogue trimming (D69) as pure functions
//! (step 3.3a).
//!
//! The manager renders the one leading system message with [`render_system`], so the text it counts and the text
//! it sends are the same. [`fit_sections`] drops and trims until that text is under the budget, and reports
//! what it did.

use super::{CatalogueTrim, PromptSection, SectionBody, SectionPriority};
use crate::config::Notices;
use crate::skill::{CatalogueEntry, SkillName, render_catalogue};

/// The default length a description is cut to when the catalogue is trimmed (`description_trim_chars`).
pub(crate) const DESCRIPTION_TRIM_CHARS: usize = 120;

/// The limits of one fit of the prompt sections.
pub(crate) struct PromptLimits<'a> {
    /// The most tokens the system text may use: `prompt_fraction` of the threshold.
    pub max_tokens: u64,
    /// The length a catalogue description is cut to under pressure.
    pub description_trim_chars: usize,
    /// The notices, for the catalogue header and fence.
    pub notices: &'a Notices,
    /// The skill tool's name, for the catalogue instruction.
    pub skill_tool: &'a str,
    /// The most tokens a catalogue may use by itself (`SkillConfig::catalogue_budget`, D69).
    pub catalogue_tokens: u64,
}

/// What fitting the sections did.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SectionFit {
    /// The sections that stay, in their original order, the catalogue trimmed.
    pub sections: Vec<PromptSection>,
    /// The names of the sections that were dropped, in the order they went.
    pub dropped: Vec<String>,
    /// What trimming did to the catalogue, with the names of the skills no longer shown. `None` when the
    /// catalogue was not touched.
    pub catalogue: Option<CatalogueTrim>,
    /// The tokens of the rendered system text after the fit.
    pub tokens: u64,
}

fn render_section(section: &PromptSection, notices: &Notices, skill_tool: &str) -> String {
    match &section.body {
        SectionBody::Text { text, .. } => text.clone(),
        SectionBody::Catalogue { entries, .. } => render_catalogue(entries, notices, skill_tool),
    }
}

/// The system text: the non-volatile sections in order, then the volatile ones, separated by a blank line, so
/// the prefix stays byte-identical between turns (D38). A section that renders empty is left out.
pub(crate) fn render_system(
    sections: &[PromptSection],
    notices: &Notices,
    skill_tool: &str,
) -> String {
    let stable = sections.iter().filter(|s| !s.volatile);
    let volatile = sections.iter().filter(|s| s.volatile);
    stable
        .chain(volatile)
        .map(|s| render_section(s, notices, skill_tool))
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// `text` cut to `max` characters, the ellipsis included, or unchanged when it is short.
fn cut_description(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_owned();
    }
    let head: String = text.chars().take(max.saturating_sub(1)).collect();
    if max == 0 {
        return String::new();
    }
    format!("{head}\u{2026}")
}

/// Trims a catalogue until `fits` says the system text is under budget, in the D69 order: drop every trigger,
/// then cut descriptions to `description_chars`, then drop entries from the end of the list, which is the lowest
/// rank (entries arrive sorted by rank). Returns the entries that stay and, when anything changed, what was done
/// with the names of the dropped skills, lowest rank first.
pub(crate) fn trim_catalogue(
    entries: &[CatalogueEntry],
    description_chars: usize,
    mut fits: impl FnMut(&[CatalogueEntry]) -> bool,
) -> (Vec<CatalogueEntry>, Option<CatalogueTrim>) {
    if fits(entries) {
        return (entries.to_vec(), None);
    }
    let mut kept = entries.to_vec();
    let mut trim = CatalogueTrim::default();

    if kept.iter().any(|e| !e.triggers.is_empty()) {
        for entry in &mut kept {
            entry.triggers.clear();
        }
        trim.triggers_dropped = true;
        if fits(&kept) {
            return (kept, Some(trim));
        }
    }

    for entry in &mut kept {
        let shorter = cut_description(&entry.description, description_chars);
        if shorter != entry.description {
            entry.description = shorter;
            trim.descriptions_trimmed = true;
        }
    }
    if trim.descriptions_trimmed && fits(&kept) {
        return (kept, Some(trim));
    }

    while !kept.is_empty() {
        let removed = kept.remove(kept.len() - 1);
        trim.dropped.push(removed.name);
        if fits(&kept) {
            break;
        }
    }
    (kept, Some(trim))
}

fn names_of(entries: &[CatalogueEntry]) -> Vec<SkillName> {
    entries.iter().map(|e| e.name.clone()).collect()
}

/// Fits the sections into `limits.max_tokens` (D42): Medium sections are dropped first, then the catalogue is
/// trimmed (D69), then High sections are dropped. Critical sections always stay. A drop takes the last section of
/// the priority first, so volatile text, which renders last, goes before stable text, and it stops as soon as the
/// text fits.
///
/// A catalogue section that is dropped whole, or trimmed to nothing, reports every skill it showed in
/// `catalogue.dropped`, so the run's loadable set can shrink with it.
pub(crate) fn fit_sections(
    sections: &[PromptSection],
    limits: &PromptLimits<'_>,
    tokens_of: &dyn Fn(&str) -> u64,
) -> SectionFit {
    let mut current: Vec<PromptSection> = sections.to_vec();
    let mut dropped: Vec<String> = Vec::new();
    let mut catalogue: Option<CatalogueTrim> = None;
    let measure = |sections: &[PromptSection]| {
        tokens_of(&render_system(sections, limits.notices, limits.skill_tool))
    };

    let drop_priority = |current: &mut Vec<PromptSection>,
                         priority: SectionPriority,
                         catalogue: &mut Option<CatalogueTrim>,
                         dropped: &mut Vec<String>| {
        while measure(current) > limits.max_tokens {
            let Some(at) = last_of(current, priority) else {
                break;
            };
            let gone = current.remove(at);
            if let SectionBody::Catalogue { entries, .. } = &gone.body {
                let trim = catalogue.get_or_insert_with(CatalogueTrim::default);
                trim.dropped.extend(names_of(entries));
            }
            dropped.push(gone.name);
        }
    };

    drop_priority(
        &mut current,
        SectionPriority::Medium,
        &mut catalogue,
        &mut dropped,
    );

    // a catalogue has a budget of its own, inside the prompt's (D69)
    for section in &mut current {
        let SectionBody::Catalogue { entries, .. } = &section.body else {
            continue;
        };
        let own = |entries: &[CatalogueEntry]| {
            tokens_of(&render_catalogue(
                entries,
                limits.notices,
                limits.skill_tool,
            ))
        };
        if own(entries) <= limits.catalogue_tokens {
            continue;
        }
        let entries = entries.clone();
        let (kept, trim) = trim_catalogue(&entries, limits.description_trim_chars, |candidate| {
            own(candidate) <= limits.catalogue_tokens
        });
        if let Some(trim) = trim {
            merge_trim(&mut catalogue, trim);
        }
        section.body = SectionBody::Catalogue { entries: kept };
    }

    if measure(&current) > limits.max_tokens {
        for at in 0..current.len() {
            if measure(&current) <= limits.max_tokens {
                break;
            }
            // a Critical section always stays, a catalogue included
            if current[at].priority == SectionPriority::Critical {
                continue;
            }
            let SectionBody::Catalogue { entries, .. } = &current[at].body else {
                continue;
            };
            let entries = entries.clone();
            let (kept, trim) =
                trim_catalogue(&entries, limits.description_trim_chars, |candidate| {
                    let mut probe = current.clone();
                    probe[at].body = SectionBody::Catalogue {
                        entries: candidate.to_vec(),
                    };
                    measure(&probe) <= limits.max_tokens
                });
            if let Some(trim) = trim {
                merge_trim(&mut catalogue, trim);
            }
            current[at].body = SectionBody::Catalogue { entries: kept };
        }
    }
    // a catalogue trimmed to nothing is no section at all, and its name is reported as dropped
    current.retain(|s| {
        let empty = matches!(&s.body, SectionBody::Catalogue { entries, .. } if entries.is_empty());
        if empty {
            dropped.push(s.name.clone());
        }
        !empty
    });

    drop_priority(
        &mut current,
        SectionPriority::High,
        &mut catalogue,
        &mut dropped,
    );

    let tokens = measure(&current);
    SectionFit {
        sections: current,
        dropped,
        catalogue,
        tokens,
    }
}

fn last_of(sections: &[PromptSection], priority: SectionPriority) -> Option<usize> {
    // the last in render order: volatile sections render after the stable ones
    let order: Vec<usize> = (0..sections.len())
        .filter(|&i| !sections[i].volatile)
        .chain((0..sections.len()).filter(|&i| sections[i].volatile))
        .collect();
    order
        .into_iter()
        .rev()
        .find(|&i| sections[i].priority == priority)
}

fn merge_trim(into: &mut Option<CatalogueTrim>, trim: CatalogueTrim) {
    match into {
        Some(existing) => {
            existing.triggers_dropped |= trim.triggers_dropped;
            existing.descriptions_trimmed |= trim.descriptions_trimmed;
            existing.dropped.extend(trim.dropped);
        }
        None => *into = Some(trim),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::HeuristicCounter;

    fn tokens(text: &str) -> u64 {
        HeuristicCounter::new()
            .with_padding(1.0)
            .text_estimate(text)
    }

    fn entry(name: &str, description: &str, triggers: &[&str]) -> CatalogueEntry {
        CatalogueEntry::new(SkillName::new(name).unwrap(), description)
            .with_triggers(triggers.iter().map(|t| (*t).to_owned()).collect())
    }

    fn limits(notices: &Notices, max_tokens: u64) -> PromptLimits<'_> {
        PromptLimits {
            max_tokens,
            description_trim_chars: DESCRIPTION_TRIM_CHARS,
            notices,
            skill_tool: "load_skill",
            catalogue_tokens: u64::MAX,
        }
    }

    fn text(name: &str, priority: SectionPriority, body: &str) -> PromptSection {
        PromptSection::text(name, priority, body)
    }

    fn long(word: &str, n: usize) -> String {
        format!("{word} ").repeat(n)
    }

    fn catalogue_of(count: usize) -> Vec<CatalogueEntry> {
        (0..count)
            .map(|i| {
                entry(
                    &format!("skill-{i}"),
                    &long("describes what the skill does", 12),
                    &["alpha trigger", "beta trigger"],
                )
            })
            .collect()
    }

    #[test]
    fn the_catalogue_budget_trims_even_when_the_prompt_has_room() {
        let notices = Notices::default();
        let sections = vec![PromptSection::catalogue(
            "skills",
            SectionPriority::High,
            catalogue_of(8),
        )];
        let roomy = limits(&notices, 100_000);
        let untouched = fit_sections(&sections, &roomy, &tokens);
        assert!(untouched.catalogue.is_none());
        let whole = untouched.tokens;

        let mut tight = limits(&notices, 100_000);
        tight.catalogue_tokens = whole / 2;
        let fitted = fit_sections(&sections, &tight, &tokens);
        let trim = fitted.catalogue.expect("trimmed by its own budget");
        assert!(trim.triggers_dropped);
        assert!(
            fitted.tokens <= tight.catalogue_tokens,
            "{} tokens",
            fitted.tokens
        );

        // a budget below the header drops every entry, and the section with them
        tight.catalogue_tokens = 1;
        let fitted = fit_sections(&sections, &tight, &tokens);
        assert!(fitted.sections.is_empty());
        assert_eq!(fitted.dropped, ["skills"]);
        assert_eq!(fitted.catalogue.unwrap().dropped.len(), 8);
    }

    #[test]
    fn render_system_puts_volatile_sections_last_and_skips_empty_ones() {
        let notices = Notices::default();
        let sections = vec![
            text("a", SectionPriority::Critical, "first"),
            text("b", SectionPriority::Medium, "clock").volatile(true),
            text("c", SectionPriority::High, "second"),
            text("d", SectionPriority::High, ""),
            PromptSection::catalogue("skills", SectionPriority::High, Vec::new()),
        ];
        assert_eq!(
            render_system(&sections, &notices, "load_skill"),
            "first\n\nsecond\n\nclock"
        );
        assert_eq!(render_system(&[], &notices, "load_skill"), "");
    }

    #[test]
    fn the_catalogue_renders_trusted_entries_then_the_fenced_untrusted_ones() {
        let notices = Notices::default();
        let mut untrusted = entry("ext", "from outside", &[]);
        untrusted.untrusted = true;
        let entries = vec![untrusted, entry("pdf", "reads pdfs", &["pdf", "document"])];
        let text = render_catalogue(&entries, &notices, "load_skill");
        assert!(text.starts_with(&notices.catalogue_header));
        assert!(
            text.contains("load_skill"),
            "the instruction names the tool"
        );
        let trusted_at = text
            .find("- pdf: reads pdfs (triggers: pdf, document)")
            .unwrap();
        let untrusted_at = text.find("- ext: from outside").unwrap();
        assert!(trusted_at < untrusted_at);
        assert!(text.contains(&notices.fence_catalogue.tag));
        assert_eq!(render_catalogue(&[], &notices, "load_skill"), "");
    }

    #[test]
    fn a_text_under_budget_is_unchanged() {
        let notices = Notices::default();
        let sections = vec![
            text("a", SectionPriority::Critical, "short"),
            text("b", SectionPriority::Medium, "also short"),
        ];
        let fit = fit_sections(&sections, &limits(&notices, 1000), &tokens);
        assert_eq!(fit.sections, sections);
        assert!(fit.dropped.is_empty() && fit.catalogue.is_none());
        assert!(fit.tokens > 0);
    }

    #[test]
    fn medium_sections_go_first_then_the_catalogue_is_trimmed_then_high_sections_go() {
        let notices = Notices::default();
        let critical = text("persona", SectionPriority::Critical, &long("always", 40));
        let medium = text("tips", SectionPriority::Medium, &long("tip", 200));
        let high = text("rules", SectionPriority::High, &long("rule", 100));
        let skills = PromptSection::catalogue("skills", SectionPriority::High, catalogue_of(8));
        let all = vec![critical.clone(), medium, skills, high.clone()];
        let full = tokens(&render_system(&all, &notices, "load_skill"));

        // 1. only the medium section is over: it alone goes
        let without_medium = vec![all[0].clone(), all[2].clone(), all[3].clone()];
        let budget = tokens(&render_system(&without_medium, &notices, "load_skill"));
        let fit = fit_sections(&all, &limits(&notices, budget), &tokens);
        assert_eq!(fit.dropped, ["tips"]);
        assert!(fit.catalogue.is_none());
        assert_eq!(fit.sections.len(), 3);

        // 2. the catalogue is trimmed before any High section goes
        let fit = fit_sections(&all, &limits(&notices, budget - 120), &tokens);
        assert_eq!(
            fit.dropped,
            ["tips"],
            "the High sections stay while trimming helps"
        );
        let trim = fit.catalogue.clone().unwrap();
        assert!(trim.triggers_dropped);
        assert!(fit.tokens <= budget - 120);
        assert!(fit.sections.iter().any(|s| s.name == "rules"));

        // 3. a budget the catalogue cannot meet drops it whole, then the High text, never the Critical text
        let critical_only = tokens(&render_system(
            std::slice::from_ref(&critical),
            &notices,
            "load_skill",
        ));
        let fit = fit_sections(&all, &limits(&notices, critical_only + 5), &tokens);
        assert_eq!(
            fit.sections
                .iter()
                .map(|s| s.name.as_str())
                .collect::<Vec<_>>(),
            ["persona"]
        );
        assert!(fit.dropped.contains(&"rules".to_owned()));
        let trim = fit.catalogue.unwrap();
        assert_eq!(
            trim.dropped.len(),
            8,
            "every skill that was shown is reported"
        );
        assert!(full > budget);

        // 4. a Critical section is never dropped, even when it alone is over
        let fit = fit_sections(&all, &limits(&notices, 1), &tokens);
        assert_eq!(fit.sections, vec![critical]);
    }

    #[test]
    fn a_dropped_catalogue_section_reports_its_skills() {
        let notices = Notices::default();
        let medium_catalogue =
            PromptSection::catalogue("skills", SectionPriority::Medium, catalogue_of(3));
        let sections = vec![
            text("persona", SectionPriority::Critical, "be brief"),
            medium_catalogue,
        ];
        let fit = fit_sections(&sections, &limits(&notices, 10), &tokens);
        assert_eq!(fit.dropped, ["skills"]);
        let names: Vec<_> = fit.catalogue.unwrap().dropped;
        assert_eq!(names.len(), 3);
    }

    #[test]
    fn volatile_sections_are_dropped_before_stable_ones_of_the_same_priority() {
        let notices = Notices::default();
        let sections = vec![
            text("stable", SectionPriority::Medium, &long("stable", 60)),
            text("clock", SectionPriority::Medium, &long("clock", 60)).volatile(true),
        ];
        let one = tokens(&render_system(&sections[..1], &notices, "load_skill"));
        let fit = fit_sections(&sections, &limits(&notices, one), &tokens);
        assert_eq!(fit.dropped, ["clock"]);
        assert_eq!(fit.sections[0].name, "stable");
    }

    #[test]
    fn trimming_follows_the_d69_order_and_returns_the_dropped_names() {
        let entries = catalogue_of(6);
        let render = |e: &[CatalogueEntry]| tokens(&render_catalogue(e, &Notices::default(), "t"));
        let full = render(&entries);

        // fits: untouched
        let (kept, trim) = trim_catalogue(&entries, 120, |e| render(e) <= full);
        assert_eq!(kept, entries);
        assert!(trim.is_none());

        // 1. dropping the triggers is enough
        let no_triggers: Vec<_> = entries
            .iter()
            .cloned()
            .map(|mut e| {
                e.triggers.clear();
                e
            })
            .collect();
        let (kept, trim) = trim_catalogue(&entries, 120, |e| render(e) <= render(&no_triggers));
        let trim = trim.unwrap();
        assert!(trim.triggers_dropped && !trim.descriptions_trimmed && trim.dropped.is_empty());
        assert!(kept.iter().all(|e| e.triggers.is_empty()));
        assert_eq!(kept[0].description, entries[0].description);

        // 2. descriptions are cut to 120 characters next
        let (kept, trim) = trim_catalogue(&entries, 20, |e| render(e) <= render(&no_triggers) - 40);
        let trim = trim.unwrap();
        assert!(trim.triggers_dropped && trim.descriptions_trimmed && trim.dropped.is_empty());
        assert!(kept.iter().all(|e| e.description.chars().count() <= 21));
        assert_eq!(kept.len(), 6);

        // 3. then entries go from the end, lowest rank first
        let (kept, trim) = trim_catalogue(&entries, 20, |e| e.len() <= 3);
        let trim = trim.unwrap();
        assert_eq!(kept.len(), 3);
        let dropped: Vec<&str> = trim.dropped.iter().map(SkillName::as_str).collect();
        assert_eq!(dropped, ["skill-5", "skill-4", "skill-3"]);
        assert!(trim.triggers_dropped && trim.descriptions_trimmed);

        // an impossible budget empties it and names every skill
        let (kept, trim) = trim_catalogue(&entries, 20, |e| e.is_empty());
        assert!(kept.is_empty());
        assert_eq!(trim.unwrap().dropped.len(), 6);
    }

    #[test]
    fn short_descriptions_and_missing_triggers_are_not_reported_as_trimmed() {
        let entries = vec![entry("a", "short", &[]), entry("b", "also short", &[])];
        let (kept, trim) = trim_catalogue(&entries, 120, |e| e.is_empty());
        assert!(kept.is_empty());
        let trim = trim.unwrap();
        assert!(!trim.triggers_dropped && !trim.descriptions_trimmed);
        assert_eq!(trim.dropped.len(), 2);
        assert_eq!(cut_description("abcdef", 3), "ab\u{2026}");
        assert_eq!(cut_description("abc", 3), "abc");
        assert_eq!(cut_description("abc", 0), "");
    }

    #[test]
    fn a_long_description_is_cut_to_the_default_length_including_the_ellipsis() {
        let long_text = "d".repeat(500);
        let cut = cut_description(&long_text, DESCRIPTION_TRIM_CHARS);
        assert_eq!(cut.chars().count(), 120);
        assert!(cut.ends_with('\u{2026}'));
        let multibyte = "\u{4e16}".repeat(200);
        assert_eq!(cut_description(&multibyte, 120).chars().count(), 120);
    }

    #[test]
    fn a_critical_catalogue_is_never_trimmed_or_dropped() {
        let notices = Notices::default();
        let entries = catalogue_of(5);
        let sections = vec![
            text("persona", SectionPriority::Critical, "be brief"),
            PromptSection::catalogue("skills", SectionPriority::Critical, entries.clone()),
        ];
        let fit = fit_sections(&sections, &limits(&notices, 1), &tokens);
        assert_eq!(
            fit.sections, sections,
            "nothing is cut from a Critical section"
        );
        assert!(fit.dropped.is_empty() && fit.catalogue.is_none());
        // the caller sees that it still does not fit
        assert!(fit.tokens > 1);
    }

    #[test]
    fn a_catalogue_trimmed_to_nothing_is_named_as_dropped_and_high_sections_follow() {
        let notices = Notices::default();
        let critical = text("persona", SectionPriority::Critical, "be brief");
        let sections = vec![
            critical.clone(),
            PromptSection::catalogue("skills", SectionPriority::High, catalogue_of(4)),
            text("rules", SectionPriority::High, &long("rule", 100)),
        ];
        let only = tokens(&render_system(
            std::slice::from_ref(&critical),
            &notices,
            "load_skill",
        ));
        let fit = fit_sections(&sections, &limits(&notices, only), &tokens);
        assert_eq!(fit.dropped, ["skills", "rules"]);
        assert_eq!(fit.catalogue.unwrap().dropped.len(), 4);
        assert_eq!(fit.sections, vec![critical]);
    }
}
