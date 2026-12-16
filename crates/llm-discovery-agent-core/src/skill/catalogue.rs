//! Edits to the catalogue section after a fit (D69, D70). The rendering and the trimming are in `context`; what
//! lives here is what the run does with the result: entries the fit dropped leave the section for good, and a
//! skill whose body section was dropped joins it.

use crate::config::Notices;
use crate::context::{PromptSection, SectionBody, SectionPriority};
use crate::fence::fence;

use super::{CatalogueEntry, SkillName};

/// The name of the catalogue section.
pub(crate) const SECTION: &str = "skills";

/// The skill catalogue as text: the header, the instruction, then the trusted entries and the untrusted ones
/// inside the catalogue fence (D69, D96). Empty for no entries.
pub(crate) fn render_catalogue(
    entries: &[CatalogueEntry],
    notices: &Notices,
    skill_tool: &str,
) -> String {
    if entries.is_empty() {
        return String::new();
    }
    let line = |entry: &CatalogueEntry| {
        let triggers = if entry.triggers.is_empty() {
            String::new()
        } else {
            format!(" (triggers: {})", entry.triggers.join(", "))
        };
        format!("- {}: {}{triggers}", entry.name.as_str(), entry.description)
    };
    let (untrusted, trusted): (Vec<&CatalogueEntry>, Vec<&CatalogueEntry>) =
        entries.iter().partition(|entry| entry.untrusted);
    let mut out = format!(
        "{}\n{}",
        notices.catalogue_header,
        notices.catalogue_instruction.replace("{tool}", skill_tool)
    );
    for entry in trusted {
        out.push('\n');
        out.push_str(&line(entry));
    }
    if !untrusted.is_empty() {
        let body: Vec<String> = untrusted.into_iter().map(line).collect();
        out.push('\n');
        out.push_str(&fence(
            &notices.fence_catalogue,
            &notices.fences(),
            &body.join("\n"),
        ));
    }
    out
}

/// The text of each section, in order: what the loop puts in the leading system message when no manager
/// renders the sections itself. A section that renders empty is left out.
pub(crate) fn section_texts(
    sections: &[PromptSection],
    notices: &Notices,
    skill_tool: &str,
) -> Vec<String> {
    sections
        .iter()
        .map(|section| match &section.body {
            SectionBody::Text { text } => text.clone(),
            SectionBody::Catalogue { entries } => render_catalogue(entries, notices, skill_tool),
        })
        .filter(|text| !text.is_empty())
        .collect()
}

/// Takes `names` out of the catalogue entries of `sections`. A catalogue left with no entry is removed.
pub(crate) fn remove_entries(sections: &mut Vec<PromptSection>, names: &[SkillName]) {
    for section in sections.iter_mut() {
        if let SectionBody::Catalogue { entries } = &mut section.body {
            entries.retain(|entry| !names.contains(&entry.name));
        }
    }
    sections
        .retain(|s| !matches!(&s.body, SectionBody::Catalogue { entries } if entries.is_empty()));
}

/// Adds `entry` to the catalogue of `sections`, which is created at `priority` when there is none. A name that
/// is already listed is left as it is.
pub(crate) fn add_entry(
    sections: &mut Vec<PromptSection>,
    entry: CatalogueEntry,
    priority: SectionPriority,
) {
    for section in sections.iter_mut() {
        if let SectionBody::Catalogue { entries } = &mut section.body {
            if !entries.iter().any(|e| e.name == entry.name) {
                entries.push(entry);
            }
            return;
        }
    }
    sections.push(PromptSection::catalogue(SECTION, priority, vec![entry]));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn name(text: &str) -> SkillName {
        SkillName::new(text).unwrap()
    }

    fn entry(text: &str) -> CatalogueEntry {
        CatalogueEntry::new(name(text), "d")
    }

    fn names(sections: &[PromptSection]) -> Vec<String> {
        sections
            .iter()
            .flat_map(|s| match &s.body {
                SectionBody::Catalogue { entries } => entries
                    .iter()
                    .map(|e| e.name.as_str().to_owned())
                    .collect::<Vec<_>>(),
                SectionBody::Text { .. } => Vec::new(),
            })
            .collect()
    }

    #[test]
    fn removing_the_last_entry_removes_the_section() {
        let mut sections = vec![
            PromptSection::text("t", SectionPriority::High, "x"),
            PromptSection::catalogue(SECTION, SectionPriority::High, vec![entry("a"), entry("b")]),
        ];
        remove_entries(&mut sections, &[name("a")]);
        assert_eq!(names(&sections), ["b"]);
        remove_entries(&mut sections, &[name("b"), name("zzz")]);
        assert_eq!(sections.len(), 1, "only the text section is left");
    }

    #[test]
    fn adding_creates_the_section_and_does_not_repeat_a_name() {
        let mut sections = Vec::new();
        add_entry(&mut sections, entry("a"), SectionPriority::Medium);
        add_entry(&mut sections, entry("a"), SectionPriority::Medium);
        add_entry(&mut sections, entry("b"), SectionPriority::Medium);
        assert_eq!(names(&sections), ["a", "b"]);
        assert_eq!(sections.len(), 1);
        assert_eq!(sections[0].priority, SectionPriority::Medium);
    }
}
