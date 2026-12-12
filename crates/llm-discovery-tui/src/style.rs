//! Colour policy and styles (TRD 3.7.7). Only the ANSI-16 palette is used, and no state is
//! conveyed by colour alone: selection also uses a marker, bold and reverse video.

use std::collections::BTreeMap;

use ratatui::style::{Color, Modifier, Style};

/// Whether colours are drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorMode {
    /// ANSI-16 colours plus modifiers.
    Color,
    /// Modifiers only.
    Plain,
}

/// Decides the colour mode. `NO_COLOR` counts only when it is set and non-empty
/// (<https://no-color.org>), and `--no-color` always counts.
#[must_use]
pub fn resolve_color(vars: &BTreeMap<String, String>, no_color_flag: bool) -> ColorMode {
    let env_no_color = vars.get("NO_COLOR").is_some_and(|v| !v.is_empty());
    if no_color_flag || env_no_color {
        ColorMode::Plain
    } else {
        ColorMode::Color
    }
}

/// The styles the views use.
#[derive(Debug, Clone, Copy)]
pub struct Styles {
    mode: ColorMode,
}

impl Styles {
    /// Styles for `mode`.
    #[must_use]
    pub fn new(mode: ColorMode) -> Self {
        Self { mode }
    }

    /// Whether moving parts (a spinner frame) may change between frames. With `NO_COLOR` the screen holds
    /// still, which is also what a screen reader or a log of the screen wants.
    #[must_use]
    pub fn animated(&self) -> bool {
        self.mode == ColorMode::Color
    }

    fn tint(&self, color: Color) -> Style {
        match self.mode {
            ColorMode::Color => Style::new().fg(color),
            ColorMode::Plain => Style::new(),
        }
    }

    /// The selected row: bold and reverse video (the `>` marker is drawn by the view).
    #[must_use]
    pub fn selected(&self) -> Style {
        Style::new().add_modifier(Modifier::BOLD | Modifier::REVERSED)
    }

    /// A pane title; the focused one is bold (it also carries a `[*]` marker).
    #[must_use]
    pub fn title(&self, focused: bool) -> Style {
        if focused {
            self.tint(Color::Cyan).add_modifier(Modifier::BOLD)
        } else {
            Style::new()
        }
    }

    /// Secondary text.
    #[must_use]
    pub fn dim(&self) -> Style {
        self.tint(Color::DarkGray)
    }

    /// A warning or a banner such as `[INSECURE TLS]`.
    #[must_use]
    pub fn warn(&self) -> Style {
        self.tint(Color::Yellow).add_modifier(Modifier::BOLD)
    }

    /// An error.
    #[must_use]
    pub fn error(&self) -> Style {
        self.tint(Color::Red).add_modifier(Modifier::BOLD)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vars(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect()
    }

    #[test]
    fn color_resolver_cases() {
        type Case<'a> = (&'a [(&'a str, &'a str)], bool, ColorMode);
        let cases: [Case; 7] = [
            (&[], false, ColorMode::Color),
            (&[("NO_COLOR", "1")], false, ColorMode::Plain),
            (&[("NO_COLOR", "anything")], false, ColorMode::Plain),
            // An empty NO_COLOR does not count.
            (&[("NO_COLOR", "")], false, ColorMode::Color),
            (&[], true, ColorMode::Plain),
            (&[("NO_COLOR", "")], true, ColorMode::Plain),
            // Other variables are irrelevant.
            (
                &[("TERM", "xterm"), ("COLORTERM", "truecolor")],
                false,
                ColorMode::Color,
            ),
        ];
        for (env, flag, want) in cases {
            assert_eq!(resolve_color(&vars(env), flag), want, "{env:?} {flag}");
        }
    }

    #[test]
    fn plain_mode_has_no_colours_but_keeps_emphasis() {
        let plain = Styles::new(ColorMode::Plain);
        for style in [plain.dim(), plain.warn(), plain.error(), plain.title(true)] {
            assert_eq!(style.fg, None);
        }
        assert!(plain.selected().add_modifier.contains(Modifier::REVERSED));
        assert!(plain.warn().add_modifier.contains(Modifier::BOLD));
        let colour = Styles::new(ColorMode::Color);
        assert_eq!(colour.warn().fg, Some(Color::Yellow));
    }
}
