//! The results pane: endpoint groups with model cards, the empty and failed states, and the rows
//! for ports that were open but not identified.

use llm_discovery::{Capability, DiscoveredModel, ModelFeature};
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::Line;
use ratatui::widgets::{Block, Paragraph, Wrap};

use crate::advice;
use crate::app::{App, Focus, ScanState, SelectionKey};
use crate::groups::{self, Group};
use crate::style::Styles;
use crate::ui;
use crate::view;

const MARK_WIDTH: usize = 2;
const CARD_INDENT: usize = 4;
const STAGES: [Capability; 5] = [
    Capability::Hints,
    Capability::HostAlive,
    Capability::PortSweep,
    Capability::Identify,
    Capability::Enrich,
];

/// The lines of one item and the key it selects as.
struct Item {
    key: Option<SelectionKey>,
    lines: Vec<Line<'static>>,
}

/// Adds `text`, wrapped to `width`, to `lines`: `first` before the first line, `rest` before the
/// others (the same width as `first`).
fn push_wrapped(
    lines: &mut Vec<Line<'static>>,
    first: &str,
    rest: &str,
    text: &str,
    width: usize,
    style: Style,
) {
    let room = width.saturating_sub(first.chars().count()).max(1);
    for (i, part) in view::wrap(text, room).into_iter().enumerate() {
        let prefix = if i == 0 { first } else { rest };
        lines.push(Line::styled(format!("{prefix}{part}"), style));
    }
}

fn mark(selected: bool) -> String {
    if selected {
        format!("{} ", view::SELECT_MARK)
    } else {
        " ".repeat(MARK_WIDTH)
    }
}

fn header_text(group: &Group, app: &App) -> String {
    let e = &group.view.endpoint;
    let fold = if group.view.collapsed {
        view::GROUP_CLOSED
    } else {
        view::GROUP_OPEN
    };
    let name = e
        .provider_name
        .as_deref()
        .or_else(|| e.provider.as_ref().map(llm_discovery::ProviderId::as_str))
        .unwrap_or("unknown");
    let who = match e.version.as_deref() {
        Some(v) => format!("{name} {v}"),
        None => name.to_owned(),
    };
    let mut text = format!(
        "{fold} {} · {} · {} · {}, {}",
        view::render_safe(&who),
        e.base_url.as_str().trim_end_matches('/'),
        view::models_count(group.total_models),
        view::auth_label(e.auth),
        view::tls_label(&e.tls),
    );
    if let Some(cached) = &group.view.cached {
        let seen = crate::clock::ago(app.now_unix, cached.last_seen_unix);
        text.push_str(" · ");
        text.push_str(&view::cached_label(&seen, cached.rechecked));
    }
    if group.view.not_found {
        text.push_str(" · ");
        text.push_str(view::NOT_FOUND);
    }
    text
}

fn feature_name(f: &ModelFeature) -> String {
    match f {
        ModelFeature::Chat => "chat".to_owned(),
        ModelFeature::Completion => "completion".to_owned(),
        ModelFeature::Embedding => "embedding".to_owned(),
        ModelFeature::Rerank => "rerank".to_owned(),
        ModelFeature::Vision => "vision".to_owned(),
        ModelFeature::Tools => "tools".to_owned(),
        ModelFeature::Reasoning => "reasoning".to_owned(),
        ModelFeature::Audio => "audio".to_owned(),
        ModelFeature::Other(s) => view::render_safe(s).into_owned(),
        _ => "other".to_owned(),
    }
}

/// The second line of a card: what the server told us about the model.
fn detail_text(model: &DiscoveredModel) -> String {
    let c = &model.card;
    let mut parts: Vec<String> = Vec::new();
    match (c.served_context_length, c.trained_context_length) {
        (Some(s), Some(t)) if s != t => parts.push(format!("ctx {s}/{t}")),
        (Some(n), _) | (None, Some(n)) => parts.push(format!("ctx {n}")),
        (None, None) => {}
    }
    for field in [&c.quantization, &c.parameter_size, &c.family, &c.format]
        .into_iter()
        .flatten()
    {
        parts.push(view::render_safe(field).into_owned());
    }
    if let Some(n) = c.size_bytes {
        parts.push(view::bytes_label(n));
    }
    if let Some(label) = view::load_label(c.load_state) {
        parts.push(label.to_owned());
    }
    if !c.features.is_empty() {
        let names: Vec<String> = c.features.iter().map(feature_name).collect();
        parts.push(names.join(","));
    }
    if c.remote == Some(true) {
        parts.push("remote".to_owned());
    }
    if parts.is_empty() {
        "no details".to_owned()
    } else {
        parts.join(" · ")
    }
}

fn group_items(group: &Group, app: &App, styles: &Styles, width: usize) -> Vec<Item> {
    let selection = app.selection.as_ref();
    let mut items = Vec::new();
    let header_key = group.header_key();
    let selected = selection == Some(&header_key);
    let style = if selected {
        styles.selected()
    } else if group.view.not_found {
        styles.dim()
    } else {
        Style::new()
    };
    let mut lines = Vec::new();
    push_wrapped(
        &mut lines,
        &mark(selected),
        &" ".repeat(MARK_WIDTH),
        &header_text(group, app),
        width,
        style,
    );
    // An endpoint with no models says why, once the scan can no longer be about to find some.
    if group.total_models == 0 {
        let hint = advice::zero_model_hint(&group.view.endpoint);
        if hint != advice::NO_MODELS || !app.scanning() {
            push_wrapped(
                &mut lines,
                &" ".repeat(CARD_INDENT),
                &" ".repeat(CARD_INDENT),
                &hint,
                width,
                styles.warn(),
            );
        }
    }
    items.push(Item {
        key: Some(header_key),
        lines,
    });
    if group.view.collapsed {
        return items;
    }
    for model in &group.models {
        let key = group.model_key(model);
        let selected = selection == Some(&key);
        let style = if selected {
            styles.selected()
        } else {
            Style::new()
        };
        let indent = " ".repeat(CARD_INDENT);
        let room = width.saturating_sub(CARD_INDENT + MARK_WIDTH);
        let id = view::middle_ellipsis(&view::render_safe(model.id()), room.max(1));
        let mut lines = vec![Line::styled(
            format!(
                "{}{}{id}",
                " ".repeat(CARD_INDENT - MARK_WIDTH),
                mark(selected)
            ),
            style,
        )];
        push_wrapped(
            &mut lines,
            &indent,
            &indent,
            &detail_text(model),
            width,
            if selected { style } else { styles.dim() },
        );
        items.push(Item {
            key: Some(key),
            lines,
        });
    }
    items
}

fn stages_off(app: &App) -> Vec<&'static str> {
    let Some(caps) = &app.scan_capabilities else {
        return Vec::new();
    };
    STAGES
        .into_iter()
        .filter(|s| !caps.contains(*s))
        .map(view::capability_label)
        .collect()
}

fn open_port_items(app: &App, width: usize, styles: &Styles) -> Vec<Item> {
    let identify_off = app
        .scan_capabilities
        .as_ref()
        .is_some_and(|c| !c.contains(Capability::Identify));
    if !identify_off {
        return Vec::new();
    }
    app.open_ports
        .iter()
        .filter(|(key, _)| !app.endpoints.contains_key(key))
        .map(|((ip, port), rtt)| {
            let addr = std::net::SocketAddr::new(*ip, *port).to_string();
            let mut lines = Vec::new();
            push_wrapped(
                &mut lines,
                &mark(false),
                &" ".repeat(MARK_WIDTH),
                &view::open_port_line(&addr, *rtt),
                width,
                styles.dim(),
            );
            Item { key: None, lines }
        })
        .collect()
}

fn empty_lines(
    app: &App,
    summary: &llm_discovery::ScanSummary,
    width: usize,
) -> Vec<Line<'static>> {
    let timed_out = app
        .stage_stats
        .get(&Capability::PortSweep)
        .map(|s| s.timed_out);
    let counts = view::EmptyCounts {
        hosts: summary.hosts,
        reachable: summary.hosts_alive,
        ports: summary.ports_probed,
        timed_out,
    };
    let text = view::empty_state(&counts, &stages_off(app), summary.cancelled);
    let mut lines = Vec::new();
    push_wrapped(&mut lines, "", "", &text, width, Style::new());
    lines
}

/// Everything the pane shows, one entry per line, and the line range of the selected item.
fn build(app: &App, styles: &Styles, width: usize) -> (Vec<Line<'static>>, Option<(usize, usize)>) {
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut selected = None;
    match &app.scan {
        ScanState::Idle => return (Vec::new(), None),
        ScanState::Running { progress, .. } => {
            for p in progress.values() {
                lines.push(Line::styled(
                    view::progress_text(view::capability_label(p.stage), p.done, p.total),
                    styles.dim(),
                ));
            }
        }
        ScanState::Failed(message) => {
            push_wrapped(&mut lines, "", "", message, width, styles.error());
        }
        ScanState::Done(_) => {}
    }
    let all = groups::groups(app);
    let mut items: Vec<Item> = all
        .iter()
        .flat_map(|g| group_items(g, app, styles, width))
        .collect();
    items.extend(open_port_items(app, width, styles));
    if let ScanState::Done(summary) = &app.scan {
        if items.is_empty() {
            lines.extend(empty_lines(app, summary, width));
        } else {
            let models: usize = all.iter().map(|g| g.total_models).sum();
            lines.push(Line::styled(
                view::done_line(all.len(), models),
                styles.dim(),
            ));
        }
    }
    for item in items {
        if item.key.is_some() && item.key.as_ref() == app.selection.as_ref() {
            selected = Some((lines.len(), lines.len() + item.lines.len()));
        }
        lines.extend(item.lines);
    }
    (lines, selected)
}

/// Draws the results pane, scrolling so the selection stays visible.
pub fn draw(frame: &mut Frame, area: Rect, app: &App, styles: &Styles) {
    let block = Block::bordered().title(ui::title(
        view::RESULTS,
        app.focus == Focus::Results,
        styles,
    ));
    if matches!(app.scan, ScanState::Idle) {
        frame.render_widget(
            Paragraph::new(ui::idle_lines(app, styles))
                .wrap(Wrap { trim: false })
                .block(block),
            area,
        );
        return;
    }
    let inner = block.inner(area);
    let (lines, selected) = build(app, styles, usize::from(inner.width));
    let height = usize::from(inner.height);
    let mut scroll = app.results_scroll.get();
    if let Some((start, end)) = selected {
        if start < scroll {
            scroll = start;
        } else if end > scroll + height {
            scroll = (end - height).min(start);
        }
    }
    scroll = scroll.min(lines.len().saturating_sub(height));
    app.results_scroll.set(scroll);
    let shown: Vec<Line<'static>> = lines.into_iter().skip(scroll).take(height).collect();
    frame.render_widget(Paragraph::new(shown).block(block), area);
}
