//! Zero-PTY dormant transcript view, progressive upward history loading, and lazy OSC 777 folds.
//!
//! Fold payloads stay raw Base64 until expanded via `OnceLock` so headless streaming ticks
//! do not decode collapsed tool details on every update, while `inner_size` tracks the
//! rendered viewport atomically for lock-free read-side hit testing.

use std::collections::BTreeSet;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::OnceLock;

use super::TerminalState;

const DORMANT_INITIAL_TAIL_LINES: usize = 600;
const DORMANT_FOLD_OSC_PREFIX: &str = "\x1b]777;fold;";

#[derive(Debug)]
pub(super) struct DormantTranscriptView {
    entries: Vec<DormantTranscriptEntry>,
    rendered_text: Option<String>,
    line_fold_ids: Vec<Option<u32>>,
    tail_lines_cap: usize,
    omitted_entries: usize,
    expanded_folds: BTreeSet<u32>,
    inner_size: AtomicU32,
}

#[derive(Debug, Clone)]
enum DormantTranscriptEntry {
    Plain(String),
    Fold {
        id: u32,
        summary: String,
        detail_b64: Box<str>,
        decoded_lines: OnceLock<Vec<String>>,
    },
}

impl DormantTranscriptView {
    pub(super) fn new() -> Self {
        Self {
            entries: Vec::new(),
            rendered_text: None,
            line_fold_ids: Vec::new(),
            tail_lines_cap: DORMANT_INITIAL_TAIL_LINES,
            omitted_entries: 0,
            expanded_folds: BTreeSet::new(),
            inner_size: AtomicU32::new(0),
        }
    }
}

fn is_plausible_fold_base64(b64_str: &str) -> bool {
    !b64_str.is_empty()
        && b64_str.len().is_multiple_of(4)
        && b64_str
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'='))
}

fn decode_dormant_fold_detail<'a>(
    detail_b64: &str,
    cache: &'a OnceLock<Vec<String>>,
) -> &'a [String] {
    cache
        .get_or_init(|| {
            use base64::{engine::general_purpose::STANDARD, Engine as _};

            let Ok(bytes) = STANDARD.decode(detail_b64) else {
                return Vec::new();
            };
            let decoded = String::from_utf8_lossy(&bytes);
            decoded
                .split('\n')
                .map(|ln| ln.strip_suffix('\r').unwrap_or(ln).to_string())
                .collect()
        })
        .as_slice()
}

fn parse_dormant_transcript_entries(raw: &str) -> Vec<DormantTranscriptEntry> {
    let mut raw_lines: Vec<&str> = raw.split('\n').collect();
    if raw_lines.len() > 1 && raw_lines.last().is_some_and(|line| line.is_empty()) {
        raw_lines.pop();
    }
    let mut entries = Vec::with_capacity(raw_lines.len());
    for raw_line in raw_lines {
        let clean = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if let Some(after_prefix) = clean.strip_prefix(DORMANT_FOLD_OSC_PREFIX) {
            if let Some((osc_body, summary_rest)) = after_prefix.split_once('\x07') {
                if let Some((id_str, b64_str)) = osc_body.split_once(';') {
                    if let Ok(id) = id_str.parse::<u32>() {
                        if is_plausible_fold_base64(b64_str) {
                            entries.push(DormantTranscriptEntry::Fold {
                                id,
                                summary: summary_rest.to_string(),
                                detail_b64: b64_str.into(),
                                decoded_lines: OnceLock::new(),
                            });
                            continue;
                        }
                    }
                }
            }
        }
        entries.push(DormantTranscriptEntry::Plain(clean.to_string()));
    }
    entries
}

fn format_dormant_fold_summary(summary: &str) -> String {
    if let Some(rest) = summary.strip_prefix("  ") {
        format!("  {rest}")
    } else {
        format!("  {summary}")
    }
}

fn dormant_text_prefers_cjk(raw: &str) -> bool {
    raw.chars()
        .any(|ch| ('\u{4e00}'..='\u{9fff}').contains(&ch))
}

/// Extract the stable member identity prefix from dormant transcript header line 0.
///
/// Header line 0 has the form `\x1b[1;36m<workgroup>/<agent>\x1b[0m  \x1b[2m<model> · <steps>\x1b[0m`
/// (or without the dim metadata suffix when model and step count are absent). Comparing only the
/// leading identity segment keeps scroll position, upward history cap, and expanded folds intact
/// as live tool-call counts increment or UI language toggles, while still resetting view state
/// whenever a pane switches to a different member.
fn dormant_header_identity(line: &str) -> &str {
    let trimmed = line.trim();
    let without_dim = trimmed
        .split_once("\x1b[2m")
        .map_or(trimmed, |(head, _)| head);
    let without_double_space = without_dim
        .split_once("  ")
        .map_or(without_dim, |(head, _)| head);
    let without_dot = without_double_space
        .split_once(" · ")
        .map_or(without_double_space, |(head, _)| head);
    let identity = without_dot.trim();
    if identity.is_empty() {
        trimmed
    } else {
        identity
    }
}

impl TerminalState {
    pub fn effective_dormant_text(&self) -> Option<&str> {
        self.dormant_view
            .rendered_text
            .as_deref()
            .or(self.dormant_text.as_deref())
    }

    pub fn clear_dormant_state(&mut self) {
        self.dormant = false;
        self.dormant_text = None;
        self.dormant_view.entries.clear();
        self.dormant_view.rendered_text = None;
        self.dormant_view.line_fold_ids.clear();
        self.dormant_scroll_offset = 0;
        self.dormant_view.tail_lines_cap = DORMANT_INITIAL_TAIL_LINES;
        self.dormant_view.omitted_entries = 0;
        self.dormant_view.expanded_folds.clear();
        self.dormant_active_fold = None;
    }

    fn rebuild_dormant_rendered_view(&mut self) {
        if self.dormant_text.is_none() {
            self.dormant_view.rendered_text = None;
            self.dormant_view.line_fold_ids.clear();
            self.dormant_view.omitted_entries = 0;
            return;
        }
        let total = self.dormant_view.entries.len();
        if total == 0 {
            self.dormant_view.rendered_text = Some(String::new());
            self.dormant_view.line_fold_ids.clear();
            self.dormant_view.omitted_entries = 0;
            return;
        }
        let is_cjk = self
            .dormant_text
            .as_deref()
            .is_some_and(dormant_text_prefers_cjk);
        let header_len = if total >= 2
            && matches!(
                self.dormant_view.entries.get(1),
                Some(DormantTranscriptEntry::Plain(s)) if s.is_empty()
            ) {
            2
        } else {
            1
        };
        let body_len = total.saturating_sub(header_len);
        let (body_start, omitted) = if body_len > self.dormant_view.tail_lines_cap {
            let cut = header_len + (body_len - self.dormant_view.tail_lines_cap);
            (cut, cut - header_len)
        } else {
            (header_len, 0)
        };
        self.dormant_view.omitted_entries = omitted;

        let mut out_lines = Vec::with_capacity(total.saturating_sub(omitted) + 8);
        let mut fold_ids = Vec::with_capacity(total.saturating_sub(omitted) + 8);

        for entry in &self.dormant_view.entries[..header_len] {
            match entry {
                DormantTranscriptEntry::Plain(s) => {
                    if s.is_empty() {
                        out_lines.push(String::new());
                    } else {
                        out_lines.push(format!("  {s}"));
                    }
                    fold_ids.push(None);
                }
                DormantTranscriptEntry::Fold { id, summary, .. } => {
                    out_lines.push(format_dormant_fold_summary(summary));
                    fold_ids.push(Some(*id));
                }
            }
        }

        if omitted > 0 {
            if is_cjk {
                out_lines.push(format!(
                    "  \x1b[2m↑ 向上滚动加载更早记录（已省略前 {omitted} 行）\x1b[0m"
                ));
            } else {
                out_lines.push(format!(
                    "  \x1b[2m↑ Scroll up to load earlier turns ({omitted} earlier lines)\x1b[0m"
                ));
            }
            fold_ids.push(None);
            out_lines.push(String::new());
            fold_ids.push(None);
        }

        for entry in &self.dormant_view.entries[body_start..] {
            match entry {
                DormantTranscriptEntry::Plain(s) => {
                    if s.is_empty() {
                        out_lines.push(String::new());
                    } else {
                        out_lines.push(format!("  {s}"));
                    }
                    fold_ids.push(None);
                }
                DormantTranscriptEntry::Fold {
                    id,
                    summary,
                    detail_b64,
                    decoded_lines,
                } => {
                    let is_open = self.dormant_view.expanded_folds.contains(id);
                    out_lines.push(format_dormant_fold_summary(summary));
                    fold_ids.push(Some(*id));
                    if is_open {
                        for detail in decode_dormant_fold_detail(detail_b64, decoded_lines) {
                            if detail.is_empty() {
                                out_lines.push(String::new());
                            } else if detail.starts_with("    ") {
                                out_lines.push(detail.clone());
                            } else {
                                out_lines.push(format!("  {detail}"));
                            }
                            fold_ids.push(None);
                        }
                    }
                }
            }
        }

        let mut joined = out_lines.join("\n");
        joined.push('\n');
        self.dormant_view.rendered_text = Some(joined);
        self.dormant_view.line_fold_ids = fold_ids;
    }

    pub fn update_dormant_text(&mut self, next_text: String) {
        if self.dormant_text.as_deref() == Some(next_text.as_str()) {
            return;
        }
        let same_header = self
            .dormant_text
            .as_deref()
            .and_then(|s| s.lines().next())
            .zip(next_text.lines().next())
            .is_some_and(|(prev_head, next_head)| {
                dormant_header_identity(prev_head) == dormant_header_identity(next_head)
            });
        let prev_rendered_lines = self.dormant_view.line_fold_ids.len();
        self.dormant_text = Some(next_text);
        self.dormant_view.entries =
            parse_dormant_transcript_entries(self.dormant_text.as_deref().unwrap_or(""));
        if !same_header {
            self.dormant_scroll_offset = 0;
            self.dormant_view.tail_lines_cap = DORMANT_INITIAL_TAIL_LINES;
            self.dormant_view.expanded_folds.clear();
            self.dormant_active_fold = None;
        }
        self.rebuild_dormant_rendered_view();
        if same_header && self.dormant_scroll_offset > 0 && prev_rendered_lines > 0 {
            let next_rendered_lines = self.dormant_view.line_fold_ids.len();
            if next_rendered_lines >= prev_rendered_lines {
                self.dormant_scroll_offset = self
                    .dormant_scroll_offset
                    .saturating_add(next_rendered_lines - prev_rendered_lines);
            } else {
                self.dormant_scroll_offset = self
                    .dormant_scroll_offset
                    .saturating_sub(prev_rendered_lines - next_rendered_lines);
            }
        }
        self.revision = self.revision.saturating_add(1);
    }

    pub fn maybe_expand_dormant_history(
        &mut self,
        offset_from_bottom: usize,
        max_offset: usize,
        viewport_rows: usize,
    ) -> bool {
        if self.dormant_view.omitted_entries == 0 {
            return false;
        }
        let threshold = viewport_rows.saturating_mul(2).max(16);
        if offset_from_bottom.saturating_add(threshold) < max_offset {
            return false;
        }
        self.dormant_view.tail_lines_cap = if (max_offset > 0 && offset_from_bottom >= max_offset)
            || self.dormant_view.tail_lines_cap >= 5400
        {
            usize::MAX
        } else {
            self.dormant_view.tail_lines_cap.saturating_mul(3).max(1800)
        };
        self.rebuild_dormant_rendered_view();
        self.revision = self.revision.saturating_add(1);
        true
    }

    pub fn expand_all_dormant_history(&mut self) -> bool {
        if self.dormant_view.omitted_entries == 0 {
            return false;
        }
        self.dormant_view.tail_lines_cap = usize::MAX;
        self.rebuild_dormant_rendered_view();
        self.revision = self.revision.saturating_add(1);
        true
    }

    pub fn dormant_fold_id_at_line(&self, line_index: usize) -> Option<u32> {
        self.dormant_view
            .line_fold_ids
            .get(line_index)
            .copied()
            .flatten()
    }

    pub fn toggle_dormant_fold(&mut self, fold_id: u32) -> bool {
        let exists = self.dormant_view.entries.iter().any(
            |entry| matches!(entry, DormantTranscriptEntry::Fold { id, .. } if *id == fold_id),
        );
        if !exists {
            return false;
        }
        self.dormant_active_fold = Some(fold_id);
        if !self.dormant_view.expanded_folds.remove(&fold_id) {
            self.dormant_view.expanded_folds.insert(fold_id);
        }
        self.rebuild_dormant_rendered_view();
        self.revision = self.revision.saturating_add(1);
        true
    }

    pub fn step_dormant_active_fold(
        &mut self,
        forward: bool,
        visible_range: Range<usize>,
    ) -> Option<usize> {
        let rendered_folds: Vec<(usize, u32)> = self
            .dormant_view
            .line_fold_ids
            .iter()
            .enumerate()
            .filter_map(|(line_idx, maybe_id)| maybe_id.map(|id| (line_idx, id)))
            .collect();
        if rendered_folds.is_empty() {
            return None;
        }
        let next_choice = if let Some(curr_id) = self.dormant_active_fold {
            if let Some(pos) = rendered_folds.iter().position(|&(_, id)| id == curr_id) {
                let next_pos = if forward {
                    (pos + 1).min(rendered_folds.len() - 1)
                } else {
                    pos.saturating_sub(1)
                };
                rendered_folds[next_pos]
            } else if forward {
                rendered_folds
                    .iter()
                    .copied()
                    .find(|&(idx, _)| visible_range.contains(&idx))
                    .unwrap_or(rendered_folds[0])
            } else {
                rendered_folds
                    .iter()
                    .rev()
                    .copied()
                    .find(|&(idx, _)| visible_range.contains(&idx))
                    .unwrap_or(*rendered_folds.last().expect("non-empty"))
            }
        } else if forward {
            rendered_folds
                .iter()
                .copied()
                .find(|&(idx, _)| visible_range.contains(&idx))
                .unwrap_or(rendered_folds[0])
        } else {
            rendered_folds
                .iter()
                .rev()
                .copied()
                .find(|&(idx, _)| visible_range.contains(&idx))
                .unwrap_or(*rendered_folds.last().expect("non-empty"))
        };
        self.dormant_active_fold = Some(next_choice.1);
        self.rebuild_dormant_rendered_view();
        self.revision = self.revision.saturating_add(1);
        Some(next_choice.0)
    }

    pub fn toggle_all_dormant_folds(&mut self) -> bool {
        let all_ids: Vec<u32> = self
            .dormant_view
            .entries
            .iter()
            .filter_map(|entry| match entry {
                DormantTranscriptEntry::Fold { id, .. } => Some(*id),
                DormantTranscriptEntry::Plain(_) => None,
            })
            .collect();
        if all_ids.is_empty() {
            return false;
        }
        if self.dormant_view.expanded_folds.len() < all_ids.len() {
            self.dormant_view.expanded_folds.extend(all_ids);
        } else {
            self.dormant_view.expanded_folds.clear();
        }
        self.rebuild_dormant_rendered_view();
        self.revision = self.revision.saturating_add(1);
        true
    }

    pub fn record_dormant_inner_size(&self, width: u16, height: u16) {
        if width > 0 && height > 0 {
            let packed = (u32::from(width) << 16) | u32::from(height);
            self.dormant_view
                .inner_size
                .store(packed, Ordering::Relaxed);
        }
    }

    pub fn dormant_inner_rect(&self) -> Option<ratatui::layout::Rect> {
        let packed = self.dormant_view.inner_size.load(Ordering::Relaxed);
        let width = (packed >> 16) as u16;
        let height = (packed & 0xFFFF) as u16;
        (width > 0 && height > 0).then(|| ratatui::layout::Rect::new(0, 0, width, height))
    }
}
