//! Terminal buffer/scrollback reading, ANSI stripping, scroll, selection, copy-mode motion/search, and PTY input.

use bytes::Bytes;

use super::super::super::api_helpers::encode_api_keys;
use super::super::responses::{encode_error, encode_success};
use super::pane_not_found;
use crate::api::types::{
    PaneCopyMotion, PaneCopyMotionParams, PaneCopySearchDirection, PaneCopySearchParams,
    PaneLinkActivateParams, PaneReadParams, PaneReadResult, PaneScrollParams,
    PaneSelectionReadParams, PaneSendInputParams, PaneSendKeysParams, PaneSendTextParams,
    PaneTarget, PaneTextPoint, PaneTextRange, ResponseResult,
};
use crate::app::App;

// ---------------------------------------------------------------------------
// Read-only screen, selection, copy-motion, and copy-search queries
// ---------------------------------------------------------------------------

impl App {
    pub(in crate::app::api) fn handle_pane_read(
        &mut self,
        id: String,
        params: PaneReadParams,
    ) -> String {
        let Some((ws_idx, pane_id)) = self.parse_pane_id(&params.pane_id) else {
            return pane_not_found(id, &params.pane_id);
        };
        let Some(public_pane_id) = self.public_pane_id(ws_idx, pane_id) else {
            return pane_not_found(id, &params.pane_id);
        };
        let Some(tab_idx) = self
            .state
            .workspaces
            .get(ws_idx)
            .and_then(|ws| ws.find_tab_index_for_pane(pane_id))
        else {
            return pane_not_found(id, &params.pane_id);
        };
        let Some((pane, workspace_id)) = self.lookup_runtime(ws_idx, pane_id) else {
            if let Some(terminal) = self.pane_terminal(ws_idx, pane_id).filter(|t| t.dormant) {
                let raw = terminal.effective_dormant_text().unwrap_or("");
                let text = if params.strip_ansi {
                    strip_ansi_codes(raw)
                } else {
                    raw.to_string()
                };
                return encode_success(
                    id,
                    ResponseResult::PaneRead {
                        read: PaneReadResult {
                            pane_id: public_pane_id,
                            workspace_id: self.public_workspace_id(ws_idx),
                            tab_id: self.public_tab_id(ws_idx, tab_idx).unwrap(),
                            source: params.source,
                            format: params.format,
                            text,
                            revision: terminal.revision,
                            truncated: false,
                        },
                    },
                );
            }
            return pane_not_found(id, &params.pane_id);
        };
        let snapshot = crate::app::api_helpers::read_terminal_snapshot(
            pane,
            params.source,
            params.format,
            params.lines,
        );

        encode_success(
            id,
            ResponseResult::PaneRead {
                read: PaneReadResult {
                    pane_id: public_pane_id,
                    workspace_id,
                    tab_id: self.public_tab_id(ws_idx, tab_idx).unwrap(),
                    source: params.source,
                    format: params.format,
                    text: snapshot.text,
                    revision: 0,
                    truncated: snapshot.truncated,
                },
            },
        )
    }

    pub(crate) fn pane_selection_text(
        &self,
        params: &PaneSelectionReadParams,
    ) -> Result<String, (&'static str, String)> {
        let Some((ws_idx, pane_id)) = self.parse_pane_id(&params.pane_id) else {
            return Err((
                "pane_not_found",
                format!("pane not found: {}", params.pane_id),
            ));
        };
        let Some(runtime) =
            self.state
                .runtime_for_pane_in_workspace(&self.terminal_runtimes, ws_idx, pane_id)
        else {
            if let Some((terminal, raw, inner_rect)) = self.dormant_pane_snapshot(ws_idx, pane_id) {
                let expected_rev = terminal.revision.saturating_mul(2);
                if params
                    .content_revision
                    .is_some_and(|revision| revision != expected_rev)
                {
                    return Err(("stale_content", "pane content changed".to_owned()));
                }
                return crate::ui::extract_dormant_selection_text(
                    raw,
                    inner_rect,
                    terminal.dormant_scroll_offset,
                    (params.anchor.row, params.anchor.col),
                    (params.cursor.row, params.cursor.col),
                )
                .ok_or_else(|| {
                    (
                        "selection_unavailable",
                        "selection text is unavailable".to_owned(),
                    )
                });
            }
            if self
                .state
                .workspaces
                .get(ws_idx)
                .and_then(|ws| ws.pane_state(pane_id))
                .is_some()
            {
                return Ok(String::new());
            }
            return Err((
                "pane_not_found",
                format!("pane not found: {}", params.pane_id),
            ));
        };
        let before = runtime.content_seq();
        if params
            .content_revision
            .is_some_and(|revision| revision != before || !before.is_multiple_of(2))
        {
            return Err(("stale_content", "pane content changed".to_owned()));
        }
        let selection = crate::selection::Selection::absolute_range(
            pane_id,
            (params.anchor.row, params.anchor.col),
            (params.cursor.row, params.cursor.col),
        );
        let Some(text) = runtime.extract_selection(&selection) else {
            return Err((
                "selection_unavailable",
                "selection text is unavailable".to_owned(),
            ));
        };
        if params.content_revision.is_some() && runtime.content_seq() != before {
            return Err(("stale_content", "pane content changed".to_owned()));
        }
        Ok(text)
    }

    pub(in crate::app::api) fn handle_pane_selection_read(
        &mut self,
        id: String,
        params: PaneSelectionReadParams,
    ) -> String {
        match self.pane_selection_text(&params) {
            Ok(text) => encode_success(
                id,
                ResponseResult::PaneSelection {
                    pane_id: params.pane_id,
                    text,
                },
            ),
            Err((code, message)) => encode_error(id, code, message),
        }
    }

    pub(in crate::app::api) fn handle_pane_copy_motion(
        &mut self,
        id: String,
        params: PaneCopyMotionParams,
    ) -> String {
        let Some((ws_idx, pane_id)) = self.parse_pane_id(&params.pane_id) else {
            return pane_not_found(id, &params.pane_id);
        };
        let Some(runtime) =
            self.state
                .runtime_for_pane_in_workspace(&self.terminal_runtimes, ws_idx, pane_id)
        else {
            if let Some((terminal, raw, inner_rect)) = self.dormant_pane_snapshot(ws_idx, pane_id) {
                let expected_rev = terminal.revision.saturating_mul(2);
                if params
                    .content_revision
                    .is_some_and(|revision| revision != expected_rev)
                {
                    return encode_error(id, "stale_content", "pane content changed");
                }
                let target = crate::ui::dormant_copy_motion_target(
                    raw,
                    inner_rect,
                    terminal.dormant_scroll_offset,
                    (params.cursor.row, params.cursor.col),
                    params.motion,
                );
                return encode_success(
                    id,
                    ResponseResult::PaneCopyMotion {
                        pane_id: params.pane_id,
                        cursor: PaneTextPoint {
                            row: target.row,
                            col: target.col,
                        },
                        content_revision: expected_rev,
                    },
                );
            }
            return pane_not_found(id, &params.pane_id);
        };
        let before = runtime.content_seq();
        if params
            .content_revision
            .is_some_and(|revision| revision != before || !before.is_multiple_of(2))
        {
            return encode_error(id, "stale_content", "pane content changed");
        }
        let target = match params.motion {
            PaneCopyMotion::LineEnd | PaneCopyMotion::FirstNonBlank => {
                let width = runtime
                    .terminal_dimensions()
                    .map_or(1, |(cols, _)| cols.max(1));
                let selection = crate::selection::Selection::absolute_range(
                    pane_id,
                    (params.cursor.row, 0),
                    (params.cursor.row, width.saturating_sub(1)),
                );
                let Some(text) = runtime.extract_selection(&selection) else {
                    return encode_error(
                        id,
                        "copy_motion_unavailable",
                        "terminal row is unavailable",
                    );
                };
                let col = match params.motion {
                    PaneCopyMotion::LineEnd => {
                        crate::copy_mode::last_character_col(&text).unwrap_or(0)
                    }
                    PaneCopyMotion::FirstNonBlank => {
                        crate::copy_mode::first_non_blank_col(&text).unwrap_or(0)
                    }
                    _ => unreachable!(),
                };
                crate::pane::TerminalTextPoint {
                    row: params.cursor.row,
                    col: col.min(width.saturating_sub(1)),
                }
            }
            PaneCopyMotion::NextWordStart
            | PaneCopyMotion::PreviousWordStart
            | PaneCopyMotion::NextWordEnd
            | PaneCopyMotion::NextBigWordStart
            | PaneCopyMotion::PreviousBigWordStart
            | PaneCopyMotion::NextBigWordEnd => {
                let motion = match params.motion {
                    PaneCopyMotion::NextWordStart => crate::pane::TerminalWordMotion::NextStart,
                    PaneCopyMotion::PreviousWordStart => {
                        crate::pane::TerminalWordMotion::PreviousStart
                    }
                    PaneCopyMotion::NextWordEnd => crate::pane::TerminalWordMotion::NextEnd,
                    PaneCopyMotion::NextBigWordStart => {
                        crate::pane::TerminalWordMotion::NextBigStart
                    }
                    PaneCopyMotion::PreviousBigWordStart => {
                        crate::pane::TerminalWordMotion::PreviousBigStart
                    }
                    PaneCopyMotion::NextBigWordEnd => crate::pane::TerminalWordMotion::NextBigEnd,
                    _ => unreachable!(),
                };
                runtime
                    .word_motion_target(params.cursor.row, params.cursor.col, motion)
                    .unwrap_or(crate::pane::TerminalTextPoint {
                        row: params.cursor.row,
                        col: params.cursor.col,
                    })
            }
            PaneCopyMotion::PreviousParagraph | PaneCopyMotion::NextParagraph => runtime
                .paragraph_motion_target(
                    params.cursor.row,
                    if params.motion == PaneCopyMotion::PreviousParagraph {
                        -1
                    } else {
                        1
                    },
                )
                .map(|target| crate::pane::TerminalTextPoint {
                    row: target.row,
                    col: params.cursor.col,
                })
                .unwrap_or(crate::pane::TerminalTextPoint {
                    row: params.cursor.row,
                    col: params.cursor.col,
                }),
        };
        let after = runtime.content_seq();
        if params.content_revision.is_some() && after != before {
            return encode_error(id, "stale_content", "pane content changed");
        }
        encode_success(
            id,
            ResponseResult::PaneCopyMotion {
                pane_id: params.pane_id,
                cursor: PaneTextPoint {
                    row: target.row,
                    col: target.col,
                },
                content_revision: after,
            },
        )
    }

    pub(in crate::app::api) fn handle_pane_copy_search(
        &mut self,
        id: String,
        params: PaneCopySearchParams,
    ) -> String {
        let Some((ws_idx, pane_id)) = self.parse_pane_id(&params.pane_id) else {
            return pane_not_found(id, &params.pane_id);
        };
        const MAX_QUERY_BYTES: usize = 4096;
        const MAX_RETURNED_MATCHES: usize = 1024;
        if params.query.len() > MAX_QUERY_BYTES {
            return encode_error(id, "query_too_large", "copy search query is too large");
        }
        let Some(runtime) =
            self.state
                .runtime_for_pane_in_workspace(&self.terminal_runtimes, ws_idx, pane_id)
        else {
            if let Some((terminal, raw, inner_rect)) = self.dormant_pane_snapshot(ws_idx, pane_id) {
                let expected_rev = terminal.revision.saturating_mul(2);
                if expected_rev != params.content_revision {
                    return encode_error(id, "stale_content", "pane content changed");
                }
                let previous = params.previous.map(|prev| {
                    (
                        (prev.start.row, prev.start.col),
                        (prev.end.row, prev.end.col),
                    )
                });
                let (matches, total, current, current_global) = crate::ui::search_dormant_text(
                    raw,
                    inner_rect,
                    terminal.dormant_scroll_offset,
                    &params.query,
                    params.query.chars().any(char::is_uppercase),
                    params.direction == PaneCopySearchDirection::Forward,
                    (params.cursor.row, params.cursor.col),
                    previous,
                    MAX_RETURNED_MATCHES,
                );
                return encode_success(
                    id,
                    ResponseResult::PaneCopySearch {
                        pane_id: params.pane_id,
                        content_revision: expected_rev,
                        matches,
                        total: u64::try_from(total).unwrap_or(u64::MAX),
                        current: current.and_then(|index| u32::try_from(index).ok()),
                        current_global: current_global.and_then(|index| u64::try_from(index).ok()),
                    },
                );
            }
            return pane_not_found(id, &params.pane_id);
        };
        let before = runtime.content_seq();
        if before != params.content_revision || !before.is_multiple_of(2) {
            return encode_error(id, "stale_content", "pane content changed");
        }
        let cursor = crate::pane::TerminalTextPoint {
            row: params.cursor.row,
            col: params.cursor.col,
        };
        let previous = params.previous.map(|previous| {
            (
                crate::pane::TerminalTextPoint {
                    row: previous.start.row,
                    col: previous.start.col,
                },
                crate::pane::TerminalTextPoint {
                    row: previous.end.row,
                    col: previous.end.col,
                },
            )
        });
        let direction = match params.direction {
            PaneCopySearchDirection::Forward => crate::pane::TerminalSearchDirection::Forward,
            PaneCopySearchDirection::Backward => crate::pane::TerminalSearchDirection::Backward,
        };
        let result = runtime.search_text_window(
            &params.query,
            params.query.chars().any(char::is_uppercase),
            direction,
            cursor,
            previous,
            MAX_RETURNED_MATCHES,
        );
        let after = runtime.content_seq();
        if after != before || !after.is_multiple_of(2) {
            return encode_error(id, "stale_content", "pane content changed");
        }
        let matches = result
            .matches
            .into_iter()
            .map(|text_match| PaneTextRange {
                start: PaneTextPoint {
                    row: text_match.start.row,
                    col: text_match.start.col,
                },
                end: PaneTextPoint {
                    row: text_match.end.row,
                    col: text_match.end.col,
                },
            })
            .collect();
        encode_success(
            id,
            ResponseResult::PaneCopySearch {
                pane_id: params.pane_id,
                content_revision: after,
                matches,
                total: u64::try_from(result.total).unwrap_or(u64::MAX),
                current: result.current.and_then(|index| u32::try_from(index).ok()),
                current_global: result
                    .current_global
                    .and_then(|index| u64::try_from(index).ok()),
            },
        )
    }
}

// ---------------------------------------------------------------------------
// Viewport scroll, screen clear, scrollback editor, and PTY input injection
// ---------------------------------------------------------------------------

impl App {
    pub(in crate::app::api) fn handle_pane_scroll(
        &mut self,
        id: String,
        params: PaneScrollParams,
    ) -> String {
        let Some((ws_idx, pane_id)) = self.parse_pane_id(&params.pane_id) else {
            return pane_not_found(id, &params.pane_id);
        };
        let requested_offset = usize::try_from(params.offset_from_bottom).unwrap_or(usize::MAX);
        if let Some(runtime) =
            self.state
                .runtime_for_pane_in_workspace(&self.terminal_runtimes, ws_idx, pane_id)
        {
            runtime.set_scroll_offset_from_bottom(requested_offset);
        } else if let Some(terminal_id) = self
            .state
            .workspaces
            .get(ws_idx)
            .and_then(|ws| ws.pane_state(pane_id))
            .map(|p| p.attached_terminal_id.clone())
        {
            let pane_scrollbars = self.state.pane_scrollbars;
            let view_pane_area = self
                .state
                .view
                .pane_infos
                .iter()
                .find(|info| info.id == pane_id)
                .map(|info| {
                    ratatui::layout::Rect::new(
                        info.inner_rect.x,
                        info.inner_rect.y,
                        info.inner_rect
                            .width
                            .saturating_add(u16::from(info.scrollbar_rect.is_some())),
                        info.inner_rect.height,
                    )
                })
                .filter(|rect| rect.width > 0 && rect.height > 0);
            let Some(terminal) = self
                .state
                .terminals
                .get_mut(&terminal_id)
                .filter(|t| t.dormant && t.effective_dormant_text().is_some())
            else {
                return pane_not_found(id, &params.pane_id);
            };
            let rect = terminal
                .dormant_inner_rect()
                .or(view_pane_area)
                .unwrap_or_else(|| ratatui::layout::Rect::new(0, 0, 80, 24));
            let mut mutated = false;
            if let Some(raw) = terminal.effective_dormant_text().map(str::to_owned) {
                let (_, _, metrics) = crate::ui::dormant_pane_layout_and_metrics(
                    &raw,
                    rect,
                    pane_scrollbars,
                    requested_offset,
                );
                let clamped = metrics.offset_from_bottom;
                if terminal.dormant_scroll_offset != clamped {
                    terminal.dormant_scroll_offset = clamped;
                    terminal.revision = terminal.revision.saturating_add(1);
                    mutated = true;
                }
                if terminal.maybe_expand_dormant_history(
                    metrics.offset_from_bottom,
                    metrics.max_offset_from_bottom,
                    metrics.viewport_rows,
                ) {
                    if requested_offset > metrics.max_offset_from_bottom {
                        if let Some(expanded_raw) = terminal.effective_dormant_text() {
                            let (_, _, expanded_metrics) =
                                crate::ui::dormant_pane_layout_and_metrics(
                                    expanded_raw,
                                    rect,
                                    pane_scrollbars,
                                    requested_offset,
                                );
                            terminal.dormant_scroll_offset = expanded_metrics.offset_from_bottom;
                        }
                    }
                    mutated = true;
                }
            }
            if mutated {
                self.render_dirty.request_generic();
                self.render_notify.notify_one();
            }
        } else {
            return pane_not_found(id, &params.pane_id);
        }
        let Some(pane) = self.pane_info(ws_idx, pane_id) else {
            return pane_not_found(id, &params.pane_id);
        };
        encode_success(id, ResponseResult::PaneInfo { pane })
    }

    pub(in crate::app::api) fn handle_pane_clear(
        &mut self,
        id: String,
        target: PaneTarget,
    ) -> String {
        let Some((ws_idx, pane_id)) = self.parse_pane_id(&target.pane_id) else {
            return pane_not_found(id, &target.pane_id);
        };
        let Some(runtime) =
            self.state
                .runtime_for_pane_in_workspace(&self.terminal_runtimes, ws_idx, pane_id)
        else {
            return pane_not_found(id, &target.pane_id);
        };
        match runtime.clear_screen() {
            Ok(()) => encode_success(id, ResponseResult::Ok {}),
            Err(err) => encode_error(id, "pane_clear_failed", err.to_string()),
        }
    }

    pub(in crate::app::api) fn handle_pane_edit_scrollback(
        &mut self,
        id: String,
        target: PaneTarget,
    ) -> String {
        let Some((ws_idx, pane_id)) = self.parse_pane_id(&target.pane_id) else {
            return pane_not_found(id, &target.pane_id);
        };
        let is_focused = self.state.active == Some(ws_idx)
            && self
                .state
                .workspaces
                .get(ws_idx)
                .and_then(crate::workspace::Workspace::focused_pane_id)
                == Some(pane_id);
        if !is_focused {
            return encode_error(id, "stale_pane_target", "pane is no longer focused");
        }
        match self.open_focused_scrollback_in_editor() {
            Ok(()) => encode_success(id, ResponseResult::Ok {}),
            Err(err) => encode_error(id, "scrollback_editor_failed", err.to_string()),
        }
    }

    pub(in crate::app::api) fn handle_pane_send_text(
        &mut self,
        id: String,
        params: PaneSendTextParams,
    ) -> String {
        let Some((ws_idx, pane_id)) = self.parse_pane_id(&params.pane_id) else {
            return pane_not_found(id, &params.pane_id);
        };
        let Some(runtime) = self.lookup_runtime_sender(ws_idx, pane_id) else {
            return pane_not_found(id, &params.pane_id);
        };
        if let Err(err) = runtime.try_send_bytes(Bytes::from(params.text)) {
            return encode_error(id, "pane_send_failed", err.to_string());
        }

        encode_success(id, ResponseResult::Ok {})
    }

    pub(in crate::app::api) fn handle_pane_send_input(
        &mut self,
        id: String,
        params: PaneSendInputParams,
    ) -> String {
        let Some((ws_idx, pane_id)) = self.parse_pane_id(&params.pane_id) else {
            return pane_not_found(id, &params.pane_id);
        };
        let Some(runtime) = self.lookup_runtime_sender(ws_idx, pane_id) else {
            return pane_not_found(id, &params.pane_id);
        };
        let bytes = match super::super::super::api_helpers::encode_api_input(
            runtime,
            &params.text,
            &params.keys,
        ) {
            Ok(bytes) => bytes,
            Err(key) => return encode_error(id, "invalid_key", format!("unsupported key {key}")),
        };
        if let Err(err) = runtime.validate_input_submission(&bytes) {
            return encode_error(id, "pane_send_failed", err.to_string());
        }
        if let Err(err) = runtime.try_send_bytes(Bytes::from(bytes)) {
            return encode_error(id, "pane_send_failed", err.to_string());
        }

        encode_success(id, ResponseResult::Ok {})
    }

    pub(in crate::app::api) fn handle_pane_send_keys(
        &mut self,
        id: String,
        params: PaneSendKeysParams,
    ) -> String {
        let Some((ws_idx, pane_id)) = self.parse_pane_id(&params.pane_id) else {
            return pane_not_found(id, &params.pane_id);
        };
        let Some(runtime) = self.lookup_runtime_sender(ws_idx, pane_id) else {
            return pane_not_found(id, &params.pane_id);
        };
        let encoded_keys = match encode_api_keys(runtime, &params.keys) {
            Ok(encoded_keys) => encoded_keys,
            Err(key) => return encode_error(id, "invalid_key", format!("unsupported key {key}")),
        };
        for bytes in encoded_keys.into_iter().filter(|bytes| !bytes.is_empty()) {
            if let Err(err) = runtime.try_send_bytes(Bytes::from(bytes)) {
                return encode_error(id, "pane_send_failed", err.to_string());
            }
        }

        encode_success(id, ResponseResult::Ok {})
    }

    pub(in crate::app::api) fn handle_pane_link_resolve(
        &mut self,
        id: String,
        params: PaneLinkActivateParams,
    ) -> String {
        match self.read_checked_pane_link(
            &id,
            &params,
            "resolution",
            |runtime, col, row| {
                runtime.link_regions_at(col, row, crate::app::actions::url_byte_range)
            },
            |raw, inner_rect, offset, col, row| {
                crate::ui::resolve_dormant_link_at(
                    raw,
                    inner_rect,
                    offset,
                    col,
                    row,
                    crate::app::actions::url_byte_range,
                )
                .1
            },
        ) {
            Ok((_, regions)) => encode_success(id, ResponseResult::PaneLinkResolved { regions }),
            Err(error) => error,
        }
    }

    pub(in crate::app::api) fn handle_pane_link_activate(
        &mut self,
        id: String,
        params: PaneLinkActivateParams,
    ) -> String {
        let (_, url) = match self.read_checked_pane_link(
            &id,
            &params,
            "activation",
            |runtime, col, row| {
                runtime
                    .link_target_at(col, row)
                    .and_then(crate::app::actions::url_from_link_target)
            },
            |raw, inner_rect, offset, col, row| {
                crate::ui::resolve_dormant_link_at(
                    raw,
                    inner_rect,
                    offset,
                    col,
                    row,
                    crate::app::actions::url_byte_range,
                )
                .0
                .and_then(|u| crate::app::actions::safe_web_url(&u).map(ToOwned::to_owned))
            },
        ) {
            Ok(value) => value,
            Err(error) => return error,
        };
        encode_success(
            id,
            ResponseResult::PaneLinkActivated {
                url,
                handled: false,
            },
        )
    }

    fn read_checked_pane_link<T>(
        &self,
        id: &str,
        params: &PaneLinkActivateParams,
        operation: &str,
        read: impl FnOnce(&crate::terminal::TerminalRuntime, u16, u16) -> T,
        read_dormant: impl FnOnce(&str, ratatui::layout::Rect, usize, u16, u16) -> T,
    ) -> Result<(crate::layout::PaneId, T), String> {
        let error = |code, message: &str| encode_error(id.to_owned(), code, message);
        let Some((ws_idx, pane_id)) = self.parse_pane_id(&params.pane_id) else {
            return Err(error("pane_not_found", "pane not found"));
        };
        if !self.state.pane_visible_on_active_surface(ws_idx, pane_id) {
            return Err(error("stale_target", "pane is no longer visible"));
        }
        let Some(runtime) =
            self.state
                .runtime_for_pane_in_workspace(&self.terminal_runtimes, ws_idx, pane_id)
        else {
            if let Some((terminal, raw, inner_rect)) = self.dormant_pane_snapshot(ws_idx, pane_id) {
                let (_, _, metrics) = crate::ui::dormant_pane_layout_and_metrics(
                    raw,
                    inner_rect,
                    false,
                    terminal.dormant_scroll_offset,
                );
                let current_offset = Some(metrics.offset_from_bottom as u64);
                if params
                    .offset_from_bottom
                    .is_some_and(|expected| current_offset != Some(expected))
                {
                    return Err(error(
                        "stale_content",
                        &format!("pane viewport changed before link {operation}"),
                    ));
                }
                let expected_rev = terminal.revision.saturating_mul(2);
                if params
                    .content_revision
                    .is_some_and(|expected| expected != expected_rev)
                {
                    return Err(error(
                        "stale_content",
                        &format!("pane content changed before link {operation}"),
                    ));
                }
                let value = read_dormant(
                    raw,
                    inner_rect,
                    terminal.dormant_scroll_offset,
                    params.col,
                    params.viewport_row,
                );
                return Ok((pane_id, value));
            }
            return Err(error("pane_not_found", "pane runtime not found"));
        };
        let current_offset = runtime
            .scroll_metrics()
            .map(|metrics| metrics.offset_from_bottom as u64);
        if params
            .offset_from_bottom
            .is_some_and(|expected| current_offset != Some(expected))
        {
            return Err(error(
                "stale_content",
                &format!("pane viewport changed before link {operation}"),
            ));
        }
        let content_revision = runtime.content_seq();
        if content_revision % 2 != 0
            || params
                .content_revision
                .is_some_and(|expected| expected != content_revision)
        {
            return Err(error(
                "stale_content",
                &format!("pane content changed before link {operation}"),
            ));
        }
        let value = read(runtime, params.col, params.viewport_row);
        if runtime.content_seq() != content_revision
            || runtime
                .scroll_metrics()
                .map(|metrics| metrics.offset_from_bottom as u64)
                != current_offset
        {
            return Err(error(
                "stale_content",
                &format!("pane content or viewport changed during link {operation}"),
            ));
        }
        Ok((pane_id, value))
    }
}

pub(crate) fn strip_ansi_codes(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            match chars.peek().copied() {
                Some('[') => {
                    let _ = chars.next();
                    for c in chars.by_ref() {
                        if ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    let _ = chars.next();
                    while let Some(c) = chars.next() {
                        if c == '\x07' {
                            break;
                        }
                        if c == '\x1b' && chars.peek() == Some(&'\\') {
                            let _ = chars.next();
                            break;
                        }
                    }
                }
                Some('(' | ')' | '*' | '+') => {
                    let _ = chars.next();
                    let _ = chars.next();
                }
                _ => {}
            }
        } else {
            out.push(ch);
        }
    }
    out
}
