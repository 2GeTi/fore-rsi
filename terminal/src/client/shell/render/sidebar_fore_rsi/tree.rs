// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the Herdr and ForeRSI projects

//! Sidebar navigation tree projection, ForeRSI seat consolidation, member semantics, and truncation.

use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap, HashSet},
};

use super::super::agent_sidebar::ordered_agent_pane_ids;
use super::super::sidebar::workspace_entries;
use super::super::*;
use super::controls::{
    effective_viewed_inner_session, is_inner_session_expanded,
    is_paused_or_stopped_workflow_status, parse_inner_catalog, progress_pane, token,
    workflow_status_token, workflow_workspace_id, InnerCatalogEntry, AGENT_STATE_METADATA_KEY,
    AGENT_WAIT_TARGET_METADATA_KEY, ENTRY_TOKEN, GROUP_ORDER_TOKEN, GROUP_TOKEN,
    INNER_CATALOG_TOKEN, INNER_SESSIONS_GROUP_KEY, INNER_SESSION_TOKEN,
    LEGACY_TRUNCATED_TOKEN_VALUE_LEN, MEMBER_TOKEN, VIEW_TOKEN,
};
use crate::protocol::{ClientShellAgent, ClientShellPane};

pub(super) const WORK_PROGRESS_LABEL: &str = "Work progress";
pub(super) const WORK_PROGRESS_LABEL_ZH: &str = "工作进展";
const TERMINAL_LABEL: &str = "Terminal";
const TERMINAL_LABEL_ZH: &str = "终端";

/// Pane identity is available before the harness has been detected as an agent.
#[derive(Clone, Copy)]
pub(super) struct Member<'a> {
    pub(super) pane: &'a ClientShellPane,
    pub(super) agent: Option<&'a ClientShellAgent>,
    tab_label: Option<&'a str>,
    seat_label_override: Option<&'a str>,
}

impl<'a> Member<'a> {
    pub(super) fn token(self, key: &str) -> Option<&'a str> {
        token(&self.pane.tokens, key)
    }
}

#[derive(Default)]
struct ForeRsiGroup<'a> {
    order: Option<u64>,
    has_entry: bool,
    members: Vec<Member<'a>>,
}

impl<'a> ForeRsiGroup<'a> {
    fn push(&mut self, member: Member<'a>, is_entry: bool) {
        self.has_entry |= is_entry;
        if let Some(order) = member
            .token(GROUP_ORDER_TOKEN)
            .and_then(|s| s.parse::<u64>().ok())
        {
            self.order = Some(self.order.map_or(order, |current| current.min(order)));
        }
        self.members.push(member);
    }
}

/// Rows in the unified workspace -> group -> pane tree.
pub(super) enum NavigationRow<'a> {
    Workspace {
        entry: WorkspaceEntry,
        workspace: &'a ClientShellWorkspace,
    },
    Group {
        label: &'a str,
        depth: u16,
        inner_rail: bool,
    },
    Member {
        member: Member<'a>,
        depth: u16,
        inner_rail: bool,
    },
    InnerSession {
        name: &'a str,
        node_badge: &'a str,
        live: bool,
        expanded: bool,
        default_open: bool,
        active: bool,
    },
    InnerProgress {
        session_name: &'a str,
        default_open: bool,
        focused: bool,
    },
}

pub(super) enum EndpointNavigationRow<'a> {
    Endpoint {
        endpoint: &'a ClientShellEndpoint,
    },
    Content {
        endpoint: &'a ClientShellEndpoint,
        snapshot: &'a ClientShellSnapshot,
        row: NavigationRow<'a>,
    },
}

#[derive(Clone, Copy)]
pub(super) enum WaitLabelTier {
    Full,
    Compact,
    Tight,
}

type SeatKey<'a> = (&'a str, u64);
type SeatShiftPriority = (u8, u8, u64, u8);
type SeatMemberCandidate<'a> = (Member<'a>, &'a str, u64);
type BestSeatMember<'a> = (Member<'a>, &'a str, SeatShiftPriority);

struct GroupRowProjector<'a> {
    snapshot: &'a ClientShellSnapshot,
    fore_rsi: bool,
    entries: HashSet<&'a str>,
    ranks: HashMap<String, usize>,
}

impl<'a> GroupRowProjector<'a> {
    fn append_groups(
        &self,
        rows: &mut Vec<NavigationRow<'a>>,
        groups: BTreeMap<Option<&'a str>, ForeRsiGroup<'a>>,
        depth: u16,
        inner_rail: bool,
        prioritize_entries: bool,
    ) {
        let mut groups = groups.into_iter().collect::<Vec<_>>();
        groups.sort_by_key(|(label, group)| {
            (!group.has_entry, group.order.unwrap_or(u64::MAX), *label)
        });
        for (label, mut group) in groups {
            if let Some(label) = label {
                rows.push(NavigationRow::Group {
                    label,
                    depth,
                    inner_rail,
                });
                if self.fore_rsi {
                    group.members = consolidate_fore_rsi_seat_members(group.members, self.snapshot);
                }
            }
            group.members.sort_by_key(|member| {
                let member_key = workflow_member_sort_key(member.token(MEMBER_TOKEN));
                (
                    prioritize_entries && !self.entries.contains(member.pane.terminal_id.as_str()),
                    member_key.0,
                    member_key.1,
                    member_key.2,
                    member_key.3,
                    self.ranks
                        .get(&member.pane.pane_id)
                        .copied()
                        .unwrap_or(usize::MAX),
                )
            });
            rows.extend(
                group
                    .members
                    .into_iter()
                    .map(|member| NavigationRow::Member {
                        member,
                        depth: depth + u16::from(label.is_some()),
                        inner_rail,
                    }),
            );
        }
    }
}

/// Expand the owning navigation scopes and return a pane's row in the unified tree.
///
/// Focus actions use this same projection path as rendering so a pane hidden by a
/// collapsed endpoint or worktree group becomes visible before its row is revealed.
pub(in crate::client::shell) fn reveal_endpoint_pane(
    endpoints: &[ClientShellEndpoint],
    collapsed_endpoints: &mut HashSet<ClientEndpointId>,
    collapsed_groups: &mut HashSet<String>,
    remote_collapsed_groups: &mut HashMap<ClientEndpointId, HashSet<String>>,
    config: &ClientShellConfig,
    endpoint_id: &ClientEndpointId,
    pane_id: &str,
) -> Option<usize> {
    collapsed_endpoints.remove(endpoint_id);
    let worktree_key = endpoints
        .iter()
        .find(|endpoint| &endpoint.endpoint_id == endpoint_id)
        .and_then(|endpoint| endpoint.snapshot.as_deref())
        .and_then(|snapshot| {
            let pane = snapshot.panes.iter().find(|pane| pane.pane_id == pane_id)?;
            let workspace = snapshot
                .workspaces
                .iter()
                .find(|workspace| workspace.workspace_id == pane.workspace_id)?;
            workspace
                .worktree
                .as_ref()
                .filter(|worktree| worktree.is_linked_worktree)
                .map(|worktree| worktree.key.clone())
        });
    if let Some(worktree_key) = worktree_key {
        if endpoint_id.is_local() {
            collapsed_groups.remove(&worktree_key);
        } else {
            remote_collapsed_groups
                .entry(endpoint_id.clone())
                .or_default()
                .remove(&worktree_key);
        }
    }
    endpoint_navigation_rows(
        endpoints,
        collapsed_endpoints,
        collapsed_groups,
        remote_collapsed_groups,
        config,
    )
    .iter()
    .position(|row| {
        matches!(
            row,
            EndpointNavigationRow::Content {
                endpoint,
                row: NavigationRow::Member { member, .. },
                ..
            } if &endpoint.endpoint_id == endpoint_id && member.pane.pane_id == pane_id
        )
    })
}

/// Project each pane into its actual workspace and group once. The entry reference only
/// affects ordering; it never replaces the member's name or creates a second row.
pub(super) fn navigation_rows<'a>(
    snapshot: &'a ClientShellSnapshot,
    config: &ClientShellConfig,
    collapsed_groups: &HashSet<String>,
    workflow_sidebar: bool,
) -> Vec<NavigationRow<'a>> {
    let agents: HashMap<_, _> = snapshot
        .agents
        .iter()
        .map(|agent| (agent.pane_id.as_str(), agent))
        .collect();
    let projector = GroupRowProjector {
        snapshot,
        fore_rsi: config.fore_rsi,
        entries: snapshot
            .workspaces
            .iter()
            .filter_map(|workspace| token(&workspace.tokens, ENTRY_TOKEN))
            .collect(),
        ranks: ordered_agent_pane_ids(snapshot, config.agent_panel_sort)
            .into_iter()
            .enumerate()
            .map(|(rank, id)| (id, rank))
            .collect(),
    };
    let workflow_workspace = workflow_workspace_id(snapshot);
    let mut by_workspace = HashMap::<&str, BTreeMap<Option<&str>, ForeRsiGroup>>::new();
    let mut by_inner = HashMap::<&str, BTreeMap<Option<&str>, ForeRsiGroup>>::new();
    let mut extra_inner_names: Vec<&str> = Vec::new();
    for pane in &snapshot.panes {
        let mut member = Member {
            pane,
            agent: agents.get(pane.pane_id.as_str()).copied(),
            tab_label: None,
            seat_label_override: None,
        };
        if let Some(inner_name) = member.token(INNER_SESSION_TOKEN).filter(|s| !s.is_empty()) {
            if member.token(VIEW_TOKEN) == Some("progress") {
                continue;
            }
            if !extra_inner_names.contains(&inner_name) {
                extra_inner_names.push(inner_name);
            }
            let label = member.token(GROUP_TOKEN);
            by_inner
                .entry(inner_name)
                .or_default()
                .entry(label)
                .or_default()
                .push(member, false);
            continue;
        }
        let label = member.token(GROUP_TOKEN);
        let is_entry = projector.entries.contains(pane.terminal_id.as_str());
        let declared_member = label.is_some() && snapshot.agent_view_label.is_none();
        // A workflow workspace uses this tree to switch shells as well as agents.
        let workflow_pane =
            workflow_sidebar && workflow_workspace == Some(pane.workspace_id.as_str());
        let visible = is_entry
            || declared_member
            || workflow_pane
            || projector.ranks.contains_key(&pane.pane_id);
        if !visible || member.token(VIEW_TOKEN) == Some("progress") {
            continue;
        }
        // A tab name identifies an unnamed standalone shell, not an individual split.
        if workflow_pane
            && member.agent.is_none()
            && pane.label.is_none()
            && !snapshot
                .panes
                .iter()
                .any(|other| other.tab_id == pane.tab_id && other.pane_id != pane.pane_id)
        {
            member.tab_label = snapshot
                .tabs
                .iter()
                .find(|tab| tab.tab_id == pane.tab_id)
                .map(|tab| tab.label.as_str());
        }
        by_workspace
            .entry(&pane.workspace_id)
            .or_default()
            .entry(label)
            .or_default()
            .push(member, is_entry);
    }

    // In a single-workspace workflow, the progress shortcut already identifies the view.
    // Keep workspace rows for ordinary terminals and whenever there is a choice of workspaces.
    let show_workspace = snapshot.workspaces.len() != 1 || workflow_workspace.is_none();
    let mut rows = Vec::new();
    for entry in workspace_entries(snapshot, collapsed_groups) {
        let Some(workspace) = snapshot.workspaces.get(entry.index) else {
            continue;
        };
        let depth = if show_workspace {
            let depth = u16::from(entry.indented) + 1;
            rows.push(NavigationRow::Workspace { entry, workspace });
            depth
        } else {
            0
        };
        if let Some(groups) = by_workspace.remove(workspace.workspace_id.as_str()) {
            projector.append_groups(&mut rows, groups, depth, false, true);
        }
    }

    if workflow_sidebar {
        append_inner_session_rows(
            &mut rows,
            &projector,
            collapsed_groups,
            &mut by_inner,
            extra_inner_names,
        );
    }
    rows
}

pub(super) fn endpoint_navigation_rows<'a>(
    endpoints: &'a [ClientShellEndpoint],
    collapsed_endpoints: &HashSet<ClientEndpointId>,
    collapsed_groups: &HashSet<String>,
    remote_collapsed_groups: &HashMap<ClientEndpointId, HashSet<String>>,
    config: &ClientShellConfig,
) -> Vec<EndpointNavigationRow<'a>> {
    let empty_collapsed_groups = HashSet::new();
    let mut rows = Vec::new();
    for endpoint in endpoints {
        rows.push(EndpointNavigationRow::Endpoint { endpoint });
        if collapsed_endpoints.contains(&endpoint.endpoint_id) {
            continue;
        }
        let Some(snapshot) = endpoint.snapshot.as_deref() else {
            continue;
        };
        let endpoint_groups = if endpoint.endpoint_id.is_local() {
            collapsed_groups
        } else {
            remote_collapsed_groups
                .get(&endpoint.endpoint_id)
                .unwrap_or(&empty_collapsed_groups)
        };
        rows.extend(
            navigation_rows(snapshot, config, endpoint_groups, false)
                .into_iter()
                .map(|row| EndpointNavigationRow::Content {
                    endpoint,
                    snapshot,
                    row,
                }),
        );
    }
    rows
}

/// Name shown for a member row: canonical logical seat override, workflow member, detected agent, pane label, or tab name.
pub(super) fn member_label<'a>(member: Member<'a>, is_zh: bool) -> &'a str {
    member
        .seat_label_override
        .or_else(|| member.token(MEMBER_TOKEN))
        .or_else(|| {
            member.agent.and_then(|agent| {
                agent
                    .display_agent
                    .as_deref()
                    .or(agent.name.as_deref())
                    .or(agent.agent.as_deref())
                    .or(agent.title.as_deref())
            })
        })
        .or(member.pane.label.as_deref())
        .or(member.tab_label)
        .unwrap_or(if is_zh {
            TERMINAL_LABEL_ZH
        } else {
            TERMINAL_LABEL
        })
}

/// State word key for a member row, reconciling the member's own state with the session status.
///
/// A stopped or completed session pauses or retires members still advertising live states, while
/// the global Coordinator entry stays `ready` whenever its terminal can still be attached.
pub(super) fn member_agent_state<'a>(
    member: Member<'a>,
    snapshot: &'a ClientShellSnapshot,
) -> Option<&'a str> {
    let raw_agent_state = member.token(AGENT_STATE_METADATA_KEY);
    if let Some(inner_name) = member.token(INNER_SESSION_TOKEN) {
        if let Some(entry) = parse_inner_catalog(snapshot)
            .into_iter()
            .find(|entry| entry.name == inner_name)
        {
            if entry.completed
                && (member.agent.is_none() || member.pane.terminal_id.is_empty())
                && is_non_terminal_member_state(raw_agent_state)
            {
                return Some("retired");
            }
            if !entry.live && is_live_member_state(raw_agent_state) {
                return Some("paused");
            }
        }
        return raw_agent_state;
    }
    let session_wf_status = workflow_status_token(snapshot);
    let is_global_entry = member.token(GROUP_TOKEN) == Some("global");
    let is_completed_wf = matches!(session_wf_status, Some("completed" | "stopped_condition"));
    let is_paused_wf = is_paused_or_stopped_workflow_status(session_wf_status);
    let has_live_agent = member.agent.is_some() && !member.pane.terminal_id.is_empty();
    if !is_global_entry {
        if is_completed_wf && is_non_terminal_member_state(raw_agent_state) {
            return Some("retired");
        }
        if is_paused_wf && is_live_member_state(raw_agent_state) {
            return Some("paused");
        }
        return raw_agent_state;
    }
    if (is_paused_wf || is_completed_wf)
        && (is_non_terminal_member_state(raw_agent_state)
            || matches!(raw_agent_state, Some("retired" | "failed")))
    {
        if has_live_agent {
            return Some("ready");
        }
        if raw_agent_state == Some("failed") {
            return Some("failed");
        }
        if is_completed_wf || raw_agent_state == Some("retired") {
            return Some("retired");
        }
        if matches!(raw_agent_state, Some("quota_exhausted" | "auth_required")) {
            return raw_agent_state;
        }
        return Some("paused");
    }
    raw_agent_state
}

/// Extract an explicit wait target (e.g. `eval:#12`) when `state` is a waiting-family state.
pub(super) fn member_wait_target<'a>(member: Member<'a>, state: &str) -> Option<&'a str> {
    if !matches!(state, "waiting" | "queued" | "sleeping") {
        return None;
    }
    member
        .token(AGENT_WAIT_TARGET_METADATA_KEY)
        .map(str::trim)
        .filter(|target| !target.is_empty())
}

pub(super) fn localized_group_label(label: &str, is_zh: bool) -> Cow<'_, str> {
    if label == INNER_SESSIONS_GROUP_KEY {
        return Cow::Borrowed(if is_zh { "子会话" } else { "Inner sessions" });
    }
    if !is_zh {
        return Cow::Borrowed(label);
    }
    match label {
        "global" => Cow::Borrowed("全局"),
        "watchdogs" => Cow::Borrowed("巡检池"),
        "auditors" => Cow::Borrowed("稽核池"),
        "supervisors" => Cow::Borrowed("监督池"),
        "maintainers" => Cow::Borrowed("维护池"),
        "explorers" => Cow::Borrowed("探索池"),
        "knowledge" => Cow::Borrowed("知识池"),
        "verifiers" => Cow::Borrowed("核验池"),
        "designers" => Cow::Borrowed("设计池"),
        "checkers" => Cow::Borrowed("审查池"),
        "experimenters" => Cow::Borrowed("实验池"),
        _ => Cow::Borrowed(label),
    }
}

pub(super) fn format_wait_target_tier<'a>(
    target: &'a str,
    tier: WaitLabelTier,
    is_zh: bool,
) -> Option<Cow<'a, str>> {
    for (prefix, zh_word, zh_tight, en_full, en_compact, en_tight) in [
        ("eval:", "评测", "测", "eval", "eval", "ev"),
        ("review:", "盲审", "审", "review", "rev", "rv"),
        ("closeout:", "结项", "结", "close", "close", "cl"),
    ] {
        if let Some(item) = target.strip_prefix(prefix).map(str::trim) {
            if !item.is_empty() {
                return Some(Cow::Owned(match (is_zh, tier) {
                    (true, WaitLabelTier::Full) => format!("等 {item} {zh_word}"),
                    (true, WaitLabelTier::Compact) => format!("等{item}{zh_word}"),
                    (true, WaitLabelTier::Tight) => format!("等{item}{zh_tight}"),
                    (false, WaitLabelTier::Full) => format!("await {item} {en_full}"),
                    (false, WaitLabelTier::Compact) => format!("{item} {en_compact}"),
                    (false, WaitLabelTier::Tight) => format!("{item}{en_tight}"),
                }));
            }
        }
    }
    let compact = !matches!(tier, WaitLabelTier::Full);
    let label = match (target, is_zh, compact) {
        ("eval", true, _) => "等评测",
        ("eval", false, true) => "eval",
        ("eval", false, false) => "await eval",
        ("review", true, _) => "等盲审",
        ("review", false, true) => "review",
        ("review", false, false) => "await review",
        ("closeout", true, _) => "等结项",
        ("closeout", false, true) => "closeout",
        ("closeout", false, false) => "await closeout",
        ("inner", true, _) => "盯内层",
        ("inner", false, true) => "inner",
        ("inner", false, false) => "watch inner",
        ("curation", true, true) => "等整理",
        ("curation", true, false) => "等知识整理",
        ("curation", false, true) => "curate",
        ("curation", false, false) => "await curation",
        ("slot", true, _) => "等槽位",
        ("slot", false, true) => "slot",
        ("slot", false, false) => "await slot",
        _ => return None,
    };
    Some(Cow::Borrowed(label))
}

pub(super) fn compact_agent_state(state: &str, is_zh: bool) -> &str {
    if is_zh {
        return localized_agent_state(state, true);
    }
    match state {
        "auth_required" => "sign in",
        "quota_exhausted" => "quota out",
        _ => state,
    }
}

pub(super) fn localized_agent_state(state: &str, is_zh: bool) -> &str {
    if !is_zh {
        return match state {
            "auth_required" => "sign in required",
            "quota_exhausted" => "quota exhausted",
            _ => state,
        };
    }
    match state {
        "ready" => "已就绪",
        "queued" => "排队中",
        "running" => "运行中",
        "auth_required" => "需登录",
        "quota_exhausted" => "待配额",
        "waiting" => "等待中",
        "sleeping" => "休眠中",
        "pausing" => "暂停中",
        "paused" => "已暂停",
        "retired" => "已换班",
        "completed" => "已完成",
        "failed" => "已失败",
        _ => state,
    }
}

pub(super) fn min_member_label_budget(label: &str) -> u16 {
    let (head, _, _) = parse_workflow_member_name(label);
    if head.len() < label.len() {
        let tail = &label[head.len()..];
        let first_head_w = head
            .chars()
            .next()
            .and_then(unicode_width::UnicodeWidthChar::width)
            .and_then(|width| u16::try_from(width).ok())
            .unwrap_or(1)
            .max(1);
        return display_width(tail)
            .saturating_add(first_head_w)
            .saturating_add(1);
    }
    4
}

/// Shorten a numbered seat label (`experimenter-1-10` -> `ex…-1-10`) without clipping its seat suffix.
pub(super) fn truncate_member_label_preserving_seat(label: &str, max_width: u16) -> String {
    if display_width(label) <= max_width {
        return label.to_owned();
    }
    let max_width = usize::from(max_width);
    let (head, _, _) = parse_workflow_member_name(label);
    if head.len() < label.len() {
        let tail = &label[head.len()..];
        let tail_w = usize::from(display_width(tail));
        if max_width >= tail_w.saturating_add(2) {
            let head_with_ellipsis = crate::ui::truncate_end(head, max_width - tail_w);
            if !head_with_ellipsis.is_empty() && head_with_ellipsis != "…" {
                return format!("{head_with_ellipsis}{tail}");
            }
        }
    }
    crate::ui::truncate_end(label, max_width)
}

/// Single-owner icon and foreground styles for a ForeRSI member row across desktop and `<80`-col mobile.
pub(super) fn member_row_visuals(
    member: Member<'_>,
    agent_state: Option<&str>,
    palette: &Palette,
    indicators: crate::config::StatusIndicatorStyle,
    row_bg: Option<ratatui::style::Color>,
) -> (&'static str, Style, Style, Style) {
    use crate::api::types::AgentStatus;

    let with_bg = |style: Style| match row_bg {
        Some(bg) => style.bg(bg),
        None => style,
    };
    let paused_style = with_bg(Style::default().fg(palette.paused_slate()));
    let retired_style = with_bg(
        Style::default()
            .fg(palette.overlay0)
            .add_modifier(Modifier::DIM),
    );
    let uniform = |status, color| {
        let style = with_bg(Style::default().fg(color));
        (status_icon(status, indicators), style, style, style)
    };
    match agent_state {
        Some("paused") => (
            "‖",
            paused_style,
            with_bg(Style::default().fg(palette.subtext0)),
            paused_style,
        ),
        Some("retired") => (
            status_icon(AgentStatus::Unknown, indicators),
            retired_style,
            retired_style,
            retired_style,
        ),
        Some("completed") => uniform(AgentStatus::Done, palette.green),
        Some("waiting") => uniform(AgentStatus::Idle, palette.teal),
        Some("sleeping") => uniform(AgentStatus::Unknown, palette.mauve),
        Some("quota_exhausted") => uniform(AgentStatus::Blocked, palette.peach),
        Some("auth_required") => uniform(AgentStatus::Blocked, palette.yellow),
        Some("failed") => uniform(AgentStatus::Blocked, palette.red),
        _ => {
            let status = member
                .agent
                .map_or(AgentStatus::Unknown, |agent| agent.agent_status);
            let style = with_bg(Style::default().fg(match agent_state {
                Some("ready") => palette.blue,
                Some("running") => palette.green,
                Some("queued" | "pausing") => palette.yellow,
                _ => palette.subtext0,
            }));
            (
                status_icon(status, indicators),
                with_bg(Style::default().fg(status_color(status, palette))),
                style,
                style,
            )
        }
    }
}

fn append_inner_session_rows<'a>(
    rows: &mut Vec<NavigationRow<'a>>,
    projector: &GroupRowProjector<'a>,
    collapsed_groups: &HashSet<String>,
    by_inner: &mut HashMap<&'a str, BTreeMap<Option<&'a str>, ForeRsiGroup<'a>>>,
    extra_inner_names: Vec<&'a str>,
) {
    let snapshot = projector.snapshot;
    let mut catalog = parse_inner_catalog(snapshot);
    let has_complete_catalog = progress_pane(snapshot)
        .and_then(|pane| token(&pane.tokens, INNER_CATALOG_TOKEN))
        .is_some_and(|raw| raw.chars().count() != LEGACY_TRUNCATED_TOKEN_VALUE_LEN);
    if !has_complete_catalog {
        let root_completed = matches!(
            workflow_status_token(snapshot),
            Some("completed" | "stopped_condition")
        );
        for extra in extra_inner_names {
            if !catalog.iter().any(|entry| entry.name == extra) {
                catalog.push(InnerCatalogEntry {
                    name: extra,
                    node_badge: "",
                    live: false,
                    completed: root_completed,
                });
            }
        }
    }
    if catalog.is_empty() {
        return;
    }
    let viewed_inner = effective_viewed_inner_session(snapshot);
    let progress_focused = progress_pane(snapshot).is_some_and(|pane| pane.focused);
    rows.push(NavigationRow::Group {
        label: INNER_SESSIONS_GROUP_KEY,
        depth: 0,
        inner_rail: false,
    });
    for entry in catalog {
        let default_open = entry.live || viewed_inner.as_deref() == Some(entry.name);
        let expanded = is_inner_session_expanded(collapsed_groups, entry.name, default_open);
        let progress_on_this = progress_focused && viewed_inner.as_deref() == Some(entry.name);
        let member_focused = snapshot.panes.iter().any(|pane| {
            pane.focused && token(&pane.tokens, INNER_SESSION_TOKEN) == Some(entry.name)
        });
        rows.push(NavigationRow::InnerSession {
            name: entry.name,
            node_badge: entry.node_badge,
            live: entry.live,
            expanded,
            default_open,
            active: progress_on_this || member_focused,
        });
        if expanded {
            rows.push(NavigationRow::InnerProgress {
                session_name: entry.name,
                default_open,
                focused: progress_on_this,
            });
            if let Some(groups) = by_inner.remove(entry.name) {
                projector.append_groups(rows, groups, 1, true, false);
            }
        }
    }
}

fn is_live_member_state(state: Option<&str>) -> bool {
    matches!(
        state,
        Some("running" | "queued" | "ready" | "waiting" | "sleeping" | "pausing")
    )
}

fn is_non_terminal_member_state(state: Option<&str>) -> bool {
    is_live_member_state(state)
        || matches!(state, Some("paused" | "quota_exhausted" | "auth_required"))
}

fn canonical_logical_seat_slice(raw_name: &str) -> Option<(SeatKey<'_>, &str, u64)> {
    let (prefix, seat_num, generation) = parse_workflow_member_name(raw_name);
    if seat_num == 0 || prefix.is_empty() {
        return None;
    }
    if generation > 1 {
        if let Some((canonical, _)) = raw_name.rsplit_once('-') {
            return Some(((prefix, seat_num), canonical, generation));
        }
    }
    Some(((prefix, seat_num), raw_name, generation))
}

fn seat_shift_priority(
    member: Member<'_>,
    generation: u64,
    snapshot: &ClientShellSnapshot,
) -> SeatShiftPriority {
    let focused_rank = u8::from(member.pane.focused);
    let state_rank = match member_agent_state(member, snapshot) {
        Some("running" | "queued") => 5,
        Some("waiting" | "sleeping" | "ready") => 4,
        Some("quota_exhausted" | "auth_required" | "failed") => 3,
        Some("paused" | "pausing") => 2,
        Some("retired") => 1,
        _ => 0,
    };
    let live_term = u8::from(!member.pane.terminal_id.is_empty());
    (focused_rank, state_rank, generation, live_term)
}

/// Fold multi-generation shift panes (`watchdog-1..watchdog-1-22`) into one canonical logical seat row.
fn consolidate_fore_rsi_seat_members<'a>(
    members: Vec<Member<'a>>,
    snapshot: &'a ClientShellSnapshot,
) -> Vec<Member<'a>> {
    let mut passthrough: Vec<Member<'a>> = Vec::new();
    let mut seat_order: Vec<SeatKey<'a>> = Vec::new();
    let mut by_seat: HashMap<SeatKey<'a>, Vec<SeatMemberCandidate<'a>>> = HashMap::new();
    for member in members {
        let Some(raw_name) = member.token(MEMBER_TOKEN) else {
            passthrough.push(member);
            continue;
        };
        let Some((seat_key, canonical_label, generation)) = canonical_logical_seat_slice(raw_name)
        else {
            passthrough.push(member);
            continue;
        };
        by_seat
            .entry(seat_key)
            .or_insert_with(|| {
                seat_order.push(seat_key);
                Vec::new()
            })
            .push((member, canonical_label, generation));
    }
    for seat_key in seat_order {
        let Some(group) = by_seat.remove(&seat_key) else {
            continue;
        };
        let mut best: Option<BestSeatMember<'a>> = None;
        for (member, canonical_label, generation) in group {
            let priority = seat_shift_priority(member, generation, snapshot);
            if best
                .as_ref()
                .is_none_or(|(_, _, current)| priority > *current)
            {
                best = Some((member, canonical_label, priority));
            }
        }
        if let Some((mut incumbent, canonical_label, _)) = best {
            incumbent.seat_label_override = Some(canonical_label);
            passthrough.push(incumbent);
        }
    }
    passthrough
}

fn parse_workflow_member_name(name: &str) -> (&str, u64, u64) {
    if let Some((rest, last_tail)) = name.rsplit_once('-') {
        if !rest.is_empty() {
            if let Ok(last_num) = last_tail.parse::<u64>() {
                if let Some((head, mid_tail)) = rest.rsplit_once('-') {
                    if !head.is_empty() {
                        if let Ok(seat_num) = mid_tail.parse::<u64>() {
                            return (head, seat_num, last_num);
                        }
                    }
                }
                return (rest, last_num, 1);
            }
        }
    }
    (name, 0, 1)
}

fn workflow_member_sort_key(member_name: Option<&str>) -> (u8, u64, u64, &str) {
    let Some(name) = member_name else {
        return (6, u64::MAX, u64::MAX, "");
    };
    let (prefix, seat, generation) = parse_workflow_member_name(name);
    let role_rank = match prefix {
        "coordinator" => 0,
        "supervisor" | "maintainer" | "watchdog" | "auditor" => 1,
        "explorer" | "knowledge" => 2,
        "checker" => 3,
        "experimenter" => 4,
        _ => 5,
    };
    (role_rank, seat, generation, name)
}
