# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Display status badges, colors, and English/Chinese UI translations for `Work progress`."""

from typing import Literal

from fore_rsi.config import UiLanguage
from fore_rsi.workflow_runtimes.exploration_pool import ExplorationItemStatus
from fore_rsi.workflow_runtimes.run_state import WorkflowState

type DisplayStatus = ExplorationItemStatus | Literal["blocked"]

ACTIVE_STATUSES: frozenset[DisplayStatus] = frozenset(
    {
        "pending_confirmation",
        "approved",
        "exploring",
        "experimenting",
    }
)

STATUS_STYLES: dict[DisplayStatus, tuple[str, str]] = {
    "pending_confirmation": ("Pending confirmation", "default"),
    "approved": ("Approved", "green"),
    "rejected": ("Rejected", "red"),
    "exploring": ("Exploring", "blue"),
    "queued_for_experiment": ("Queued for experiment", "yellow"),
    "experimenting": ("Experimenting", "blue"),
    "blocked": ("Blocked", "magenta"),
    "retired": ("Retired", "default"),
    "mature": ("Mature", "green"),
}

WORKFLOW_STATUS_LABELS: dict[WorkflowState, str] = {
    WorkflowState.COMPLETED: "Workflow completed",
    WorkflowState.STOPPED: "Workflow stopped",
    WorkflowState.FAILED: "Workflow failed",
    WorkflowState.INTERRUPTED: "Workflow interrupted",
    WorkflowState.UNKNOWN: "Workflow state unknown",
}

TIER_LABELS: dict[str, str] = {
    "micro": "Micro",
    "probe": "Probe",
    "full": "Full",
}


def translate(text: str, language: UiLanguage) -> str:
    """Return the localized UI string for `text` in `language` (`"en"` or `"zh"`).

    Called via `WorkProgressApp.tr()` across `app`, `details`, and `exploration_graph`. English
    keys serve as the canonical source text and pass through unchanged when `language == "en"` or
    when a key is not present in `ZH_TRANSLATIONS`.
    """
    if language == "zh":
        return ZH_TRANSLATIONS.get(text, text)
    return text


ZH_TRANSLATIONS: dict[str, str] = {
    "No explorations to display": "暂无可显示的探索节点",
    "Overview": "概览",
    "No overview report yet": "暂无概览报告",
    "Proposal": "节点方案",
    "Experiments": "实验数据",
    "Watchdog report": "巡查报告",
    "Watchdog #{number}": "巡查报告 #{number}",
    "Review #{number}": "第 {number} 次巡查",
    "Cannot read file": "无法读取文件",
    "Loading report…": "正在读取报告…",
    "Parents": "父节点",
    "Outcome": "实验结论",
    "Experiment details": "实验记录",
    "Experiment running…": "评测运行中…",
    "Evaluation scope": "评测粒度",
    "Screened": "已筛查",
    "Micro": "微基准",
    "Probe": "快速探针",
    "Full": "完整评测",
    "Adopted conditions": "采纳工况",
    "Conclusion": "方案结论",
    "Commands ({count})": "执行命令（{count} 条）",
    "Parent controls ({count})": "父节点实测对照（{count} 项）",
    "click to expand": "点击展开",
    "click to collapse": "点击收起",
    "Measurements": "测量指标",
    "Metric": "指标",
    "Measured value": "实测值",
    "Baseline": "基线",
    "Baseline #0": "基线 #0",
    "Gain vs #0": "较 #0 提升",
    "{gain:+.3g}% vs #0": "较 #0 {gain:+.3g}%",
    "reported by #{source}": "由 #{source} 报告",
    "Failed": "失败",
    "Reference only": "仅供参考",
    "Code workspace": "代码目录",
    "Stopped": "已停止",
    "Task stopped": "任务已停止",
    "Time budget exhausted": "时间预算已用完",
    "Stop condition met": "已满足停止条件",
    "Stopped by user": "已按用户要求停止",
    "Workflow completed": "工作流已完成",
    "Workflow stopped": "工作流已停止",
    "Workflow failed": "工作流失败",
    "Workflow interrupted": "工作流已中断",
    "Workflow state unknown": "工作流状态未知",
    "Branch stop reason": "分支停止原因",
    "Exploration groups": "探索组",
    "Paused": "已暂停",
    "Experiment team blocked": "实验团队受阻",
    "Resource allocation failed. Ask the Coordinator to resubmit the task to retry.": (
        "资源分配失败。请让协调者重新提交任务以重试。"
    ),
    "Experiment cleanup is unconfirmed.": "实验资源清理尚未确认。",
    "Verify cleanup and notify the Coordinator.": "请核实清理后通知协调者。",
    "Check that jobs stopped and resources were released.": "请核实作业是否结束、资源是否释放。",
    "No experiment result yet": "暂无实验数据",
    "External reference": "外部引用",
    "Collapse details (D)": "收起详情（D）",
    "Expand details (D)": "展开详情（D）",
    "Toggle details": "收起/展开详情",
    "Resume": "恢复运行",
    "Resume (R)": "恢复运行 (R)",
    "Resume workflow execution": "恢复工作流运行",
    "Resuming workflow…": "正在恢复工作流…",
    "Press R or message Coordinator to resume": "按 R 或给协调者发消息以恢复运行",
    "Pending confirmation": "待确认",
    "Approved": "已批准",
    "Rejected": "已拒绝",
    "Exploring": "探索中",
    "Queued for experiment": "实验排队中",
    "Experimenting": "实验中",
    "Blocked": "受阻",
    "Retired": "已归档",
    "Mature": "已成熟",
}
