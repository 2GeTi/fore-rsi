# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""TCSS stylesheet for `BudgetHarnessModal` across wide and narrow viewports."""

from __future__ import annotations

__all__ = ["BUDGET_MODAL_CSS"]

BUDGET_MODAL_CSS = """
BudgetHarnessModal {
    align: center middle;
    background: transparent;

    #budget-dialog {
        width: 130;
        max-width: 98%;
        height: 92%;
        max-height: 46;
        background: $background;
        color: $foreground;
        border: round #64748b;
        padding: 1 2;

        &.-narrow {
            width: 100%;
            max-width: 100%;
            padding: 0 1;
            height: 98%;
            max-height: 54;

            #budget-title-row, .account-row, .field-row, .cap-row, .section-header-row.-with-action {
                layout: vertical;
                height: auto;
                align-vertical: top;
            }
            #budget-title { width: 100%; height: auto; text-wrap: wrap; }
            #budget-title-actions {
                width: 100%;
                height: 1;
                & > Button:first-of-type { margin-left: 0; }
            }
            #budget-scroll { scrollbar-size-vertical: 1; }
            .section-header-row.-with-action {
                & > .section-title { width: 100%; }
                & > Button { margin-left: 0; }
            }
            .field-row.-inline-narrow {
                layout: horizontal;
                height: 1;
                align-vertical: middle;
                & > .field-label { width: 22; }
            }
            .account-identity-row {
                layout: vertical;
                width: 100%;
                height: auto;
                align-vertical: top;
            }
            .account-provider, .field-label, .cap-label { width: 100%; margin-right: 0; }
            .account-status { width: 100%; height: auto; text-wrap: wrap; padding-left: 2; }
            .account-actions-row {
                width: 100%;
                height: 1;
                padding-left: 0;
                & > Button { width: auto; min-width: 0; margin-left: 0; margin-right: 1; }
            }
            .logout-spacer { display: none; }
            .field-control-row { width: 100%; height: 1; padding-left: 2; }
            #pause-after-cost-hint { padding-left: 0; }
            #preset-primary-row {
                layout: grid;
                grid-size: 2;
                grid-columns: auto auto;
                grid-gutter: 0 1;
                width: auto;
                height: auto;
                .preset-btn { margin-right: 0; }
            }
            .compact-input { width: 1fr; min-width: 12; }
            .harness-input { width: 1fr; }
            #budget-footer { layout: vertical; height: auto; align-horizontal: right; }
            #budget-footer-secondary { width: 100%; height: 1; align-horizontal: right; }
            #btn-save-resume, #btn-save-live { width: 100%; margin-left: 0; margin-top: 1; }
        }
    }

    #budget-title-row { height: 1; margin-bottom: 1; align-vertical: middle; }
    #budget-title, .section-title {
        width: 1fr;
        min-width: 0;
        overflow: hidden;
        text-wrap: nowrap;
        text-overflow: ellipsis;
        text-style: bold;
    }
    #budget-title-actions, .account-actions-row, .harness-auth-head {
        width: auto;
        height: 1;
        align-vertical: middle;
    }
    #budget-banner { margin-bottom: 1; }
    #budget-scroll { height: 1fr; }
    #accounts-panel { height: auto; }

    .section-header-row {
        layout: horizontal;
        height: 1;
        margin-top: 1;
        margin-bottom: 1;
        align-vertical: middle;
    }
    .field-row, .account-row, .cap-row {
        layout: horizontal;
        height: 1;
        margin-bottom: 1;
        align-vertical: middle;
    }
    .account-identity-row, .field-control-row {
        layout: horizontal;
        width: 1fr;
        min-width: 0;
        height: 1;
        align-vertical: middle;
    }
    .account-provider {
        width: 25;
        margin-right: 1;
        min-width: 0;
        overflow: hidden;
        text-wrap: nowrap;
        text-overflow: ellipsis;
        height: 1;
        text-style: bold;
        content-align: left middle;
    }
    .account-status {
        width: 1fr;
        min-width: 0;
        height: 1;
        overflow: hidden;
        content-align: left middle;
    }
    .harness-auth-row {
        layout: horizontal;
        height: auto;
        margin-bottom: 1;
        align-vertical: middle;
        &.-stacked {
            layout: vertical;
            & > .harness-auth-key-row { width: 100%; margin-top: 1; padding-left: 2; }
        }
    }
    .harness-auth-key-row { width: 1fr; height: 1; align-vertical: middle; }
    .field-label { width: 19; color: $text-muted; content-align: left middle; height: 1; }
    .cap-label { width: 28; margin-right: 2; color: $text-muted; height: 1; content-align: left middle; }
    .section-hint { width: 100%; height: auto; margin-top: 1; color: $text-muted; text-wrap: wrap; }
    #pause-after-cost-hint {
        width: 1fr;
        height: auto;
        padding-left: 2;
        margin: 0 0 1 0;
        color: $text-muted;
        text-wrap: wrap;
    }
    .account-quota { display: none; margin: 0 0 1 2; }
    #per-backend-caps-box { height: auto; margin-bottom: 1; }

    Input, Input:hover, Input.-invalid {
        height: 1;
        min-height: 1;
        scrollbar-size-horizontal: 0;
        border: none !important;
        padding: 0 1;
        background: $surface !important;
        color: $surface-text !important;
        text-style: none;
    }
    Input:focus, Input.-invalid:focus {
        border: none !important;
        background: $panel !important;
        color: $surface-text !important;
        text-style: bold;
    }
    Input > .input--placeholder { color: $text-muted !important; }
    Input > .input--cursor { background: #2563eb !important; color: #ffffff !important; }

    Button { width: auto; min-width: 0; padding: 0; }
    Button, Button:hover, Button:focus, Button.-active, Button.-default {
        height: 1;
        min-height: 1;
        border: none !important;
        tint: transparent;
        text-style: bold !important;
    }
    *:disabled, *:disabled:can-focus { opacity: 1 !important; text-opacity: 1 !important; }

    #preset-bar {
        layout: horizontal;
        height: auto;
        margin-bottom: 1;
        &.-stacked {
            layout: vertical;
            & > #preset-aux-row { margin-top: 1; }
        }
    }
    .preset-cluster { width: auto; height: 1; }

    .preset-btn, .quick-btn, .apikey-toggle-btn, .step-btn, .login-btn, .logout-slot,
    #btn-save-only, #btn-cancel { background: $background !important; }
    .preset-btn, .quick-btn, .step-btn, #btn-save-only { color: $foreground !important; }
    .preset-btn { margin-right: 1; }
    .preset-btn, .quick-btn, .apikey-toggle-btn, .step-btn, #btn-save-only {
        &:hover, &:focus, &.-active { background: $background !important; color: #2f6fed !important; }
    }

    .compact-input { width: 18; }
    .harness-input { width: 19; margin-right: 1; }
    .role-input { width: 1fr; }
    .role-count { width: 4; height: 1; content-align: center middle; color: #2f6fed; text-style: bold; }
    .quick-btn { margin-left: 1; }
    .apikey-toggle-btn {
        width: 13;
        min-width: 13;
        margin-left: 1;
        color: $text-muted !important;
        &.-key-active { color: #16a34a !important; }
    }
    .step-btn { width: 5; min-width: 5; margin-left: 1; }
    .login-btn {
        width: 13;
        min-width: 13;
        margin-left: 1;
        color: #2f6fed !important;
        &:hover, &:focus, &.-active { background: $background !important; color: #60a5fa !important; }
    }
    .logout-slot {
        width: 12;
        min-width: 12;
        margin-left: 1;
        color: $text-muted !important;
        &:hover, &:focus, &.-active { background: #e11d48 !important; color: #ffffff !important; }
    }
    .logout-spacer { width: 12; min-width: 12; height: 1; margin-left: 1; }

    #budget-warning { color: #d97706; height: auto; }
    #budget-error { color: #e11d48; height: auto; }

    #budget-footer {
        layout: horizontal;
        height: 1;
        margin-top: 1;
        align-horizontal: right;
        Button {
            margin-left: 1;
            padding: 0 1;
            &:disabled, &:disabled:hover, &:disabled:focus {
                background: $background !important;
                color: $text-disabled !important;
                text-style: dim !important;
            }
        }
    }
    #budget-footer-secondary { width: auto; height: 1; }
    #btn-save-resume, #btn-save-live {
        background: #2563eb !important;
        color: #ffffff !important;
        &:hover, &:focus, &.-active { background: #1d4ed8 !important; color: #ffffff !important; }
    }
    #btn-cancel {
        color: $text-muted !important;
        &:hover, &:focus, &.-active { background: $background !important; color: $foreground !important; }
    }
    Button:disabled, Button:disabled:hover, Button:disabled:focus, Button:disabled.-active {
        background: $background !important;
        color: $text-disabled !important;
        text-style: dim !important;
    }
}
"""
