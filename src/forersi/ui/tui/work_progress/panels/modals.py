# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Lightweight confirmation modals for `WorkProgressApp`."""

from __future__ import annotations

from typing import ClassVar

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Static

__all__ = ["CoordinatorRefreshModal"]


class CoordinatorRefreshModal(ModalScreen[bool]):
    """Lightweight user-confirmation dialog for in-place lossless `Coordinator` session refresh."""

    CSS_PATH = "../styles/coordinator_refresh_modal.tcss"
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "cancel", show=False),
        Binding("enter,r", "confirm", show=False),
    ]

    def __init__(
        self, *, title_text: str, body_text: str, confirm_label: str, cancel_label: str
    ) -> None:
        super().__init__()
        self.title_text = title_text
        self.body_text = body_text
        self.confirm_label = confirm_label
        self.cancel_label = cancel_label

    def compose(self) -> ComposeResult:
        cleaned_cancel = self.cancel_label.strip()
        cancel_text = (
            cleaned_cancel
            if (cleaned_cancel.startswith("[") and cleaned_cancel.endswith("]"))
            else f"[{cleaned_cancel}]"
        )
        with Vertical(id="coord-refresh-dialog"):
            yield Static(self.title_text, id="coord-refresh-title")
            yield Static(self.body_text, id="coord-refresh-body")
            with Horizontal(id="coord-refresh-actions"):
                yield Button(Text(cancel_text), id="coord-refresh-cancel")
                yield Button(Text(self.confirm_label.strip()), id="coord-refresh-confirm")

    @on(Button.Pressed, "#coord-refresh-confirm")
    def action_confirm(self) -> None:
        self.dismiss(True)

    @on(Button.Pressed, "#coord-refresh-cancel")
    def action_cancel(self) -> None:
        self.dismiss(False)
