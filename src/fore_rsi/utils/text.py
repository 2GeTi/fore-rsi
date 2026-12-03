# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared Unicode and text-classification helpers."""

__all__ = ["contains_cjk"]


def contains_cjk(text: str) -> bool:
    """Return whether `text` contains any CJK Unified Ideograph character."""
    return any("\u4e00" <= char <= "\u9fff" for char in text)
