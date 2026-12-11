# -*- coding: utf-8 -*-
"""Twelve independent architectural screening variants for ExDark."""
from __future__ import annotations

from .common import (
    safe_logit,
    safe_sigmoid,
    sanitized_box_cxcywh,
)
from .spec import ARCH_V2_COHORT, ARCH_V2_EXPERIMENTS, ARCH_V2_MODES
from .installer import install_arch_variant

__all__ = [
    "ARCH_V2_COHORT",
    "ARCH_V2_EXPERIMENTS",
    "ARCH_V2_MODES",
    "install_arch_variant",
    "safe_logit",
    "safe_sigmoid",
    "sanitized_box_cxcywh",
]
