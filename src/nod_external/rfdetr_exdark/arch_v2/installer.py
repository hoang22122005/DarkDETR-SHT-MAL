# -*- coding: utf-8 -*-
"""Unified deterministic installer for all 8 EXDARK-HOLDOUT72820-ARCH-V1 mechanisms."""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .spec import ARCH_V2_EXPERIMENTS, ARCH_V2_MODES
from .decoder_modules import install_besr_refiner, install_coupled_iter_ref, install_pgr_bias
from .head_loss_modules import install_aa_quality_head, install_fdr_edge, install_mpdiou_nwd_loss, install_cqh_head
from .neck_modules import install_nfr_wav_bypass, install_phase_fourier_p4
from rfdetr_exdark.v5_high_order_matcher import install_v5_high_order_matcher


def install_arch_variant(
    model: nn.Module,
    mode: str,
    criterion: nn.Module | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministically attach one atomic ARCH-V1 mechanism onto `model` (and `criterion` if applicable)."""
    if mode not in ARCH_V2_MODES:
        raise ValueError(f"Unknown arch_v2 mode {mode!r}; expected one of {ARCH_V2_MODES}")

    spec = ARCH_V2_EXPERIMENTS[mode]
    rng_state = torch.random.get_rng_state()
    torch.manual_seed(int(seed))
    try:
        if mode == "arch01_fdr":
            install_fdr_edge(model, criterion, use_golsd=False)
        elif mode == "arch02_golsd":
            install_fdr_edge(model, criterion, use_golsd=True)
        elif mode == "arch03_pgr":
            install_pgr_bias(model)
        elif mode == "arch04_aa_qh":
            install_aa_quality_head(model, criterion)
        elif mode == "arch05_besr":
            install_besr_refiner(model)
        elif mode == "arch06_nfr":
            install_nfr_wav_bypass(model, use_nfr=True, use_haar=False)
        elif mode == "arch07_haar":
            install_nfr_wav_bypass(model, use_nfr=False, use_haar=True)
        elif mode == "arch08_fourier":
            install_phase_fourier_p4(model)
        elif mode == "arch09_mpdiou":
            install_mpdiou_nwd_loss(model, criterion, mode="mpdiou")
        elif mode == "arch10_nwd":
            install_mpdiou_nwd_loss(model, criterion, mode="nwd")
        elif mode == "arch11_pmc":
            if criterion is not None:
                install_v5_high_order_matcher(criterion)
        elif mode == "arch12_cqh":
            install_cqh_head(model, criterion)
    finally:
        torch.random.set_rng_state(rng_state)

    arch_params = [n for n, p in model.named_parameters() if "arch_" in n and p.requires_grad]
    arch_numel = sum(p.numel() for n, p in model.named_parameters() if "arch_" in n and p.requires_grad)
    return {
        "mode": mode,
        "hypothesis_id": spec["hypothesis_id"],
        "experiment_id": spec["experiment_id"],
        "target_module_name": spec["target_module_name"],
        "is_loss_only": bool(spec["is_loss_only"]),
        "new_param_names": arch_params,
        "trainable_new_parameters": int(arch_numel),
    }
