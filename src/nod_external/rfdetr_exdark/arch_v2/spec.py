"""Twelve single-intervention ExDark 72/8/20 screening runs."""

ARCH_V2_COHORT = "EXDARK-HOLDOUT72820-ARCH-V2"

_SLOTS = (
    (1, "fdr", "FDR signed 32-bin with FGL", "Head", "hoang22122005", False, "model.arch_fdr_head"),
    (2, "golsd", "GO-LSD added to matched FDR", "Distillation", "hoang22122005", False, "model.arch_fdr_head"),
    (3, "pgr", "Stock self-attention geometry bias", "Decoder", "nhominh", False, "model.transformer.decoder.arch_pgr_bias"),
    (4, "aa_qh", "Assignment-aware class-valid quality", "Quality", "nhominh", False, "model.arch_quality_head"),
    (5, "besr", "P4 boundary evidence signed refiner", "Refiner", "cngchafifa", False, "model.arch_besr_refiner"),
    (6, "nfr", "Noise-floor Retinex bypass", "Neck", "cngchafifa", False, "model.backbone.0.arch_nfr_wav"),
    (7, "haar", "Stride-4 Haar bypass", "Neck", "ongphng", False, "model.backbone.0.arch_nfr_wav"),
    (8, "fourier", "Phase-preserving Fourier P4", "Neck", "ongphng", False, "model.backbone.0.arch_fourier_p4"),
    (9, "mpdiou", "MPDIoU loss only", "Loss", "ductheslayer", True, "criterion.criterion_loss_fn"),
    (10, "nwd", "NWD loss only", "Loss", "ductheslayer", True, "criterion.criterion_loss_fn"),
    (11, "pmc", "Position-modulated matcher only", "Matcher", "anhgianggg", True, "criterion.matcher"),
    (12, "cqh", "COCO threshold quality head", "Quality", "anhgianggg", False, "model.arch_cqh_head"),
)

ARCH_V2_EXPERIMENTS = {
    f"arch{slot:02d}_{name}": {
        "slot": slot, "account": account,
        "hypothesis_id": f"HYP-ARCH-V2-{slot:02d}",
        "experiment_id": f"EXP-H72820-ARCH-V2-{slot:02d}",
        "slug": f"rf-detr-exdark-h72820-v2-arch{slot:02d}-{name.replace('_', '-')}",
        "title": f"H72820 V2-{slot:02d}: {title}",
        "mode": f"arch{slot:02d}_{name}",
        "target_module_name": target, "is_loss_only": loss_only,
        "axis": axis, "delta": title, "soup_compatible": loss_only,
    }
    for slot, name, title, axis, account, loss_only, target in _SLOTS
}

ARCH_V2_MODES = tuple(ARCH_V2_EXPERIMENTS)
