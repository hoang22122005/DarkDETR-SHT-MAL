"""Run one frozen branch and report scope-limited zero-gate acceptance."""
from collections import Counter
import json
import math
from pathlib import Path

import torch
from pytorch_lightning import Callback

from . import atomic_relaunch as base
from .resplit_80_20 import materialize
from .soup_faithful_losses import RuntimeFidelity, configure, contract_tests, install

GATES = {"mal": ("gate_enc", "gate_dec"), "o2m": ("gate_o2m",)}


class GateEvidence(Callback):
    def __init__(self, names):
        self.names = names
        self.steps = Counter()
        self.epochs = {}

    def on_train_start(self, trainer, module):
        parameters = dict(module.criterion.named_parameters())
        self.parameters = {name: parameters[f"intervention.{name}"] for name in self.names}
        assert all(p.requires_grad and not torch.count_nonzero(p) for p in self.parameters.values())

    def on_before_optimizer_step(self, trainer, module, optimizer):
        for name, p in self.parameters.items():
            g = p.grad
            if g is not None and torch.isfinite(g).all() and torch.linalg.vector_norm(g) > 0:
                self.steps[name] += 1

    def on_validation_epoch_end(self, trainer, module):
        if not trainer.sanity_checking:
            self.epochs[trainer.current_epoch + 1] = {
                n: {"nonzero_grad_steps": self.steps[n], "absolute_delta": float(p.detach().float().norm())}
                for n, p in self.parameters.items()
            }


def run(cfg, audit_fn, input_resolver=None):
    root = Path("/kaggle/working")
    spec = cfg["split"]
    names = GATES.get(cfg["mode"], ())
    gates = GateEvidence(names)

    def inputs():
        original, weights = base.resolve_inputs()
        destination = root / "development_80_20"
        materialize(original, destination, spec)
        return destination, weights

    def initialize(model, path, mode):
        info = base.load_author_state(model, path, mode)
        if mode != "m0":
            counts = spec["train_box_counts"]
            total = sum(counts)
            with torch.no_grad():
                for name, bias in model.named_parameters():
                    if "class_embed" in name and name.endswith(".bias"):
                        for c, count in enumerate(counts):
                            bias[c] -= 0.10 * math.log(12 * count / total)
            info.update(prior_bias_calibration=True, prior_alpha=0.10, train_box_counts=counts)
        return info

    def preflight(**kwargs):
        evidence = audit_fn(**kwargs)
        assert evidence["call_count"] > 0
        assert all(math.isfinite(d) and d > 0 for d in evidence["parameter_delta_norms"].values())
        return evidence

    base.run(
        cfg, audit_fn=preflight, input_resolver=input_resolver or inputs, initializer=initialize,
        criterion_installer=lambda criterion, mode: criterion if mode == "m0" else install(criterion, mode),
        contract_tests=contract_tests, configure_module=configure,
        extra_callbacks=[RuntimeFidelity(), gates],
    )
    audit_path = root / "convergence_audit.json"
    audit = json.loads(audit_path.read_bytes())
    summary = json.loads((root / "run_summary.json").read_bytes())
    fidelity = json.loads((root / "fidelity_runtime.json").read_bytes())
    selection = audit["selected_checkpoint"]
    assert summary["checkpoint_sha256"] == selection["sha256"]
    reasons = list(audit["reasons"])
    evidence = {}
    if names:
        group = audit["history"][-1]["groups"]["new_loss"]
        selected = gates.epochs[selection["epoch"] + 1]
        final = gates.epochs[cfg["epochs"]]
        evidence = {"initial_norm": group["initial_norm"], "selected": selected, "final": final}
        verified = group["initial_norm"] == 0 and group["tensor_count"] == len(names)
        verified &= all(
            math.isfinite(row["absolute_delta"]) and row["absolute_delta"] > 0 and row["nonzero_grad_steps"] > 0
            for stage in (selected, final) for row in stage.values()
        )
        if verified:
            gate_reasons = {"new_loss_r_change_outside_2_40_percent",
                            "new_loss_strict_project_r_change_outside_2_40_percent"}
            reasons = [reason for reason in reasons if reason not in gate_reasons]
        else:
            reasons.append("zero_gate_gradient_or_absolute_update_missing")
    if cfg["mode"] not in ("m0", "m1") and fidelity["calls"] <= 0:
        reasons.append("criterion_intervention_not_called_in_training")
    accepted = not reasons and selection["accepted"] and summary["actual_optimizer_steps"] > 0
    result = {
        "cohort": cfg["cohort"], "mode": cfg["mode"], "accepted": accepted, "reasons": reasons,
        "raw_audit_accepted": audit["accepted"], "raw_audit_sha256": base.sha(audit_path),
        "zero_gate_policy": "finite_nonzero_gradient_and_absolute_displacement",
        "gate_evidence": evidence, "checkpoint_sha256": summary["checkpoint_sha256"],
        "annotation_sha256": spec["annotation_sha256"], "selected_epoch": selection["epoch"] + 1,
        "initial_detector_sha256": json.loads((root / "common_initialization.json").read_bytes())["detector_state_sha256"],
        "test_evaluated": False,
    }
    if "run" in cfg:
        history = json.loads((root / cfg["slug"] / "validation_history.json").read_bytes())
        scores = [row["ema_map"] for row in history]
        assert len(scores) == cfg["epochs"] and all(math.isfinite(score) for score in scores)
        min_delta = cfg["plateau_min_delta_ap_points"]
        patience = cfg["plateau_patience_epochs"]
        reference, last_improvement = scores[0], 1
        for epoch, score in enumerate(scores[1:], 2):
            if score >= reference + min_delta:
                reference, last_improvement = score, epoch
        result.update(
            run=cfg["run"], seed=cfg["seed"], selection="best_EMA_validation_bbox_map",
            selected_validation_ap_points=scores[result["selected_epoch"] - 1],
            validation_ema_ap_points=scores,
            validation_plateau={
                "min_delta_ap_points": min_delta, "patience_epochs": patience,
                "last_meaningful_improvement_epoch": last_improvement,
                "status": "plateau_observed" if len(scores) - last_improvement >= patience else "plateau_not_established",
            },
        )
    base.write_json(root / f"{cfg.get('run', cfg['mode'])}_acceptance.json", result)
    print("COHORT_ACCEPTANCE", json.dumps(result), flush=True)
