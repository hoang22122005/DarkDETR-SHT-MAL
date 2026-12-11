"""Fail-closed preflight on a deep copy of the model and actual optimizer."""
from __future__ import annotations

import copy
import random
from typing import Any, Callable, Sequence, Mapping

import torch
from torch import nn


def audit_model_integrity_and_convergence(
    model: nn.Module,
    dummy_input_fn: Callable[[], Any],
    new_param_keywords: Sequence[str] | None = None,
    loss_fn: Callable[[Any], torch.Tensor] | None = None,
    lr: float = 1e-4,
    verbose: bool = True,
    optimizer: torch.optim.Optimizer | None = None,
    target_module_name: str | None = None,
    lr_scheduler: Any | None = None,
    is_control: bool = False,
    # V3 Backward-compatible multi-step & isolated criterion extensions
    max_probe_updates: int = 1,
    allowed_zero_grad_step1: Sequence[str] | None = None,
    loss_factory: Callable[[nn.Module], Callable[[Any], torch.Tensor]] | None = None,
    is_loss_only: bool = False,
) -> dict[str, Any]:
    """Check insertion, call-path, loss gradient and real optimizer steps on copies.

    ``optimizer`` must be the actual configured training optimizer and ``loss_fn``
    (or ``loss_factory``) must compute the actual training criterion using the
    supplied batch targets. The caller is responsible for verifying criterion fidelity
    and checkpoint round-trip. A synthetic loss is not accepted as proof of training integrity.
    Model, optimizer and an optional scheduler are deep-copied together. When
    a target learning rate is zero during warmup, one zero-rate optimizer step
    and scheduler step are simulated on the copies, followed by a fresh
    forward/backward and positive-rate update(s). Training state and RNG are
    restored; the live optimizer and schedule are never stepped.

    V3 Extension:
    - ``max_probe_updates`` (1 or 2): Allows up to 2 probe updates to verify delayed
      upstream gradients (e.g. for R zero-output linear init).
    - ``allowed_zero_grad_step1``: Exact list of tensor parameter names permitted to
      have 0 gradient at step 1. At step 2, ALL target tensors must have finite nonzero gradient.
    - ``loss_factory``: Generates criterion bound to the cloned copy of the model,
      preventing mutations of live trainer/model state.
    """
    del lr  # retained only for compatibility; never substitute a new optimizer
    if is_control or is_loss_only:
        if not new_param_keywords:
            new_param_keywords = ("projector",)
        if not target_module_name:
            target_module_name = "backbone.0.projector"
    if loss_fn is None and loss_factory is None:
        raise ValueError('preflight requires training criterion loss_fn or loss_factory')
    if not new_param_keywords or not target_module_name or optimizer is None:
        raise ValueError('preflight requires target keywords, target module, and training optimizer')
    if max_probe_updates not in (1, 2):
        raise ValueError(f'preflight max_probe_updates must be 1 or 2, got {max_probe_updates}')

    cpu_rng = torch.random.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    python_rng = random.getstate()
    try:
        import numpy as np
    except ImportError:
        np = None
    numpy_rng = np.random.get_state() if np is not None else None

    live_tracker = getattr(optimizer, "_step_tracker", None)
    live_step_before = getattr(live_tracker, "actual_optimizer_step_count", 0) if live_tracker is not None else 0

    try:
        audit_model, audit_optimizer, audit_scheduler = copy.deepcopy((model, optimizer, lr_scheduler))
        if audit_scheduler is not None and getattr(audit_scheduler, 'optimizer', None) is not audit_optimizer:
            raise AssertionError('preflight: scheduler is not attached to the supplied training optimizer')

        # Bind criterion to cloned copy if factory is provided
        if loss_factory is not None:
            active_loss_fn = loss_factory(audit_model)
        else:
            active_loss_fn = loss_fn

        targets = {n: p for n, p in audit_model.named_parameters()
                   if any(k in n for k in new_param_keywords)}
        if not targets or any(not p.requires_grad for p in targets.values()):
            raise AssertionError('preflight: missing or frozen target parameters')
        optimizer_ids = {id(p) for group in audit_optimizer.param_groups for p in group['params']}
        missing = [n for n, p in targets.items() if id(p) not in optimizer_ids]
        if missing:
            raise AssertionError(f'preflight: target parameters missing from training optimizer: {missing}')

        modules = dict(audit_model.named_modules())
        if target_module_name not in modules and not is_loss_only:
            raise AssertionError(f'preflight: target module not found: {target_module_name}')

        calls = []
        handle = None
        if target_module_name in modules:
            handle = modules[target_module_name].register_forward_hook(lambda *_: calls.append(1))
        elif is_loss_only:
            # Wire hook directly to criterion module to measure actual loss execution
            if isinstance(active_loss_fn, nn.Module):
                handle = active_loss_fn.register_forward_hook(lambda *_: calls.append(1))
            elif hasattr(active_loss_fn, "criterion") and isinstance(active_loss_fn.criterion, nn.Module):
                handle = active_loss_fn.criterion.register_forward_hook(lambda *_: calls.append(1))

        audit_model.train()
        audit_optimizer.zero_grad(set_to_none=True)
        batch = dummy_input_fn()

        def forward_and_backward(step_idx: int):
            audit_optimizer.zero_grad(set_to_none=True)
            if isinstance(batch, dict):
                output = audit_model(**batch)
            elif isinstance(batch, (tuple, list)):
                output = audit_model(*batch)
            else:
                output = audit_model(batch)
            loss = active_loss_fn(output)
            if not isinstance(loss, torch.Tensor) or loss.numel() != 1 or not torch.isfinite(loss).item():
                raise AssertionError('preflight: criterion must return a finite scalar loss')
            loss.backward()
            gradients = {}
            for name, param in targets.items():
                grad = param.grad
                if grad is None or not torch.isfinite(grad).all():
                    raise AssertionError(f'preflight: missing or nonfinite gradient: {name}')
                gnorm = float(grad.norm().item())
                if gnorm == 0:
                    if step_idx == 1 and allowed_zero_grad_step1 and name in allowed_zero_grad_step1:
                        # Permitted delayed gradient for step 1
                        pass
                    else:
                        raise AssertionError(f'preflight: unexpected zero gradient at step {step_idx}: {name}')
                gradients[name] = gnorm
            return loss, gradients

        all_step_gradients = []
        before = {name: p.detach().clone() for name, p in targets.items()}

        try:
            # Step 1
            loss, gradients = forward_and_backward(step_idx=1)
            all_step_gradients.append(gradients)
            if handle is not None and not calls:
                raise AssertionError(f'preflight: target module {target_module_name} was not called during forward')

            target_ids = {id(p) for p in targets.values()}
            target_groups = [g for g in audit_optimizer.param_groups if any(id(p) in target_ids for p in g['params'])]
            initial_lrs = [float(g['lr']) for g in target_groups]
            warmup_step = any(rate == 0 for rate in initial_lrs)

            if warmup_step:
                if audit_scheduler is None:
                    raise AssertionError('preflight: zero target LR requires the actual training scheduler')
                if any(rate < 0 for rate in initial_lrs):
                    raise AssertionError('preflight: negative target learning rate')
                audit_optimizer.step()  # same zero-rate warmup update as training, on copies only
                audit_scheduler.step()
                if any(float(g['lr']) <= 0 for g in target_groups):
                    raise AssertionError('preflight: target LR remains nonpositive after warmup step')
                loss, gradients = forward_and_backward(step_idx=1)
                all_step_gradients[-1] = gradients

            audit_optimizer.step()
            if audit_scheduler is not None and not warmup_step:
                audit_scheduler.step()

            # Optional Step 2 (for multi-step probe like R)
            if max_probe_updates >= 2:
                loss, gradients2 = forward_and_backward(step_idx=2)
                all_step_gradients.append(gradients2)
                audit_optimizer.step()
                if audit_scheduler is not None:
                    audit_scheduler.step()
                gradients = gradients2

        finally:
            if handle is not None:
                handle.remove()

        if live_tracker is not None:
            live_step_after = getattr(live_tracker, "actual_optimizer_step_count", 0)
            if live_step_after != live_step_before:
                raise AssertionError(f"preflight: live optimizer tracker was mutated during preflight ({live_step_before} -> {live_step_after})")

        changes = {}
        zero_delta_rounding = []
        for name, param in targets.items():
            delta = float((param.detach() - before[name]).norm().item())
            if not torch.isfinite(param).all():
                raise AssertionError(f'preflight: nonfinite parameter detected after update: {name}')
            if delta <= 0:
                if gradients.get(name, 0.0) > 0.0:
                    zero_delta_rounding.append(name)
                else:
                    raise AssertionError(f'preflight: invalid or zero optimizer update: {name}')
            changes[name] = delta

        component_delta_norm = float(torch.tensor(list(changes.values())).norm().item()) if changes else 0.0
        if component_delta_norm <= 0:
            raise AssertionError(f'preflight: zero component optimizer update for {target_module_name}')

        result = {
            'status': 'PASSED',
            'probe_updates': max_probe_updates,
            'call_count': len(calls),
            'loss': float(loss.detach()),
            'gradient_norms': gradients,
            'gradient_norms_per_step': all_step_gradients,
            'parameter_delta_norms': changes,
            'component_delta_norm': component_delta_norm,
            'zero_delta_rounding': zero_delta_rounding,
            'target_params_count': sum(p.numel() for p in targets.values()),
            'target_initial_lrs': initial_lrs,
            'simulated_zero_lr_warmup_step': warmup_step,
            'allowed_zero_grad_step1': list(allowed_zero_grad_step1) if allowed_zero_grad_step1 else [],
            'audit_isolated_from_training_state': True,
        }
        if verbose:
            print(f"Preflight PASS: {target_module_name}, steps={max_probe_updates}, calls={result['call_count']}, tensors={len(targets)}")
        return result
    finally:
        torch.random.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        random.setstate(python_rng)
        if np is not None:
            np.random.set_state(numpy_rng)
