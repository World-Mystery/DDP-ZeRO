"""AdamW construction and per-rank state storage accounting."""

from collections import defaultdict

import torch


def make_optimizer(strategy, parameters, learning_rate, weight_decay):
    options = dict(lr=learning_rate, weight_decay=weight_decay, foreach=False, fused=False)
    if strategy == "zero1":
        from torch.distributed.optim import ZeroRedundancyOptimizer

        optimizer = ZeroRedundancyOptimizer(
            parameters,
            optimizer_class=torch.optim.AdamW,
            parameters_as_bucket_view=False,
            overlap_with_ddp=False,
            **options,
        )
        return optimizer, optimizer.optim
    optimizer = torch.optim.AdamW(parameters, **options)
    return optimizer, optimizer


def local_state_usage(local_optimizer, model):
    """Count allocated storage capacity once per (device, address)."""
    seen = set()
    by_device = defaultdict(int)
    owners = []
    for name, parameter in model.named_parameters():
        state = local_optimizer.state.get(parameter, {})
        if not state:
            continue
        owners.append(name)
        # AdamW state is a flat mapping: step, exp_avg, exp_avg_sq.
        for value in state.values():
            if isinstance(value, torch.Tensor):
                storage = value.untyped_storage()
                device = str(value.device)
                key = (device, storage.data_ptr())
                if key not in seen:
                    by_device[device] += storage.nbytes()
                    seen.add(key)
    return dict(by_device), owners
