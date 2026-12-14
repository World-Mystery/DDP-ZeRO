"""Single-node torchrun process and device setup."""

import os
from contextlib import contextmanager
from datetime import timedelta

import torch
import torch.distributed as dist


@contextmanager
def training_context(strategy, device_type):
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    size = int(os.environ.get("WORLD_SIZE", 1))
    if strategy == "single" and size != 1:
        raise ValueError("single requires exactly one process")
    if strategy != "single" and (size < 2 or "LOCAL_RANK" not in os.environ):
        raise ValueError("ddp and zero1 require torchrun with at least two processes")
    if int(os.environ.get("LOCAL_WORLD_SIZE", size)) != size:
        raise ValueError("This benchmark supports one node")

    backend = None
    device = torch.device("cpu")
    if device_type == "cuda":
        if not torch.cuda.is_available() or torch.cuda.device_count() < size:
            raise ValueError(f"Expected {size} visible CUDA device(s)")
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
    if size > 1:
        backend = "nccl" if device_type == "cuda" else "gloo"
        dist.init_process_group(backend=backend, timeout=timedelta(minutes=5))
    try:
        yield rank, local_rank, size, device, backend
    finally:
        if backend:
            dist.destroy_process_group()


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def align_start(device, backend):
    if backend == "nccl":
        dist.barrier(device_ids=[device.index])
    elif backend == "gloo":
        dist.barrier()
    synchronize(device)
