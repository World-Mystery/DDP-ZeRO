"""Run one benchmark repeat. Rank zero writes its own immutable run directory."""

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from distributed import align_start, synchronize, training_context
from models import DecoderTransformer, prepare_batches
from optimizer import local_state_usage, make_optimizer


STEADY_POINT = "after final measured optimizer.step, with gradients resident"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", required=True, choices=("single", "ddp", "zero1"))
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-layers", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16, help="Sequences per device")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--bucket-mb", type=float, default=25)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True, help="New run directory")
    args = parser.parse_args()
    if args.vocab_size < 2 or min(args.seq_len, args.d_model, args.n_heads, args.n_layers) < 1:
        parser.error("decoder dimensions must be positive and vocab size must be at least two")
    if args.d_model % args.n_heads != 0:
        parser.error("--d-model must be divisible by --n-heads")
    if min(args.batch_size, args.warmup, args.steps, args.cpu_threads, args.repeat) < 1:
        parser.error("batch size, warmup, steps, CPU threads and repeat must be positive")
    if not 0 <= args.seed < 2**32 - 1:
        parser.error("--seed must be in [0, 2**32-2]")
    if not all(map(math.isfinite, (args.lr, args.bucket_mb, args.weight_decay))):
        parser.error("optimizer and bucket options must be finite")
    if args.lr <= 0 or args.bucket_mb <= 0 or args.weight_decay < 0:
        parser.error("lr and bucket size must be positive and weight decay nonnegative")
    return args


def model_digest(state):
    fingerprint = hashlib.sha256()
    for name, value in state.items():
        fingerprint.update(name.encode())
        fingerprint.update(memoryview(value.numpy()))
    return fingerprint.hexdigest()


def training_step(model, optimizer, batch):
    inputs, targets = batch
    optimizer.zero_grad(set_to_none=True)
    logits = model(inputs)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten())
    loss.backward()
    optimizer.step()
    return loss.detach()


def memory_metrics(device):
    if device.type == "cpu":
        return dict.fromkeys(("peak_allocated_bytes", "steady_allocated_bytes",
                              "peak_reserved_bytes", "steady_reserved_bytes"))
    return {
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "steady_allocated_bytes": torch.cuda.memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "steady_reserved_bytes": torch.cuda.memory_reserved(device),
    }


def benchmark(args, rank, local_rank, size, device, backend):
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.cpu_threads)
    # Enforce FP32 matrix multiplications, including on TF32-capable GPUs.
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(args.seed)
    module = DecoderTransformer(args.vocab_size, args.seq_len, args.d_model, args.n_heads, args.n_layers)
    initial_digest = model_digest(module.state_dict())
    parameter_sizes = {name: p.numel() for name, p in module.named_parameters()}
    module.to(device)

    model = module
    if backend:
        model = DDP(
            module, device_ids=[local_rank] if device.type == "cuda" else None,
            broadcast_buffers=False, bucket_cap_mb=args.bucket_mb, gradient_as_bucket_view=True,
        )
    optimizer, local_optimizer = make_optimizer(
        args.strategy, model.parameters(), args.lr, args.weight_decay
    )
    batches, data_digest = prepare_batches(
        args.vocab_size, args.seq_len, args.batch_size, args.warmup + args.steps, args.seed, rank, device
    )
    measured_losses = torch.empty(args.steps, dtype=torch.float32, device=device)
    for batch in batches[:args.warmup]:
        training_step(model, optimizer, batch)

    synchronize(device)
    align_start(device, backend)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    for step, batch in enumerate(batches[args.warmup:]):
        measured_losses[step] = training_step(model, optimizer, batch)
    synchronize(device)
    elapsed = perf_counter() - started
    memory = memory_metrics(device)

    state_bytes, owners = local_state_usage(local_optimizer, module)
    final_state = {name: value.cpu() for name, value in module.state_dict().items()}
    gpu = None
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        gpu = {
            "name": props.name, "total_memory_bytes": props.total_memory,
            "compute_capability": list(torch.cuda.get_device_capability(device)),
        }

    local = {
        "rank": rank, "local_rank": local_rank, "device": str(device), "gpu": gpu,
        "elapsed_s": elapsed, "memory": memory, "optimizer_state_bytes_by_device": state_bytes,
        "optimizer_state_bytes_total": sum(state_bytes.values()),
        "optimizer_state_bytes_on_training_device": state_bytes.get(str(device), 0),
        "optimizer_parameter_names": owners,
        "optimizer_parameter_elements": sum(parameter_sizes[name] for name in owners),
        "initial_parameter_sha256": initial_digest, "final_parameter_sha256": model_digest(final_state),
        "data_sha256": data_digest, "sample_id_first_step_start": rank * args.batch_size,
        "sample_id_step_stride": size * args.batch_size,
        "local_loss_by_step": [
            value if math.isfinite(value) else None for value in measured_losses.cpu().tolist()
        ],
    }
    ranks = [local]
    if backend:
        ranks = [None] * size if rank == 0 else None
        dist.gather_object(local, ranks, dst=0)
    if rank != 0:
        return
    save_run(args, ranks, backend, parameter_sizes, final_state)


def save_run(args, ranks, backend, parameter_sizes, final_state):
    size = len(ranks)
    worst_elapsed = max(row["elapsed_s"] for row in ranks)
    batch_size = args.batch_size * size
    checks = {
        "initial_replicas_identical": len({row["initial_parameter_sha256"] for row in ranks}) == 1,
        "final_replicas_identical": len({row["final_parameter_sha256"] for row in ranks}) == 1,
        "rank_data_distinct": len({row["data_sha256"] for row in ranks}) == size,
        "finite_losses": all(None not in row["local_loss_by_step"] for row in ranks),
    }
    owners = [set(row["optimizer_parameter_names"]) for row in ranks]
    checks["expected_optimizer_ownership"] = (
        set.union(*owners) == set(parameter_sizes) and sum(map(len, owners)) == len(parameter_sizes)
        if args.strategy == "zero1" else all(names == set(parameter_sizes) for names in owners)
    )
    memory_keys = ranks[0]["memory"]
    peak_across_ranks = {
        key: max(row["memory"][key] for row in ranks) if args.device == "cuda" else None
        for key in memory_keys
    }
    loss_by_step = [
        sum(step_losses) / size if None not in step_losses else None
        for step_losses in zip(*(row["local_loss_by_step"] for row in ranks))
    ]
    config = vars(args).copy()
    config.pop("out")
    result = {
        "config": config,
        "environment": {
            "pytorch": str(torch.__version__), "cuda_build": torch.version.cuda,
            "python": platform.python_version(), "os": platform.platform(), "backend": backend,
            "nccl": torch.cuda.nccl.version() if backend == "nccl" else None,
            "world_size": size, "gpu_count": size if args.device == "cuda" else 0,
        },
        "model": {
            "architecture": "decoder_only_transformer", "loss": "next_token_cross_entropy",
            "parameter_count": sum(parameter_sizes.values()), "dtype": "float32",
        },
        "measurement": {
            "steady_memory_point": STEADY_POINT, "global_batch_size": batch_size,
            "global_elapsed_s": worst_elapsed, "mean_step_ms": 1000 * worst_elapsed / args.steps,
            "throughput_samples_s": batch_size * args.steps / worst_elapsed,
            "global_tokens_per_step": batch_size * args.seq_len,
            "throughput_tokens_s": batch_size * args.seq_len * args.steps / worst_elapsed,
            "memory_max_across_ranks": peak_across_ranks,
            "max_rank_optimizer_state_bytes": max(row["optimizer_state_bytes_total"] for row in ranks),
            "max_rank_device_optimizer_state_bytes": max(
                row["optimizer_state_bytes_on_training_device"] for row in ranks
            ),
            "global_loss_by_step": loss_by_step,
        },
        "checks": checks, "ranks": ranks,
    }
    if args.strategy != "single":
        torch.save(final_state, args.out / "final.pt")
    # A complete JSON file is the marker that a repeat finished writing.
    temp = args.out / "run.json.tmp"
    temp.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.rename(args.out / "run.json")
    print(f"{args.strategy} repeat {args.repeat}: {args.out / 'run.json'}  {checks}", flush=True)
    if not all(checks.values()):
        raise RuntimeError(f"Correctness check failed: {checks}")


def main():
    args = parse_args()
    with training_context(args.strategy, args.device) as context:
        benchmark(args, *context)


if __name__ == "__main__":
    main()
