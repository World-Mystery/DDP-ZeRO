"""Summarize one completed suite and draw figures for measured CUDA runs."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "results" / "runs"
RTOL, ATOL = 1e-5, 1e-6
MIB = 2**20
STRATEGIES = ("single", "ddp", "zero1")
NAMES = {"single": "Single GPU", "ddp": "DDP", "zero1": "DDP + ZeRO-1"}
COLORS = {"single": "#64748b", "ddp": "#2563a6", "zero1": "#158475"}


def latest_cuda_suite():
    suites = list(RUNS.glob("cuda-*/summary/summary.json"))
    if not suites:
        raise ValueError("No completed CUDA suite. Run bash run_exp.sh or pass a suite path.")
    return max(suites, key=lambda path: path.stat().st_mtime).parents[1]


def comparison_config(record):
    return {key: value for key, value in record["config"].items() if key not in ("strategy", "repeat")}


def load_runs(suite):
    runs = {strategy: {} for strategy in STRATEGIES}
    for log in sorted((suite / "raw").glob("*/run.json")):
        record = json.loads(log.read_text())
        strategy, repeat = (record["config"][key] for key in ("strategy", "repeat"))
        if repeat in runs[strategy]:
            raise ValueError(f"Duplicate run: {strategy} {repeat}")
        if not all(record["checks"].values()):
            raise ValueError(f"Run has a failed correctness check: {log}")
        runs[strategy][repeat] = (record, log.parent)
    repeats = sorted(runs["single"])
    if not repeats or repeats != list(range(1, len(repeats) + 1)):
        raise ValueError("Expected consecutive repeats starting at 1")
    if any(sorted(group) != repeats for group in runs.values()):
        raise ValueError("Every strategy needs the same repeat IDs")

    single = runs["single"][1][0]
    ddp = runs["ddp"][1][0]
    for strategy, group in runs.items():
        for record, path in group.values():
            baseline = single if strategy == "single" else ddp
            if (
                comparison_config(record) != comparison_config(single)
                or record["model"] != single["model"]
                or record["environment"] != baseline["environment"]
                or [r["gpu"] for r in record["ranks"]] != [r["gpu"] for r in baseline["ranks"]]
            ):
                raise ValueError(f"Mismatched experiment controls: {path}")
    for key in ("pytorch", "cuda_build", "python", "os"):
        if single["environment"][key] != ddp["environment"][key]:
            raise ValueError(f"Mismatched single/distributed environment: {key}")
    if single["ranks"][0]["gpu"] != ddp["ranks"][0]["gpu"]:
        raise ValueError("Single GPU must match the first DDP GPU")
    return runs, repeats


def compare_parameters(ddp_path, zero_path):
    baseline = torch.load(ddp_path / "final.pt", map_location="cpu", weights_only=True, mmap=True)
    sharded = torch.load(zero_path / "final.pt", map_location="cpu", weights_only=True, mmap=True)
    if baseline.keys() != sharded.keys():
        raise ValueError("Final parameters have different names")

    max_abs, diff_sq, ref_sq = 0.0, 0.0, 0.0
    allclose = True
    for name, reference in baseline.items():
        candidate = sharded[name]
        if reference.shape != candidate.shape or reference.dtype != candidate.dtype:
            raise ValueError(f"Final parameters have incompatible shape or dtype: {name}")
        for ref, test in zip(reference.flatten().split(2**20), candidate.flatten().split(2**20)):
            ref, test = ref.double(), test.double()
            diff = test - ref
            max_abs = max(max_abs, diff.abs().max().item())
            diff_sq += diff.square().sum().item()
            ref_sq += ref.square().sum().item()
            allclose &= bool(torch.allclose(test, ref, rtol=RTOL, atol=ATOL))
    return {
        "parameter_allclose": allclose, "parameter_max_abs_error": max_abs,
        "parameter_relative_l2": math.sqrt(diff_sq / ref_sq) if ref_sq else None,
    }


def percent_saved(baseline, sharded):
    return 100 * (1 - sharded / baseline) if baseline else None


def pair_metrics(ddp_run, zero_run):
    ddp, ddp_path = ddp_run
    zero, zero_path = zero_run
    for key in ("initial_parameter_sha256", "data_sha256"):
        if [rank[key] for rank in ddp["ranks"]] != [rank[key] for rank in zero["ranks"]]:
            raise ValueError(f"DDP and ZeRO-1 differ in {key}")
    ddp_m, zero_m = ddp["measurement"], zero["measurement"]
    ddp_loss, zero_loss = (
        torch.tensor(m["global_loss_by_step"], dtype=torch.float64) for m in (ddp_m, zero_m)
    )
    result = compare_parameters(ddp_path, zero_path)
    result.update(
        initial_parameters_match=True,
        rank_data_match=True,
        loss_allclose=bool(torch.allclose(zero_loss, ddp_loss, rtol=RTOL, atol=ATOL)),
        loss_max_abs_error=(zero_loss - ddp_loss).abs().max().item(),
        peak_allocated_saved_pct=percent_saved(*(
            m["memory_max_across_ranks"]["peak_allocated_bytes"] for m in (ddp_m, zero_m)
        )),
        device_optimizer_state_saved_pct=percent_saved(*(
            m["max_rank_device_optimizer_state_bytes"] for m in (ddp_m, zero_m)
        )),
        total_optimizer_state_saved_pct=percent_saved(*(
            m["max_rank_optimizer_state_bytes"] for m in (ddp_m, zero_m)
        )),
    )
    return result


def stats(values):
    values = [value for value in values if value is not None]
    return {
        "n": len(values), "mean": statistics.mean(values) if values else None,
        "sd": statistics.stdev(values) if len(values) > 1 else None,
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect_metrics(runs, repeats):
    repeat_rows, rank_rows, loss_rows, pairs = [], [], [], []
    for repeat in repeats:
        single_throughput = runs["single"][repeat][0]["measurement"]["throughput_samples_s"]
        for strategy in STRATEGIES:
            record = runs[strategy][repeat][0]
            measure = record["measurement"]
            size = record["environment"]["world_size"]
            speedup = measure["throughput_samples_s"] / single_throughput
            label = {"strategy": strategy, "repeat": repeat}
            repeat_rows.append({
                **label, "world_size": size, "global_batch_size": measure["global_batch_size"],
                "global_elapsed_s": measure["global_elapsed_s"], "mean_step_ms": measure["mean_step_ms"],
                "throughput_samples_s": measure["throughput_samples_s"],
                "global_tokens_per_step": measure.get("global_tokens_per_step"),
                "throughput_tokens_s": measure.get("throughput_tokens_s"),
                "speedup_vs_single": speedup if strategy != "zero1" else None,
                "parallel_efficiency_pct": 100 * speedup / size if strategy != "zero1" else None,
                **measure["memory_max_across_ranks"],
                "max_rank_optimizer_state_bytes": measure["max_rank_optimizer_state_bytes"],
                "max_rank_device_optimizer_state_bytes": measure["max_rank_device_optimizer_state_bytes"],
            })
            for row in record["ranks"]:
                rank_rows.append({
                    **label, "rank": row["rank"], "elapsed_s": row["elapsed_s"], **row["memory"],
                    "optimizer_state_bytes_total": row["optimizer_state_bytes_total"],
                    "optimizer_state_bytes_on_training_device": row["optimizer_state_bytes_on_training_device"],
                    "optimizer_parameter_elements": row["optimizer_parameter_elements"],
                    "gpu_name": row["gpu"]["name"] if row["gpu"] else None,
                })
            for step, loss in enumerate(measure["global_loss_by_step"], 1):
                loss_rows.append({**label, "measured_step": step, "global_loss": loss})
        pairs.append({"repeat": repeat, **pair_metrics(runs["ddp"][repeat], runs["zero1"][repeat])})
    return repeat_rows, rank_rows, loss_rows, pairs


def draw_gpu_figures(output, summary, per_rank, losses, size, batch_size, seq_len):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(exist_ok=True)
    plt.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.grid": True, "axes.grid.axis": "y", "grid.alpha": 0.22, "font.size": 11,
    })
    ddp_pair = ("ddp", "zero1")
    throughput_field = "throughput_tokens_s" if seq_len is not None else "throughput_samples_s"
    throughput_label = "Throughput (tokens/s)" if seq_len is not None else "Throughput (samples/s)"
    workload = f"batch {batch_size} per GPU"
    if seq_len is not None:
        workload += f", {seq_len} tokens per sequence"

    def save(fig, name):
        fig.savefig(output / f"{name}.png", dpi=180, facecolor="white")
        plt.close(fig)

    def bars(ax, strategies, field, ylabel, scale=1):
        vals = [summary[strategy][field] for strategy in strategies]
        ax.bar([NAMES[s] for s in strategies], [v["mean"] * scale for v in vals],
               yerr=[(v["sd"] or 0) * scale for v in vals], capsize=4,
               color=[COLORS[s] for s in strategies], width=0.58)
        ax.set_ylabel(ylabel)

    for field, label, name in (
        (throughput_field, throughput_label, "exp1_throughput"),
        ("mean_step_ms", "Mean step time (ms)", "exp1_time"),
    ):
        fig, ax = plt.subplots(figsize=(6.4, 4), layout="constrained")
        fig.suptitle(f"Experiment 1 | 1 vs {size} GPUs\n{workload}")
        bars(ax, ("single", "ddp"), field, label)
        save(fig, name)

    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.8), layout="constrained")
    bars(axes[0], ("single", "ddp"), "speedup_vs_single", "Throughput speedup (×)")
    bars(axes[1], ("single", "ddp"), "parallel_efficiency_pct", "Parallel efficiency (%)")
    axes[0].axhline(size, color="#888", linestyle="--", label="Ideal DDP")
    axes[1].axhline(100, color="#888", linestyle="--", label="Ideal")
    for ax in axes:
        ax.legend()
    fig.suptitle("Experiment 1 | Throughput scaling")
    save(fig, "exp1_scaling")

    for field, title, name in (
        ("peak_allocated_bytes", "Peak allocated memory", "exp2_peak"),
        ("optimizer_state_bytes_on_training_device", "GPU optimizer state storage", "exp2_optimizer"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(9.3, 4), sharey=True, layout="constrained")
        ranks = list(range(size))
        for index, strategy in enumerate(ddp_pair):
            vals = [stats([r[field] for r in per_rank if r["rank"] == rank and r["strategy"] == strategy])
                    for rank in ranks]
            axes[0].bar([rank + (index - 0.5) * 0.34 for rank in ranks],
                        [v["mean"] / MIB for v in vals], width=0.34, color=COLORS[strategy],
                        yerr=[(v["sd"] or 0) / MIB for v in vals], capsize=3, label=NAMES[strategy])
        axes[0].set(xlabel="Rank", ylabel="Memory (MiB)", xticks=ranks, title="Per rank")
        axes[0].legend(fontsize=9)
        max_key = "peak_allocated_bytes" if name == "exp2_peak" else "max_rank_device_optimizer_state_bytes"
        bars(axes[1], ddp_pair, max_key, "", 1 / MIB)
        axes[1].set_title("Maximum rank per repeat")
        fig.suptitle(f"Experiment 2 | {title}")
        save(fig, name)

    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.8), layout="constrained")
    bars(axes[0], ddp_pair, throughput_field, throughput_label)
    bars(axes[1], ddp_pair, "mean_step_ms", "Mean step time (ms)")
    fig.suptitle("Experiment 2 | Training performance")
    save(fig, "exp2_performance")

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for strategy, style in zip(ddp_pair, ("-", "--")):
        by_step = {}
        for row in losses:
            if row["strategy"] == strategy:
                by_step.setdefault(row["measured_step"], []).append(row["global_loss"])
        steps = sorted(by_step)
        vals = [stats(by_step[step]) for step in steps]
        means = [v["mean"] for v in vals]
        sd = [v["sd"] or 0 for v in vals]
        ax.plot(steps, means, style, label=NAMES[strategy], color=COLORS[strategy])
        ax.fill_between(steps, [m - s for m, s in zip(means, sd)],
                        [m + s for m, s in zip(means, sd)], alpha=0.14, color=COLORS[strategy])
    loss_label = "Mean next-token cross-entropy" if seq_len is not None else "Global mean MSE"
    ax.set(xlabel="Measured training step (after warmup)", ylabel=loss_label)
    ax.legend()
    fig.suptitle("Experiment 2 | Loss trajectory")
    save(fig, "exp2_loss")


def summarize(suite):
    torch.set_num_threads(1)
    runs, repeats = load_runs(suite)
    rows, ranks, losses, pairs = collect_metrics(runs, repeats)
    fields = list(rows[0])[4:]
    grouped = {
        strategy: {field: stats([r[field] for r in rows if r["strategy"] == strategy]) for field in fields}
        for strategy in STRATEGIES
    }
    mode = runs["single"][1][0]["config"]["device"]
    pair_fields = (
        "peak_allocated_saved_pct", "device_optimizer_state_saved_pct", "total_optimizer_state_saved_pct",
        "parameter_max_abs_error", "parameter_relative_l2", "loss_max_abs_error",
    )
    passed = all(row["parameter_allclose"] and row["loss_allclose"] for row in pairs)
    summary = {
        "device": mode, "repeat_count": len(repeats),
        "strategy_settings": {
            strategy: {key: runs[strategy][1][0][key] for key in ("config", "environment", "model")}
            for strategy in STRATEGIES
        },
        "rtol": RTOL, "atol": ATOL, "all_pairs_numerically_consistent": passed,
        "strategies": grouped, "paired_metrics": {field: stats([p[field] for p in pairs]) for field in pair_fields},
        "paired_checks": pairs,
    }

    output = suite / "summary"
    output.mkdir(exist_ok=True)
    for name, records in (("repeats", rows), ("ranks", ranks), ("losses", losses), ("pairs", pairs)):
        write_csv(output / f"{name}.csv", records)
    write_csv(output / "statistics.csv", [
        {"group": strategy, "metric": field, **value}
        for strategy, metrics in {**grouped, "ddp_vs_zero1": summary["paired_metrics"]}.items()
        for field, value in metrics.items()
    ])
    if mode == "cuda":
        ddp = runs["ddp"][1][0]
        draw_gpu_figures(suite / "figures", grouped, ranks, losses,
                         ddp["environment"]["world_size"], ddp["config"]["batch_size"],
                         ddp["config"].get("seq_len"))
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Summary: {output} | DDP/ZeRO-1 numeric agreement: {passed}")
    if not passed:
        raise ValueError("DDP / ZeRO-1 numerical mismatch. See summary/pairs.csv.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path, nargs="?", help="Suite folder, defaults to latest CUDA summary")
    args = parser.parse_args()
    try:
        summarize(args.suite if args.suite else latest_cuda_suite())
    except ValueError as error:
        parser.exit(1, f"{error}\n")
