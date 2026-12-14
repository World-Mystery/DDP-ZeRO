"""Generate analytical model-state and payload data, distinct from measurements."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results" / "theoretical"
FIGURES = ROOT / "figures" / "theoretical"
DIAGRAMS = ROOT / "figures" / "diagrams"
GIB, MIB = 2**30, 2**20
N_VALUES = (1, 2, 4, 8, 16, 32, 64)
PARAMETERS = (10**6, 10**7, 5 * 10**7, 10**8, 5 * 10**8, 10**9)
FOCUS_PARAMETERS = 10**8
FOCUS_N = 2
PRECISIONS = {
    "FP16 mixed precision": (2, 2, 12),
    "FP32": (4, 4, 8),
}
STRATEGIES = ("DDP", "ZeRO-1", "ZeRO-2", "ZeRO-3")
COLORS = ("#263b58", "#2468ad", "#168475", "#9a541b")
MARKERS = ("o", "s", "^", "D")
SHARDS = {
    "DDP": (False, False, False),
    "ZeRO-1": (False, False, True),
    "ZeRO-2": (False, True, True),
    "ZeRO-3": (True, True, True),
}


def state_bytes(precision, strategy, n, parameters):
    return tuple(
        bytes_per_element * parameters / (n if shard else 1)
        for bytes_per_element, shard in zip(PRECISIONS[precision], SHARDS[strategy])
    )


def all_memory_rows():
    for precision in PRECISIONS:
        for strategy in STRATEGIES:
            for n in N_VALUES:
                for parameters in PARAMETERS:
                    weight, gradient, optimizer = state_bytes(precision, strategy, n, parameters)
                    total = weight + gradient + optimizer
                    baseline = sum(state_bytes(precision, "DDP", n, parameters))
                    yield {
                        "source": "theoretical", "precision": precision, "strategy": strategy,
                        "data_parallel_size": n, "parameters": parameters, "weight_bytes": weight,
                        "gradient_bytes": gradient, "optimizer_bytes": optimizer,
                        "total_bytes": total, "saved_pct_vs_ddp": 100 * (1 - total / baseline),
                    }


def all_payload_rows():
    for precision, (weight_b, gradient_b, _) in PRECISIONS.items():
        variants = [
            ("DDP", 2, 0, 0),
            # ZeRO-1 ideal uses owner-directed reduction but can retain a full gradient buffer.
            ("ZeRO-1 (ideal)", 1, 1, 0),
            ("ZeRO-2 (ideal)", 1, 1, 0),
            ("ZeRO-3 (ideal)", 1, 2, 0),
        ]
        if precision == "FP32":
            variants.append(("DDP + PyTorch ZeRO-1", 2, 0, 1))
        for n in N_VALUES:
            for parameters in PARAMETERS:
                # Ring phases are equal-size per-rank. Broadcast uses rank-mean
                # logical delivery payload, one delivery per non-owner.
                ring_factor = (n - 1) / n
                for strategy, grad_rounds, gather_rounds, broadcasts in variants:
                    grad = grad_rounds * ring_factor * gradient_b * parameters
                    gather = gather_rounds * ring_factor * weight_b * parameters
                    broadcast = broadcasts * ring_factor * weight_b * parameters
                    yield {
                        "source": "theoretical", "precision": precision, "strategy": strategy,
                        "data_parallel_size": n, "parameters": parameters,
                        "send_gradient_bytes": grad, "send_parameter_gather_bytes": gather,
                        "mean_send_parameter_broadcast_bytes": broadcast,
                        "mean_send_total_bytes": grad + gather + broadcast,
                    }


def write_rows(name, rows):
    with (DATA / name).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=180, facecolor="white")
    plt.close(fig)


def memory_figure(rows, what):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3), sharey=True, layout="constrained")
    for ax, precision in zip(axes, PRECISIONS):
        ax.set_title(precision, fontsize=11)
        for strategy, color, marker in zip(STRATEGIES, COLORS, MARKERS):
            group = [r for r in rows if r["strategy"] == strategy and r["precision"] == precision]
            if what == "memory_vs_parameters":
                selected = [r for r in group if r["data_parallel_size"] == FOCUS_N]
                x = [r["parameters"] / 10**6 for r in selected]
                y = [r["total_bytes"] / GIB for r in selected]
            else:
                selected = [r for r in group if r["parameters"] == FOCUS_PARAMETERS]
                x = [r["data_parallel_size"] for r in selected]
                field = "saved_pct_vs_ddp" if what == "memory_saving" else "total_bytes"
                scale = 1 if what == "memory_saving" else GIB
                y = [r[field] / scale for r in selected]
            ax.plot(x, y, marker=marker, markersize=5, color=color, label=strategy, linewidth=1.8)
        if what == "memory_vs_parameters":
            ax.set(xscale="log", xlabel="Model parameters (millions)", xticks=[1, 10, 100, 1000],
                   xticklabels=["1", "10", "100", "1,000"])
        else:
            ax.set_xscale("log", base=2)
            ax.set(xlabel="Data-parallel ranks", xticks=N_VALUES, xticklabels=N_VALUES)
    axes[0].legend(loc="upper left" if what == "memory_vs_parameters" else "best", fontsize=9)
    if what == "memory_saving":
        axes[0].set(ylabel="Model-state savings vs DDP (%)", ylim=(-3, 103))
        title = "Theoretical model-state savings | 100M parameters"
    else:
        axes[0].set(ylabel="Model-state memory per rank (GiB)", ylim=(0, None))
        titles = {
            "memory_vs_ranks": "Theoretical model-state memory | 100M parameters",
            "memory_vs_parameters": "Theoretical model-state memory | 2 ranks",
        }
        title = titles[what]
    fig.suptitle(title, weight="bold")
    save(fig, FIGURES, what)


def payload_figure(rows):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), sharey=True, layout="constrained")
    fields = ("send_gradient_bytes", "send_parameter_gather_bytes", "mean_send_parameter_broadcast_bytes")
    labels = ("Gradient reduction", "Parameter all-gather", "Parameter broadcasts")
    colors = ("#2468ad", "#158475", "#9a541b")
    x_labels = ("DDP", "ZeRO-1", "ZeRO-2", "ZeRO-3", "DDP +\nPyTorch\nZeRO-1")
    for ax, precision in zip(axes, PRECISIONS):
        subset = [r for r in rows if r["precision"] == precision
                  and r["parameters"] == FOCUS_PARAMETERS and r["data_parallel_size"] == FOCUS_N]
        x = list(range(len(subset)))
        bottom = [0] * len(subset)
        for field, color in zip(fields, colors):
            vals = [row[field] / MIB for row in subset]
            ax.bar(x, vals, bottom=bottom, width=0.58, color=color)
            bottom = [b + v for b, v in zip(bottom, vals)]
        for slot, value in zip(x, bottom):
            ax.text(slot, value + 9, f"{value:.1f}", ha="center", fontsize=9)
        ax.set_title(precision, fontsize=11)
        ax.set_xticks(x, x_labels[:len(subset)])
        ax.set_ylim(0, 680)
    axes[0].set_ylabel("Mean sent bytes per rank per step (MiB)")
    axes[0].legend(handles=[Patch(facecolor=c, label=l) for c, l in zip(colors, labels)],
                   loc="upper left", fontsize=8)
    fig.suptitle("Theoretical payload | 100M parameters, 2 ranks", weight="bold")
    save(fig, FIGURES, "communication")


def panel(ax, x, y, w, h, label, color="#2468ad", fontsize=10):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.055",
        facecolor=color + "18", edgecolor=color, linewidth=1.3,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fontsize, color="#192837")


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1),
                arrowprops=dict(arrowstyle="-|>", color="#52637a", lw=1.2, shrinkA=2, shrinkB=2))


def ddp_diagram():
    fig, (ax, timeline) = plt.subplots(1, 2, figsize=(12.5, 4.2), layout="constrained")
    ax.set(xlim=(0, 7), ylim=(0, 5.4))
    ax.axis("off")
    ax.set_title("A  |  Data-parallel replicas", loc="left", weight="bold")
    for x, rank, data in ((0.25, 0, "A"), (3.85, 1, "B")):
        panel(ax, x, 4.2, 2.9, .62, f"Rank {rank} · local batch {data}", COLORS[1])
        panel(ax, x, 3.0, 2.9, .65, "Replica: forward + backward", COLORS[1], 9)
        panel(ax, x, 0.5, 2.9, .65, "Identical local AdamW update", COLORS[2], 9)
        center = x + 1.45
        arrow(ax, center, 4.2, center, 3.65)
        arrow(ax, center, 3.0, center, 2.42)
        arrow(ax, center, 1.69, center, 1.15)
    panel(ax, 0.9, 1.69, 5.2, .73, "Bucket All-Reduce → mean gradients on both ranks", COLORS[3], 9)
    timeline.set_title("B  |  Backward and communication overlap", loc="left", weight="bold")
    timeline.set(xlim=(0, 10), ylim=(0, 5.4))
    timeline.axis("off")
    for x, part in ((0.3, "Bucket 0\ngradients"), (2.65, "Bucket 1\ngradients"), (5.0, "Bucket 2\ngradients")):
        panel(timeline, x, 3.4, 2.1, .75, part, COLORS[1], 9)
    for x, part in ((2.43, "All-Reduce 0"), (4.83, "All-Reduce 1"), (7.15, "All-Reduce 2")):
        panel(timeline, x, 2.0, 2.05, .65, part, COLORS[2], 8.5)
        arrow(timeline, x - .22, 3.4, x + .25, 2.65)
    arrow(timeline, .3, 1.30, 9.5, 1.30)
    timeline.text(.3, .87, "Time →  optimizer waits for all bucket results", color="#52637a", fontsize=9)
    save(fig, DIAGRAMS, "ddp")


def sharding_diagram():
    fig, (ax, flow) = plt.subplots(1, 2, figsize=(12, 4.1), gridspec_kw={"width_ratios": [1.06, 1]},
                                   layout="constrained")
    ax.set_title("A  |  Persistent placement on rank 0 of 2", loc="left", weight="bold")
    ax.set(xlim=(-.1, 4.25), ylim=(-.1, 4.8))
    ax.axis("off")
    for i, label in enumerate(("Parameters", "Gradients", "Adam states")):
        ax.text(1.72 + i * .87, 4.29, label, fontsize=8, ha="center")
    for row, strategy in enumerate(STRATEGIES):
        y = 3.46 - row * .93
        ax.text(.05, y + .25, strategy, va="center", fontsize=10)
        for i, sharded in enumerate(SHARDS[strategy]):
            x = 1.31 + i * .87
            color = COLORS[i + 1]
            panel(ax, x, y, .38, .5, "A", color, 8)
            if not sharded:
                panel(ax, x + .41, y, .38, .5, "B", color, 8)
    ax.text(.05, .27, "A and B are complementary shards. Rank 1 owns B.", color="#52637a", fontsize=8.5)

    flow.set_title("B  |  Project's PyTorch ZeRO-1 update", loc="left", weight="bold")
    flow.set(xlim=(0, 6), ylim=(-.1, 4.8))
    flow.axis("off")
    panel(flow, .52, 3.63, 4.96, .55, "DDP All-Reduce: both ranks get all mean gradients", COLORS[1], 9)
    panel(flow, .52, 2.45, 2.36, .62, "Rank 0 updates A\nwith Adam states A", COLORS[2], 8.5)
    panel(flow, 3.12, 2.45, 2.36, .62, "Rank 1 updates B\nwith Adam states B", COLORS[2], 8.5)
    panel(flow, .52, 1.10, 4.96, .64, "Owner broadcasts updated parameter tensors\nBoth replicas now hold updated A and B", COLORS[3], 8.5)
    for x in (1.70, 4.30):
        arrow(flow, x, 3.63, x, 3.07)
        arrow(flow, x, 2.45, x, 1.74)
    save(fig, DIAGRAMS, "sharding")


def system_diagram():
    fig, (system, flow) = plt.subplots(1, 2, figsize=(12.5, 5.6), layout="constrained")
    for ax, title in ((system, "A  |  Experiment modules"), (flow, "B  |  One training repeat")):
        ax.set(xlim=(0, 7), ylim=(0, 7))
        ax.axis("off")
        ax.set_title(title, loc="left", weight="bold")

    boxes = [
        (1.26, 5.97, 4.48, .63, "run_exp.sh · process launch and repeats"),
        (1.26, 4.84, 4.48, .63, "train.py · shared training and measurement"),
        (.17, 3.56, 2.1, .69, "distributed.py\nDevice and process group"),
        (2.45, 3.56, 2.1, .69, "models.py\nDecoder and token batches"),
        (4.73, 3.56, 2.1, .69, "optimizer.py\nAdamW and state bytes"),
        (1.26, 2.23, 4.48, .63, "Per-run JSON and final parameter files"),
        (1.26, 1.08, 4.48, .63, "plot.py · validation, CSV and figures"),
    ]
    for index, box in enumerate(boxes):
        panel(system, *box, color=COLORS[1 if index < 2 else 2], fontsize=8.7)
    arrow(system, 3.5, 5.97, 3.5, 5.47)
    for x in (1.22, 3.5, 5.78):
        arrow(system, 3.5, 4.84, x, 4.25)
        arrow(system, x, 3.56, 3.5, 2.86)
    arrow(system, 3.5, 2.23, 3.5, 1.71)

    steps = (
        "Bind device and prepare model and batches",
        "Warm up and initialize AdamW states",
        "Synchronize → barrier → reset peak stats",
        "Timed steps: forward → backward → update",
        "Synchronize → stop timer → read memory",
        "Gather losses and rank metrics → save → close group",
    )
    for index, label in enumerate(steps):
        y = 5.99 - index * 1.05
        panel(flow, .58, y, 5.84, .64, label, color=COLORS[3 if index == 3 else 1], fontsize=9)
        if index < len(steps) - 1:
            arrow(flow, 3.5, y, 3.5, y - .41)
    save(fig, DIAGRAMS, "system")


def main():
    for folder in (DATA, FIGURES, DIAGRAMS):
        folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10, "text.color": "#1a2a3e", "axes.labelcolor": "#1a2a3e",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.grid": True, "axes.grid.axis": "y", "grid.alpha": 0.22,
    })
    memory = list(all_memory_rows())
    payload = list(all_payload_rows())
    write_rows("model_states.csv", memory)
    write_rows("communication.csv", payload)
    for name in ("memory_vs_ranks", "memory_vs_parameters", "memory_saving"):
        memory_figure(memory, name)
    payload_figure(payload)
    ddp_diagram()
    sharding_diagram()
    system_diagram()
    print(f"Theoretical CSV: {DATA}\nTheoretical figures: {FIGURES}\nDiagrams: {DIAGRAMS}")


if __name__ == "__main__":
    main()
