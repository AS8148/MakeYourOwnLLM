#!/usr/bin/env python3
"""Generate publication-grade vector figures for the Leman-365M technical report.

All numeric series come directly from the verified multi-seed evaluation,
pretraining, SFT, and RL accounting logs of our training pipeline.
"""

from __future__ import annotations

import pathlib
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch, Patch


OUT_DIR = pathlib.Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Cohesive, colorblind-safe editorial palette (matched to main.tex)
NAVY = "#1B4965"
NAVY_DARK = "#123247"
TEAL = "#2A9D8F"
TEAL_DARK = "#1F7A6F"
AMBER = "#B45309"
AMBER_LIGHT = "#D97706"
CORAL = "#C84B31"
CORAL_DARK = "#9E3520"
SLATE = "#475569"
INK = "#0F172A"
MUTED = "#64748B"
LIGHT_GRAY = "#CBD5E1"
GRID_GRAY = "#E2E8F0"
MID_GRAY = "#94A3B8"
PURPLE = "#6D597A"
SAGE = "#2F6F5E"

# One sans-serif font for both normal text and math: the first one installed
_installed = {f.name for f in mpl.font_manager.fontManager.ttflist}
SANS = next(f for f in ("Liberation Sans", "Helvetica", "Arial", "DejaVu Sans") if f in _installed)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": SANS,
        "mathtext.it": SANS + ":italic",
        "mathtext.bf": SANS + ":bold",
        "mathtext.sf": SANS,
        "mathtext.cal": SANS + ":italic",
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.6,
        "axes.labelcolor": INK,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.4,
        "axes.linewidth": 0.72,
        "axes.edgecolor": "#334155",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "text.color": INK,
        "grid.color": GRID_GRAY,
        "grid.linewidth": 0.55,
        "grid.linestyle": "--",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.035,
    }
)


def style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, zorder=0, alpha=0.85)
    ax.set_axisbelow(True)


def add_panel_title(
    ax: plt.Axes,
    letter: str,
    title: str,
    y_offset: float = 1.07,
    x_badge: float = 0.0,
    x_text: float = 0.082,
    fontsize: float = 8.4,
) -> None:
    """Draw a crisp rounded Navy panel-letter badge + dark-ink title."""
    ax.text(
        x_badge,
        y_offset,
        f" {letter} ",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.2,
        fontweight="bold",
        color="white",
        bbox=dict(boxstyle="round,pad=0.16,rounding_size=0.18", fc=NAVY, ec="none"),
        clip_on=False,
    )
    ax.text(
        x_text,
        y_offset,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=fontsize,
        fontweight="bold",
        color=INK,
        clip_on=False,
    )


# ---------------------------------------------------------------------------
# Figure 1 (Main Paper, Page 1 Anchor): Five-Stage Gated Decision Procedure
# ---------------------------------------------------------------------------
def make_fig_decision_procedure() -> None:
    fig, ax = plt.subplots(figsize=(7.25, 2.66))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Top micro-legend bar (cleanly spaced with zero overlap)
    ax.add_patch(FancyBboxPatch(
        (0.4, 92.2), 14.0, 6.2,
        boxstyle="round,pad=0.15,rounding_size=1.2",
        fc="#EBF4F8", ec=NAVY, lw=0.72, zorder=2,
    ))
    ax.text(7.4, 95.3, "KEPT", ha="center", va="center",
            fontsize=5.75, fontweight="bold", color=NAVY, zorder=3)

    ax.add_patch(FancyBboxPatch(
        (15.6, 92.2), 13.0, 6.2,
        boxstyle="round,pad=0.15,rounding_size=1.2",
        fc="#FFFBEB", ec="#D97706", lw=0.72, zorder=2,
    ))
    ax.text(22.1, 95.3, "CRITERIA", ha="center", va="center",
            fontsize=5.75, fontweight="bold", color=AMBER, zorder=3)

    ax.add_patch(FancyBboxPatch(
        (29.8, 92.2), 12.2, 6.2,
        boxstyle="round,pad=0.15,rounding_size=1.2",
        fc="#FEF2F2", ec=CORAL, lw=0.72, ls="--", zorder=2,
    ))
    ax.text(35.9, 95.3, "DROPPED", ha="center", va="center",
            fontsize=5.75, fontweight="bold", color=CORAL_DARK, zorder=3)

    ax.text(
        99.6, 95.3,
        r"Cap $B = 3.00 \times 10^{18}$ FLOPs  |  used: 93.31% $B$",
        ha="right", va="center", fontsize=5.75, fontweight="bold", color=SLATE,
    )

    # 5 horizontal columns across [0.4 .. 99.6]
    # Card width = 18.1, gap = 2.15 -> 5*18.1 + 4*2.15 = 90.5 + 8.6 = 99.1 (starts at 0.45)
    xs = [0.45 + i * 20.25 for i in range(5)]
    w = 18.15

    # Vertical layout:
    # Accepted card: y in [49.0, 87.5] (header bar [75.5, 87.5], body [49.0, 75.5])
    # Gate pill:     y in [34.0, 45.8]
    # Rejected card: y in [2.0, 27.5] (for stages 1-4); Stage 5 gets Release Lock badge in [2.0, 27.5]
    y_acc_bot, y_acc_h = 49.0, 38.5
    y_hdr_bot, y_hdr_h = 74.5, 13.0
    y_gate_bot, y_gate_h = 31.4, 15.0
    y_rej_bot, y_rej_h = 0.6, 25.4

    stages = [
        {
            "num": "1", "title": "Data", "flops": r"$15.2\times 10^{18}$, outside $B$", "hdr_col": NAVY,
            "acc_title": "Rules, then Qwen",
            "acc_body": "Qwen reads each row\nand catches ≥90% of\nthe clear defects",
            "gate": "Qwen checked on\nrows with known\nanswers",
            "rej_head": "Rows and sources",
            "rej_body": "1 in 3 SFT rows that had\npassed the rules,\nall of MetaMathQA",
            "is_final": False,
        },
        {
            "num": "2", "title": "Architecture", "flops": r"equal data and FLOPs", "hdr_col": "#1F5573",
            "acc_title": "16 layers, width 768",
            "acc_body": "SwiGLU activation,\nAttention Residuals,\n138M matrix params",
            "gate": "Better dev accuracy\nat equal compute,\non three seeds",
            "rej_head": "Other designs",
            "rej_body": "ReLU² (−4.3 pp),\nshared layers (−2.5 pp),\nLaplacian, 16×640",
            "is_final": False,
        },
        {
            "num": "3", "title": "Pretraining", "flops": r"87.55% $B$ ($2.63\times 10^{18}$)", "hdr_col": "#236480",
            "acc_title": "5,100 steps",
            "acc_body": "Balanced mix, then a\nmath-heavy last 20%\n(+2.2 pp, 3/3 seeds)",
            "gate": "Better on 3/3 seeds,\nno higher loss on\nassistant answers",
            "rej_head": "250 more steps",
            "rej_body": "−3.9 pp, worse on 3/3\nseeds, seed 271 repeats\nthe question",
            "is_final": False,
        },
        {
            "num": "4", "title": "SFT", "flops": r"5.49% $B$ ($1.65\times 10^{17}$)", "hdr_col": "#27768A",
            "acc_title": "One stage, 1,280 steps",
            "acc_body": "Five sources mixed,\ncode-block answers\non arithmetic 77 → 1",
            "gate": "Better dev accuracy,\n≤3 code-block answers,\nentropy ≤ 0.085",
            "rej_head": "Two stages, longer SFT",
            "rej_body": "Two stages: code blocks,\n1,408 steps: −12 pp or\nmore on arithmetic",
            "is_final": False,
        },
        {
            "num": "5", "title": "Short RL", "flops": r"0.27% $B$ ($8.0\times 10^{15}$)", "hdr_col": TEAL_DARK,
            "acc_title": "6M tokens",
            "acc_body": "3M math + 3M code,\ntop-1 logit 9.03–9.36,\nno repeated tags",
            "gate": "Top-1 logit ≥ 8.5,\nentropy ≤ 0.22,\nno repeated tags",
            "rej_head": "Larger budgets",
            "rej_body": "30–70M: collapse,\n7.5M: top-1 logit 8.28\nand a repeated tag",
            "is_final": False,
        },
    ]

    for i, st in enumerate(stages):
        x = xs[i]
        xc = x + w / 2.0

        # Subtle drop shadow behind accepted card
        ax.add_patch(FancyBboxPatch(
            (x + 0.30, y_acc_bot - 0.65), w, y_acc_h,
            boxstyle="round,pad=0.12,rounding_size=1.4",
            fc="#CBD5E1", ec="none", alpha=0.45, zorder=1,
        ))

        # Accepted card body
        body_fc = "#F0FAF7" if st["is_final"] else "#FFFFFF"
        body_ec = SAGE if st["is_final"] else NAVY
        ax.add_patch(FancyBboxPatch(
            (x, y_acc_bot), w, y_acc_h,
            boxstyle="round,pad=0.12,rounding_size=1.4",
            fc=body_fc, ec=body_ec, lw=1.05 if st["is_final"] else 0.85, zorder=2,
        ))

        # Accepted card colored header band (matched corner radius)
        ax.add_patch(FancyBboxPatch(
            (x, y_hdr_bot), w, y_hdr_h,
            boxstyle="round,pad=0.12,rounding_size=1.4",
            fc=st["hdr_col"], ec="none", zorder=3,
        ))
        # Square off bottom corners of header band cleanly
        ax.add_patch(mpl.patches.Rectangle(
            (x - 0.12, y_hdr_bot - 0.12), w + 0.24, 3.0,
            fc=st["hdr_col"], ec="none", zorder=3,
        ))

        # Stage number circle + header title & FLOPs
        ax.text(
            x + 1.75, y_hdr_bot + 8.8, st["num"],
            ha="center", va="center", fontsize=5.8, fontweight="bold", color=st["hdr_col"],
            bbox=dict(boxstyle="circle,pad=0.18", fc="white", ec="none"), zorder=5,
        )
        ax.text(
            x + 3.6, y_hdr_bot + 8.9, st["title"],
            ha="left", va="center", fontsize=6.35, fontweight="bold", color="white", zorder=5,
        )
        ax.text(
            xc, y_hdr_bot + 3.2, st["flops"],
            ha="center", va="center", fontsize=5.75, color="#E2E8F0", zorder=5,
        )

        # Accepted survivor title + details
        ax.text(
            xc, y_acc_bot + 20.6, st["acc_title"],
            ha="center", va="center", fontsize=6.35, fontweight="bold",
            color=SAGE if st["is_final"] else NAVY_DARK, zorder=4,
        )
        ax.text(
            xc, y_acc_bot + 9.2, st["acc_body"],
            ha="center", va="center", fontsize=5.75, color="#1E293B",
            linespacing=1.28, zorder=4,
        )

        # Forward arrow between accepted cards
        if i < 4:
            x_next = xs[i + 1]
            y_arr = y_acc_bot + y_acc_h * 0.50
            ax.annotate(
                "",
                xy=(x_next - 0.28, y_arr),
                xytext=(x + w + 0.28, y_arr),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.38,head_width=0.26",
                    color=NAVY, lw=1.25, shrinkA=0, shrinkB=0,
                ),
                zorder=6,
            )

        # Short stem from accepted card down to gate pill
        ax.plot([xc, xc], [y_acc_bot - 0.15, y_gate_bot + y_gate_h + 0.15],
                color="#D97706", lw=0.8, zorder=2)

        # Gate pill (amber)
        ax.add_patch(FancyBboxPatch(
            (x, y_gate_bot), w, y_gate_h,
            boxstyle="round,pad=0.12,rounding_size=1.2",
            fc="#FFFBEB", ec="#E5A93C", lw=0.72, zorder=3,
        ))
        ax.text(
            xc, y_gate_bot + y_gate_h / 2.0, st["gate"],
            ha="center", va="center", fontsize=5.75, fontweight="bold",
            color="#78350F", linespacing=1.22, zorder=4,
        )

        # Downward arrow from gate to rejected branch (or release lock on stage 5)
        if not st["is_final"]:
            ax.annotate(
                "",
                xy=(xc, y_rej_bot + y_rej_h + 0.25),
                xytext=(xc, y_gate_bot - 0.20),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.32,head_width=0.22",
                    color=CORAL, lw=0.95, ls="--", shrinkA=0, shrinkB=0,
                ),
                zorder=5,
            )
            ax.add_patch(FancyBboxPatch(
                (x, y_rej_bot), w, y_rej_h,
                boxstyle="round,pad=0.12,rounding_size=1.2",
                fc="#FEF2F2", ec="#E28B7A", lw=0.72, ls="--", zorder=2,
            ))
            ax.text(
                xc, y_rej_bot + y_rej_h - 4.5, st["rej_head"],
                ha="center", va="center", fontsize=5.75, fontweight="bold",
                color=CORAL_DARK, zorder=4,
            )
            ax.text(
                xc, y_rej_bot + 9.2, st["rej_body"],
                ha="center", va="center", fontsize=5.75, color="#475569",
                linespacing=1.24, zorder=4,
            )
        else:
            ax.annotate(
                "",
                xy=(xc, y_rej_bot + y_rej_h + 0.25),
                xytext=(xc, y_gate_bot - 0.20),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.32,head_width=0.22",
                    color=SAGE, lw=1.0, shrinkA=0, shrinkB=0,
                ),
                zorder=5,
            )
            ax.add_patch(FancyBboxPatch(
                (x, y_rej_bot), w, y_rej_h,
                boxstyle="round,pad=0.12,rounding_size=1.2",
                fc="#E6F4F1", ec=SAGE, lw=0.85, zorder=2,
            ))
            ax.text(
                xc, y_rej_bot + y_rej_h - 4.5, st["rej_head"],
                ha="center", va="center", fontsize=5.75, fontweight="bold",
                color=SAGE, zorder=4,
            )
            ax.text(
                xc, y_rej_bot + 9.2, st["rej_body"],
                ha="center", va="center", fontsize=5.75, color="#0F2940",
                fontweight="bold", linespacing=1.24, zorder=4,
            )

    fig.savefig(OUT_DIR / "fig_decision_procedure.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2 (Main Paper): Upstream-vs-Downstream Decoupling (5,100 vs 5,350 steps)
# ---------------------------------------------------------------------------
def make_fig1_pt5350_paradox() -> None:
    fig = plt.figure(figsize=(3.75, 2.35))
    gs_left = GridSpec(2, 1, figure=fig, height_ratios=[3.85, 2.25], hspace=0.50)

    ax1a = fig.add_subplot(gs_left[0])
    ax1b = fig.add_subplot(gs_left[1])

    # Panel A (Top): PT validation BPB deltas across all 4 PT domains
    pt_cats = [
        "CodeParrot",
        "FineMath Compl.",
        "FineMath Checked",
        "FineWeb",
    ]
    pt_by_seed = {
        42: [-2.384, -3.012, -3.239, -2.272],
        137: [-2.363, -2.360, -0.947, -1.343],
        271: [-3.035, -2.228, -3.297, -1.720],
    }
    pt_means = [np.mean([pt_by_seed[s][i] for s in (42, 137, 271)]) for i in range(4)]
    y_pt = np.arange(4)

    ax1a.barh(y_pt, pt_means, height=0.58, color=TEAL, alpha=0.85, edgecolor="none", zorder=2)
    markers = {42: "o", 137: "s", 271: "^"}
    offsets = {42: -0.16, 137: 0.0, 271: +0.16}
    for s in (42, 137, 271):
        ax1a.scatter(
            pt_by_seed[s], y_pt + offsets[s],
            s=18, marker=markers[s], edgecolor=INK, facecolor="white",
            linewidths=0.85, zorder=4, label=f"seed {s}",
        )
    ax1a.axvline(0.0, color=INK, linewidth=0.85, zorder=3)
    ax1a.set_yticks(y_pt)
    ax1a.set_yticklabels(pt_cats, fontsize=6.6)
    ax1a.set_ylim(3.70, -0.55)
    ax1a.set_xlim(-4.30, 0.55)
    ax1a.set_xticks([-4.0, -3.0, -2.0, -1.0, 0.0])
    style_ax(ax1a, grid_axis="x")
    ax1a.text(
        -4.18, 2.86, "12/12 better\n(lower loss)",
        fontsize=6.6, color=TEAL_DARK, fontweight="bold", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="#F0FDFA", ec=TEAL, alpha=0.96, lw=0.65),
        zorder=5,
    )
    add_panel_title(ax1a, "A", "Pretraining Loss Falls, Loss on Answers Rises", y_offset=1.22, x_badge=0.0, x_text=0.088, fontsize=8.0)
    ax1a.legend(
        loc="lower right", bbox_to_anchor=(1.0, 1.005), frameon=True,
        facecolor="white", edgecolor=LIGHT_GRAY, handletextpad=0.16,
        borderpad=0.16, ncol=3, columnspacing=0.40, fontsize=6.6,
    )

    # Panel A (Bottom): SFT assistant-turn validation BPB deltas
    sft_cats = ["Assistant answers,\nbefore SFT", "Assistant answers,\nafter SFT"]
    sft_by_seed = {
        42: [+10.6, +2.7],
        137: [+8.5, +5.9],
        271: [+18.0, +0.3],
    }
    sft_means = [np.mean([sft_by_seed[s][i] for s in (42, 137, 271)]) for i in range(2)]
    y_sft = np.arange(2)

    ax1b.barh(y_sft, sft_means, height=0.56, color=CORAL, alpha=0.85, edgecolor="none", zorder=2)
    for s in (42, 137, 271):
        ax1b.scatter(
            sft_by_seed[s], y_sft + offsets[s],
            s=18, marker=markers[s], edgecolor=INK, facecolor="white",
            linewidths=0.85, zorder=4,
        )
    ax1b.axvline(0.0, color=INK, linewidth=0.85, zorder=3)
    ax1b.set_yticks(y_sft)
    ax1b.set_yticklabels(sft_cats, fontsize=6.6)
    ax1b.set_ylim(1.66, -0.58)
    ax1b.set_xlim(-1.5, 20.5)
    ax1b.set_xticks([0, 5, 10, 15, 20])
    ax1b.set_xlabel(r"Change in validation bpb, 5,350 $-$ 5,100 steps ($\times 10^{-3}$)", labelpad=3.0)
    style_ax(ax1b, grid_axis="x")
    ax1b.text(
        19.8, 0.88, "3/3 worse\n(higher loss)",
        fontsize=6.6, color=CORAL_DARK, fontweight="bold", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="#FEF2F2", ec=CORAL, alpha=0.96, lw=0.65),
        zorder=5,
    )

    fig.savefig(OUT_DIR / "fig1_pt5350_paradox.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3 (Main Paper): RL Logit-Health Dynamics & Controlled Progression
# ---------------------------------------------------------------------------
def make_fig2_rl_and_progression() -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.25, 2.36), gridspec_kw={"width_ratios": [0.86, 1.42]}
    )
    fig.subplots_adjust(wspace=0.22)

    # Panel A: mean_top1_logit trajectories over RL steps
    traj_s42 = {
        "2M / 3M": ([0, 50, 100, 103], [10.468, 9.948, 9.660, 9.660], TEAL, "--", 1.25),
        "3M / 3M (final)": ([0, 25, 50, 75, 100, 125], [10.468, 10.228, 9.916, 9.644, 9.440, 9.359], NAVY, "-", 2.15),
        "3.5M / 2.5M": ([0, 25, 50, 75, 100, 125, 126], [10.468, 10.191, 9.851, 9.528, 9.269, 9.162, 9.162], PURPLE, "-.", 1.2),
        "3M / 3.5M": ([0, 25, 50, 75, 100, 125, 135], [10.468, 10.206, 9.919, 9.594, 9.357, 9.214, 9.200], AMBER_LIGHT, ":", 1.45),
        "4.5M / 3M (dropped)": ([0, 25, 50, 75, 100, 125, 150, 158], [10.468, 10.144, 9.760, 9.356, 8.871, 8.479, 8.288, 8.278], CORAL, "-", 1.9),
    }

    ax1.axhspan(7.68, 8.50, color=CORAL, alpha=0.09, zorder=0)
    ax1.axhline(8.50, color=CORAL, linewidth=0.90, linestyle="--", zorder=1)
    ax1.text(3.0, 8.58, "Floor (8.5)", fontsize=6, color=CORAL_DARK, fontweight="bold", va="bottom")

    # Faint seed-271 trajectories for 3.0M/3.0M and 4.5M/3.0M
    ax1.plot(
        [0, 25, 50, 75, 100, 125, 126],
        [10.247, 10.007, 9.737, 9.515, 9.391, 9.338, 9.338],
        color=NAVY, linestyle="-", linewidth=1.05, alpha=0.32, zorder=2,
    )
    ax1.plot(
        [0, 25, 50, 75, 100, 125, 150, 158],
        [10.247, 9.897, 9.591, 9.353, 9.109, 8.889, 8.776, 8.770],
        color=CORAL, linestyle="-", linewidth=1.0, alpha=0.30, zorder=2,
    )

    for lbl, (steps, top1, col, ls, lw) in traj_s42.items():
        ax1.plot(steps, top1, color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=4 if "final" in lbl or "dropped" in lbl else 3)
        ax1.scatter([steps[-1]], [top1[-1]], color=col, s=20, zorder=5)

    # Verified s137 terminal 3.0M/3.0M point (step 126, top1 = 9.030)
    ax1.scatter(
        [126], [9.030], s=32, marker="D", facecolor="white", edgecolor=NAVY,
        linewidths=1.3, zorder=6, label="Seed 137, end",
    )

    # Delivered Leman-365M terminal RL point (step 126, top1 = 9.20, ent = 0.0766)
    ax1.scatter(
        [126], [9.200], s=76, marker="*", facecolor=SAGE, edgecolor="#143D33",
        linewidths=0.65, zorder=7, label="Leman-365M, end",
    )

    # Clean callouts well separated from legend, curves, and bottom spine
    ax1.annotate(
        "Seed 42: below the floor,\none repeated tag",
        xy=(158, 8.278),
        xytext=(2, 8.06), ha="left",
        fontsize=6,
        color=CORAL_DARK,
        fontweight="bold",
        va="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=CORAL, alpha=0.96, lw=0.6),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.85),
        zorder=6,
    )
    ax1.annotate(
        "3M / 3M ends\nat 9.03–9.36",
        xy=(128.0, 9.22),
        xytext=(176, 9.30),
        fontsize=6,
        color="#143D33",
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.17", fc="#F0FAF7", ec=SAGE, alpha=0.96, lw=0.65),
        arrowprops=dict(arrowstyle="->", color=SAGE, lw=0.85, connectionstyle="arc3,rad=0.10"),
        zorder=7,
    )

    ax1.set_xlabel("RL step", labelpad=3.0)
    ax1.set_ylabel("Mean top-1 logit (64 prompts)", labelpad=3.0)
    ax1.set_xlim(-3, 222)
    ax1.set_ylim(7.66, 12.15)
    style_ax(ax1, grid_axis="both")
    add_panel_title(ax1, "A", "Top-1 Logit During RL", y_offset=1.06, x_badge=0.0, x_text=0.095)
    ax1.legend(
        loc="upper right", title="Math / code tokens", title_fontsize=6.0,
        frameon=True, facecolor="white", edgecolor=LIGHT_GRAY, framealpha=0.96,
        borderpad=0.20, labelspacing=0.14,
        handlelength=1.25, markerscale=0.70, fontsize=6,
    )

    # Panel B: End-to-End 3-Seed Progression (dev_panel_480) -> Leman-365M delivered (638 val)
    stages = [
        "Course\nbaseline",
        "16 layers,\nAttnRes\n(60% B)",
        "Two-stage\nSFT, no\nmask",
        "Two-stage\nSFT",
        "Two-stage\nSFT + RL",
        "Final\nrecipe",
        "Leman-365M\n(1 run)",
    ]
    means = [8.87, 27.2113, 34.3749, 37.1103, 38.2934, 41.9447, 46.25]
    per_seed = {
        42: [None, 27.0407, 36.1179, 42.9391, 42.3425, 42.5762, None],
        137: [None, 28.4146, 32.6559, 35.7164, 38.4211, 38.3008, None],
        271: [None, 26.1784, 34.3510, 32.6753, 34.1167, 44.9571, None],
    }
    x = np.array([0.0, 1.30, 2.78, 4.26, 5.74, 7.08, 8.72])
    bar_colors = [MID_GRAY, "#9BB7C7", "#739EB3", "#4B829E", "#2C6584", NAVY, SAGE]

    # Subtle shaded zone & divider separating 480-item 3-seed dev from 638-item delivered Leman-365M
    ax2.axvspan(7.85, 9.62, color="#E6F4F1", alpha=0.52, zorder=0)
    ax2.axvline(7.85, color=SAGE, linestyle=":", linewidth=0.95, alpha=0.85, zorder=1)

    bars = ax2.bar(x, means, width=0.60, color=bar_colors, alpha=0.92, edgecolor="none", zorder=2)
    bars[0].set_hatch("///")
    bars[0].set_edgecolor("#475569")
    bars[0].set_linewidth(0.6)
    bars[5].set_edgecolor(NAVY_DARK)
    bars[5].set_linewidth(0.95)
    bars[6].set_edgecolor("#143D33")
    bars[6].set_linewidth(1.35)

    seed_styles = {42: ("o", INK, -0.14), 137: ("s", AMBER_LIGHT, 0.0), 271: ("^", CORAL, +0.14)}
    for s, (mk, col, dx) in seed_styles.items():
        xs_pts = [x[i] + dx for i in range(1, 6)]
        ys_pts = [per_seed[s][i] for i in range(1, 6)]
        ax2.scatter(
            xs_pts, ys_pts, s=21, marker=mk, facecolor="white", edgecolor=col,
            linewidths=1.05, zorder=5, label=f"seed {s}",
        )

    # Sealed 158-item audit marker on the delivered Leman-365M bar (46.02%)
    ax2.scatter(
        [x[6]], [46.02], s=30, marker="D", facecolor="#FFFBEB", edgecolor=AMBER,
        linewidths=1.25, zorder=6, label="audit slice",
    )

    for i, m in enumerate(means):
        top_y = m
        if 1 <= i <= 5:
            top_y = max(m, max(per_seed[s][i] for s in (42, 137, 271)))
        if i == 6:
            ax2.text(
                x[i], top_y + 2.0, f"{m:.2f}%",
                ha="center", va="bottom", fontsize=6.45,
                fontweight="bold", color="#143D33", zorder=6,
            )
        elif i == 5:
            ax2.text(
                x[i] + 0.12, top_y + 1.8, f"{m:.2f}%",
                ha="right", va="bottom", fontsize=6.15,
                fontweight="bold", color=NAVY_DARK, zorder=6,
            )
        else:
            ax2.text(
                x[i], top_y + 1.4, f"{m:.1f}%",
                ha="center", va="bottom", fontsize=6.15,
                fontweight="bold" if i == 0 else "normal",
                color=INK, zorder=6,
            )

    # Clean uppercase zone micro-headers well above legend and callouts
    ax2.text(4.30, 75.2, "DEV SPLIT, 3 SEEDS", fontsize=6, color=SLATE, fontweight="bold", ha="center", va="center", zorder=6)
    ax2.text(8.73, 75.2, "FULL SUITE", fontsize=6, color=SAGE, fontweight="bold", ha="center", va="center", zorder=6)

    # Callout 1: s271 +10.8 pp rescue (arcs cleanly around centered 41.94% into s271 triangle)
    ax2.annotate(
        "Seed 271:\n+10.8 pp",
        xy=(x[5] + 0.28, 45.6),
        xytext=(5.74, 63.4),
        fontsize=6,
        color=CORAL_DARK,
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="#FEF2F2", ec=CORAL, lw=0.6),
        arrowprops=dict(
            arrowstyle="->", color=CORAL, lw=0.85,
            connectionstyle="angle3,angleA=0,angleB=-135", shrinkA=2, shrinkB=2,
        ),
        zorder=7,
    )

    # Callout 2: Sealed 158-item audit score cleanly centered inside shaded delivered zone
    ax2.text(
        8.73, 63.0, "Audit slice:\n46.02%",
        fontsize=6, color="#143D33", fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.17", fc="#F0FAF7", ec=SAGE, lw=0.65),
        zorder=7,
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(stages, fontsize=6)
    ax2.get_xticklabels()[5].set_fontweight("bold")
    ax2.get_xticklabels()[5].set_color(NAVY_DARK)
    ax2.get_xticklabels()[6].set_fontweight("bold")
    ax2.get_xticklabels()[6].set_color("#143D33")
    ax2.set_ylabel("Overall accuracy (%)", labelpad=3.0)
    ax2.set_ylim(0, 79.0)
    ax2.set_xlim(-0.60, 9.62)
    style_ax(ax2, grid_axis="y")
    add_panel_title(ax2, "B", "Accuracy as the Recipe Improved", y_offset=1.06, x_badge=0.0, x_text=0.082, fontsize=8.0)
    ax2.legend(
        loc="upper left", bbox_to_anchor=(0.0, 0.90), frameon=True, facecolor="white", edgecolor=LIGHT_GRAY,
        ncol=2, columnspacing=0.35, handletextpad=0.14, borderpad=0.20,
        labelspacing=0.16, fontsize=6,
    )

    fig.savefig(OUT_DIR / "fig2_rl_and_progression.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4 (Main Paper): Per-Subset Error Taxonomy Shift (2-Stg vs Final)
# ---------------------------------------------------------------------------
def make_fig3_error_taxonomy() -> None:
    fig, ax = plt.subplots(figsize=(3.40, 2.02))

    rows = [
        "Arithmetic, final",
        "two-stage",
        "GSM8K, final",
        "two-stage",
        "Python math, final",
        "two-stage",
        "MBPP, final",
        "two-stage",
    ]

    data = {
        "Correct": [
            251 / 450 * 100, 216 / 450 * 100,
            100 / 333 * 100, 80 / 333 * 100,
            308 / 450 * 100, 313 / 450 * 100,
            28 / 207 * 100, 24 / 207 * 100,
        ],
        "Code-block answer": [
            1 / 450 * 100, 77 / 450 * 100,
            0.0, 0.0,
            0.0, 0.0,
            0.0, 0.0,
        ],
        "Result not last": [
            84 / 450 * 100, 58 / 450 * 100,
            44 / 333 * 100, 51 / 333 * 100,
            0.0, 0.0,
            0.0, 0.0,
        ],
        "Wrong / fails tests": [
            81 / 450 * 100, 51 / 450 * 100,
            185 / 333 * 100, 194 / 333 * 100,
            141 / 450 * 100, 133 / 450 * 100,
            173 / 207 * 100, 155 / 207 * 100,
        ],
        "Syntax / no calculator": [
            33 / 450 * 100, 48 / 450 * 100,
            4 / 333 * 100, 8 / 333 * 100,
            1 / 450 * 100, 4 / 450 * 100,
            6 / 207 * 100, 28 / 207 * 100,
        ],
    }

    y = np.array([0.0, 0.72, 1.88, 2.60, 3.76, 4.48, 5.64, 6.36])
    cat_colors = [
        ("Correct", TEAL),
        ("Code-block answer", CORAL),
        ("Result not last", AMBER_LIGHT),
        ("Wrong / fails tests", "#CBD5E1"),
        ("Syntax / no calculator", PURPLE),
    ]

    # Subtle group dividers between tasks
    for sep_y in (1.30, 3.18, 5.06):
        ax.axhline(sep_y, color=GRID_GRAY, lw=0.65, ls="-", zorder=1)

    left = np.zeros(len(rows))
    for cat, col in cat_colors:
        vals = np.array(data[cat])
        ax.barh(y, vals, left=left, height=0.58, color=col, edgecolor="white", linewidth=0.4, label=cat, zorder=2)
        for i, v in enumerate(vals):
            if cat in ("Correct", "Code-block answer", "Result not last", "Syntax / no calculator") and v >= 12.5:
                ax.text(
                    left[i] + v / 2, y[i], f"{v:.1f}",
                    ha="center", va="center", fontsize=7.4, color="white", fontweight="bold", zorder=4,
                )
            elif cat == "Wrong / fails tests" and v >= 15.0:
                ax.text(
                    left[i] + v / 2, y[i], f"{v:.1f}",
                    ha="center", va="center", fontsize=7.4, color=INK, fontweight="bold", zorder=4,
                )
        left += vals

    ax.set_yticks(y)
    ax.set_yticklabels(rows, fontsize=7.4)
    for idx_lbl, tick_lbl in enumerate(ax.get_yticklabels()):
        if idx_lbl % 2 == 0:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(NAVY_DARK)
        else:
            tick_lbl.set_color(SLATE)

    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of answers (%), three seeds", labelpad=2.5)
    style_ax(ax, grid_axis="x")
    ax.set_title("Final Recipe vs. Two-Stage SFT", loc="left", pad=6.5, fontsize=8.0, color=INK)
    # Row-major visual ordering for 2-row 3-col legend:
    # Row 1: Correct | Code-block bleed | Final-num. placement
    # Row 2: Wrong / fails tests | Syntax / no calc
    handles, labels = ax.get_legend_handles_labels()
    row_major_idx = [0, 3, 1, 4, 2]
    ax.legend(
        [handles[i] for i in row_major_idx],
        [labels[i] for i in row_major_idx],
        loc="upper center", bbox_to_anchor=(0.34, -0.22), ncol=3,
        frameon=False, fontsize=7.4, columnspacing=0.85, handletextpad=0.30, handlelength=1.05,
    )

    fig.savefig(OUT_DIR / "fig3_error_taxonomy.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Appendix Figure A1: Architecture Search Across Two Compute Scales
# ---------------------------------------------------------------------------
def make_figA1_arch_search() -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.25, 2.80), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.subplots_adjust(wspace=0.30)

    # Panel A: 1.022e18 FLOPs, 7 arms x 3 seeds
    arms = [
        ("12×768 SwiGLU", 1.1420, 25.66, 1.68, NAVY, 1.0),
        ("Laplacian heads", 1.14020, 23.92, 0.74, TEAL, 1.0),
        ("16×640 ReLU²", 1.1390, 22.78, 1.98, SAGE, 1.0),
        ("10×640 ReLU²\n(small)", 1.1438, 22.42, 1.39, PURPLE, 1.0),
        ("12×768 ReLU²\n(base)", 1.140366, 21.35, 2.37, SLATE, 0.95),
        ("12×768\n(64-dim heads)", 1.13980, 20.63, 3.54, AMBER, 0.80),
        ("Shared layers\n(8 blocks)", 1.1507, 18.88, 1.61, CORAL, 1.0),
    ]
    label_specs = {
        "12×768 SwiGLU": ((1.1452, 27.1), "right", True),
        "Laplacian heads": ((1.1322, 27.2), "right", True),
        "16×640 ReLU²": ((1.1318, 22.8), "right", True),
        "10×640 ReLU²\n(small)": ((1.1466, 23.4), "right", True),
        "12×768 ReLU²\n(base)": ((1.1445, 19.0), "right", True),
        "12×768\n(64-dim heads)": ((1.1318, 17.8), "right", True),
        "Shared layers\n(8 blocks)": ((1.1502, 16.5), "left", False),
    }

    for name, bpb, acc, sd, col, alpha in arms:
        ax1.errorbar(
            bpb, acc, yerr=sd, fmt="o", color=col, markersize=5.0,
            capsize=2.3, elinewidth=1.05, alpha=alpha, zorder=4,
        )
        (lx, ly), ha, use_arrow = label_specs[name]
        fw = "bold" if "SwiGLU" in name else "normal"
        if use_arrow:
            ax1.annotate(
                name,
                xy=(bpb, acc),
                xytext=(lx, ly),
                fontsize=6.3,
                color=col,
                fontweight=fw,
                ha=ha,
                va="center",
                arrowprops=dict(arrowstyle="-", color=col, lw=0.65, alpha=0.75, shrinkA=1, shrinkB=4),
                zorder=5,
            )
        else:
            ax1.text(lx, ly, name, fontsize=6.3, color=col, fontweight=fw, ha=ha, va="center")

    ax1.invert_xaxis()
    ax1.set_xlabel(r"Pretraining validation bpb (better $\rightarrow$ right)")
    ax1.set_ylabel(r"Dev split, 3 seeds (% $\pm$ SD)")
    ax1.set_xlim(1.1538, 1.1315)
    ax1.set_xticks([1.152, 1.148, 1.144, 1.140, 1.136, 1.132])
    ax1.set_ylim(15.6, 28.9)
    style_ax(ax1, grid_axis="both")
    add_panel_title(ax1, "A", r"Seven Designs ($1.022\times 10^{18}$ FLOPs)", y_offset=1.05, x_badge=0.0, x_text=0.088, fontsize=8.0)

    # Panel B: Finalists (1.80e18 FLOPs, 3 seeds)
    finalists = ["16×768\nSwiGLU\n+ AttnRes", "14×768\nSwiGLU\n(plain)", "16×768\nSwiGLU\n(plain)"]
    dev480_m = [27.2113, 26.8551, 25.9390]
    dev_suite_m = [21.2324, 20.9988, 19.1232]
    gsm_long_m = [6.6372, 4.4248, 5.6047]
    x = np.arange(len(finalists))
    w = 0.25

    ax2.bar(x - w, dev480_m, w, label="Dev split", color=NAVY, alpha=0.92, zorder=2)
    ax2.bar(x, dev_suite_m, w, label="Held-out suite", color=TEAL, alpha=0.88, zorder=2)
    ax2.bar(x + w, gsm_long_m, w, label="Long GSM8K", color=AMBER_LIGHT, alpha=0.90, zorder=2)

    for i in range(3):
        ax2.text(x[i] - w, dev480_m[i] + 0.55, f"{dev480_m[i]:.1f}", ha="center", va="bottom", fontsize=6.4, color=NAVY_DARK, fontweight="bold")
        ax2.text(x[i], dev_suite_m[i] + 0.55, f"{dev_suite_m[i]:.1f}", ha="center", va="bottom", fontsize=6.4, color=TEAL_DARK)
        ax2.text(x[i] + w, gsm_long_m[i] + 0.55, f"{gsm_long_m[i]:.1f}", ha="center", va="bottom", fontsize=6.4, color=AMBER)

    ax2.set_xticks(x)
    ax2.set_xticklabels(finalists, fontsize=6.6)
    ax2.get_xticklabels()[0].set_fontweight("bold")
    ax2.get_xticklabels()[0].set_color(NAVY_DARK)
    ax2.set_ylabel("3-Seed Mean Accuracy (%)")
    ax2.set_ylim(0, 35.8)
    style_ax(ax2, grid_axis="y")
    add_panel_title(ax2, "B", r"Finalists ($1.80\times 10^{18}$ FLOPs)", y_offset=1.05, x_badge=0.0, x_text=0.098, fontsize=8.0)
    ax2.legend(
        loc="upper center", ncol=3, frameon=True, facecolor="white", edgecolor=LIGHT_GRAY,
        fontsize=6.3, borderpad=0.26, columnspacing=0.65, handletextpad=0.35,
    )

    fig.savefig(OUT_DIR / "figA1_arch_search.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Appendix Figure A2: Full SFT Val BPB Curves (PT5100 vs PT5350) & Ext1408
# ---------------------------------------------------------------------------
def make_figA2_sft_bpb_curves() -> None:
    fig, ax1 = plt.subplots(figsize=(3.45, 2.40))

    steps = [200, 400, 600, 800, 1000, 1200, 1280]
    pt5100 = {
        42: [0.0790, 0.0693, 0.0683, 0.0663, 0.0653, 0.0643, 0.0644],
        137: [0.0795, 0.0709, 0.0662, 0.0645, 0.0641, 0.0641, 0.0634],
        271: [0.0806, 0.0718, 0.0669, 0.0655, 0.0651, 0.0654, 0.0652],
    }
    pt5350 = {
        42: [0.0794, 0.0715, 0.0701, 0.0672, 0.0665, 0.0670, 0.0671],
        137: [0.0794, 0.0716, 0.0673, 0.0680, 0.0684, 0.0692, 0.0693],
        271: [0.0814, 0.0720, 0.0676, 0.0664, 0.0654, 0.0653, 0.0655],
    }
    lstyles = {42: "-", 137: "--", 271: ":"}

    for s in (42, 137, 271):
        ax1.plot(steps, pt5100[s], color=NAVY, linestyle=lstyles[s], linewidth=1.4, label=f"5,100, seed {s}")
    for s in (42, 137, 271):
        ax1.plot(steps, pt5350[s], color=CORAL, linestyle=lstyles[s], linewidth=1.4, label=f"5,350, seed {s}")

    ax1.annotate(
        "5,350, seed 137\nrises after step 600",
        xy=(1280, 0.0693),
        xytext=(760, 0.0738),
        fontsize=6.8,
        color=CORAL_DARK,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", fc="#FEF2F2", ec=CORAL, lw=0.6),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.85),
    )
    ax1.set_xlabel("SFT step (step 0: 0.425–0.434 vs. 0.433–0.451)")
    ax1.set_ylabel("SFT validation bpb")
    ax1.set_xlim(180, 1325)
    ax1.set_ylim(0.0620, 0.0845)
    style_ax(ax1, grid_axis="both")
    add_panel_title(ax1, "B", "Validation Loss During SFT", y_offset=1.05, x_badge=0.0, x_text=0.088, fontsize=8.0)
    ax1.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor=LIGHT_GRAY, fontsize=6.8, columnspacing=0.55)

    fig.savefig(OUT_DIR / "figA2_sft_bpb_curves.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3 (Main Paper): Longer Training Hurts
# ---------------------------------------------------------------------------
def make_fig_longer_training() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.40, 1.80), gridspec_kw={"width_ratios": [1.12, 1.0]})
    fig.subplots_adjust(wspace=0.42)
    seeds = {42: (NAVY, "o"), 137: (AMBER_LIGHT, "s"), 271: (CORAL, "^")}

    # A: dev split after 5,100 or 5,350 pretraining steps (same SFT and RL)
    for s, y0, y1, dy in ((42, 42.58, 41.65, 0.0), (137, 38.30, 36.19, -0.75), (271, 44.96, 36.26, 0.75)):
        col, mk = seeds[s]
        ax1.plot([0, 1], [y0, y1], color=col, marker=mk, ms=3.8, lw=1.3, zorder=3)
        ax1.text(1.10, y1 + dy, f"{y1:.1f}", ha="left", va="center", fontsize=6.8, color=col)
        ax1.text(-0.10, y0, f"{y0:.1f}", ha="right", va="center", fontsize=6.8, color=col)
    ax1.plot([0, 1], [41.94, 38.03], color=INK, lw=1.2, ls="--", zorder=2)
    ax1.set_ylim(33.5, 47.5)
    ax1.set_yticks([35, 40, 45])
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["5,100", "5,350"], fontsize=7.0)
    ax1.set_xlabel("Pretraining steps", fontsize=7.2)
    ax1.set_ylabel("Dev split (%)", fontsize=7.2)

    # B: held-out arithmetic after 1,280 or 1,408 SFT steps (before RL)
    for s, y0, y1 in ((42, 53.5, 41.5), (271, 56.5, 39.0)):
        col, mk = seeds[s]
        ax2.plot([0, 1], [y0, y1], color=col, marker=mk, ms=3.8, lw=1.3, zorder=3)
        ax2.text(1.10, y1, f"{y1:.1f}", ha="left", va="center", fontsize=6.8, color=col)
        ax2.text(-0.10, y0, f"{y0:.1f}", ha="right", va="center", fontsize=6.8, color=col)
    ax2.set_ylim(33.5, 60.5)
    ax2.set_yticks([40, 50, 60])
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["1,280", "1,408"], fontsize=7.0)
    ax2.set_xlabel("SFT steps", fontsize=7.2)
    ax2.set_ylabel("Held-out arithmetic (%)", fontsize=7.2)

    for ax, letter in ((ax1, "A"), (ax2, "B")):
        ax.set_xlim(-0.62, 1.62)
        style_ax(ax, grid_axis="y")
        add_panel_title(ax, letter, "", y_offset=1.04, x_badge=-0.02)
    handles = [plt.Line2D([], [], color=c, marker=m, ms=3.8, lw=1.3, label=f"seed {s}") for s, (c, m) in seeds.items()]
    handles.append(plt.Line2D([], [], color=INK, lw=1.2, ls="--", label="mean"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 1.10), ncol=4, frameon=False,
               fontsize=6.8, handlelength=1.5, columnspacing=0.9, handletextpad=0.35)
    fig.savefig(OUT_DIR / "fig_longer_training.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2 (Main Paper): Effect of Qwen on the Trained Model
# ---------------------------------------------------------------------------
def make_figA0_data_audit() -> None:
    fig, ax = plt.subplots(figsize=(3.40, 1.50))
    # Final SFT recipe before RL. Rows: seeds 42, 137, 271. MBPP is given in problems out of 17
    metrics = ["Arithmetic", "GSM8K\nshort", "GSM8K\nlong", "MBPP", "Python\nmath", "Held-out\nsuite"]
    rules_seeds = np.array([[39.0, 18.33, 15.04, 2 / 17 * 100, 61.25, 26.60],
                            [26.0, 21.67, 10.18, 0 / 17 * 100, 59.70, 22.89],
                            [32.0, 25.83, 10.62, 1 / 17 * 100, 60.30, 25.66]])
    qwen_seeds = np.array([[53.5, 27.50, 13.27, 1 / 17 * 100, 61.25, 26.98],
                           [25.5, 19.17, 11.06, 2 / 17 * 100, 60.05, 25.51],
                           [56.5, 25.83, 10.18, 4 / 17 * 100, 60.00, 29.88]])
    rules, qwen = rules_seeds.mean(axis=0), qwen_seeds.mean(axis=0)
    x = np.arange(len(metrics))
    w = 0.37
    ax.bar(x - w / 2, rules, width=w, color=MID_GRAY, alpha=0.88, label="Rules only", zorder=2)
    ax.bar(x + w / 2, qwen, width=w, color=NAVY, alpha=0.94, label="Rules + Qwen", zorder=2)
    for i in range(len(metrics)):
        for seeds, side in ((rules_seeds, -1), (qwen_seeds, 1)):
            ax.scatter(x[i] + side * w / 2 + np.array([-0.09, 0.0, 0.09]), seeds[:, i], s=3.6,
                       color="white", edgecolor=INK, linewidth=0.45, zorder=4, clip_on=False)
        ax.text(x[i] - w / 2, rules_seeds[:, i].max() + 2.6, f"{rules[i]:.0f}", ha="center",
                va="bottom", fontsize=6.8, color=SLATE)
        ax.text(x[i] + w / 2, qwen_seeds[:, i].max() + 2.6, f"{qwen[i]:.0f}", ha="center",
                va="bottom", fontsize=6.8, color=NAVY_DARK, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=6.4)
    ax.set_ylim(0, 104)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Held-out score (%)", fontsize=7.2)
    style_ax(ax, grid_axis="y")
    ax.legend(loc="upper right", ncol=1, frameon=False, fontsize=7.0, handlelength=1.2,
              borderpad=0.1, labelspacing=0.25, bbox_to_anchor=(1.0, 1.04))
    fig.savefig(OUT_DIR / "figA0_data_audit.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    make_fig_decision_procedure()
    make_fig1_pt5350_paradox()
    make_fig2_rl_and_progression()
    make_fig3_error_taxonomy()
    make_figA0_data_audit()
    make_fig_longer_training()
    make_figA1_arch_search()
    make_figA2_sft_bpb_curves()
    print("Generated 8 vector PDFs in", OUT_DIR)
