#!/usr/bin/env python3
"""Rebuild paper figures from official generator_log.jsonl. No local paths in art."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

SRC = Path("/workspace/ncm-gpt1-v10-status/dl/artifacts/generator/generator_log.jsonl")
OUT_EN = Path("/workspace/ncm-gpt1-paper/figures")
OUT_ZH = Path("/workspace/ncm-gpt1-paper-zh/figures")

ALPHA_STEP = 27596
MID_AUX_STEP = 54684
DONE_STEP = 100000

# Verified baseline finals (Tiny Shakespeare char-level MiniGPT-style; not OpenAI GPT-1)
PRE_VAL_LOSS = 1.5896036893129348
PRE_VAL_PPL = 4.901805905265475
POST_VAL_LOSS = 1.6463480353355409
POST_VAL_PPL = 5.1879988009565485


def load_rows():
    rows = []
    with SRC.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def rolling_median(xs, ys, half=10):
    """Median in a window of 2*half+1 points (~1050 steps when log_every=50)."""
    out_x, out_y = [], []
    n = len(ys)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out_x.append(xs[i])
        out_y.append(statistics.median(ys[lo:hi]))
    return out_x, out_y


def setup_style(lang="en"):
    if lang == "zh":
        family = ["Noto Serif CJK TC", "Noto Serif CJK", "DejaVu Serif"]
    else:
        family = ["DejaVu Serif", "Times New Roman", "Times"]
    plt.rcParams.update({
        "font.family": family,
        "font.serif": family,
        "axes.unicode_minus": False,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.4,
        "axes.linewidth": 0.7,
        "figure.dpi": 160,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linewidth": 0.5,
    })


def save(fig, name, lang):
    out = OUT_ZH if lang == "zh" else OUT_EN
    out.mkdir(parents=True, exist_ok=True)
    # language-neutral stem: training_val_curves.png etc.
    fig.savefig(out / name)
    plt.close(fig)


def recipe_spans(ax, labels, ymin, ymax):
    ax.axvspan(0, ALPHA_STEP, color="#4c78a8", alpha=0.06, zorder=0)
    ax.axvspan(ALPHA_STEP, MID_AUX_STEP, color="#f2a93b", alpha=0.07, zorder=0)
    ax.axvspan(MID_AUX_STEP, DONE_STEP, color="#e45756", alpha=0.06, zorder=0)
    ax.axvline(ALPHA_STEP, color="#c44e52", ls="--", lw=0.9, zorder=3)
    ax.axvline(MID_AUX_STEP, color="#d67e00", ls="--", lw=0.9, zorder=3)
    ax.annotate(labels["alpha"], xy=(ALPHA_STEP, 5.95),
                xytext=(ALPHA_STEP - 16500, 6.55),
                fontsize=7, color="#8b2e2e",
                arrowprops=dict(arrowstyle="->", color="#8b2e2e", lw=0.6))
    ax.annotate(labels["mid"], xy=(MID_AUX_STEP, 7.55),
                xytext=(MID_AUX_STEP - 20000, 8.05),
                fontsize=7, color="#8a5a00",
                arrowprops=dict(arrowstyle="->", color="#8a5a00", lw=0.6))


def fig_curves(rows, lang):
    zh = lang == "zh"
    steps = [r["step"] for r in rows]
    loss = [r["loss"] for r in rows]
    ce_last = [r["ce_last"] for r in rows]
    # split by recipe for median traces
    def seg(pred):
        xs, ys, zs = [], [], []
        for r in rows:
            if pred(r):
                xs.append(r["step"]); ys.append(r["loss"]); zs.append(r["ce_last"])
        return xs, ys, zs

    def is_v5(r):
        return r["step"] <= 27550 and r.get("alpha") is None and r.get("mid_aux") is None

    def is_a05(r):
        return r.get("alpha") == 0.5 and r.get("mid_aux") is None

    def is_aux(r):
        return r.get("mid_aux") == 0.5

    fig, ax = plt.subplots(figsize=(7.4, 4.55))
    # raw faint
    ax.plot(steps, loss, color="#9aa4ad", lw=0.45, alpha=0.45, zorder=2, label=None)
    ax.plot(steps, ce_last, color="#b7d4b0", lw=0.45, alpha=0.5, zorder=2)

    labs = {
        "v5": r"Train loss, $\alpha=0$ (median)" if not zh else r"訓練損失，$\alpha=0$（中位數）",
        "a05": r"Train loss, $\alpha=0.5$ (median)" if not zh else r"訓練損失，$\alpha=0.5$（中位數）",
        "aux": r"Train loss, $\alpha=0.5+\mathrm{mid\_aux}=0.5$ (median)" if not zh else r"訓練損失，$\alpha=0.5+\mathrm{mid\_aux}=0.5$（中位數）",
        "ce": r"Train $\mathrm{ce\_last}$ (median, comparable)" if not zh else r"訓練 $\mathrm{ce\_last}$（中位數，可跨場次比較）",
        "vloss_a": r"Val loss ($\alpha=0.5$, no $\mathrm{mid\_aux}$)" if not zh else r"驗證損失（$\alpha=0.5$，無 $\mathrm{mid\_aux}$）",
        "vloss_m": r"Val loss (includes $\mathrm{mid\_aux}$; incomparable)" if not zh else r"驗證損失（含 $\mathrm{mid\_aux}$，不可比）",
        "vlast": r"Val $\mathrm{ce\_last}$ (comparable)" if not zh else r"驗證 $\mathrm{ce\_last}$（可比較）",
        "vmid": r"Val $\mathrm{ce\_mid}$ (comparable)" if not zh else r"驗證 $\mathrm{ce\_mid}$（可比較）",
        "vfirst": r"Val $\mathrm{ce\_first}$ (comparable)" if not zh else r"驗證 $\mathrm{ce\_first}$（可比較）",
        "alpha": r"$\alpha=0.5$ at 27,596" if not zh else r"改 $\alpha=0.5$（第 27,596 步）",
        "mid": r"$\mathrm{mid\_aux}=0.5$ at 54,684" if not zh else r"加上 $\mathrm{mid\_aux}=0.5$（第 54,684 步）",
        "xlabel": "Generator step" if not zh else "生成器訓練步數",
        "ylabel": "Loss / code cross-entropy" if not zh else "損失／碼交叉熵",
        "title": "NCM-GPT1 BookCorpus generator: training and validation"
                 if not zh else "NCM-GPT1 在 BookCorpus 上的生成器訓練與驗證",
    }

    colors = {"v5": "#4c78a8", "a05": "#e45756", "aux": "#9b59b6", "ce": "#2ca02c"}
    for pred, key in ((is_v5, "v5"), (is_a05, "a05"), (is_aux, "aux")):
        xs, ys, zs = seg(pred)
        mx, my = rolling_median(xs, ys)
        ax.plot(mx, my, color=colors[key], lw=1.7, zorder=4, label=labs[key])
    # ce_last median over all (comparable)
    mx, my = rolling_median(steps, ce_last)
    ax.plot(mx, my, color=colors["ce"], lw=1.8, zorder=5, label=labs["ce"])

    # validation
    val = [r for r in rows if "val_loss" in r]
    vs = [r["step"] for r in val]
    # split val loss
    v_a = [r for r in val if r.get("mid_aux") is None]
    v_m = [r for r in val if r.get("mid_aux") == 0.5]
    ax.plot([r["step"] for r in v_a], [r["val_loss"] for r in v_a], "o-", color="#1f4e79",
            ms=3.2, lw=1.2, zorder=6, label=labs["vloss_a"])
    ax.plot([r["step"] for r in v_m], [r["val_loss"] for r in v_m], "s-", color="#7b4173",
            ms=3.2, lw=1.2, zorder=6, label=labs["vloss_m"])
    ax.plot(vs, [r["val_ce_last"] for r in val], "D-", color="#137547", ms=3.0, lw=1.15, zorder=6, label=labs["vlast"])
    ax.plot(vs, [r["val_ce_mid"] for r in val], "^-", color="#d4a017", ms=3.2, lw=1.05, zorder=6, label=labs["vmid"])
    ax.plot(vs, [r["val_ce_first"] for r in val], "v-", color="#3175b3", ms=3.2, lw=1.05, zorder=6, label=labs["vfirst"])

    recipe_spans(ax, labs, 0, 8.6)
    ax.set_xlim(0, 100000)
    ax.set_ylim(0, 8.6)
    ax.set_xlabel(labs["xlabel"])
    ax.set_ylabel(labs["ylabel"])
    ax.set_title(labs["title"], pad=6)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _p: f"{int(x):,}"))
    ax.legend(loc="upper right", framealpha=0.92, ncol=1, borderpad=0.4)
    fig.tight_layout()
    save(fig, "training_val_curves.png", lang)


def fig_val_bands(rows, lang):
    zh = lang == "zh"
    val = [r for r in rows if "val_loss" in r]
    vs = [r["step"] for r in val]
    fig, ax = plt.subplots(figsize=(7.2, 3.7))
    ax.axvline(ALPHA_STEP, color="#c44e52", ls="--", lw=0.9)
    ax.axvline(MID_AUX_STEP, color="#d67e00", ls="--", lw=0.9)
    ax.plot(vs, [r["val_ce_first"] for r in val], "o-", color="#3175b3", ms=3.6, lw=1.4,
            label=r"$\mathrm{val\_ce\_first}$ (coarsest predicted)" if not zh else r"$\mathrm{val\_ce\_first}$（最粗預測層）")
    ax.plot(vs, [r["val_ce_mid"] for r in val], "s-", color="#d4a017", ms=3.6, lw=1.4,
            label=r"$\mathrm{val\_ce\_mid}$ (middle predicted level)" if not zh else r"$\mathrm{val\_ce\_mid}$（中間單一預測層）")
    ax.plot(vs, [r["val_ce_last"] for r in val], "D-", color="#137547", ms=3.6, lw=1.4,
            label=r"$\mathrm{val\_ce\_last}$ (finest, $\ell=512$)" if not zh else r"$\mathrm{val\_ce\_last}$（最細層，$\ell=512$）")
    ax.set_xlim(27000, 101000)
    ax.set_ylim(0.8, 6.4)
    ax.set_xlabel("Generator step" if not zh else "生成器訓練步數")
    ax.set_ylabel("Held-out per-level mean CE" if not zh else "保留集每層平均交叉熵")
    ax.set_title("Validation code CE bands (first live val at step 28,000)"
                 if not zh else "驗證碼交叉熵三帶（首次實測驗證在第 28,000 步）")
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _p: f"{int(x):,}"))
    ax.legend(loc="center right", framealpha=0.92)
    ax.annotate(r"$\alpha=0.5$" if not zh else r"已改 $\alpha=0.5$", xy=(ALPHA_STEP, 6.15), fontsize=7.5, color="#8b2e2e")
    ax.annotate(r"$\mathrm{mid\_aux}$ on" if not zh else r"已開 $\mathrm{mid\_aux}$", xy=(MID_AUX_STEP + 400, 6.15), fontsize=7.5, color="#8a5a00")
    fig.tight_layout()
    save(fig, "val_ce_bands.png", lang)


def fig_per_level(rows, lang):
    zh = lang == "zh"
    want = {54000: None, 80000: None, 100000: None}
    for r in rows:
        if r["step"] in want and "val_ce_levels" in r:
            want[r["step"]] = r["val_ce_levels"]
    # 22 predicted levels: lengths 4,9,...,484,512
    lengths = [k * k for k in range(2, 23)] + [512]
    assert len(lengths) == 22
    xs = np.arange(1, 23)
    fig, ax = plt.subplots(figsize=(7.3, 3.75))
    styles = {
        54000: ("#1f4e79", "o-", "step 54,000 (v8 last val; no mid_aux)" if not zh else "第 54,000 步（v8 最後驗證，無 mid_aux）"),
        80000: ("#e45756", "s-", "step 80,000 (mid_aux on)" if not zh else "第 80,000 步（已開 mid_aux）"),
        100000: ("#137547", "D-", "step 100,000 (finished)" if not zh else "第 100,000 步（已完成）"),
    }
    for step, (color, fmt, lab) in styles.items():
        ys = want[step]
        ax.plot(xs, ys, fmt, color=color, ms=3.8, lw=1.3, label=lab)
    # shade mid_aux band: predicted indices [7:14) -> x=8..14 in 1-based
    ax.axvspan(7.5, 14.5, color="#f2a93b", alpha=0.18, zorder=0,
               label=r"$\mathrm{mid\_aux}$ band $[7:14)$" if not zh else r"$\mathrm{mid\_aux}$ 帶 $[7:14)$")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(L) for L in lengths], rotation=60, ha="right", fontsize=7)
    ax.set_xlabel(r"Predicted-level length $\ell_k$ (level 0 is not a generator target)"
                  if not zh else r"預測層長度 $\ell_k$（第 0 層不是生成器目標）")
    ax.set_ylabel("Validation per-level mean CE" if not zh else "驗證每層平均交叉熵")
    ax.set_title("Held-out per-level CE at three campaign milestones"
                 if not zh else "三次里程碑的保留集每層交叉熵")
    ax.set_ylim(0.8, 6.5)
    ax.legend(loc="upper right", framealpha=0.92, fontsize=7.2)
    fig.tight_layout()
    save(fig, "per_level_val_ce.png", lang)


def fig_throughput(rows, lang):
    zh = lang == "zh"
    # split sessions by hours reset
    sessions = []
    start = 0
    for i in range(1, len(rows)):
        h0 = rows[i - 1].get("hours") or 0
        h1 = rows[i].get("hours") or 0
        if h1 + 0.05 < h0:
            sessions.append((start, i - 1))
            start = i
    sessions.append((start, len(rows) - 1))
    names = [
        "v5\n(bs=2)",
        "v7\n(bs=4)",
        "v8\n(bs=4)",
        "v9\n(bs=2)",
        "v10\n(bs=2)",
    ]
    med_sps, med_tps, med_mem, first_mem = [], [], [], []
    for s, e in sessions:
        chunk = rows[s : e + 1]
        warm = chunk[20:] if len(chunk) > 25 else chunk
        med_sps.append(statistics.median(r["steps_per_s"] for r in warm))
        med_tps.append(statistics.median(r["tokens_per_s"] for r in warm))
        med_mem.append(statistics.median(r["mem_gb"] for r in warm))
        first_mem.append(chunk[0]["mem_gb"])

    fig, axes = plt.subplots(1, 3, figsize=(7.5, 3.15))
    x = np.arange(len(sessions))
    colors = ["#4c78a8", "#e45756", "#e45756", "#59a14f", "#59a14f"]
    axes[0].bar(x, med_sps, color=colors, width=0.7)
    axes[0].set_title("Median steps/s" if not zh else "中位數 steps/s")
    axes[0].set_ylabel("steps/s")
    axes[1].bar(x, med_tps, color=colors, width=0.7)
    axes[1].set_title("Median tok/s" if not zh else "中位數 tok/s")
    axes[1].set_ylabel("tokens/s")
    # memory: first-step vs after warmup median
    w = 0.35
    axes[2].bar(x - w / 2, first_mem, width=w, color="#9aa4ad", label="First logged step" if not zh else "首筆紀錄")
    axes[2].bar(x + w / 2, med_mem, width=w, color="#1f4e79", label="Median after warmup" if not zh else "熱身後中位數")
    axes[2].set_title("Allocated memory (GiB)" if not zh else "配置顯存（GiB）")
    axes[2].set_ylabel("GiB")
    axes[2].legend(fontsize=6.5, loc="lower right")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=7.2)
    fig.suptitle("Kaggle Tesla T4 x2 throughput and memory, by session"
                 if not zh else "Kaggle Tesla T4 x2 各場次吞吐與顯存", y=1.02, fontsize=11)
    fig.tight_layout()
    save(fig, "throughput_memory.png", lang)


def fig_baseline_caveat(rows, lang):
    """Percent-of-budget overlay with strong incomparability caveats."""
    zh = lang == "zh"
    # NCM ce_last and val_ce_last vs step percent
    steps = [r["step"] for r in rows]
    pct = [100.0 * s / 100000.0 for s in steps]
    ce = [r["ce_last"] for r in rows]
    mx, my = rolling_median(pct, ce)

    fig, ax = plt.subplots(figsize=(7.3, 3.6))
    ax.plot(pct, ce, color="#b7d4b0", lw=0.4, alpha=0.45)
    ax.plot(mx, my, color="#137547", lw=1.8,
            label="NCM-GPT1 train ce_last (median)" if not zh else "NCM-GPT1 訓練 ce_last（中位數）")
    val = [r for r in rows if "val_loss" in r]
    ax.plot([100 * r["step"] / 100000 for r in val], [r["val_ce_last"] for r in val], "D-",
            color="#0b3d2e", ms=3.2, lw=1.1,
            label="NCM-GPT1 val ce_last" if not zh else "NCM-GPT1 驗證 ce_last")

    # Baseline is a different task; plot only final markers at 100% with annotation
    ax.axhline(PRE_VAL_LOSS, color="#1f4e79", ls=":", lw=1.0, alpha=0.9)
    ax.axhline(POST_VAL_LOSS, color="#e45756", ls=":", lw=1.0, alpha=0.9)
    ax.plot([100], [PRE_VAL_LOSS], "o", color="#1f4e79", ms=6, zorder=5,
            label="Tiny Shakespeare Pre-LN val loss at 2,500 steps" if not zh else "Tiny Shakespeare Pre-LN 驗證損失（2,500 步）")
    ax.plot([100], [POST_VAL_LOSS], "s", color="#e45756", ms=6, zorder=5,
            label="Tiny Shakespeare Post-LN val loss at 2,500 steps" if not zh else "Tiny Shakespeare Post-LN 驗證損失（2,500 步）")

    ax.set_xlim(0, 102)
    ax.set_ylim(0, 6.2)
    ax.set_xlabel("Percent of each run's planned steps (not matched compute)"
                  if not zh else "各run計劃步數的百分比（並非對齊的計算量）")
    # avoid "run" in Chinese awkwardly - use 各自規劃步數
    if zh:
        ax.set_xlabel("各訓練規劃步數的百分比（並非對齊的計算量）")
    ax.set_ylabel("Loss / CE (not on a shared scale)" if not zh else "損失／交叉熵（尺度不可共用）")
    ax.set_title("Incomparable scales: NCM-GPT1 code CE vs a small character-level GPT"
                 if not zh else "尺度不可比：NCM-GPT1 碼交叉熵與小型字元級 GPT")
    ax.legend(loc="upper right", fontsize=6.8, framealpha=0.92)
    fig.tight_layout()
    save(fig, "incomparable_baseline.png", lang)


def main():
    rows = load_rows()
    assert len(rows) == 2005
    for lang in ("en", "zh"):
        setup_style(lang)
        fig_curves(rows, lang)
        fig_val_bands(rows, lang)
        fig_per_level(rows, lang)
        fig_throughput(rows, lang)
        fig_baseline_caveat(rows, lang)
    print("wrote figures to", OUT_EN, "and", OUT_ZH)
    print("files", sorted(p.name for p in OUT_EN.glob("*.png")))


if __name__ == "__main__":
    main()
