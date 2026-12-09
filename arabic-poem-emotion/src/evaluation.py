"""Plots shared by notebooks 04-06."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from . import viz
from .config import EMOTIONS


def plot_scores(table: pd.DataFrame, title: str, col: str = "macro_f1",
                refs: dict | None = None, highlight: str | None = None):
    """Horizontal bar chart of one score per row (index = model / representation)."""
    t = table.sort_values(col)
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(t) + 1.2))
    colors = [viz.SEQ if i == highlight else "#86b6ef" for i in t.index]
    ax.barh(t.index, t[col], color=colors, height=0.6)
    for y, v in enumerate(t[col]):
        ax.text(v + 0.005, y, f"{v:.3f}", va="center", fontsize=8.5, color=viz.INK_2)
    for name, v in (refs or {}).items():
        ax.axvline(v, color=viz.INK_2, ls="--", lw=1)
        ax.text(v, len(t) - 0.4, f" {name} {v:.2f}", fontsize=8, color=viz.INK_2, va="bottom")
    ax.set_xlim(0, max(t[col].max(), *(refs or {0: 0}).values()) * 1.15)
    ax.set_xlabel(col.replace("_", "-")); ax.grid(axis="y", visible=False)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_confusion(y_true, y_pred, title: str):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(EMOTIONS)))
    rate = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    im = ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n{rate[i, j]:.0%}", ha="center", va="center", fontsize=9,
                    color="#ffffff" if rate[i, j] > 0.6 else viz.INK)
    ax.set_xticks(range(3), EMOTIONS); ax.set_yticks(range(3), EMOTIONS); ax.grid(False)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    fig.colorbar(im, ax=ax, shrink=0.8, label="share of true class")
    ax.set_title(title)
    return fig


def plot_contributions(tokens: list[tuple[str, float]], title: str, n: int = 10):
    """Top-n positive and negative words (contributions summed per word type)."""
    s = pd.Series(dict(pd.DataFrame(tokens, columns=["w", "c"]).groupby("w")["c"].sum()))
    pick = pd.concat([s.nlargest(n), s.nsmallest(n)]).drop_duplicates().sort_values()
    pick = pick[pick != 0]
    fig, ax = plt.subplots(figsize=(6, 0.3 * len(pick) + 1.2))
    ax.barh([viz.ar(w) for w in pick.index], pick.values,
            color=[viz.SEQ if v > 0 else "#d65a2a" for v in pick.values], height=0.65)
    ax.axvline(0, color=viz.AXIS, lw=1); ax.grid(axis="y", visible=False)
    ax.set_xlabel("contribution to the score (tf-idf × coefficient)")
    ax.set_title(title)
    fig.tight_layout()
    return fig
