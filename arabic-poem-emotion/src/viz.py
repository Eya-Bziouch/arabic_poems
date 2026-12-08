"""Plot helpers: consistent style, Arabic rendering, saving to figure folders."""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

from .config import EMOTION_COLORS, EMOTIONS

INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"
SEQ = "#2a78d6"  # single hue for non-emotion magnitudes


def setup_style() -> None:
    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans",          # has Arabic glyphs
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "legend.frameon": False,
        "figure.dpi": 110,
    })


def ar(text: str) -> str:
    """Make Arabic display correctly in matplotlib (shaping + right-to-left)."""
    # matplotlib >= 3.11 shapes and orders Arabic itself (libraqm): pre-reshaping
    # would reverse the words a second time.
    from packaging.version import Version
    if Version(matplotlib.__version__) >= Version("3.11"):
        return text
    import arabic_reshaper
    from bidi.algorithm import get_display
    # ligatures off: DejaVu Sans has no glyph for the "Allah" ligature (U+FDF2)
    reshaper = arabic_reshaper.ArabicReshaper(configuration={"support_ligatures": False})
    return get_display(reshaper.reshape(text))


def ar_wordcloud(text: str) -> str:
    """WordCloud uses Pillow: if Pillow has libraqm it shapes Arabic itself,
    otherwise we must reshape + reorder manually."""
    from PIL import features
    return text if features.check("raqm") else ar(text)


def arabic_font_path() -> str:
    from matplotlib import font_manager
    return font_manager.findfont("DejaVu Sans")


def color(emotion: str) -> str:
    return EMOTION_COLORS[emotion]


def palette() -> dict:
    return {e: EMOTION_COLORS[e] for e in EMOTIONS}


def save(fig, folder: Path, name: str) -> Path:
    path = Path(folder) / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"saved → {path.relative_to(Path(folder).parents[2])}")
    return path
