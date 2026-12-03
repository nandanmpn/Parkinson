"""Architecture diagram of the proposed interpretable DaTSCAN pipeline (simple version: step titles and icons
only, no equations or explanatory text).  usage: fig_architecture.py <outdir>"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle, Circle, FancyArrowPatch
from matplotlib.path import Path
import matplotlib.patches as mpatches

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6})
W, H = 132, 62
fig = plt.figure(figsize=(7.4, 3.5))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

EDGE = "#3F4A5A"; DARK = "#1F2A36"; ORANGE = "#D55E00"


def panel(x, y, w, h, top="#F4F6F9", bot="#C9D2DE", r=2.2, lw=1.1, z=1):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc="none", ec=EDGE, lw=lw, zorder=z + 1)
    ax.add_patch(p)
    grad = np.linspace(0, 1, 256)[:, None]
    c1, c2 = np.array(matplotlib.colors.to_rgb(top)), np.array(matplotlib.colors.to_rgb(bot))
    img = c1 + (c2 - c1) * grad[..., None]
    im = ax.imshow(img, extent=(x, x + w, y, y + h), origin="upper", aspect="auto", zorder=z)
    im.set_clip_path(p)


def doc(x, y, w=5.4, h=7.4, fc="#DDE3EA", ec="#4A5563", lines=4, fold=1.5, z=5):
    pts = [(x, y), (x + w, y), (x + w, y + h - fold), (x + w - fold, y + h), (x, y + h)]
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=0.9, zorder=z))
    ax.add_patch(Polygon([(x + w - fold, y + h), (x + w - fold, y + h - fold), (x + w, y + h - fold)], closed=True,
                         fc="white", ec=ec, lw=0.7, zorder=z + 1))
    for i in range(lines):
        yy = y + h - 2.3 - i * (h - 3.2) / max(lines, 1)
        ax.plot([x + 0.9, x + w - 1.0], [yy, yy], color=ec, lw=0.6, zorder=z + 1)


def arrow(x1, y1, x2, y2, lw=1.8, color="black", ms=8, z=8):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color,
                                 zorder=z, shrinkA=0, shrinkB=0))


def line(xs, ys, lw=1.8, color="black", z=8):
    ax.plot(xs, ys, color=color, lw=lw, zorder=z, solid_capstyle="butt")


def title(x, y, s, size=6.6):
    ax.text(x, y, s, ha="center", va="top", fontsize=size, fontweight="bold", color=DARK, zorder=10, linespacing=1.2)


def label(x, y, s, size=5.6, color="#222222", weight="normal"):
    ax.text(x, y, s, ha="center", va="top", fontsize=size, color=color, zorder=10, linespacing=1.2, fontweight=weight)


def table(x, y, rows, cols, cw=2.2, rh=1.7, head="#9DB2CC"):
    for r in range(rows):
        for c in range(cols):
            ax.add_patch(Rectangle((x + c * cw, y + r * rh), cw, rh, fc="#E9EEF4" if r < rows - 1 else head,
                                   ec="#4A5563", lw=0.5, zorder=6))


def shape_fn(x, y, w, h, rising=False, band=False):
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec="#4A5563", lw=0.6, zorder=6))
    xs = np.linspace(0, 1, 40)
    s = 1 / (1 + np.exp(-(xs - 0.48) * 15))
    ys = 0.15 + 0.7 * s if rising else 0.85 - 0.7 * s
    px, py = x + 0.6 + xs * (w - 1.2), y + 0.5 + ys * (h - 1.0)
    ax.step(px, py, where="post", color=ORANGE, lw=1.1, zorder=7)
    if band:
        ax.fill_between(px, py - 0.5, py + 0.5, step="post", color=ORANGE, alpha=0.18, lw=0, zorder=7)


# ------------------------------------------------------------------ inputs
ax.text(6.1, 61.0, "Inputs", ha="center", va="top", fontsize=7.2, fontweight="bold", color=DARK)
ins = [("#AFC3DA", "#3C5A80", "PPMI\nDaTSCAN"),
       ("#BFD8BC", "#3F7040", "Regional\nSBRs"),
       ("#F3DDA6", "#9A7420", "Visual\nread"),
       ("#E3B3B8", "#8A3A44", "Clinical\nknowledge")]
for i, (fc, ec, lab) in enumerate(ins):
    y0 = 48.0 - i * 13.6
    doc(3.4, y0, fc=fc, ec=ec)
    label(6.1, y0 - 0.5, lab, size=5.4)
bx = 13.2
ax.add_patch(mpatches.PathPatch(Path([(bx - 1.2, 57.5), (bx, 57.5), (bx, 55.5), (bx, 33.5), (bx, 31.5), (bx + 1.4, 31.5),
                                      (bx, 31.5), (bx, 29.5), (bx, 6.5), (bx, 4.5), (bx - 1.2, 4.5)],
                                     [1, 3, 3, 2, 3, 3, 3, 3, 2, 3, 3]), fc="none", ec="black", lw=1.3, zorder=6))
arrow(bx + 1.4, 31.5, 17.0, 31.5)

# ------------------------------------------------------------------ step 1: curation + indices
panel(17.0, 12.0, 16.0, 39.0)
title(25.0, 49.6, "Step 1\nData Curation\n& Indices")
table(19.4, 30.0, 4, 2)                       # 6 raw SBRs (compact)
arrow(24.2, 33.4, 26.6, 33.4, lw=1.0, ms=5)
table(26.8, 28.3, 5, 2, head="#E3B3B8")       # expanded with derived indices
label(25.0, 26.0, "Raw + derived\nfeatures", size=5.4)

arrow(33.0, 31.5, 35.6, 31.5)
doc(35.8, 27.8)
label(38.5, 27.2, "Feature\nsets", size=5.4)
line([41.2, 42.6], [31.5, 31.5]); line([42.6, 42.6], [17.0, 45.5])
arrow(42.6, 45.5, 45.0, 45.5); arrow(42.6, 17.0, 45.0, 17.0)

# ------------------------------------------------------------------ step 2: EBM
panel(45.0, 34.0, 21.0, 25.0)
title(55.5, 57.6, "Step 2\nProposed EBM")
shape_fn(47.0, 37.0, 8.0, 9.5)
shape_fn(56.5, 37.0, 8.0, 9.5, rising=True)

# ------------------------------------------------------------------ step 3: baselines
panel(45.0, 3.5, 21.0, 25.0)
title(55.5, 27.0, "Step 3\nBaseline Models")
gx, gy = 47.5, 7.5
line([gx + 2.5, gx + 0.8], [gy + 8, gy + 4.5], lw=0.9, color="#3F7040")
line([gx + 2.5, gx + 4.2], [gy + 8, gy + 4.5], lw=0.9, color="#3F7040")
line([gx + 0.8, gx + 0.0], [gy + 4.5, gy + 1.2], lw=0.9, color="#3F7040")
line([gx + 0.8, gx + 1.8], [gy + 4.5, gy + 1.2], lw=0.9, color="#3F7040")
for p in [(gx + 2.5, gy + 8), (gx + 0.8, gy + 4.5), (gx + 4.2, gy + 4.5), (gx + 0.0, gy + 1.2), (gx + 1.8, gy + 1.2)]:
    ax.add_patch(Circle(p, 0.7, fc="#BFD8BC", ec="#3F7040", lw=0.6, zorder=8))
L = [[(gx + 9.0, gy + 7.4), (gx + 9.0, gy + 2.6)],
     [(gx + 12.5, gy + 8.4), (gx + 12.5, gy + 5.0), (gx + 12.5, gy + 1.6)],
     [(gx + 16.0, gy + 5.0)]]
for a in range(2):
    for p in L[a]:
        for q in L[a + 1]:
            line([p[0], q[0]], [p[1], q[1]], lw=0.45, color="#3C5A80", z=7)
for layer in L:
    for p in layer:
        ax.add_patch(Circle(p, 0.7, fc="#AFC3DA", ec="#3C5A80", lw=0.6, zorder=8))

# ------------------------------------------------------------------ model outputs -> step 4
arrow(66.0, 45.5, 68.2, 45.5); doc(68.4, 41.8, fc="#F6D2BC", ec="#A0522D")
label(71.1, 41.2, "Glass-box", size=5.2)
arrow(66.0, 17.0, 68.2, 17.0); doc(68.4, 13.3)
label(71.1, 12.7, "Black-box", size=5.2)
line([74.2, 76.0], [45.5, 45.5]); line([74.2, 76.0], [17.0, 17.0]); line([76.0, 76.0], [17.0, 45.5])
arrow(76.0, 31.5, 78.0, 31.5)

# ------------------------------------------------------------------ step 4: validation
panel(78.0, 10.0, 19.5, 43.0)
title(87.75, 51.6, "Step 4\nNested CV &\nStatistics")
fx, fy = 81.2, 29.5
for r in range(5):
    for c in range(10):
        col = ORANGE if c == (r * 3) % 10 else "#C9D2DE"
        ax.add_patch(Rectangle((fx + c * 1.35, fy + r * 1.35), 1.2, 1.15, fc=col, ec="none", zorder=7))
# box-plot icon (model comparison)
for i, (m, s) in enumerate([(0.62, 0.10), (0.75, 0.07), (0.50, 0.12)]):
    cx = 83.5 + i * 4.3
    lo, hi = 14.0 + (m - s) * 10, 14.0 + (m + s) * 10
    line([cx, cx], [lo - 1.2, hi + 1.2], lw=0.6, color="#333333", z=7)
    ax.add_patch(Rectangle((cx - 1.2, lo), 2.4, hi - lo, fc="#AFC3DA" if i != 1 else "#F6D2BC", ec="#333333",
                           lw=0.6, zorder=8))
    line([cx - 1.2, cx + 1.2], [14.0 + m * 10] * 2, lw=0.9, color="#333333", z=9)

arrow(97.5, 31.5, 100.0, 31.5)

# ------------------------------------------------------------------ step 5: interpretation
panel(100.0, 6.0, 20.0, 54.0, top="#E7ECF2", bot="#AFBCCB", lw=1.3)
title(110.0, 58.4, "Step 5\nInterpretation\n& Clinical Audit")
bx0, by0 = 105.0, 34.0
for i, v in enumerate([1.0, 0.45, 0.44, 0.38, 0.33]):
    ax.add_patch(Rectangle((bx0, by0 + (4 - i) * 1.9), v * 9.5, 1.35, fc=ORANGE, ec="none", zorder=7))
line([bx0, bx0], [by0 - 0.4, by0 + 9.4], lw=0.6, color="#333333", z=7)
shape_fn(105.0, 15.0, 10.0, 9.0, rising=True, band=True)
ax.add_patch(FancyArrowPatch((102.3, 14.5), (102.3, 44.0), arrowstyle="-|>", mutation_scale=9, lw=2.6,
                             color="#E8A33D", zorder=6))
ax.add_patch(FancyArrowPatch((117.9, 44.0), (117.9, 14.5), arrowstyle="-|>", mutation_scale=9, lw=2.6,
                             color="#F2C94C", zorder=6))

# ------------------------------------------------------------------ final output
arrow(120.0, 31.5, 122.6, 31.5)
doc(123.0, 28.0, w=6.2, h=8.2, fc="#BFE0BF", ec="#3F7040", lines=3)
ax.add_patch(Circle((128.6, 28.6), 1.55, fc="#4CAF50", ec="white", lw=0.8, zorder=9))
line([127.9, 128.45, 129.4], [28.6, 28.0, 29.3], lw=0.9, color="white", z=10)
label(126.1, 26.0, "Interpretable\nprediction", size=5.6, color="#2E6B30", weight="bold")

# ------------------------------------------------------------------ knowledge -> audit (grey arrow)
G = "#8C8C8C"
line([bx - 1.0, bx - 1.0], [4.5, 1.6], lw=3.0, color=G, z=3)
line([bx - 1.0, 108.0], [1.6, 1.6], lw=3.0, color=G, z=3)
arrow(108.0, 1.6, 108.0, 6.0, lw=3.0, color=G, ms=10, z=3)

fig.savefig(f"{OUT}/fig_architecture.png", dpi=300)
fig.savefig(f"{OUT}/fig_architecture.pdf")
print("saved")
