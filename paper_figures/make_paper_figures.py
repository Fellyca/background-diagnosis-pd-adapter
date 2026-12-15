"""Create Fig. 1 to Fig. 5 of the manuscript from the result files in results/.

Run from the project folder or from the paper_figures folder:
    python paper_figures/make_paper_figures.py
Output: paper_figures/Fig1.png to Fig5.png (600 dpi).
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
OUT = HERE

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "legend.frameon": False, "savefig.dpi": 600,
})
BB = ["ViT-L/14", "ViT-B/16", "BioCLIP"]
COLOURS = {"ViT-L/14": "#1b6ca8", "ViT-B/16": "#c8553d", "BioCLIP": "#3a8d4b"}
MARKERS = {"ViT-L/14": "o", "ViT-B/16": "s", "BioCLIP": "^"}
WIDTH_2COL = 6.85   # 174 mm
WIDTH_1COL = 3.35   # 84 mm


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", name)


# ---------------------------------------------------------------- Fig. 1
def fig1_protocol():
    fig, ax = plt.subplots(figsize=(WIDTH_2COL, 2.7))
    ax.set_xlim(0, 100); ax.set_ylim(-0.5, 38.5); ax.axis("off")
    fs = 5.3
    src, tgt, op, gr, out = "#e1ecf7", "#e4f2e1", "#fdf3dc", "#efefef", "#f7e1dd"

    def box(x, y, w, h, t, fc, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9",
                                    fc=fc, ec="#4a4a4a", lw=0.7, zorder=2))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", linespacing=1.25, zorder=3)

    def arrow(p, q, ls="-", c="#333"):
        ax.annotate("", xy=q, xytext=p, zorder=1,
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=0.8, ls=ls,
                                    mutation_scale=7, shrinkA=0, shrinkB=0))

    def line(xs, ys):
        ax.plot(xs, ys, color="#333", lw=0.8, solid_capstyle="butt", zorder=1)

    # source domain, PlantVillage box centred on the three split boxes
    ys = {"train": 31.0, "val": 24.0, "test": 17.0}; bh = 5.2
    ax.text(0, 37.2, "Source domain (laboratory)", fontsize=6.6, fontweight="bold", color="#1b4f7a")
    box(0, 24 - 6.5, 12.5, 13, "PlantVillage\n38 classes\n54,305\nimages", src, True)
    line([12.5, 15], [24, 24]); line([15, 15], [17, 31])
    box(18, ys["train"] - bh / 2, 20, bh, "Train pool, 16 images\nper class and seed", src)
    box(18, ys["val"] - bh / 2, 20, bh, "Validation, 3,741 images\nused only for HPO check", gr)
    box(18, ys["test"] - bh / 2, 20, bh, "Test, 3,741 images\nused only for lab fidelity", gr)
    for k in ys:
        arrow((15, ys[k]), (18, ys[k]))
    box(43, 27, 17, 8, "PD-Adapter training\non frozen CLIP\nencoder, 5 seeds", op)
    arrow((38, 31), (43, 31)); arrow((38, 24), (43, 28.2), ls="--", c="#888")
    box(65, 27, 15, 8, "Frozen adapter\n(weights fixed)", op, True)
    arrow((60, 31), (65, 31))

    # domain boundary with its label placed on the line
    ysep = 12.3
    ax.plot([0, 100], [ysep, ysep], color="#9a9a9a", lw=0.6, ls=(0, (4, 3)), zorder=0)
    ax.text(30, ysep, " no field image crosses this line into training or tuning ", fontsize=fs,
            color="#9b1c1c", style="italic", ha="center", va="center",
            bbox=dict(fc="white", ec="none", pad=0.6), zorder=2)
    arrow((72.5, 27), (72.5, 9.2))
    ax.text(72.5, ysep + 4.6, "frozen adapter\nonly", fontsize=fs, color="#333", ha="center",
            va="center", linespacing=1.15, bbox=dict(fc="white", ec="none", pad=0.5), zorder=2)

    # target domain
    ax.text(0, 10.2, "Target domain (field)", fontsize=6.6, fontweight="bold", color="#2a6b35")
    box(0, 0, 12.5, 8.9, "Bean, Pumpkin,\nRoCoLe\n11 classes\n4,855 images", tgt, True)
    line([12.5, 15], [4.45, 4.45]); line([15, 15], [2.1, 6.8])
    box(18, 4.85, 20, 3.9, "Annotation set, 90 images\nIoU reference only", gr)
    box(18, 0, 20, 4.2, "Evaluation pool\n4,765 images", tgt, True)
    arrow((15, 6.8), (18, 6.8)); arrow((15, 2.1), (18, 2.1))
    box(43, 0, 17, 9.2, "Single-factor\ninterventions\nbackground, lighting,\nscale, F1 to F5, dose", op)
    arrow((38, 2.1), (43, 2.1))
    box(65, 0, 15, 9.2, "Paired episodes\nK-shot support and\ndisjoint queries\n12 cells x 100", tgt)
    arrow((60, 4.6), (65, 4.6))
    box(84, 0, 16, 9.2, "Paired contrasts\nt-test with Holm,\nimage bootstrap", out, True)
    arrow((80, 4.6), (84, 4.6))
    save(fig, "Fig1.png")


# ---------------------------------------------------------------- Fig. 2
def _runs(mask, minlen):
    r, s = [], None
    for i, v in enumerate(list(mask) + [False]):
        if v and s is None:
            s = i
        if not v and s is not None:
            if i - s >= minlen:
                r.append((s, i))
            s = None
    return r


def _crop_43(a, ar=4 / 3):
    h, w = a.shape[:2]
    if w / h > ar:
        nw = int(h * ar); x = (w - nw) // 2
        return a[:, x:x + nw]
    nh = int(w / ar); y = (h - nh) // 2
    return a[y:y + nh]


GREY_FILL = 124  # grey fill used for the SAM mask and the other grey variants


def _pv_fill(orig, masked, pv):
    """Recolour the grey fill of the SAM-masked panel with the PlantVillage background colour (check F2)."""
    grey = np.full(3, GREY_FILL, float)
    num = np.abs(masked - orig).sum(2)
    den = np.abs(grey - orig).sum(2) + 1e-6
    alpha = np.clip(num / den, 0, 1)
    flat = den < 15
    alpha[flat] = np.abs(masked - grey).sum(2)[flat] < 12
    return np.clip(masked + alpha[..., None] * (pv - grey), 0, 255).astype(np.uint8)


def fig2_variants():
    """Take the panels from results/1_main/figures/variant_examples.png, add the F2 panel and lay them out again."""
    src = np.array(Image.open(os.path.join(RESULTS, "1_main", "figures", "variant_examples.png")).convert("RGB"))
    pv = np.array(pd.read_json(os.path.join(RESULTS, "1_main", "plantvillage_background_colour.json"), typ="series").values, float)
    not_white = np.abs(src.astype(int) - 255).sum(2) > 30
    rows = _runs(not_white.mean(1) > 0.3, 60)
    panel = []
    for r0, r1 in rows:
        r0, r1 = max(0, r0 - 25), min(src.shape[0], r1 + 25)
        cols = _runs(not_white[r0:r1].mean(0) > 0.3, 60)
        row = []
        for c0, c1 in cols:
            m = not_white[r0:r1, c0:c1]
            yy = np.where(m.mean(1) > 0.3)[0]; xx = np.where(m.mean(0) > 0.3)[0]
            tile = src[r0 + yy[0]:r0 + yy[-1] + 1, c0 + xx[0]:c0 + xx[-1] + 1]
            row.append(np.array(Image.fromarray(_crop_43(tile)).resize((400, 300), Image.LANCZOS)).astype(float))
        row.insert(4, _pv_fill(row[0], row[1], pv))
        panel.append([t.astype(np.uint8) for t in row])
    titles = ["(a) Original", "(b) SAM mask", "(c) Random mask", "(d) Dilated mask\n(F1)",
              "(e) PlantVillage\nfill (F2)", "(f) Blurred\nbackground (F3)", "(g) Background\nonly (F4)",
              "(h) Crop to leaf\n(F5)"]
    row_names = ["Bean", "Pumpkin", "RoCoLe"]
    fig, axs = plt.subplots(len(panel), 8, figsize=(WIDTH_2COL, 2.33))
    for i in range(len(panel)):
        for j in range(8):
            a = axs[i, j]
            a.imshow(panel[i][j]); a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)
            if i == 0:
                a.set_title(titles[j], fontsize=5.8, linespacing=1.1, va="bottom")
            if j == 0:
                a.set_ylabel(row_names[i], fontsize=6.6)
    fig.subplots_adjust(wspace=0.04, hspace=0.06, left=0.03, right=1, top=0.86, bottom=0)
    save(fig, "Fig2.png")


# ---------------------------------------------------------------- Fig. 3
CONTRASTS = [
    ("H1 masker SAM vs kontrol acak", "H2: SAM mask $-$ random mask"),
    ("Masker SAM vs asli", "H1: SAM mask $-$ original"),
    ("F1 masker diperlebar vs masker SAM", "F1: dilated mask $-$ SAM mask"),
    ("F2 isian warna PlantVillage vs isian abu-abu", "F2: PlantVillage fill $-$ grey fill"),
    ("F3 latar kabur vs asli", "F3: blurred background $-$ original"),
    ("F4 latar saja vs peluang 1/N", "F4: background only $-$ chance"),
    ("F5 potong ke daun vs asli", "F5: crop to leaf $-$ original"),
    ("Cahaya CLAHE vs asli", "Lighting: CLAHE $-$ original"),
    ("Cahaya luminansi vs asli", "Lighting: luminance $-$ original"),
    ("Perkecil 70% vs asli", "Scale: shrink 70% $-$ original"),
    ("Potong tengah 70% vs asli", "Scale: centre crop 70% $-$ original"),
]


def fig3_contrasts():
    d = pd.read_csv(os.path.join(RESULTS, "1_main", "contrasts.csv"))
    d = d[d.metode == "pdadapter"]
    fig, ax = plt.subplots(figsize=(WIDTH_2COL, 2.65))
    n = len(CONTRASTS)
    for i, (key, label) in enumerate(CONTRASTS):
        y = n - 1 - i
        if i < 2:
            ax.axhspan(y - 0.45, y + 0.45, color="#f3f3f3", zorder=0)
        for j, b in enumerate(BB):
            r = d[(d.backbone == b) & (d.kontras == key)].iloc[0]
            yy = y + (1 - j) * 0.24
            ax.errorbar(r.selisih, yy, xerr=[[r.selisih - r.ci_lo], [r.ci_hi - r.selisih]],
                        fmt=MARKERS[b], color=COLOURS[b], ms=3.3, lw=0.8, capsize=1.4,
                        label=b if i == 0 else None, zorder=3)
    ax.axvline(0, color="#555", lw=0.6)
    ax.set_yticks(range(n)); ax.set_yticklabels([k[1] for k in CONTRASTS][::-1], fontsize=6.6)
    ax.set_xlabel("Top-1 accuracy difference (percentage points), 95% bootstrap CI", fontsize=6.8)
    ax.set_xlim(-12, 37); ax.grid(axis="x", color="#e3e3e3", lw=0.5); ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.legend(loc="lower right", fontsize=6.4, handletextpad=0.3)
    save(fig, "Fig3.png")


# ---------------------------------------------------------------- Fig. 4
def fig4_h2():
    h2 = pd.read_csv(os.path.join(RESULTS, "1_main", "h2_decision_rule_all_backbones.csv"))
    seg = pd.read_csv(os.path.join(RESULTS, "1_main", "h2_per_segmenter.csv"))
    iou = pd.read_csv(os.path.join(RESULTS, "4_iou_sensitivity", "annotation_iou_v2.csv"))
    iou_mean = iou.groupby("kandidat")["iou"].mean()
    ks, ns = [1, 5, 10, 16], [5, 8, 11]
    fig = plt.figure(figsize=(WIDTH_2COL, 2.25))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 0.12, 1.7], wspace=0.15,
                          left=0.06, right=0.99, bottom=0.2, top=0.86)
    for i, b in enumerate(BB):
        a = fig.add_subplot(gs[0, i])
        m = np.array([[h2[(h2.backbone == b) & (h2.K == k) & (h2.N == n)].selisih.iloc[0]
                       for n in ns] for k in ks])
        a.imshow(m, cmap="YlGn", vmin=6, vmax=16, aspect="auto")
        for r in range(4):
            for c in range(3):
                v = m[r, c]
                a.text(c, r, f"{v:.1f}", ha="center", va="center", fontsize=6.4,
                       color="white" if v > 12.5 else "#1a1a1a")
        a.set_xticks(range(3)); a.set_xticklabels([str(n) for n in ns], fontsize=6.2)
        a.set_yticks(range(4)); a.set_yticklabels([str(k) for k in ks] if i == 0 else [], fontsize=6.2)
        a.set_xlabel("N-way", fontsize=6.3)
        if i == 0:
            a.set_ylabel("K-shot", fontsize=6.3)
        a.set_title(b, fontsize=6.8)
        for s in a.spines.values():
            s.set_visible(False)
        a.tick_params(length=0)
    fig.text(0.06, 0.94, "(a)", fontsize=7.5, fontweight="bold")
    a = fig.add_subplot(gs[0, 4])
    order = [("hsv", "HSV"), ("hsv_dilate", "HSV-dil."), ("grabcut", "GrabCut"), ("sam", "SAM")]
    x = np.arange(len(order)); w = 0.25
    for j, b in enumerate(BB):
        g = seg[seg.backbone == b].groupby("segmenter")["selisih"]
        mean = np.array([g.mean()[s] for s, _ in order])
        lower = mean - np.array([g.min()[s] for s, _ in order])
        upper = np.array([g.max()[s] for s, _ in order]) - mean
        a.bar(x + (j - 1) * w, mean, w * 0.92, color=COLOURS[b], label=b, yerr=[lower, upper],
              error_kw=dict(lw=0.6, capsize=1.2, ecolor="#333"))
    a.axhline(2, color="#666", lw=0.6, ls="--", label="2-point threshold")
    a.set_xticks(x); a.set_xticklabels([f"{t}\n{iou_mean[s]:.2f}" for s, t in order], fontsize=6)
    a.set_xlabel("Segmenter and mean IoU", fontsize=6.3)
    a.set_ylabel("Mask $-$ random (points)", fontsize=6.3)
    a.tick_params(labelsize=6); a.set_ylim(-1.5, 19)
    a.legend(fontsize=5.6, loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.2)
    fig.text(0.64, 0.94, "(b)", fontsize=7.5, fontweight="bold")
    save(fig, "Fig4.png")


# ---------------------------------------------------------------- Fig. 5
def fig5_dose():
    d = pd.read_csv(os.path.join(RESULTS, "2_additional", "dose_control_summary.csv"))
    d = d[d.subset == "mask_valid"]
    fig, axs = plt.subplots(1, 3, figsize=(WIDTH_1COL, 1.75), sharey=True)
    for a, b in zip(axs, BB):
        r = d[d.backbone == b].sort_values("dosis_persen_latar")
        dose = r.dosis_persen_latar.values
        covered_bg, covered_free = r.akurasi_tutup_latar.values, r.akurasi_tutup_bebas.values
        a.fill_between(dose, covered_free, covered_bg, color=COLOURS[b], alpha=0.15, lw=0)
        a.plot(dose, covered_bg, "-", marker=MARKERS[b], color=COLOURS[b], ms=3, lw=1)
        a.plot(dose, covered_free, "--", marker=MARKERS[b], mfc="white", color=COLOURS[b], ms=3, lw=1)
        a.axhline(r.akurasi_asli.iloc[0], color="#888", lw=0.6, ls=":")
        a.set_title(b, fontsize=6.6); a.set_xticks(dose); a.tick_params(labelsize=5.8)
        a.set_xlim(18, 82)
    axs[0].set_ylabel("Top-1 accuracy (%)", fontsize=6.3)
    axs[1].set_xlabel("Occluded area (% of background pixels)", fontsize=6.3)
    h1 = plt.Line2D([], [], color="#444", ls="-", marker="o", ms=3, lw=1)
    h2 = plt.Line2D([], [], color="#444", ls="--", marker="o", mfc="white", ms=3, lw=1)
    h3 = plt.Line2D([], [], color="#888", ls=":", lw=0.8)
    fig.legend([h1, h2, h3], ["background covered", "free positions covered", "original"],
               loc="upper center", ncol=3, fontsize=5.6, bbox_to_anchor=(0.53, 1.06), handlelength=2)
    fig.subplots_adjust(wspace=0.12, top=0.8, bottom=0.22, left=0.13, right=0.99)
    save(fig, "Fig5.png")


if __name__ == "__main__":
    fig1_protocol()
    fig2_variants()
    fig3_contrasts()
    fig4_h2()
    fig5_dose()
