#!/usr/bin/env python3
"""
Generate 6 polished, publication-grade vector figures (.pdf + .png) for the
mSecVec INTERPRETABILITY showcase suite (zero text overlap / zero clipping).
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT = "/root/.zrk/r26secvec/mSecVec/INTERPRETABILITY"
RES_PATH = os.path.join(ROOT, "results", "interp_showcase.json")
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "axes.titlesize": 8.6,
    "axes.labelsize": 8.1,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.75,
    "grid.linewidth": 0.45,
    "grid.linestyle": "--",
    "grid.alpha": 0.45,
    "lines.linewidth": 1.65,
    "lines.markersize": 4.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

C_CRIMSON = "#C0392B"
C_BLUE    = "#1F618D"
C_TEAL    = "#148F77"
C_AMBER   = "#D68910"
C_PLUM    = "#7D3C98"
C_SLATE   = "#4A5568"


def style_ax(ax, grid_axis="y", spines_top_right=False):
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.45, alpha=0.45, color="#9AA5B1")
    ax.set_axisbelow(True)
    for k, sp in ax.spines.items():
        if not spines_top_right and k in ("top", "right"):
            sp.set_visible(False)
        else:
            sp.set_linewidth(0.75)
            sp.set_color("#2D3748")
    ax.tick_params(direction="out", length=3.0, width=0.65, color="#2D3748")


def save_fig(fig, name):
    p_pdf = os.path.join(FIG_DIR, f"{name}.pdf")
    p_png = os.path.join(FIG_DIR, f"{name}.png")
    fig.savefig(p_pdf)
    fig.savefig(p_png, dpi=240)
    plt.close(fig)
    print(f"  [Saved] {p_pdf}")


def draw_pill(ax, x, y, w, h, text, fc, ec, tc="#1A202C", fontsize=6.0, bold=False, mono=False, lw=0.85, alpha=1.0):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.010,rounding_size=0.020",
        facecolor=fc, edgecolor=ec, linewidth=lw, alpha=alpha, zorder=3
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2.0, y + h / 2.0, text,
        ha="center", va="center", color=tc,
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        family="monospace" if mono else "sans-serif",
        linespacing=1.22,
        zorder=4,
    )


def draw_curve(ax, p0, p1, color, lw=1.15, ls="-", rad=0.0, alpha=0.88):
    arr = FancyArrowPatch(
        p0, p1,
        arrowstyle="-|>,head_length=3.6,head_width=2.0",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, alpha=alpha, zorder=2
    )
    ax.add_patch(arr)


# ==============================================================================
# FIGURE I1: Bipolar Mechanistic Attribution Circuit + 40 Syntax Twins Tornado
# ==============================================================================
def make_fig_I1(data):
    m1 = data["module1_bipolar_circuit"]
    fig = plt.figure(figsize=(8.6, 5.85))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.26, 1.0], hspace=0.27, wspace=0.06)

    # ---- Panel (a): Excitatory Attack Circuit (Multi-Encoded SQLi) ----
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1); ax1.axis("off")
    ax1.add_patch(FancyBboxPatch((0.008, 0.015), 0.984, 0.965, boxstyle="round,pad=0.008,rounding_size=0.02",
                                 facecolor="#FDF7F6", edgecolor="#E6B0AA", linewidth=0.9, zorder=0))
    ax1.text(0.50, 0.945, "(a) Attack Circuit: Multi-Encoded SQLi (Case 1)",
             ha="center", va="center", fontsize=8.0, fontweight="bold", color="#7B241C", family="sans-serif")

    for sx, st in [(0.155, "1. Wire & Decode"), (0.520, "2. Concept Bottleneck"), (0.855, "3. Verdict")]:
        ax1.text(sx, 0.885, st, ha="center", va="center", fontsize=6.0, fontweight="bold", color="#566573", family="sans-serif")

    draw_pill(ax1, 0.025, 0.56, 0.265, 0.26,
              "GET /api/v2/items?id=1\n%2527%20/*!50000UNION*/\n%20SELECT%20user,pass\nFROM%20users%201=1--+",
              "#FFF5F5", C_CRIMSON, "#7B241C", fontsize=4.7, mono=True, lw=0.95)
    ax1.text(0.157, 0.525, "Raw bytes [20, 88)", ha="center", va="center", fontsize=5.4, color=C_CRIMSON, fontweight="bold", family="sans-serif")
    draw_curve(ax1, (0.157, 0.495), (0.157, 0.375), C_AMBER, lw=1.15)
    draw_pill(ax1, 0.025, 0.12, 0.265, 0.24,
              "2-Layer Decode Track\nchain: sql_union_from\n' UNION SELECT ...\nWHERE 1=1--+",
              "#FEF9E7", C_AMBER, "#7E5109", fontsize=4.9, mono=True, lw=0.85)

    c1_nodes = [
        (0.73, "multi_prim_confirm",   "1.00  (+2.62)", "#FADBD8", C_CRIMSON, "#7B241C", 1.95, "-"),
        (0.57, "sub_sqli_union_stack", "1.00  (+1.28)", "#FADBD8", C_CRIMSON, "#7B241C", 1.45, "-"),
        (0.41, "prim_sql_dml",         "1.00  (+1.25)", "#FADBD8", C_CRIMSON, "#7B241C", 1.35, "-"),
        (0.25, "comment_null_signal",  "1.00  (+0.68)", "#FDEBD0", C_AMBER,   "#7E5109", 1.00, "-"),
        (0.08, "suppress_source_code", "0.00  (silent)","#F2F4F4", "#AEB6BF", "#7F8C8D", 0.65, ":"),
    ]
    for ny, cname, cval, fc, ec, tc, lw, ls in c1_nodes:
        draw_pill(ax1, 0.355, ny, 0.330, 0.115, f"{cname}\n{cval}", fc, ec, tc, fontsize=5.2, bold=(lw > 1.25), lw=0.8)
        if ls == "-":
            draw_curve(ax1, (0.298, 0.26 if ny < 0.5 else 0.67), (0.348, ny + 0.058), ec, lw=lw*0.72, rad=0.05 if ny > 0.5 else -0.05)
            draw_curve(ax1, (0.692, ny + 0.058), (0.735, 0.60), ec, lw=lw*0.95, rad=0.07 if ny < 0.5 else -0.07)
        else:
            draw_curve(ax1, (0.692, ny + 0.058), (0.735, 0.54), "#BDC3C7", lw=0.65, ls=":")

    draw_pill(ax1, 0.742, 0.48, 0.232, 0.26,
              "ALERT: AtkSQLi\nCWE-89 | T1190\np = 1.000\nRank-1 Query",
              C_CRIMSON, "#7B241C", "white", fontsize=5.3, bold=True, lw=0.95)
    draw_pill(ax1, 0.742, 0.12, 0.232, 0.25,
              "Counterfactual\nProof:\nDel [20, 88)\nDrivers -> 0.00\nVerdict Flips!",
              "#E8F8F5", C_TEAL, "#0E6251", fontsize=5.1, bold=True, lw=0.85)
    draw_curve(ax1, (0.858, 0.382), (0.858, 0.472), C_TEAL, lw=1.05, ls="--")

    # ---- Panel (b): Inhibitory Exoneration Circuit (Hard-Benign SQL DDL Twin) ----
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 1); ax2.axis("off")
    ax2.add_patch(FancyBboxPatch((0.008, 0.015), 0.984, 0.965, boxstyle="round,pad=0.008,rounding_size=0.02",
                                 facecolor="#F4F9FD", edgecolor="#A9CCE3", linewidth=0.9, zorder=0))
    ax2.text(0.50, 0.945, "(b) Exoneration Circuit: Hard-Benign SQL DDL (Case 2)",
             ha="center", va="center", fontsize=8.0, fontweight="bold", color="#154360", family="sans-serif")
    for sx, st in [(0.155, "1. Benign Code"), (0.520, "2. Suppressor Gate"), (0.855, "3. Exoneration")]:
        ax2.text(sx, 0.885, st, ha="center", va="center", fontsize=6.0, fontweight="bold", color="#566573", family="sans-serif")

    draw_pill(ax2, 0.025, 0.50, 0.265, 0.32,
              "CREATE TABLE IF NOT\nEXISTS tenant_events\n(id BIGSERIAL,\n select_mode VARCHAR,\n created_at TIMESTZ);\nCREATE INDEX idx_org",
              "#FFFFFF", C_BLUE, "#1B4F72", fontsize=4.65, mono=True, lw=0.9)
    draw_pill(ax2, 0.025, 0.12, 0.265, 0.25,
              "Rule WAF Failure:\nCoraza CRS v4 (PL1)\nFALSE ALERT!\nRule 942350 (SQLi)\n(No Exoneration)",
              "#FDEDEC", C_CRIMSON, "#922B21", fontsize=5.0, bold=True, lw=0.85)

    c2_nodes = [
        (0.73, "suppress_source_code", "0.96  (+1.76 Benign)", "#D4E6F1", C_BLUE, "#154360", 1.95, "-"),
        (0.57, "suppress_minified_js", "0.89  (+1.40 Benign)", "#D4E6F1", C_BLUE, "#154360", 1.60, "-"),
        (0.41, "payload_len_log",      "0.71  (Balanced Doc)", "#D1F2EB", C_TEAL, "#0E6251", 1.15, "-"),
        (0.25, "shannon_entropy",      "0.63  (Normal Code)",  "#D1F2EB", C_TEAL, "#0E6251", 0.95, "-"),
        (0.08, "multi_prim_confirm",   "0.00  (Vetoed/Zero)",  "#F2F4F4", "#AEB6BF", "#7F8C8D", 0.65, ":"),
    ]
    for ny, cname, cval, fc, ec, tc, lw, ls in c2_nodes:
        draw_pill(ax2, 0.355, ny, 0.330, 0.115, f"{cname}\n{cval}", fc, ec, tc, fontsize=5.15, bold=(lw > 1.3), lw=0.8)
        if ls == "-":
            draw_curve(ax2, (0.298, 0.66), (0.348, ny + 0.058), ec, lw=lw*0.70, rad=0.05 if ny > 0.5 else -0.05)
            draw_curve(ax2, (0.692, ny + 0.058), (0.735, 0.59), ec, lw=lw*0.95, rad=0.07 if ny < 0.5 else -0.07)
        else:
            draw_curve(ax2, (0.692, ny + 0.058), (0.735, 0.53), "#BDC3C7", lw=0.65, ls=":")

    draw_pill(ax2, 0.742, 0.47, 0.232, 0.27,
              "ALLOW (Safe)\nBenignCodeJS\np_atk = 4.5e-7\nHTTP Risk\n0.00085",
              C_TEAL, "#0E6251", "white", fontsize=5.2, bold=True, lw=0.95)
    draw_pill(ax2, 0.742, 0.12, 0.232, 0.25,
              "White-Box Proof:\nProto Sim = 97.2%\n0 Attack Prims\nExplicit Benign\nSuppressor Veto",
              "#EBF5FB", C_BLUE, "#154360", fontsize=5.0, bold=True, lw=0.85)
    draw_curve(ax2, (0.858, 0.382), (0.858, 0.462), C_BLUE, lw=1.05, ls="--")

    # ---- Panel (c): 40 Syntax/Protocol Twins Contrastive Concept Tug-of-War ----
    ax3 = fig.add_subplot(gs[1, :])
    excit = m1["twins_40_excitatory"][:6]
    inhib = m1["twins_40_inhibitory"][:6]
    rows = list(reversed(inhib)) + list(reversed(excit))
    labels = [r["name"] for r in rows]
    deltas = [r["act_delta"] for r in rows]
    y_pos = np.arange(len(rows))
    colors = [C_BLUE if d < 0 else C_CRIMSON for d in deltas]

    ax3.barh(y_pos, deltas, height=0.66, color=colors, edgecolor="#1A202C", linewidth=0.55, alpha=0.90)
    ax3.axvline(0.0, color="#1A202C", linewidth=0.9)
    ax3.axhline(len(inhib) - 0.5, color="#7F8C8D", linewidth=0.75, linestyle="--", alpha=0.75)

    for yp, d, r in zip(y_pos, deltas, rows):
        if d >= 0:
            ax3.text(d + 0.010, yp, f"+{d:.2f}  (Atk {r['act_atk']:.2f} vs. Ben {r['act_ben']:.2f})",
                     ha="left", va="center", fontsize=6.4, color="#7B241C", fontweight="bold")
        else:
            ax3.text(d - 0.010, yp, f"{d:.2f}  (Ben {r['act_ben']:.2f} vs. Atk {r['act_atk']:.2f})",
                     ha="right", va="center", fontsize=6.4, color="#154360", fontweight="bold")

    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(labels, fontsize=7.0, family="monospace")
    ax3.set_xlim(-0.59, 0.61)
    ax3.set_xlabel(r"Mean White-Box Concept Activation Contrast $\Delta = \bar{c}_{\mathrm{Attack\ Twins}} - \bar{c}_{\mathrm{Benign\ Twins}}$ ($n = 40$ Paired Syntax Twins)", fontsize=7.9)
    ax3.set_title("(c) Corpus-Wide Bipolar Concept Tug-of-War Across 40 Paired Syntax/Protocol Twins (22 Active Injections vs. 18 Benign Twins)",
                  fontsize=8.2, fontweight="bold", pad=5)
    style_ax(ax3, grid_axis="x")

    # Place badges cleanly inside the two completely empty off-diagonal quadrants!
    ax3.text(-0.565, 8.8,
             "Upper Half (+): Attack & Breakout Concepts\nLower Half (-): Benign Exoneration Concepts",
             ha="left", va="center", fontsize=6.5, fontweight="bold", color=C_BLUE,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#EBF5FB", edgecolor=C_BLUE, lw=0.7))
    ax3.text(0.585, 2.3,
             "40-Twin Classification Accuracy:\nSecVec: 0.978 F1 (5.6% FPR)\nvs. Coraza 55.6% & TextCNN 61.1% FPR",
             ha="right", va="center", fontsize=6.5, fontweight="bold", color="#1A202C",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF9E7", edgecolor=C_AMBER, lw=0.75))

    save_fig(fig, "fig_I1_bipolar_circuit")


# ==============================================================================
# FIGURE I2: Global Concept-to-Threat Monosemanticity Matrix + Open-Set L5FO
# ==============================================================================
def make_fig_I2(data):
    m2 = data["module2_monosemanticity"]
    mat = np.array(m2["matrix"])
    row_labels = m2["row_labels"]
    col_labels = m2["col_labels"]
    col_groups = m2["col_groups"]
    metrics = m2["metrics"]

    fig = plt.figure(figsize=(8.6, 5.15))
    gs = gridspec.GridSpec(1, 2, width_ratios=[2.02, 1.08], wspace=0.34)

    ax1 = fig.add_subplot(gs[0, 0])
    n_r, n_c = mat.shape
    rgb = np.ones((n_r, n_c, 3), dtype=np.float64)

    for j, grp in enumerate(col_groups):
        for i in range(n_r):
            v = np.clip(mat[i, j], 0.0, 1.0)
            vg = v ** 0.78
            if grp == "attack":
                rgb[i, j] = plt.cm.Reds(0.04 + 0.86 * vg)[:3] if v > 0.015 else (0.994, 0.994, 0.996)
            elif grp == "shared":
                rgb[i, j] = plt.cm.YlOrBr(0.06 + 0.78 * vg)[:3] if v > 0.015 else (0.994, 0.994, 0.996)
            else:
                rgb[i, j] = plt.cm.Blues(0.04 + 0.86 * vg)[:3] if v > 0.015 else (0.994, 0.994, 0.996)

    ax1.imshow(rgb, aspect="auto", interpolation="nearest")
    ax1.set_xticks(np.arange(-0.5, n_c, 1), minor=True)
    ax1.set_yticks(np.arange(-0.5, n_r, 1), minor=True)
    ax1.grid(which="minor", color="#E2E8F0", linestyle="-", linewidth=0.38)
    ax1.tick_params(which="minor", bottom=False, left=False)

    ax1.axhline(13.5, color="#1A202C", linewidth=1.45)
    ax1.axvline(13.5, color="#1A202C", linewidth=1.25)
    ax1.axvline(15.5, color="#1A202C", linewidth=1.25)
    for sp in ax1.spines.values():
        sp.set_linewidth(0.85)
        sp.set_color("#1A202C")

    for i in range(n_r):
        for j in range(n_c):
            v = mat[i, j]
            if v >= 0.15:
                tc = "white" if v >= 0.54 else "#1A202C"
                is_diag = (i < 14 and i == j) or (i >= 14 and j == i + 2)
                ax1.text(j, i, f"{v:.2f}".lstrip("0") if v < 0.995 else "1.0",
                         ha="center", va="center", fontsize=5.5, color=tc,
                         fontweight="bold" if is_diag else "normal")

    ax1.set_xticks(np.arange(n_c))
    ax1.set_xticklabels(col_labels, rotation=46, ha="right", fontsize=6.5)
    ax1.set_yticks(np.arange(n_r))
    ax1.set_yticklabels(row_labels, fontsize=6.7)
    for idx_t, lbl in enumerate(ax1.get_yticklabels()):
        lbl.set_color("#7B241C" if idx_t < 14 else "#154360")
        if idx_t >= 14:
            lbl.set_fontweight("bold")

    spec_ratio = metrics["cwe_specificity_ratio"]
    sup_sel = metrics["benign_suppressor_selectivity"]
    ax1.text(6.4, -1.22, f"CWE Attack Primitives (14×14 Diag: {spec_ratio:.1f}×)",
             ha="center", va="center", fontsize=6.6, fontweight="bold", color=C_CRIMSON)
    ax1.text(14.5, -1.22, "Shared",
             ha="center", va="center", fontsize=5.8, fontweight="bold", color=C_AMBER)
    ax1.text(18.3, -1.22, f"Benign Suppressors\n({sup_sel:.0f}× Selectivity)",
             ha="center", va="center", fontsize=5.9, fontweight="bold", color=C_BLUE)

    ax1.set_xlabel("(a) Global White-Box Concept-to-Threat Monosemanticity (Wild-Holdout, n = 3,554)",
                   fontsize=8.0, fontweight="bold", labelpad=5)

    # ---- Panel (b): Open-Set L5FO Mechanistic Generalization (Canonical 128d PVec2x) ----
    ax2 = fig.add_subplot(gs[0, 1])
    l5_classes = [
        ("AtkSSTI", "SSTI\n(CWE-1336)"),
        ("AtkSSRF", "SSRF\n(CWE-918)"),
        ("AtkXXE", "XXE\n(CWE-611)"),
        ("AtkCodeWebShell", "WebShell\n(CWE-94)"),
        ("AtkDeserialization", "Deser.\n(CWE-502)"),
    ]
    buckets = m2["l5fo_buckets"]
    b_short = [
        "Multi-Prim & Prims",
        "Entropy & Scale",
        "Encoding & Breakout",
        "Suppressor Absence",
        "Grey/Opaque Sketch",
    ]
    b_cols = [C_CRIMSON, "#2E86C1", C_PLUM, C_TEAL, "#CBD5E0"]
    b_txt_cols = ["white", "white", "white", "white", "#2D3748"]

    y2 = np.arange(len(l5_classes))
    lefts = np.zeros(len(l5_classes))
    for b_full, b_lbl, col, tcol in zip(buckets, b_short, b_cols, b_txt_cols):
        vals = np.array([m2["l5fo_breakdown"][cls]["bucket_pct"][b_full] for cls, _ in l5_classes])
        ax2.barh(y2, vals, left=lefts, height=0.56, label=b_lbl, color=col,
                 edgecolor="white", linewidth=0.7, alpha=0.95)
        for idx_y, (lv, v) in enumerate(zip(lefts, vals)):
            if v >= 11.0:
                ax2.text(lv + v / 2.0, idx_y, f"{v:.0f}%", ha="center", va="center",
                         fontsize=6.1, color=tcol, fontweight="bold")
        lefts += vals

    # Visual divider highlighting >90% White-Box vs <10% Grey/Opaque share
    ax2.annotate("", xy=(0.5, -0.56), xytext=(92.2, -0.56),
                 arrowprops=dict(arrowstyle="<->", color="#1A202C", lw=0.8))
    ax2.text(46.5, -0.74, "90%–94% White-Box",
             ha="center", va="center", fontsize=6.4, fontweight="bold", color="#1A202C")

    for idx_y, (cls, _) in enumerate(l5_classes):
        rec = m2["l5fo_breakdown"][cls]["unseen_recall"] * 100.0
        ax2.text(103.5, idx_y, f"Rec\n{rec:.1f}%", ha="left", va="center",
                 fontsize=6.6, fontweight="bold", color="#0E6251")

    ov_tp = metrics["l5fo_overall_tp"]
    ov_cnt = metrics["l5fo_overall_count"]
    ov_rec = metrics["l5fo_overall_recall"] * 100.0
    ax2.set_yticks(y2)
    ax2.set_yticklabels([disp for _, disp in l5_classes], fontsize=6.9, fontweight="bold")
    ax2.set_ylim(len(l5_classes) - 0.45, -1.02)
    ax2.set_xlim(0, 130)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax2.set_xlabel("(b) Open-Set L5FO Exact TreeSHAP\n(5 Unseen CWE Families)", fontsize=8.0, fontweight="bold", labelpad=5)
    ax2.set_title(f"Open-Set L5FO (Zero Training Samples)\nOverall Recall: {ov_tp}/{ov_cnt} = {ov_rec:.1f}%",
                  fontsize=7.3, fontweight="bold", pad=6)
    style_ax(ax2, grid_axis="x")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.46, -0.21), ncol=2, frameon=True,
               edgecolor="#CBD5E0", fontsize=6.2, handlelength=1.05, columnspacing=0.7)

    save_fig(fig, "fig_I2_monosemantic_heatmap")


# ==============================================================================
# FIGURE I3: Authoritative 0%-Supervision Causal Shortcut Audit + Exact Shapley
# ==============================================================================
def make_fig_I3(data):
    m3 = data["module3_spurious_shortcut"]
    cd = m3["causal_decomposition"]
    case = m3["cve_case_exact_shapley"]
    d2_main = json.load(open("/root/.zrk/r26secvec/mSecVec/results/exp2_explainability.json"))
    wf = d2_main["part_b_longdoc_wild"]["wild_faithfulness"]

    fig = plt.figure(figsize=(8.6, 5.55))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.02, 1.02], width_ratios=[1.02, 1.15], hspace=0.58, wspace=0.34)

    # ---- Panel (a): Unified 0%-Supervision Causal Confidence Decomposition (ERASER) ----
    ax1 = fig.add_subplot(gs[0, 0])
    ds_list = ["FPAD", "FPAD-OOD", "CVE"]
    ds_disp = {"FPAD": "FPAD", "FPAD-OOD": "FPAD-OOD", "CVE": "CVE"}
    bar_labels, pay_v, sar_v = [], [], []
    for ds in ds_list:
        sv = cd[ds]["SecVec"]
        tc = cd[ds]["TextCNN"]
        bar_labels.extend([f"{ds_disp[ds]}\nSecVec", f"{ds_disp[ds]}\nTextCNN"])
        pay_v.extend([sv["causal_payload_pct"], tc["causal_payload_pct"]])
        sar_v.extend([sv["causal_sar_pct"], tc["causal_sar_pct"]])

    y_pos = np.array([0.0, 0.84, 2.15, 2.99, 4.30, 5.14])
    pay_v = np.array(pay_v)
    sar_v = np.array(sar_v)
    ax1.barh(y_pos, pay_v, height=0.66, color=C_CRIMSON, edgecolor="white", lw=0.65,
             label="Causal Payload Attribution")
    ax1.barh(y_pos, sar_v, left=pay_v, height=0.66, color="#95A5A6", edgecolor="white", lw=0.65,
             label="Spurious Non-Payload Context")

    for yp, pv, sv_r in zip(y_pos, pay_v, sar_v):
        if pv >= 18.0:
            ax1.text(pv / 2.0, yp, f"{pv:.1f}%", ha="center", va="center",
                     fontsize=6.2, color="white", fontweight="bold")
        if sv_r >= 22.0:
            ax1.text(pv + sv_r / 2.0, yp, f"{sv_r:.1f}%", ha="center", va="center",
                     fontsize=6.1, color="#1A202C", fontweight="bold")
        ax1.text(102.0, yp, f"SAR: {sv_r:.1f}%", ha="left", va="center", fontsize=6.2,
                 color=C_CRIMSON if sv_r > 20.0 else C_TEAL, fontweight="bold")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(bar_labels, fontsize=6.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 134)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax1.set_title("(a) Causal Confidence Decomposition (0% Loc. Labels)", fontsize=7.9, fontweight="bold", pad=22)
    style_ax(ax1, grid_axis="x")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.46, 1.01), ncol=2, frameon=True,
               edgecolor="#CBD5E0", fontsize=5.9, handlelength=1.0, columnspacing=0.6)

    # ---- Panel (b): Payload-Free Alert Persistence & Neutral-HTTP Baseline ----
    ax2 = fig.add_subplot(gs[0, 1])
    b_ds = ["Wild-GH", "FPAD", "FPAD-\nOOD", "CVE\n(0-Day)", "Neutral\nHTTP"]
    sv_res = [
        (1.0 - wf["SecVec_Released_128d"]["deletion_flip_rate"]) * 100.0,
        cd["FPAD"]["SecVec"]["alert_persist_pct"],
        cd["FPAD-OOD"]["SecVec"]["alert_persist_pct"],
        cd["CVE"]["SecVec"]["alert_persist_pct"],
        cd["CVE"]["SecVec"]["neutral_empty_alert_pct"],
    ]
    tc_res = [
        (1.0 - wf["TextCNN_700_IG"]["deletion_flip_rate"]) * 100.0,
        cd["FPAD"]["TextCNN"]["alert_persist_pct"],
        cd["FPAD-OOD"]["TextCNN"]["alert_persist_pct"],
        cd["CVE"]["TextCNN"]["alert_persist_pct"],
        cd["CVE"]["TextCNN"]["neutral_empty_alert_pct"],
    ]
    x2 = np.arange(len(b_ds))
    w2 = 0.32
    gap2 = 0.03
    ax2.axvspan(3.55, 4.45, color="#EBF5FB", alpha=0.72, zorder=0)
    ax2.bar(x2 - w2 / 2 - gap2 / 2, tc_res, width=w2, color=C_BLUE, edgecolor="#1A202C", lw=0.6, hatch="//", alpha=0.88,
            label="WebSpotter (TextCNN)")
    ax2.bar(x2 + w2 / 2 + gap2 / 2, sv_res, width=w2, color=C_CRIMSON, edgecolor="#1A202C", lw=0.6, alpha=0.93,
            label="SecVec (HTTPDetector)")
    for xi, v1, v2 in zip(x2, tc_res, sv_res):
        ax2.text(xi - w2 / 2 - gap2 / 2, v1 + 2.0, f"{v1:.1f}%", ha="center", va="bottom",
                 fontsize=5.8, fontweight="bold", color=C_BLUE)
        ax2.text(xi + w2 / 2 + gap2 / 2 + 0.04, v2 + 2.0, f"{v2:.1f}%", ha="center", va="bottom",
                 fontsize=5.8, fontweight="bold", color=C_CRIMSON)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(b_ds, fontsize=6.6)
    ax2.set_ylabel("Alert Rate w/o Payload (%)", fontsize=7.6)
    ax2.set_ylim(0, 118)
    ax2.set_title("(b) Payload-Free Alert Persistence & Neutral Baseline", fontsize=7.9, fontweight="bold", pad=22)
    style_ax(ax2, grid_axis="y")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True,
               edgecolor="#CBD5E0", fontsize=6.0, handlelength=1.1, columnspacing=0.7)

    # ---- Panel (c): Multi-CVE Exact 2^L Coalitional Shapley Strip (Zero-Value Fields Omitted) ----
    ax3 = fig.add_subplot(gs[1, :])
    cases = m3["cve_cases_exact_shapley"]
    n_cases = len(cases)

    # Each CVE displays ONLY non-zero components: Baseline Prior v(empty) and True Exploit MSU
    # (all benign MSUs have 0.0% exact Shapley contribution and are omitted for high information density)
    group_pitch = 2.45
    slot_gap = 0.92
    w3 = 0.34
    bar_gap = 0.03

    tc_labeled = False
    sv_labeled = False
    tick_xs, tick_lbls = [], []

    for ci, c in enumerate(cases):
        gx = ci * group_pitch
        x_prior = gx
        x_expl = gx + slot_gap
        mj = c["mal_idx"]

        tc_p = max(0.0, c["textcnn_v_empty"] * 100.0)
        sv_p = max(0.0, c["secvec_v_empty"] * 100.0)
        tc_e = max(0.0, c["textcnn_shapley_raw"][mj] * 100.0)
        sv_e = max(0.0, c["secvec_shapley_raw"][mj] * 100.0)

        # Subtle background bands for Prior (pale blue) vs Exploit (pale red)
        ax3.axvspan(x_prior - 0.43, x_prior + 0.43, color="#EBF5FB", alpha=0.80, zorder=0)
        ax3.axvspan(x_expl - 0.43, x_expl + 0.43, color="#FADBD8", alpha=0.58, zorder=0)
        if ci > 0:
            ax3.axvline(gx - (group_pitch - slot_gap) / 2.0, color="#CBD5E0", linestyle="--", lw=0.85, zorder=1)

        # Plot bars for Prior and Exploit
        for sx, vt, vs in ((x_prior, tc_p, sv_p), (x_expl, tc_e, sv_e)):
            ax3.bar(sx - w3 / 2 - bar_gap / 2, vt, width=w3, color=C_BLUE, edgecolor="#1A202C",
                    lw=0.6, hatch="//", alpha=0.88,
                    label="WebSpotter (TextCNN)" if not tc_labeled else None)
            ax3.bar(sx + w3 / 2 + bar_gap / 2, vs, width=w3, color=C_CRIMSON, edgecolor="#1A202C",
                    lw=0.6, alpha=0.94,
                    label="SecVec (HTTPDetector)" if not sv_labeled else None)
            tc_labeled = True
            sv_labeled = True
            ax3.text(sx - w3 / 2 - bar_gap / 2, vt + 2.0, f"{vt:.1f}%", ha="center", va="bottom",
                     fontsize=5.8, color=C_BLUE, fontweight="bold")
            ax3.text(sx + w3 / 2 + bar_gap / 2 + 0.03, vs + 2.0, f"{vs:.1f}%", ha="center", va="bottom",
                     fontsize=5.8, color=C_CRIMSON, fontweight="bold")

        tick_xs.extend([x_prior, x_expl])
        tick_lbls.extend(["$v(\\emptyset)$", "Exploit"])

        # Compact 2-line CVE header directly below each pair (zero clutter!)
        mid_x = (x_prior + x_expl) / 2.0
        n_omitted = c["num_benign_zero"]
        ax3.text(mid_x, -20.5, f"{c['display_title']} ({c['display_loc']})",
                 ha="center", va="top", fontsize=6.4, fontweight="bold", color="#1A202C", clip_on=False)
        ax3.text(mid_x, -30.5, f"{c['display_payload']}",
                 ha="center", va="top", fontsize=5.6, family="monospace", color="#7B241C", clip_on=False)

    ax3.set_xticks(tick_xs)
    ax3.set_xticklabels(tick_lbls, fontsize=6.1, fontweight="bold")
    for k_t, t_obj in enumerate(ax3.get_xticklabels()):
        t_obj.set_color(C_BLUE if k_t % 2 == 0 else C_CRIMSON)

    ax3.set_xlim(-0.62, (n_cases - 1) * group_pitch + slot_gap + 0.62)
    ax3.set_ylabel("Exact Shapley Contribution\nto $P_{\\mathrm{atk}}$ (%)", fontsize=7.6)
    ax3.set_ylim(0, 118)
    ax3.set_title("(c) Exact $2^L$ Coalitional Shapley Across Five Zero-Day CVE Families & Carriers (All 0.0% Benign MSUs Omitted)",
                  fontsize=7.8, fontweight="bold", pad=22)
    style_ax(ax3, grid_axis="y")
    ax3.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, frameon=True,
               edgecolor="#CBD5E0", facecolor="white", framealpha=0.95, fontsize=6.2, columnspacing=1.2)

    save_fig(fig, "fig_I3_spurious_shortcut")


# ==============================================================================
# FIGURE I4: Adversarial Explanation Stability under 7 Obfuscations
# ==============================================================================
def make_fig_I4(data):
    m4 = data["module4_obfuscation_stability"]
    t_keys = m4["transforms"]
    t_disp = ["2x URL", "3x URL", "B64-JSON", "JSON-Uni", "Syn-Split", "UTF-16", "SOAP-CD"]
    sv = m4["secvec"]
    ig = m4["textcnn_ig"]

    fig = plt.figure(figsize=(8.2, 3.85))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.28)

    ax1 = fig.add_subplot(gs[0, 0])
    x = np.arange(len(t_keys))
    w = 0.27
    sv_cos = [sv[k]["cos_detected"] * 100.0 for k in t_keys]
    sv_jac = [sv[k]["top3_jaccard_detected"] * 100.0 for k in t_keys]
    ig_jac = [ig[k]["top3_token_jaccard"] * 100.0 for k in t_keys]

    ax1.bar(x - w, sv_cos, width=w, color=C_CRIMSON, edgecolor="#1A202C", lw=0.55, label="SecVec Threat Concept Cosine")
    ax1.bar(x,     sv_jac, width=w, color=C_AMBER,   edgecolor="#1A202C", lw=0.55, hatch="..", alpha=0.92, label="SecVec Top-3 Concept Jaccard")
    ax1.bar(x + w, ig_jac, width=w, color=C_BLUE,    edgecolor="#1A202C", lw=0.55, hatch="//", alpha=0.88, label="TextCNN-IG Top-3 Token Jaccard")

    for xi, c, j2 in zip(x, sv_cos, ig_jac):
        ax1.text(xi - w, c + 1.8, f"{c:.0f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C_CRIMSON)
        ax1.text(xi + w, j2 + 1.8, f"{j2:.0f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C_BLUE)

    ax1.set_xticks(x)
    ax1.set_xticklabels(t_disp, rotation=24, ha="right", fontsize=7.0)
    ax1.set_ylabel("Explanation Stability vs. Original (%)")
    ax1.set_ylim(0, 114)
    ax1.set_title("(a) Explanation Invariance Under Obfuscation", fontsize=8.0, fontweight="bold", pad=6)
    style_ax(ax1, grid_axis="y")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.09), ncol=2, frameon=True, edgecolor="#CBD5E0", fontsize=6.0)

    ax2 = fig.add_subplot(gs[0, 1])
    diag_cols = [
        ("Threat Retain", None),
        ("URL Dens", "url_encode_density"),
        ("Nested Depth", "nested_encode_depth"),
        ("Decode Layers", "decode_layers_norm"),
        ("Base64/JWT", "b64_jwt_like"),
        ("Escape Dens", "escape_density"),
        ("Packer/Obf", "evasion_packer_obfusc"),
        ("Unicode Split", "evasion_unicode_split"),
        ("XML/Struct", "structured_like"),
    ]
    mat = np.zeros((len(t_keys), len(diag_cols)))
    for i, tk in enumerate(t_keys):
        mat[i, 0] = sv[tk]["cos_detected"]
        dm = sv[tk]["evasion_diag_mean"]
        for j, (_, key) in enumerate(diag_cols[1:], start=1):
            mat[i, j] = dm.get(key, 0.0)

    rgb = np.ones((mat.shape[0], mat.shape[1], 3))
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = np.clip(mat[i, j], 0.0, 1.0)
            if j == 0:
                rgb[i, j] = plt.cm.Greens(0.15 + 0.72 * v)[:3]
            else:
                rgb[i, j] = plt.cm.Oranges(0.05 + 0.82 * (v ** 0.8))[:3] if v > 0.02 else (0.985, 0.985, 0.99)

    ax2.imshow(rgb, aspect="auto", interpolation="nearest")
    ax2.axvline(0.5, color="#1A202C", linewidth=1.35)
    ax2.set_xticks(np.arange(-0.5, len(diag_cols), 1), minor=True)
    ax2.set_yticks(np.arange(-0.5, len(t_keys), 1), minor=True)
    ax2.grid(which="minor", color="#E2E8F0", linewidth=0.4)
    ax2.tick_params(which="minor", bottom=False, left=False)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if j == 0:
                ax2.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.0, fontweight="bold",
                         color="white" if v >= 0.75 else "#1A202C")
            elif v >= 0.10:
                ax2.text(j, i, f"{v:.2f}".lstrip("0") if v < 0.995 else "1.0", ha="center", va="center",
                         fontsize=5.8, fontweight="bold" if v >= 0.45 else "normal",
                         color="white" if v >= 0.55 else "#1A202C")

    ax2.set_xticks(np.arange(len(diag_cols)))
    ax2.set_xticklabels([c[0] for c in diag_cols], rotation=34, ha="right", fontsize=6.5)
    ax2.set_yticks(np.arange(len(t_keys)))
    ax2.set_yticklabels(t_disp, fontsize=6.9, fontweight="bold")
    ax2.set_title("(b) Dual-Channel: Invariant Threat + Evasion Forensics", fontsize=8.0, fontweight="bold", pad=6)

    save_fig(fig, "fig_I4_obfuscation_stability")


# ==============================================================================
# FIGURE I5: Formal Minimal Sufficient Certificates (AXP) & Zero-Retraining TTI
# ==============================================================================
def make_fig_I5(data):
    m5 = data["module5_formal_axp_tti"]
    ks = [1, 2, 3, 4, 5, 8]
    sv_suff = [m5["secvec_suff_curve"][str(k)] * 100.0 for k in ks]
    sv_del  = [m5["secvec_delflip_curve"][str(k)] * 100.0 for k in ks]
    ig_cve  = [m5["ig_cve_delflip"][str(k)] * 100.0 for k in ks]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.85))
    fig.subplots_adjust(wspace=0.31)

    ax1.plot(ks, sv_suff, "-o",  color=C_CRIMSON, label="SecVec AXP Sufficiency (200 Benign BGs)")
    ax1.plot(ks, sv_del,  "--s", color=C_AMBER,   label="SecVec Deletion Flip (Comprehensiveness)")
    ax1.plot(ks, ig_cve,  ":^",  color=C_BLUE,    label="TextCNN-IG Deletion Flip (Zero-Day CVE)")

    ax1.axhline(95.0, color=C_TEAL, linestyle=":", linewidth=0.95, alpha=0.85)
    ax1.text(0.85, 96.8, "95% Cert.", ha="left", va="bottom", fontsize=6.0, color=C_TEAL, fontweight="bold")

    ax1.annotate("k=2: 94.5%", xy=(2, sv_suff[1]), xytext=(3.65, 72.0),
                 fontsize=6.3, fontweight="bold", color=C_CRIMSON,
                 arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=0.85))
    ax1.annotate("k=3: 98.0%", xy=(3, sv_suff[2]), xytext=(3.65, 105.5),
                 fontsize=6.3, fontweight="bold", color=C_CRIMSON,
                 arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=0.85))
    ax1.text(4.8, 5.2, "TextCNN-IG flat at 1.0% even at k=8 MSUs", fontsize=6.0, color=C_BLUE, fontweight="bold", ha="center")

    cert_txt = (
        "Formal AXP Certificate (200/200 Certified):\n"
        "Median |E_AXP| = 2 concepts (82% need <= 2)\n"
        "Rule: multi_prim_confirm >= 0.47 AND\n"
        "      payload_len_log >= 0.41 => ALERT"
    )
    ax1.text(0.98, 0.16, cert_txt, transform=ax1.transAxes, ha="right", va="bottom",
             fontsize=5.55, family="monospace", color="#1A202C",
             bbox=dict(boxstyle="round,pad=0.33", facecolor="#F4FBF8", edgecolor=C_TEAL, lw=0.8, alpha=0.96))

    ax1.set_xticks(ks)
    ax1.set_xlim(0.7, 8.4)
    ax1.set_ylim(-4, 113)
    ax1.set_xlabel("Explanation Size k (Concepts / MSUs)")
    ax1.set_ylabel("Formal Faithfulness / Sufficiency (%)")
    ax1.set_title("(a) Formal AXP Conciseness vs. Faithfulness", fontsize=8.0, fontweight="bold", pad=6)
    style_ax(ax1, grid_axis="y")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.10), ncol=1, frameon=True, edgecolor="#CBD5E0", fontsize=6.1)

    tti_ks = m5["tti"]["ks"]
    hw = m5["tti"]["hard_wrappers"]
    wb_g = [v * 100.0 for v in hw["wb_guided"]]
    wb_r = [v * 100.0 for v in hw["wb_random"]]
    op_g = [v * 100.0 for v in hw["opaque_guided"]]

    ax2.plot(tti_ks, wb_g, "-o",  color=C_CRIMSON, label="White-Box Concept Intervention (SecVec)")
    ax2.plot(tti_ks, wb_r, "--d", color=C_SLATE,   label="Random White-Box Control")
    ax2.plot(tti_ks, op_g, ":x",  color=C_PLUM,    label="Opaque Sketch Intervention (Non-Actionable)")
    ax2.fill_between(tti_ks, op_g, wb_g, color=C_CRIMSON, alpha=0.08)

    ax2.annotate("+7.7 pp (99.3%)\nZero Retraining!", xy=(8, wb_g[6]), xytext=(4.2, 99.8),
                 fontsize=6.3, fontweight="bold", color=C_CRIMSON,
                 arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=0.85))
    ax2.annotate("-2.4 pp Drift\n(No Causal Handle)", xy=(5, op_g[5]), xytext=(5.8, 87.1),
                 fontsize=6.1, fontweight="bold", color=C_PLUM,
                 arrowprops=dict(arrowstyle="->", color=C_PLUM, lw=0.85))

    ax2.set_xticks(tti_ks)
    ax2.set_xlim(-0.4, 12.6)
    ax2.set_ylim(86.2, 102.4)
    ax2.set_xlabel("Intervened Concepts k at Test Time (Frozen Model)")
    ax2.set_ylabel("Hard-Wrapper Obfuscation Recall (%)")
    ax2.set_title("(b) Zero-Retraining Concept Intervention (TTI)", fontsize=8.0, fontweight="bold", pad=6)
    style_ax(ax2, grid_axis="y")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.10), ncol=1, frameon=True, edgecolor="#CBD5E0", fontsize=6.1)

    save_fig(fig, "fig_I5_formal_axp_tti")


# ==============================================================================
# FIGURE I6: Epistemic Uncertainty & Selective Abstention Frontier
# ==============================================================================
def make_fig_I6(data):
    m6 = data["module6_uncertainty_abstention"]
    bins = np.array(m6["proto_bins"])
    centers = 0.5 * (bins[:-1] + bins[1:])
    pd = m6["proto_distributions"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.85))
    fig.subplots_adjust(wspace=0.33)

    curves = [
        ("wild_benign",     "Wild-Holdout Benign (mean 0.979)",     C_TEAL,    "-",  0.18),
        ("ext_ood_correct", "External-OOD Correct (mean 0.970)",    C_BLUE,    "--", 0.14),
        ("ext_ood_error",   "External-OOD Errors (mean 0.914)",     C_CRIMSON, "-",  0.22),
    ]
    for key, lbl, col, ls, alp in curves:
        dens = gaussian_filter1d(np.array(pd[key]["density"]), sigma=1.1)
        ax1.plot(centers, dens, linestyle=ls, color=col, linewidth=1.7, label=lbl)
        ax1.fill_between(centers, 0, dens, color=col, alpha=alp)

    ax1.axvline(0.92, color=C_AMBER, linestyle=":", linewidth=1.15)
    ax1.text(0.912, 14.5, "OOD / Review\nUncertainty Zone", ha="right", va="center",
             fontsize=6.2, fontweight="bold", color="#9A6700")
    ax1.annotate("Heavy OOD Error Tail\n(p10 = 0.749 vs. 0.964)", xy=(0.79, 1.15), xytext=(0.57, 6.4),
                 fontsize=6.1, fontweight="bold", color=C_CRIMSON,
                 arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=0.9))

    auroc_ps = m6["ext_ood_error_auroc_protosim"]
    auroc_cb = m6["ext_ood_error_auroc_combined"]
    rc_ext = m6["ext_ood_risk_coverage"]
    box_txt = (
        f"Ext-OOD Error AUROC: {auroc_cb:.3f}\n"
        f"  (ProtoSim alone: {auroc_ps:.3f})\n"
        f"Epistemic REVIEW @ 20%:\n"
        f"  Error: {rc_ext[0]['err_pct']:.1f}% -> {rc_ext[-1]['err_pct']:.1f}% (-49%)\n"
        f"  FPR:   {rc_ext[0]['fpr_pct']:.2f}% -> {rc_ext[-1]['fpr_pct']:.2f}% (4.3x)"
    )
    ax1.text(0.03, 0.96, box_txt, transform=ax1.transAxes, ha="left", va="top",
             fontsize=5.8, family="monospace", color="#1A202C",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF9E7", edgecolor=C_AMBER, lw=0.8))

    ax1.set_xlim(0.55, 1.005)
    ax1.set_ylim(0, None)
    ax1.set_xlabel("Prototype Cosine Similarity (proto_similarity)")
    ax1.set_ylabel("Probability Density")
    ax1.set_title("(a) Prototype-Similarity OOD Density", fontsize=8.0, fontweight="bold", pad=6)
    style_ax(ax1, grid_axis="y")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.10), ncol=1, frameon=True, edgecolor="#CBD5E0", fontsize=6.1)

    rc_sv = m6["risk_coverage_secvec"]
    rc_nv = m6["risk_coverage_naive"]
    ab_sv = [r["abstain_pct"] for r in rc_sv]
    err_sv = [r["err_pct"] for r in rc_sv]
    fpr_sv = [r["fpr_pct"] for r in rc_sv]
    fblk_sv = [r["false_block_pct"] for r in rc_sv]
    ab_nv = [r["abstain_pct"] for r in rc_nv]
    err_nv = [r["err_pct"] for r in rc_nv]

    ax2.plot(ab_sv, err_sv, "-o",  color=C_CRIMSON, label="SecVec Coverage+Uncert. (Err %)")
    ax2.plot(ab_nv, err_nv, "--^", color=C_BLUE,    label="Naive Score-Margin Gate (Err %)")
    ax2.plot(ab_sv, fpr_sv, "-s",  color=C_AMBER,   linewidth=1.35, markersize=4.0, label="SecVec Alert FPR (%)")
    ax2.plot(ab_sv, fblk_sv, "-d", color=C_TEAL,    linewidth=1.5,  markersize=4.2, label="SecVec False Block (0.0000%)")

    ax2.axvline(0.175, color="#7B241C", linestyle=":", linewidth=1.0)
    ax2.annotate("Native REVIEW (0.17%, 304 reqs)\nImmediate Error & FPR Drop!", xy=(0.175, 0.1411), xytext=(0.95, 0.114),
                 fontsize=6.0, fontweight="bold", color="#7B241C",
                 arrowprops=dict(arrowstyle="->", color="#7B241C", lw=0.85))

    tr = m6["truncation_audit_1000"]
    tr_txt = (
        "Layer-3 Truncated-Capture Stress Audit:\n"
        "  Complete (n=1,000): 509 ALLOW / 300 OBS / 191 BLK\n"
        f"  Truncated (n=1,000): {tr['truncated_actions'].get('REVIEW',0)}/1,000 -> REVIEW (100%)\n"
        "  Blind False-Blocks: 0 / 1,000 (0.00%)"
    )
    ax2.text(0.97, 0.19, tr_txt, transform=ax2.transAxes, ha="right", va="bottom",
             fontsize=5.55, family="monospace", color="#0E6251",
             bbox=dict(boxstyle="round,pad=0.33", facecolor="#E8F8F5", edgecolor=C_TEAL, lw=0.8))

    ax2.set_xlim(-0.1, 5.2)
    ax2.set_ylim(-0.012, 0.165)
    ax2.set_xlabel("Abstention Routed to REVIEW (% of 173,924 Reqs)")
    ax2.set_ylabel("Residual Error / FPR / False-Block (%)")
    ax2.set_title("(b) 173k Shadow Selective Abstention Frontier", fontsize=8.0, fontweight="bold", pad=6)
    style_ax(ax2, grid_axis="y")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.10), ncol=2, frameon=True, edgecolor="#CBD5E0", fontsize=5.8, columnspacing=0.6)

    save_fig(fig, "fig_I6_uncertainty_abstention")


def main():
    data = json.load(open(RES_PATH))
    print("Regenerating 6 polished Interpretability Showcase figures...")
    make_fig_I1(data)
    make_fig_I2(data)
    make_fig_I3(data)
    make_fig_I4(data)
    make_fig_I5(data)
    make_fig_I6(data)
    print("All 6 polished figures generated cleanly!")


if __name__ == "__main__":
    main()
