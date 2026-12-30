#!/usr/bin/env python3
"""
Generate publication-grade vector PDF/PNG figures for the mSecVec evaluation report.

Clean sequential numbering matching tex/main.tex (9 figures total, zero redundancy):
  Fig. 1 (Sec. III-A): Full-Corpus Native SecVec Interpretability Audit (45,966 Alerts, 0% MSU Labels)
  Fig. 2 (Sec. III-B): Global White-Box Monosemanticity & Open-Set L5FO TreeSHAP (INTERPRETABILITY I2)
  Fig. 3 (Sec. III-C): Post-Perturbation Core-Attribution Breakdown Under Deletion & Insertion (Replaces old Fig. 3 & Fig. 4)
  Fig. 4 (Sec. IV-A) : Hard-Negative Genre FPR & Multi-Class / External-OOD / Open-Set L5FO F1
  Fig. 5 (Sec. V-A)  : Detection-Level Label Poisoning Robustness (Raw F1 & Causal Attribution Verification)
  Fig. 6 (Sec. V-B)  : Causally Verified 7-Transform Obfuscation Evasion & Paired Benign-Wrapper / Syntax Twins
  Fig. 7 (Sec. VI)   : Payload White-Box Feature Groups (+ Null-Boundary Integrity) & Multi-Field HTTP Context Ablation
  Fig. 8 (Appendix A): Native Emitted Wire-Span Compactness & HTTP Carrier Breakdown (44,299 HTTP Alerts)
  Fig. 9 (Appendix B): Pure-CPU Single-Thread Latency & Multi-Core Scaling
"""
import glob
import json
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = "/root/.zrk/r26secvec"
RES_DIR = os.path.join(ROOT, "mSecVec", "results")
FIG_DIR = os.path.join(ROOT, "mSecVec", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "axes.titlesize": 8.6,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.0,
    "axes.linewidth": 0.75,
    "grid.linewidth": 0.5,
    "grid.linestyle": "--",
    "grid.alpha": 0.45,
    "lines.linewidth": 1.5,
    "lines.markersize": 4.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

C_RED = "#D62728"      # SecVec (primary)
C_ORANGE = "#E67E22"   # Secondary highlight
C_BLUE = "#1F77B4"     # TextCNN / WebSpotter / Secondary series
C_GREEN = "#2CA02C"    # Auxiliary / L5FO
C_EMERALD = "#1B7F5C"  # Genuine payload/innocence attribution
C_TEAL = "#148F77"     # Genuine kept-payload attribution
C_AMBER = "#F5B041"    # Spurious route-whitelist benign flip
C_CRIMSON = "#C0392B"  # Spurious context/mask artifact
C_PURPLE = "#7F3C8D"   # TF-IDF + LR
C_GRAY = "#5C6670"     # Coraza CRS v4
C_CYAN = "#17A2B8"     # FastText / Bi-LSTM


def style_ax(ax, grid_axis="y"):
    ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.5, alpha=0.45, color="#999999")
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_linewidth(0.75)
        sp.set_color("#222222")
    ax.tick_params(direction="in", length=3.0, width=0.65, top=False, right=False)


def save_fig(fig, name):
    out_pdf = os.path.join(FIG_DIR, f"{name}.pdf")
    out_png = os.path.join(FIG_DIR, f"{name}.png")
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"  [Saved] {out_pdf}")


def _load_interp_module():
    interp_scripts = os.path.join(ROOT, "mSecVec", "INTERPRETABILITY", "scripts")
    if interp_scripts not in sys.path:
        sys.path.insert(0, interp_scripts)
    import generate_interp_figures as g_interp
    return g_interp


def make_fig1_native_explainability_corpus():
    """Fig. 1 (Sec III-A): Full-Corpus Native Interpretability Audit Across All 5 Benchmarks (45,966 Alerts)."""
    audit = json.load(open(os.path.join(RES_DIR, "native_explainability_audit.json")))
    cmap = {c["name"]: c for c in audit["corpora"]}
    agg = audit["aggregate_all"]

    fig, ax1 = plt.subplots(figsize=(3.75, 2.65))
    order = ["Wild-GitHub", "CVE (Zero-Day)", "FPAD", "FPAD-OOD", "WCP 20k"]
    disp = [
        f"Wild-GH\n({cmap['Wild-GitHub']['native_alerts']/1000:.1f}k)",
        f"CVE 0-Day\n({cmap['CVE (Zero-Day)']['native_alerts']/1000:.1f}k)",
        f"FPAD\n({cmap['FPAD']['native_alerts']/1000:.1f}k)",
        f"FPAD-OOD\n({cmap['FPAD-OOD']['native_alerts']/1000:.1f}k)",
        f"WCP 20k\n({cmap['WCP 20k']['native_alerts']/1000:.1f}k)",
        f"All 5\n({agg['native_alerts']/1000:.1f}k)",
    ]
    rows = [cmap[k] for k in order] + [agg]
    x = np.arange(len(rows))
    w = 0.20

    s_span = [r["span_emitted_rate"] * 100.0 for r in rows]
    s_wb3 = [r["wb_top3_share_mean"] * 100.0 for r in rows]
    s_cfdrv = [r["cf_driver_verified_rate"] * 100.0 for r in rows]
    s_flip = [r["cf_verdict_flip_rate"] * 100.0 for r in rows]

    ax1.axvspan(4.52, 5.48, color="#F4F6F7", zorder=0)
    ax1.axvline(4.52, color="#BDC3C7", linestyle="--", linewidth=0.8, zorder=1)

    specs = [
        ("Direct Byte Span (Where)", s_span, C_RED, ""),
        ("White-Box Top-3 Drivers (Why)", s_wb3, C_TEAL, ".."),
        ("Counterfactual Driver Drop", s_cfdrv, C_ORANGE, "//"),
        ("Wire-Span Mask Verdict Flip", s_flip, C_BLUE, "\\\\"),
    ]
    agg_label_pos = [(102.0, -0.05), (111.5, -0.02), (86.5, 0.00), (102.0, 0.06)]
    for i, (lbl, vals, col, hatch) in enumerate(specs):
        off = (i - 1.5) * w
        ax1.bar(x + off, vals, width=w, label=lbl, color=col, edgecolor="#222222", linewidth=0.45, hatch=hatch, alpha=0.93)
        yy, dx = agg_label_pos[i]
        ax1.text(x[-1] + off + dx, yy, f"{vals[-1]:.1f}", ha="center", va="bottom",
                 fontsize=5.6, fontweight="bold", color=col, zorder=8,
                 bbox=dict(facecolor="white", edgecolor="none", pad=0.30, alpha=0.94))

    ax1.set_xticks(x)
    ax1.set_xticklabels(disp, fontsize=6.1)
    ax1.set_ylabel("Share of Native Alerts (%)", fontsize=7.8)
    ax1.set_ylim(0, 121)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_xlabel("Evaluation Benchmark (Native Alert Count)", fontsize=7.6, labelpad=4)
    style_ax(ax1, "y")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=2, frameon=True,
               edgecolor="#888888", fontsize=6.1, handlelength=1.1, columnspacing=0.6)

    save_fig(fig, "fig1_native_explainability_corpus")


def make_fig2_monosemantic_l5fo():
    """Fig. 2 (Sec III-B): Global White-Box Monosemanticity Matrix & Open-Set L5FO TreeSHAP."""
    src_pdf = os.path.join(ROOT, "mSecVec", "INTERPRETABILITY", "figures", "fig_I2_monosemantic_heatmap.pdf")
    if not os.path.exists(src_pdf):
        g_interp = _load_interp_module()
        data = json.load(open(g_interp.RES_PATH))
        g_interp.make_fig_I2(data)
    for ext in ("pdf", "png"):
        src = os.path.join(ROOT, "mSecVec", "INTERPRETABILITY", "figures", f"fig_I2_monosemantic_heatmap.{ext}")
        dst = os.path.join(FIG_DIR, f"fig2_monosemantic_l5fo.{ext}")
        shutil.copy2(src, dst)
    print(f"  [Saved] {os.path.join(FIG_DIR, 'fig2_monosemantic_l5fo.pdf')}")


def make_fig3_faithfulness_attribution():
    """Fig. 3 (Sec III-C): Post-Perturbation Core-Attribution Breakdown Under Deletion & Insertion."""
    fa = json.load(open(os.path.join(RES_DIR, "faithfulness_attribution_audit.json")))
    ds_keys = ["Wild-GitHub", "FPAD", "FPAD-OOD", "CVE"]
    ds_lbls = ["Wild-GH", "FPAD", "FPAD-OOD", "CVE 0-Day"]

    def extract(method, ds):
        r = fa[method][ds]
        ev = float(r["evaluated"])
        src = r["space_baseline"] if (method == "WebSpotter" and ds != "Wild-GitHub") else r
        return {
            "del_true_ben": src["del_benign_true_innocence"] / ev * 100.0,
            "del_wl_ben": src["del_benign_spurious_wl"] / ev * 100.0,
            "del_res_mal": src["del_mal_residual_payload"] / ev * 100.0,
            "del_bias_mal": src["del_mal_spurious_bias"] / ev * 100.0,
            "ins_true_pay": src["ins_mal_true_payload_keep"] / ev * 100.0,
            "ins_mask_art": src["ins_mal_spurious_mask_art"] / ev * 100.0,
            "ins_drop": src["ins_benign_drop"] / ev * 100.0,
        }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.65, 3.32))
    fig.subplots_adjust(wspace=0.29, top=0.73, bottom=0.18)

    # Paired bar x-positions: 4 groups, each with WS (left) and SV (right)
    centers = np.arange(len(ds_keys)) * 1.24
    w = 0.42
    x_ws = centers - 0.24
    x_sv = centers + 0.24

    # ---- Panel (a): Deletion Regime (x_del) ----
    del_cats = [
        ("del_true_ben", "Benign: True Innocence", C_EMERALD, "", "white"),
        ("del_wl_ben", "Benign: Spurious Whitelist", C_AMBER, "///", "#4A2300"),
        ("del_res_mal", "Malicious: Residual Payload", "#2E86C1", "", "white"),
        ("del_bias_mal", "Malicious: Spurious Bias", C_CRIMSON, "xxx", "white"),
    ]
    for is_sv, xs in [(False, x_ws), (True, x_sv)]:
        mname = "SecVec" if is_sv else "WebSpotter"
        bottoms = np.zeros(len(ds_keys))
        for ci, (k, lbl, col, hatch, txt_col) in enumerate(del_cats):
            vals = np.array([extract(mname, ds)[k] for ds in ds_keys])
            ax1.bar(
                xs, vals, width=w, bottom=bottoms,
                color=col, edgecolor="#222222", linewidth=0.55, hatch=hatch, alpha=0.94,
                label=lbl if is_sv else None, zorder=3,
            )
            for xi, b0, v in zip(xs, bottoms, vals):
                if v >= 15.0:
                    y_txt = b0 + v / 2.0 + (4.0 if (not is_sv and v > 85) else (-4.0 if (is_sv and v > 85) else 0.0))
                    s_lbl = "100%" if v >= 99.95 else f"{v:.1f}%"
                    ax1.text(xi, y_txt, s_lbl, ha="center", va="center",
                             fontsize=5.2, fontweight="bold", color=txt_col, zorder=5,
                             bbox=dict(facecolor=col, edgecolor="none", pad=0.22, alpha=0.84) if hatch else None)
            bottoms += vals

    # Subtle group separators & WS / SV sub-labels
    for c_i in range(len(centers) - 1):
        ax1.axvline((centers[c_i] + centers[c_i + 1]) / 2.0, color="#D5D8DC", linestyle=":", linewidth=0.75, zorder=1)
    for xi_w, xi_s in zip(x_ws, x_sv):
        ax1.text(xi_w, -3.0, "WS", ha="center", va="top", fontsize=6.0, fontweight="bold", color="#34495E")
        ax1.text(xi_s, -3.0, "SV", ha="center", va="top", fontsize=6.0, fontweight="bold", color=C_EMERALD)

    ax1.set_xticks(centers)
    ax1.set_xticklabels(ds_lbls, fontsize=7.0)
    ax1.tick_params(axis="x", pad=12, length=0)
    ax1.set_ylabel("Share of Evaluated Alerts (%)")
    ax1.set_ylim(0, 106)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_xlabel("(a) Deletion Regime ($\\mathbf{x}_{\\mathrm{del}}$): Verdict Core Attribution", fontsize=8.0, labelpad=4)
    style_ax(ax1, "y")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.03), ncol=2, frameon=True,
               edgecolor="#888888", fontsize=5.6, handlelength=1.1, columnspacing=0.5)

    # ---- Panel (b): Insertion Regime (x_ins) ----
    ins_cats = [
        ("ins_true_pay", "Malicious: True Kept-Payload", C_TEAL, "", "white"),
        ("ins_mask_art", "Malicious: Mask/Bias Artifact", C_CRIMSON, "xxx", "white"),
        ("ins_drop", "Benign: Dropped (1$-$InsKeep)", "#BDC3C7", "", "#222222"),
    ]
    for is_sv, xs in [(False, x_ws), (True, x_sv)]:
        mname = "SecVec" if is_sv else "WebSpotter"
        bottoms = np.zeros(len(ds_keys))
        for k, lbl, col, hatch, txt_col in ins_cats:
            vals = np.array([extract(mname, ds)[k] for ds in ds_keys])
            ax2.bar(
                xs, vals, width=w, bottom=bottoms,
                color=col, edgecolor="#222222", linewidth=0.55, hatch=hatch, alpha=0.94,
                label=lbl if is_sv else None, zorder=3,
            )
            for xi, b0, v in zip(xs, bottoms, vals):
                if v >= 15.0:
                    y_txt = b0 + v / 2.0 + (6.0 if not is_sv else -6.0)
                    s_lbl = "100%" if v >= 99.95 else f"{v:.1f}%"
                    ax2.text(xi, y_txt, s_lbl, ha="center", va="center",
                             fontsize=5.2, fontweight="bold", color=txt_col, zorder=5,
                             bbox=dict(facecolor=col, edgecolor="none", pad=0.22, alpha=0.84) if hatch else None)
            bottoms += vals

    # Highlight that WebSpotter's Raw InsKeep = 1.000 across all 4 benchmarks yet 99.4-100% spurious!
    for xi_w in x_ws:
        ax2.text(xi_w, 101.2, "Raw 1.0", ha="center", va="bottom", fontsize=5.2, fontweight="bold", color=C_CRIMSON)
    for c_i in range(len(centers) - 1):
        ax2.axvline((centers[c_i] + centers[c_i + 1]) / 2.0, color="#D5D8DC", linestyle=":", linewidth=0.75, zorder=1)
    for xi_w, xi_s in zip(x_ws, x_sv):
        ax2.text(xi_w, -3.0, "WS", ha="center", va="top", fontsize=6.0, fontweight="bold", color="#34495E")
        ax2.text(xi_s, -3.0, "SV", ha="center", va="top", fontsize=6.0, fontweight="bold", color=C_TEAL)

    ax2.set_xticks(centers)
    ax2.set_xticklabels(ds_lbls, fontsize=7.0)
    ax2.tick_params(axis="x", pad=12, length=0)
    ax2.set_ylabel("Share of Evaluated Alerts (%)")
    ax2.set_ylim(0, 109)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_xlabel("(b) Insertion Regime ($\\mathbf{x}_{\\mathrm{ins}}$): InsKeep Attribution", fontsize=8.0, labelpad=4)
    style_ax(ax2, "y")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.52, 1.03), ncol=2, frameon=True,
               edgecolor="#888888", fontsize=5.6, handlelength=1.1, columnspacing=0.5)

    save_fig(fig, "fig3_faithfulness_attribution")


def make_fig4_hardneg_and_ood():
    """Fig. 4 (Sec IV-A): Hard-Negative 5-Genre FPR & Multi-Class / OOD / Open-Set L5FO F1."""
    d1 = json.load(open(os.path.join(RES_DIR, "exp1_offline_detection.json")))
    wh = d1["part_a_wild"]["wild_holdout"]
    ext = d1["part_a_wild"]["external_ood"]
    l5 = d1["part_a_wild"]["open_set_l5fo"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 2.95))
    fig.subplots_adjust(wspace=0.28, top=0.76)

    genres = ["minified_js", "source_code", "tech_article", "structured", "prose"]
    g_labels = ["MinJS", "Source\nCode", "Tech\nArticle", "Struct.\nConfig", "Natural\nProse"]
    methods = [
        ("Coraza_CRS4_PL1", "Coraza CRS v4", C_GRAY, "//"),
        ("TFIDF_LR", "TF-IDF + LR", C_PURPLE, ".."),
        ("FastText_700", "FastText", C_CYAN, "xx"),
        ("TextCNN_700", "TextCNN", C_BLUE, "--"),
        ("SecVec_Released_128d", "SecVec", C_RED, ""),
    ]
    x = np.arange(len(genres))
    w = 0.16
    for i, (mkey, mlabel, col, hatch) in enumerate(methods):
        vals = [wh[mkey]["genre_fpr"][g]["fpr"] * 100.0 for g in genres]
        offset = (i - (len(methods) - 1) / 2.0) * w
        ax1.bar(x + offset, vals, width=w, label=mlabel, color=col, edgecolor="#222222", linewidth=0.55, hatch=hatch, alpha=0.92)
        if mkey == "SecVec_Released_128d":
            for bx in x + offset:
                ax1.text(bx + 0.05, 2.2, "0%", ha="center", va="bottom", fontsize=6.3, color=C_RED, fontweight="bold",
                         bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.85))
    ax1.set_xticks(x); ax1.set_xticklabels(g_labels)
    ax1.set_ylabel("False Positive Rate (%)")
    ax1.set_ylim(0, 108)
    ax1.set_xlabel("(a) Hard-Negative FPR Across 5 Benign Genres", fontsize=8.3, labelpad=5)
    style_ax(ax1, "y")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=True, edgecolor="#888888", fontsize=6.3, handlelength=1.2, columnspacing=0.6)

    metrics_lbls = ["Wild 14-Cls\nMacro-F1", "External-OOD\n(19,964) F1", "Open-Set\nL5FO F1"]
    x2 = np.arange(len(metrics_lbls))
    w2 = 0.16
    m_specs = [
        ("Coraza CRS v4", [0.0, ext["Coraza_CRS4_PL1"]["f1"] * 100.0, l5["Coraza_CRS4_PL1"]["f1"] * 100.0], C_GRAY, "//"),
        ("TF-IDF + LR", [wh["TFIDF_LR"]["attack_macro_f1"] * 100.0, ext["TFIDF_LR"]["f1"] * 100.0, l5["TFIDF_LR"]["f1"] * 100.0], C_PURPLE, ".."),
        ("FastText", [wh["FastText_700"]["attack_macro_f1"] * 100.0, ext["FastText_700"]["f1"] * 100.0, l5["FastText_700"]["f1"] * 100.0], C_CYAN, "xx"),
        ("TextCNN", [wh["TextCNN_700"]["attack_macro_f1"] * 100.0, ext["TextCNN_700"]["f1"] * 100.0, l5["TextCNN_700"]["f1"] * 100.0], C_BLUE, "--"),
        ("SecVec", [wh["SecVec_Released_128d"]["attack_macro_f1"] * 100.0, ext["SecVec_Released_128d"]["f1"] * 100.0, l5["SecVec_Scratch_128d"]["f1"] * 100.0], C_RED, ""),
    ]
    for i, (lbl, vals, col, hatch) in enumerate(m_specs):
        offset = (i - (len(m_specs) - 1) / 2.0) * w2
        ax2.bar(x2 + offset, vals, width=w2, label=lbl, color=col, edgecolor="#222222", linewidth=0.55, hatch=hatch, alpha=0.92)
        if lbl == "Coraza CRS v4":
            ax2.text(x2[0] + offset, 2.0, "N/A", ha="center", va="bottom", fontsize=5.3, color=C_GRAY, fontweight="bold")
        if lbl == "SecVec":
            for bx, v in zip(x2 + offset, vals):
                ax2.text(bx, v + 1.8, f"{v:.1f}", ha="center", va="bottom", fontsize=6.4, color=C_RED, fontweight="bold")
    ax2.set_xticks(x2); ax2.set_xticklabels(metrics_lbls)
    ax2.set_ylabel("F1-Score (%)")
    ax2.set_ylim(0, 112)
    ax2.set_xlabel("(b) Multi-Class, OOD & Open-Set F1", fontsize=8.3, labelpad=5)
    style_ax(ax2, "y")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=True, edgecolor="#888888", fontsize=6.3, handlelength=1.2, columnspacing=0.6)

    save_fig(fig, "fig4_hardneg_and_ood")


def make_fig5_poisoning_robustness():
    """Fig. 5 (Sec V-A): Label Poisoning Robustness — Wild-GitHub F1 Decay & Causal Grounding vs. Raw Illusion."""
    d3 = json.load(open(os.path.join(RES_DIR, "exp3_robustness.json")))
    ca = json.load(open(os.path.join(RES_DIR, "causal_grounded_audit.json")))
    pa = d3["part_a_detection_poisoning"]
    p1 = ca["part1_http_causal_detection"]
    p2 = ca.get("part2_poisoning_causal", {})
    ratios = ["0.0", "0.01", "0.05", "0.1", "0.2"]
    x = np.arange(len(ratios))
    x_lbls = ["0", "1", "5", "10", "20"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.45, 2.95))
    fig.subplots_adjust(wspace=0.28, top=0.77)

    # Panel (a): Wild-GitHub Binary F1 under 0%-20% poisoning + @20% strict causal recall
    w_det = pa["wild_github"]
    for mkey, lbl, col, ls, mk in [
        ("SecVec_Scratch_128d", "SecVec (C-Rec@20%: 0.193)", C_RED, "-", "o"),
        ("TFIDF_LR", "TF-IDF + LR (C-Rec@20%: 0.000)", C_PURPLE, "--", "s"),
        ("TextCNN_700", "TextCNN (C-Rec@20%: 0.000)", C_BLUE, "-.", "^"),
    ]:
        ys = [w_det[mkey][r]["f1"] for r in ratios]
        es = [w_det[mkey][r].get("f1_std", 0.0) for r in ratios]
        ax1.errorbar(x, ys, yerr=es, color=col, linestyle=ls, marker=mk, capsize=2.0, elinewidth=0.8, label=lbl)
    ax1.set_xticks(x); ax1.set_xticklabels(x_lbls)
    ax1.set_xlabel("(a) Wild-GitHub Label Corruption Ratio (%)", fontsize=8.0, labelpad=4)
    ax1.set_ylabel("Binary F1-Score")
    ax1.set_ylim(0.935, 1.002)
    style_ax(ax1, "both")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=1, frameon=True, edgecolor="#888888", fontsize=5.8, handlelength=1.6)

    # Panel (b): FPAD & FPAD-OOD at 20% Poisoning — Raw F1 vs. Strict Causally Verified Recall (C-Rec)
    d1_ind = json.load(open(os.path.join(RES_DIR, "exp1_offline_detection.json")))["part_b_http"]["in_domain"]
    sv_fp_raw = d1_ind["SecVec_Released"]["FPAD"]["alert_only"]["f1"] * 100.0
    sv_oo_raw = d1_ind["SecVec_Released"]["FPAD-OOD"]["alert_only"]["f1"] * 100.0

    cats = ["FPAD\n(Raw F1)", "FPAD\n(C-Rec)", "FPAD-OOD\n(Raw F1)", "FPAD-OOD\n(C-Rec)"]
    x2 = np.arange(len(cats))
    w2 = 0.25
    fh = pa["fpad_http"]
    tf_fp_c = p2.get("TFIDF_LR", {}).get("FPAD", {}).get("0.2", {}).get("c_rec_strict", 0.0) * 100.0
    tf_oo_c = p2.get("TFIDF_LR", {}).get("FPAD-OOD", {}).get("0.2", {}).get("c_rec_strict", 0.0) * 100.0
    tc_fp_c = p2.get("TextCNN", {}).get("FPAD", {}).get("0.2", {}).get("c_rec_strict", 0.0) * 100.0
    tc_oo_c = p2.get("TextCNN", {}).get("FPAD-OOD", {}).get("0.2", {}).get("c_rec_strict", 0.0) * 100.0
    sv_fp_c = p1["FPAD"]["SecVec_Native"]["c_rec_strict"] * 100.0
    sv_oo_c = p1["FPAD-OOD"]["SecVec_Native"]["c_rec_strict"] * 100.0

    b_specs = [
        ("TF-IDF + LR (@20%)", [fh["TFIDF_LR"]["FPAD"]["0.2"]["bin_f1"] * 100.0, tf_fp_c, fh["TFIDF_LR"]["FPAD-OOD"]["0.2"]["bin_f1"] * 100.0, tf_oo_c], C_PURPLE, ".."),
        ("TextCNN (@20%)", [fh["TextCNN_WebSpotter"]["FPAD"]["0.2"]["bin_f1"] * 100.0, tc_fp_c, fh["TextCNN_WebSpotter"]["FPAD-OOD"]["0.2"]["bin_f1"] * 100.0, tc_oo_c], C_BLUE, "//"),
        ("SecVec Native (0% site-tr.)", [sv_fp_raw, sv_fp_c, sv_oo_raw, sv_oo_c], C_RED, ""),
    ]
    for i, (lbl, vals, col, hatch) in enumerate(b_specs):
        off = (i - 1.0) * w2
        ax2.bar(x2 + off, vals, width=w2, label=lbl, color=col, edgecolor="#222222", linewidth=0.5, hatch=hatch, alpha=0.92)
        for j, (bx, v) in enumerate(zip(x2 + off, vals)):
            if j in (1, 3):
                if i == 0:
                    ax2.text(bx - 0.05, v + 2.6, f"{v:.1f}", ha="center", va="bottom", fontsize=5.2, fontweight="bold", color=col)
                elif i == 1:
                    ax2.text(bx + 0.02, v + 8.5, f"{v:.1f}", ha="center", va="bottom", fontsize=5.2, fontweight="bold", color=col)
                else:
                    ax2.text(bx, v + 2.2, f"{v:.1f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=col)

    ax2.set_xticks(x2); ax2.set_xticklabels(cats, fontsize=6.7)
    ax2.set_ylabel("Score (%)")
    ax2.set_ylim(0, 114)
    ax2.set_xlabel("(b) HTTP @20% Poisoning: Raw F1 vs. C-Rec", fontsize=7.6, labelpad=4)
    style_ax(ax2, "y")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=2, frameon=True, edgecolor="#888888", fontsize=5.7, handlelength=1.1, columnspacing=0.5)

    save_fig(fig, "fig5_poisoning_robustness")


def make_fig6_evasion_and_twins():
    """Fig. 6 (Sec V-B): Causally Verified 7-Transform Obfuscation Evasion & Paired Wrapper/Twin FPR."""
    d3 = json.load(open(os.path.join(RES_DIR, "exp3_robustness.json")))
    ev_ca = json.load(open(os.path.join(RES_DIR, "causal_grounded_audit.json")))["part3_evasion_benign_wrappers"]
    tw = d3["part_c_evasion_twins"]["protocol_twins"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.55, 2.95), gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.subplots_adjust(wspace=0.28, top=0.77)

    tkeys = ["0_original", "1_double_url", "2_triple_url", "3_b64_json", "4_json_unicode", "5_syntax_split", "6_ghostbits_utf16", "7_soap_cdata", "mean_7_obfuscated"]
    tlbls = ["Orig", "2xURL", "3xURL", "B64-JSON", "JSON-Uni", "SynSplit", "Ghost16", "SOAP", "Mean-7"]
    x = np.arange(len(tkeys))
    w = 0.25

    ax1.axvspan(7.52, 8.48, color="#F4F6F7", zorder=0)
    ax1.axvline(7.52, color="#BDC3C7", linestyle="--", linewidth=0.8, zorder=1)

    series = [
        ("Coraza_PL1", "Coraza CRS v4 (C-Rec)", C_GRAY, "//"),
        ("TextCNN_Wild", "TextCNN (C-Rec)", C_BLUE, ".."),
        ("SecVec_Released", "SecVec (C-Rec)", C_RED, ""),
    ]
    for i, (mkey, lbl, col, hatch) in enumerate(series):
        c_vals = [ev_ca[mkey][k]["c_rec"] * 100.0 for k in tkeys]
        off = (i - 1.0) * w
        # For TextCNN, draw faint dashed ghost bar showing inflated Raw Recall vs collapsed C-Rec!
        if mkey == "TextCNN_Wild":
            r_vals = [ev_ca[mkey][k]["raw_rec"] * 100.0 for k in tkeys]
            ax1.bar(x + off, r_vals, width=w, color="#D6EAF8", edgecolor=C_BLUE, linewidth=0.65,
                    linestyle="--", alpha=0.55, label="TextCNN Inflated Raw Rec", zorder=2)
        ax1.bar(x + off, c_vals, width=w, label=lbl, color=col, edgecolor="#222222", linewidth=0.5, hatch=hatch, alpha=0.93, zorder=3)
        if mkey == "SecVec_Released":
            ax1.text(x[-1] + off, c_vals[-1] + 2.0, f"{c_vals[-1]:.1f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_RED)
        elif mkey == "TextCNN_Wild":
            ax1.text(x[7] + off, 2.5, "0%", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color="#154360",
                     bbox=dict(facecolor="white", edgecolor="none", pad=0.18, alpha=0.90))
            ax1.text(x[-1] + off - 0.02, c_vals[-1] + 2.8, f"{c_vals[-1]:.1f}", ha="center", va="bottom", fontsize=4.9, fontweight="bold", color="#154360",
                     bbox=dict(facecolor="white", edgecolor="none", pad=0.15, alpha=0.92), zorder=6)

    ax1.set_xticks(x)
    ax1.set_xticklabels(tlbls, fontsize=6.4, rotation=22, ha="right")
    ax1.set_ylabel("Causally Verified Recall (%)")
    ax1.set_ylim(0, 112)
    ax1.set_xlabel("(a) 7-Transform Paired Obfuscation Audit (8,000 Requests)", fontsize=8.0, labelpad=3)
    style_ax(ax1, "y")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=2, frameon=True, edgecolor="#888888", fontsize=5.8, handlelength=1.15, columnspacing=0.6)

    # Panel (b): False Positive Rates on Benign Wrappers + Syntax Twins & Twin F1
    cats = ["Mean-7\nWrapFPR $\\downarrow$", "SOAP\nWrapFPR $\\downarrow$", "Twin\nFPR $\\downarrow$", "Twin\nF1 $\\uparrow$"]
    x2 = np.arange(len(cats))
    w2 = 0.25
    series_b = [
        ("Coraza_PL1", "Coraza CRS v4", C_GRAY, "//"),
        ("TextCNN_Wild", "TextCNN", C_BLUE, ".."),
        ("SecVec_Released", "SecVec", C_RED, ""),
    ]
    for i, (mkey, lbl, col, hatch) in enumerate(series_b):
        t = tw[mkey]
        vals = [
            ev_ca[mkey]["mean_7_obfuscated"]["wrap_fpr"] * 100.0,
            ev_ca[mkey]["7_soap_cdata"]["wrap_fpr"] * 100.0,
            t["fpr"] * 100.0,
            t["f1"] * 100.0,
        ]
        off = (i - 1.0) * w2
        ax2.bar(x2 + off, vals, width=w2, label=lbl, color=col, edgecolor="#222222", linewidth=0.5, hatch=hatch, alpha=0.93)
        if mkey == "SecVec_Released":
            for bx, v in zip(x2 + off, vals):
                ax2.text(bx, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=5.6, color=C_RED, fontweight="bold",
                         bbox=dict(facecolor="white", edgecolor="none", pad=0.25, alpha=0.88))
        elif mkey == "TextCNN_Wild":
            for j, (bx, v) in enumerate(zip(x2 + off, vals)):
                if j in (0, 1):
                    ax2.text(bx, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=5.4, color=C_BLUE, fontweight="bold")

    ax2.set_xticks(x2); ax2.set_xticklabels(cats, fontsize=6.5)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 114)
    ax2.set_xlabel("(b) Wrapper FPR & Syntax Twins", fontsize=8.0, labelpad=4)
    style_ax(ax2, "y")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=3, frameon=True, edgecolor="#888888", fontsize=5.9, handlelength=1.1, columnspacing=0.5)

    save_fig(fig, "fig6_evasion_and_twins")


def make_fig7_whitebox_ablation():
    """Fig. 7 (Sec VI): Payload White-Box Feature Groups (Detection + SecSHAP + Null Integrity) & HTTP Context Ablation."""
    d5 = json.load(open(os.path.join(RES_DIR, "exp5_ablation.json")))
    ca4 = json.load(open(os.path.join(RES_DIR, "causal_grounded_audit.json")))["part4_ablation_causal"]
    wp = d5["whitebox_payload_ablation"]
    hm = d5["httpmulti_ablation"]
    pa_c = ca4["payload_ablation"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.65, 3.10), gridspec_kw={"width_ratios": [1.26, 1.0]})
    fig.subplots_adjust(wspace=0.33, top=0.77)

    ab_a = [
        ("Full_128d", "Full_128d", "Full PVec2x (128d)"),
        ("WhiteBox_Only_100d", "Whitebox_Only_100d", "White-Box Only (100d)"),
        ("wo_EncodingSyntaxBalance", "wo_EncodingSyntax", "w/o Encoding/Balance"),
        ("wo_PurityAndSuppressors", "wo_PuritySuppressors", "w/o Purity/Suppressors"),
        ("wo_AttackPrimitives", "wo_AttackPrimitives", "w/o Attack Primitives"),
        ("OpaqueSketch_Only_12d", "OpaqueSketch_Only", "Sketch Only (No WB)"),
    ]
    y1 = np.arange(len(ab_a))
    h1 = 0.19
    mac_v = [wp[k5]["wild_macro14"] for k5, _, _ in ab_a]
    ood_v = [wp[k5]["ext_ood_f1"] for k5, _, _ in ab_a]
    sec_v = [pa_c[kc]["sec_concept_shap_share"] for _, kc, _ in ab_a]
    nb_v = [1.0 - pa_c[kc]["blank_fpr"] for _, kc, _ in ab_a]  # Null-Boundary Integrity = 1 - BlankFPR!

    ax1.barh(y1 - 1.5 * h1, mac_v, height=h1, color=C_RED, edgecolor="#222222", linewidth=0.45, label="Wild Mac14")
    ax1.barh(y1 - 0.5 * h1, ood_v, height=h1, color=C_BLUE, edgecolor="#222222", linewidth=0.45, hatch="//", label="Ext-OOD F1")
    ax1.barh(y1 + 0.5 * h1, sec_v, height=h1, color=C_TEAL, edgecolor="#222222", linewidth=0.45, hatch="..", label="SecSHAP (WB Attr.)")
    ax1.barh(y1 + 1.5 * h1, nb_v, height=h1, color=C_AMBER, edgecolor="#222222", linewidth=0.45, hatch="xx", label="Null Integrity (1−BlkFPR)")

    # Clean non-overlapping callouts exposing EVERY ablation failure!
    _wb_box = dict(facecolor="white", edgecolor="none", pad=0.18, alpha=0.92)
    ax1.text(sec_v[0] + 0.025, y1[0] + 0.48 * h1, f"{sec_v[0]*100:.1f}%", va="center", ha="left", fontsize=5.1, fontweight="bold", color=C_TEAL, bbox=_wb_box, zorder=6)
    ax1.text(nb_v[1] + 0.025, y1[1] + 1.50 * h1, f"{nb_v[1]*100:.1f}%", va="center", ha="left", fontsize=5.2, fontweight="bold", color="#7D3C00", bbox=_wb_box, zorder=6)
    ax1.text(sec_v[2] + 0.025, y1[2] + 0.48 * h1, f"{sec_v[2]*100:.1f}%", va="center", ha="left", fontsize=5.1, fontweight="bold", color=C_TEAL, bbox=_wb_box, zorder=6)
    ax1.text(sec_v[3] + 0.025, y1[3] + 0.48 * h1, f"{sec_v[3]*100:.1f}%", va="center", ha="left", fontsize=5.1, fontweight="bold", color=C_TEAL, bbox=_wb_box, zorder=6)
    ax1.text(sec_v[4] + 0.025, y1[4] + 0.48 * h1, f"{sec_v[4]*100:.1f}%", va="center", ha="left", fontsize=5.1, fontweight="bold", color=C_TEAL, bbox=_wb_box, zorder=6)
    ax1.text(nb_v[5] + 0.025, y1[5] + 1.48 * h1, f"{nb_v[5]*100:.1f}%", va="center", ha="left", fontsize=5.2, fontweight="bold", color="#7D3C00", bbox=_wb_box, zorder=6)

    ax1.set_yticks(y1)
    ax1.set_yticklabels([lbl for _, _, lbl in ab_a], fontsize=6.8)
    ax1.set_ylim(len(ab_a) - 0.35, -0.60)
    ax1.set_xlim(0.0, 1.09)
    ax1.set_xlabel("(a) Payload Groups: Accuracy, SecSHAP & Null Integrity", fontsize=7.8, labelpad=6)
    style_ax(ax1, "x")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.03), ncol=2, frameon=True, edgecolor="#888888", fontsize=5.7, handlelength=1.1, columnspacing=0.5)

    ds_list = ["FPAD", "FPAD-OOD", "CVE"]
    x2 = np.arange(len(ds_list)) * 1.08
    w2 = 0.27
    ctx_specs = [
        ("Full_248d_Global+Local", "Full 248d (Global+Local)", C_RED, ""),
        ("Global_Only_128d", "Global-Only (128d)", C_BLUE, "//"),
        ("Local_Only_120d", "Local-Only (120d)", C_ORANGE, ".."),
    ]
    for i, (ckey, lbl, col, hatch) in enumerate(ctx_specs):
        vals = [hm[ds][ckey]["macro_f1"] * 100.0 for ds in ds_list]
        off = (i - 1.0) * w2
        ax2.bar(x2 + off, vals, width=w2, color=col, edgecolor="#222222", linewidth=0.5, hatch=hatch, alpha=0.92, label=lbl)
        x_nudge = -0.045 if i == 0 else (0.045 if i == 2 else 0.005)
        for bx, v in zip(x2 + off, vals):
            ax2.text(bx + x_nudge, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=5.4,
                     fontweight="bold" if i == 0 else "normal", color=col if i == 0 else "#222222")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["FPAD\n(In-Domain)", "FPAD-OOD\n(Unseen)", "CVE\n(Zero-Day)"], fontsize=7.0)
    ax2.set_ylabel("Multi-Class Macro-F1 (%)")
    ax2.set_ylim(64, 103.5)
    ax2.set_xlabel("(b) HTTP Request Context (HTTPMulti)", fontsize=7.9, labelpad=6)
    style_ax(ax2, "y")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=2, frameon=True, edgecolor="#888888", fontsize=5.9, handlelength=1.1, columnspacing=0.5)

    save_fig(fig, "fig7_whitebox_ablation")


def make_fig8_span_compactness_carriers():
    """Fig. 8 (Appendix A): Emitted Wire-Span Compactness & Native HTTP Carrier Breakdown (44,299 HTTP Alerts)."""
    audit = json.load(open(os.path.join(RES_DIR, "native_explainability_audit.json")))
    cmap = {c["name"]: c for c in audit["corpora"]}
    agg_h = audit["aggregate_http"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 2.55))
    fig.subplots_adjust(wspace=0.32)

    http_order = ["CVE (Zero-Day)", "FPAD", "FPAD-OOD", "WCP 20k"]
    http_lbls = [
        f"CVE 0-Day\n({cmap['CVE (Zero-Day)']['native_alerts']/1000:.1f}k)",
        f"FPAD\n({cmap['FPAD']['native_alerts']/1000:.1f}k)",
        f"FPAD-OOD\n({cmap['FPAD-OOD']['native_alerts']/1000:.1f}k)",
        f"WCP 20k\n({cmap['WCP 20k']['native_alerts']/1000:.1f}k)",
    ]
    y1 = np.arange(len(http_order))
    for yi, k in enumerate(http_order):
        c = cmap[k]
        p25, p50, p75 = c["span_ratio_p25"] * 100.0, c["span_ratio_p50"] * 100.0, c["span_ratio_p75"] * 100.0
        ax1.barh(yi, p75 - p25, left=p25, height=0.46, color="#FADBD8", edgecolor=C_RED, linewidth=0.9, zorder=2,
                 label="IQR (P25–P75)" if yi == 0 else None)
        ax1.scatter([p50], [yi], color=C_RED, s=30, zorder=4, label="Median Span Share (P50)" if yi == 0 else None)
        ax1.text(p75 + 1.8, yi, f"{p50:.1f}% ({c['span_len_p50']}B / {c['raw_len_p50']}B)",
                 va="center", ha="left", fontsize=6.5, fontweight="bold", color="#7B241C")
    ax1.set_yticks(y1); ax1.set_yticklabels(http_lbls, fontsize=6.8); ax1.invert_yaxis()
    ax1.set_xlim(0, 82); ax1.set_xticks([0, 20, 40, 60]); ax1.set_xticklabels(["0%", "20%", "40%", "60%"])
    ax1.set_xlabel("Emitted Span / Full HTTP Wire Bytes (P25–P50–P75)", fontsize=7.5, labelpad=4)
    ax1.set_title("(a) Emitted Wire-Span Compactness", pad=20, fontsize=8.3)
    style_ax(ax1, "x")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, frameon=True, edgecolor="#888888", fontsize=6.2, handlelength=1.1, columnspacing=0.7)

    carrier_rows = [cmap[k] for k in http_order] + [agg_h]
    carrier_lbls = ["CVE 0-Day", "FPAD", "FPAD-OOD", "WCP 20k", f"All HTTP\n({agg_h['native_alerts']/1000:.1f}k)"]
    y2 = np.arange(len(carrier_rows))
    ax2.axhspan(3.52, 4.48, color="#F4F6F7", zorder=0)
    ax2.axhline(3.52, color="#BDC3C7", linestyle="--", linewidth=0.8, zorder=1)
    series_meta = [("query", "Query", C_RED), ("body", "Body", C_BLUE), ("path", "Path", C_ORANGE), ("other", "Other / Multi-Field", "#95A5A6")]
    for yi, row in enumerate(carrier_rows):
        tot = float(row["native_alerts"])
        cc = row["carrier_counts"]
        q, b, p = cc.get("query", 0) / tot * 100.0, cc.get("body", 0) / tot * 100.0, cc.get("path", 0) / tot * 100.0
        o = max(0.0, 100.0 - q - b - p)
        left = 0.0
        for (_, lbl, col), v in zip(series_meta, [q, b, p, o]):
            ax2.barh(yi, v, left=left, height=0.56, color=col, edgecolor="white", linewidth=0.7, label=lbl if yi == 0 else None, zorder=3)
            if v >= 13.0:
                ax2.text(left + v / 2.0, yi, f"{v:.1f}%", ha="center", va="center", fontsize=6.1, color="white", fontweight="bold", zorder=4)
            elif v >= 8.0:
                ax2.text(left + v / 2.0, yi, f"{v:.0f}%", ha="center", va="center", fontsize=5.6, color="white", fontweight="bold", zorder=4)
            left += v
    ax2.set_yticks(y2); ax2.set_yticklabels(carrier_lbls, fontsize=6.8); ax2.invert_yaxis()
    ax2.set_xlim(0, 100); ax2.set_xticks([0, 25, 50, 75, 100]); ax2.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax2.set_xlabel("Share of Native HTTP Alerts (%)", fontsize=7.5, labelpad=4)
    ax2.set_title("(b) Native HTTP Carrier Distribution (44,299 Alerts)", pad=20, fontsize=8.3)
    style_ax(ax2, "x")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=4, frameon=True, edgecolor="#888888", fontsize=5.9, handlelength=0.95, columnspacing=0.55)

    save_fig(fig, "fig8_span_compactness_carriers")


def make_fig9_latency_and_scaling():
    """Fig. 9 (Appendix B): Pure-CPU Single-Thread Latency (log scale) & Multi-Core Scaling."""
    d4 = json.load(open(os.path.join(RES_DIR, "exp4_online_monitoring.json")))
    sv_s, sv_p, cor, py, sc = d4["secvec_http_single"], d4["secvec_payload_single"], d4["coraza_b12_single"], d4["python_ml_dl_single_thread"], d4["secvec_http_scaling"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.25, 2.75))
    fig.subplots_adjust(wspace=0.28)
    items = [
        ("SecVec HTTP (P50)", sv_s["cgo_detect"]["p50_ns"] / 1e6, C_RED, ""),
        ("SecVec HTTP (Mean)", 1e3 / sv_s["cgo_detect"]["requests_per_second"], C_ORANGE, "//"),
        ("SecVec Payload", sv_p["cgo_128d"]["mean_us"] / 1e3, "#E59866", "\\\\"),
        ("TF-IDF + LR", py["TFIDF_LR"]["mean_us"] / 1e3, C_PURPLE, ".."),
        ("Bi-LSTM", py["BiLSTM_700"]["mean_us"] / 1e3, C_CYAN, "//"),
        ("Coraza CRS v4", 1e3 / cor["PL1"]["requests_per_second"], C_GRAY, "xx"),
        ("TextCNN", py["TextCNN_512d_WebSpotter"]["mean_us"] / 1e3, C_BLUE, "\\\\"),
        ("Nomic-137M (1 MSU)", py["Nomic_137M_1MSU"]["mean_us"] / 1e3, "#5499C7", ".."),
        ("WebSpotter (IG-50)", py["WebSpotter_IG50"]["mean_us"] / 1e3, "#1B4F72", "xx"),
    ]
    x = np.arange(len(items))
    vals = [it[1] for it in items]
    bars = ax1.bar(x, vals, width=0.60, color=[it[2] for it in items], edgecolor="#222222", linewidth=0.55, alpha=0.92)
    for b, it in zip(bars, items):
        b.set_hatch(it[3])
    for xi, v in zip(x, vals):
        lbl = f"{v:.2f}" if v < 1 else (f"{v:.1f}" if v < 100 else f"{v:.0f}")
        ax1.text(xi, v * 1.28, lbl, ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#111111")
    ax1.set_yscale("log"); ax1.set_ylim(0.08, 45000)
    ax1.set_xticks(x); ax1.set_xticklabels([it[0] for it in items], fontsize=6.5, rotation=32, ha="right")
    ax1.set_ylabel("Latency per Request (ms, log)")
    ax1.set_title("(a) Single-Thread CPU Latency (Log Scale)", pad=6)
    style_ax(ax1, "y")

    ws = [1, 2, 4, 6]
    cgo_http_qps = [sc["cgo"][f"http_w{w}"]["qps"] for w in ws]
    pure_http_qps = [sc["pure"][f"http_w{w}"]["qps"] for w in ws]
    cgo_pl_qps = [sc["cgo"][f"payload_w{w}"]["qps"] for w in ws]
    ax2.plot(ws, cgo_http_qps, color=C_RED, linestyle="-", marker="o", label="SecVec HTTP (CGO)")
    ax2.plot(ws, pure_http_qps, color=C_ORANGE, linestyle="--", marker="s", label="SecVec HTTP (Pure-Go)")
    ax2.plot(ws, cgo_pl_qps, color=C_GREEN, linestyle="-.", marker="D", label="SecVec Payload (CGO)")
    ax2.axhline(cor["PL1"]["requests_per_second"], color=C_GRAY, linestyle=":", linewidth=1.3, label="Coraza CRS v4 (30.3 QPS)")
    ax2.axhline(py["TextCNN_512d_WebSpotter"]["qps"], color=C_BLUE, linestyle=":", linewidth=1.3, label="TextCNN (15.4 QPS)")
    for wi, q in zip(ws, cgo_http_qps):
        dx = 0.22 if wi == 1 else (0.0 if wi != 6 else -0.15)
        dy = 240 if wi != 4 else 280
        ax2.text(wi + dx, q + dy, f"{q:,.0f}", ha="center", va="bottom", fontsize=6.5, color=C_RED, fontweight="bold",
                 bbox=dict(facecolor="white", edgecolor="none", pad=0.2, alpha=0.85))
    ax2.set_xlim(0.65, 6.35); ax2.set_xticks(ws)
    ax2.set_xlabel("CPU Worker Threads"); ax2.set_ylabel("Throughput (Requests / sec)"); ax2.set_ylim(0, 6200)
    ax2.set_title("(b) Multi-Core CPU Scaling (WCP 20k)", pad=6)
    style_ax(ax2, "both")
    ax2.legend(loc="center right", bbox_to_anchor=(0.985, 0.28), ncol=1, frameon=True, edgecolor="#888888", fontsize=6.2, handlelength=1.6, framealpha=0.95)

    save_fig(fig, "fig9_latency_and_scaling")


def main():
    for old in glob.glob(os.path.join(FIG_DIR, "*")):
        if old.endswith((".pdf", ".png")):
            os.remove(old)
    print("Generating top-conference mSecVec figures (9 figures, zero redundancy)...")
    make_fig1_native_explainability_corpus()
    make_fig2_monosemantic_l5fo()
    make_fig3_faithfulness_attribution()
    make_fig4_hardneg_and_ood()
    make_fig5_poisoning_robustness()
    make_fig6_evasion_and_twins()
    make_fig7_whitebox_ablation()
    make_fig8_span_compactness_carriers()
    make_fig9_latency_and_scaling()
    print("[DONE] Figures generated in", FIG_DIR)


if __name__ == "__main__":
    main()
