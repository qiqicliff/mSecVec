#!/usr/bin/env python3
"""
Generate publication-grade vector PDF/PNG figures for the mSecVec evaluation report.

Clean sequential numbering matching tex/main.tex (10 figures total):
  Fig. 1: Full-Corpus Native SecVec Interpretability Audit (45,966 Native Alerts, 0% MSU Labels)
  Fig. 2: Global White-Box Monosemanticity & Open-Set L5FO TreeSHAP (INTERPRETABILITY Module I2)
  Fig. 3: 54 KB Long-Document Needle Localization & Causal Faithfulness (0% Loc. Supervision)
  Fig. 4: Zero-Location-Supervision Causal Shortcut Audit (2 panels, INTERPRETABILITY Module I3)
  Fig. 5: Hard-Negative Genre FPR & Multi-Class / External-OOD / Open-Set L5FO F1
  Fig. 6: Detection-Level Label Poisoning Robustness (Wild-GitHub, FPAD & FPAD-OOD)
  Fig. 7: 7-Transform Adversarial Obfuscation Evasion & Syntax/Protocol Twins
  Fig. 8: Payload White-Box Feature Groups & Multi-Field HTTP Context Ablation
  Fig. 9: Native Emitted Wire-Span Compactness & HTTP Carrier Breakdown (Appendix A)
  Fig. 10: Pure-CPU Single-Thread Latency & Multi-Core Scaling (Appendix B)
"""
import glob
import json
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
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
C_PURPLE = "#7F3C8D"   # TF-IDF + LR
C_GRAY = "#5C6670"     # Coraza CRS v4
C_TEAL = "#17A2B8"     # FastText / Bi-LSTM / Exoneration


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

    # Subtle shaded highlight on aggregate column
    ax1.axvspan(4.52, 5.48, color="#F4F6F7", zorder=0)
    ax1.axvline(4.52, color="#BDC3C7", linestyle="--", linewidth=0.8, zorder=1)

    specs = [
        ("Direct Byte Span (Where)", s_span, C_RED, ""),
        ("White-Box Top-3 Drivers (Why)", s_wb3, "#148F77", ".."),
        ("Counterfactual Driver Drop", s_cfdrv, C_ORANGE, "//"),
        ("Wire-Span Mask Verdict Flip", s_flip, C_BLUE, "\\\\"),
    ]
    # Place All-5 numeric labels cleanly above bars without colliding with neighboring bars
    agg_label_pos = [(102.0, -0.05), (111.5, -0.02), (86.5, 0.00), (102.0, 0.06)]
    for i, (lbl, vals, col, hatch) in enumerate(specs):
        off = (i - 1.5) * w
        ax1.bar(x + off, vals, width=w, label=lbl, color=col, edgecolor="#222222", linewidth=0.45, hatch=hatch, alpha=0.93)
        v_agg = vals[-1]
        yy, dx = agg_label_pos[i]
        ax1.text(x[-1] + off + dx, yy, f"{v_agg:.1f}", ha="center", va="bottom",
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


def make_fig3_longdoc_and_faithfulness():
    """Fig. 3 (Sec III-C): 54 KB Long-Document Needle Localization & Causal Faithfulness."""
    d1 = json.load(open(os.path.join(RES_DIR, "exp1_offline_detection.json")))
    d2 = json.load(open(os.path.join(RES_DIR, "exp2_explainability.json")))
    wh = d1["part_a_wild"]["wild_holdout"]
    n200 = d2["part_b_longdoc_wild"]["needles_200"]
    wf = d2["part_b_longdoc_wild"]["wild_faithfulness"]
    hf = d2["part_c_http_faithfulness"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 2.95))
    fig.subplots_adjust(wspace=0.28, top=0.76)

    buckets = ["1-8KB", "8-32KB", ">32KB", "all"]
    b_labels = ["1–8 KB\n(n=15)", "8–32 KB\n(n=122)", ">32 KB\n(n=63)", "All Needles\n(n=200)"]
    x1 = np.arange(len(buckets))
    w1 = 0.165

    def get_det_rec(mkey):
        return [wh[mkey]["needle_recall"][b]["recall"] * 100.0 for b in buckets]

    sv_ov = [
        (n200["SecVec_Released_128d"]["by_bucket"][b]["overlap"] / max(1, n200["SecVec_Released_128d"]["by_bucket"][b]["total"]) * 100.0)
        if b != "all" else n200["SecVec_Released_128d"]["overlap_rate"] * 100.0
        for b in buckets
    ]
    tc_ov = [
        (n200["TextCNN_700_IG"]["by_bucket"][b]["overlap"] / max(1, n200["TextCNN_700_IG"]["by_bucket"][b]["total"]) * 100.0)
        if b != "all" else n200["TextCNN_700_IG"]["overlap_rate"] * 100.0
        for b in buckets
    ]
    series1 = [
        ("FastText (Det)", get_det_rec("FastText_700"), C_TEAL, ".."),
        ("TF-IDF + LR (Det)", get_det_rec("TFIDF_LR"), C_PURPLE, "//"),
        ("TextCNN (Det)", get_det_rec("TextCNN_700"), C_BLUE, "\\\\"),
        ("WebSpotter (Span)", tc_ov, "#85C1E9", "xx"),
        ("SecVec (Det+Span)", sv_ov, C_RED, ""),
    ]
    for i, (lbl, vals, col, hatch) in enumerate(series1):
        offset = (i - (len(series1) - 1) / 2.0) * w1
        ax1.bar(
            x1 + offset, vals, width=w1, label=lbl, color=col,
            edgecolor="#222222", linewidth=0.55, hatch=hatch, alpha=0.92
        )
        if lbl.startswith("WebSpotter"):
            for bx in x1 + offset:
                ax1.text(bx, 2.2, "0%", ha="center", va="bottom", fontsize=6.3, color="#1B4F72", fontweight="bold",
                         bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.85))
        if lbl.startswith("SecVec"):
            for bx, v in zip(x1 + offset, vals):
                ax1.text(bx, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.3, color=C_RED, fontweight="bold")

    ax1.set_xticks(x1)
    ax1.set_xticklabels(b_labels)
    ax1.set_ylabel("Recall / Byte-Span Overlap (%)")
    ax1.set_ylim(0, 114)
    ax1.set_xlabel("(a) 54 KB Long-Document Needle Localization", fontsize=8.3, labelpad=5)
    style_ax(ax1, "y")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=True, edgecolor="#888888", fontsize=6.1, handlelength=1.2, columnspacing=0.5)

    ds_list = ["Wild-GitHub", "FPAD", "FPAD-OOD", "CVE"]
    x2 = np.arange(len(ds_list))
    w2 = 0.19

    sv_del = [
        wf["SecVec_Released_128d"]["deletion_flip_rate"] * 100.0,
        hf["SecVec_Released"]["FPAD"]["deletion_flip_rate"] * 100.0,
        hf["SecVec_Released"]["FPAD-OOD"]["deletion_flip_rate"] * 100.0,
        hf["SecVec_Released"]["CVE"]["deletion_flip_rate"] * 100.0,
    ]
    ws_del = [
        wf["TextCNN_700_IG"]["deletion_flip_rate"] * 100.0,
        hf["WebSpotter_TextCNN"]["FPAD"]["deletion_flip_rate"] * 100.0,
        hf["WebSpotter_TextCNN"]["FPAD-OOD"]["deletion_flip_rate"] * 100.0,
        hf["WebSpotter_TextCNN"]["CVE"]["deletion_flip_rate"] * 100.0,
    ]
    sv_ins = [
        wf["SecVec_Released_128d"]["insertion_keep_rate"] * 100.0,
        hf["SecVec_Released"]["FPAD"]["insertion_keep_rate"] * 100.0,
        hf["SecVec_Released"]["FPAD-OOD"]["insertion_keep_rate"] * 100.0,
        hf["SecVec_Released"]["CVE"]["insertion_keep_rate"] * 100.0,
    ]
    ws_ins = [
        wf["TextCNN_700_IG"]["insertion_keep_rate"] * 100.0,
        hf["WebSpotter_TextCNN"]["FPAD"]["insertion_keep_rate"] * 100.0,
        hf["WebSpotter_TextCNN"]["FPAD-OOD"]["insertion_keep_rate"] * 100.0,
        hf["WebSpotter_TextCNN"]["CVE"]["insertion_keep_rate"] * 100.0,
    ]
    bars_spec = [
        ("SecVec Del-Flip", sv_del, C_RED, ""),
        ("WebSpotter Del-Flip", ws_del, C_BLUE, "//"),
        ("SecVec Ins-Keep", sv_ins, C_ORANGE, ".."),
        ("WebSpotter Ins-Keep", ws_ins, "#85C1E9", "\\\\"),
    ]
    for i, (lbl, vals, col, hatch) in enumerate(bars_spec):
        off = (i - 1.5) * w2
        ax2.bar(x2 + off, vals, width=w2, label=lbl, color=col, edgecolor="#222222", linewidth=0.5, hatch=hatch, alpha=0.92)
        if lbl == "SecVec Del-Flip":
            for bx, v in zip(x2 + off, vals):
                ax2.text(bx, v + 2.0, f"{v:.1f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=col)
        elif lbl == "WebSpotter Del-Flip":
            for bx, v in zip(x2 + off, vals):
                if v > 50:
                    ax2.text(bx, v - 4.5, f"{v:.1f}", ha="center", va="top", fontsize=5.8, fontweight="bold",
                             color="#154360", bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.88))
                else:
                    ax2.text(bx, v + 2.0, f"{v:.1f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=col)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(ds_list)
    ax2.set_ylabel("Faithfulness Rate (%)")
    ax2.set_ylim(0, 114)
    ax2.set_xlabel("(b) Causal Faithfulness", fontsize=8.3, labelpad=11)
    style_ax(ax2, "y")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=True, edgecolor="#888888", fontsize=6.3, handlelength=1.2, columnspacing=0.6)

    save_fig(fig, "fig3_longdoc_and_faithfulness")


def make_fig4_spurious_shortcut():
    """Fig. 4 (Sec III-D): 2-Panel Zero-Location-Supervision Causal Shortcut Audit (WebSpotter vs SecVec)."""
    src_pdf = os.path.join(ROOT, "mSecVec", "INTERPRETABILITY", "figures", "fig_I3_spurious_shortcut.pdf")
    if not os.path.exists(src_pdf):
        g_interp = _load_interp_module()
        data = json.load(open(g_interp.RES_PATH))
        g_interp.make_fig_I3(data)
    for ext in ("pdf", "png"):
        src = os.path.join(ROOT, "mSecVec", "INTERPRETABILITY", "figures", f"fig_I3_spurious_shortcut.{ext}")
        dst = os.path.join(FIG_DIR, f"fig4_spurious_shortcut.{ext}")
        shutil.copy2(src, dst)
    print(f"  [Saved] {os.path.join(FIG_DIR, 'fig4_spurious_shortcut.pdf')}")


def make_fig5_hardneg_and_ood():
    """Fig. 5 (Sec IV-A): Hard-Negative 5-Genre FPR & Multi-Class / OOD / Open-Set L5FO F1."""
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
        ("FastText_700", "FastText", C_TEAL, "xx"),
        ("TextCNN_700", "TextCNN", C_BLUE, "--"),
        ("SecVec_Released_128d", "SecVec", C_RED, ""),
    ]
    x = np.arange(len(genres))
    w = 0.16
    for i, (mkey, mlabel, col, hatch) in enumerate(methods):
        vals = [wh[mkey]["genre_fpr"][g]["fpr"] * 100.0 for g in genres]
        offset = (i - (len(methods) - 1) / 2.0) * w
        ax1.bar(
            x + offset, vals, width=w, label=mlabel, color=col,
            edgecolor="#222222", linewidth=0.55, hatch=hatch, alpha=0.92
        )
        if mkey == "SecVec_Released_128d":
            for bx in x + offset:
                ax1.text(bx + 0.05, 2.2, "0%", ha="center", va="bottom", fontsize=6.3, color=C_RED, fontweight="bold",
                         bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.85))

    ax1.set_xticks(x)
    ax1.set_xticklabels(g_labels)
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
        ("FastText", [wh["FastText_700"]["attack_macro_f1"] * 100.0, ext["FastText_700"]["f1"] * 100.0, l5["FastText_700"]["f1"] * 100.0], C_TEAL, "xx"),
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

    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics_lbls)
    ax2.set_ylabel("F1-Score (%)")
    ax2.set_ylim(0, 112)
    ax2.set_xlabel("(b) Multi-Class, OOD & Open-Set F1", fontsize=8.3, labelpad=5)
    style_ax(ax2, "y")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=True, edgecolor="#888888", fontsize=6.3, handlelength=1.2, columnspacing=0.6)

    save_fig(fig, "fig5_hardneg_and_ood")


def make_fig6_poisoning_robustness():
    """Fig. 6 (Sec V-A): Detection-Level Label Poisoning (0%-20%; 1x2 layout, 0% MSU labels)."""
    d3 = json.load(open(os.path.join(RES_DIR, "exp3_robustness.json")))
    pa = d3["part_a_detection_poisoning"]
    ratios = ["0.0", "0.01", "0.05", "0.1", "0.2"]
    x = np.arange(len(ratios))
    x_lbls = ["0", "1", "5", "10", "20"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 2.75))
    fig.subplots_adjust(wspace=0.26)

    w_det = pa["wild_github"]
    for mkey, lbl, col, ls, mk in [
        ("SecVec_Scratch_128d", "SecVec", C_RED, "-", "o"),
        ("TFIDF_LR", "TF-IDF + LR", C_PURPLE, "--", "s"),
        ("TextCNN_700", "TextCNN", C_BLUE, "-.", "^"),
    ]:
        ys = [w_det[mkey][r]["f1"] for r in ratios]
        es = [w_det[mkey][r].get("f1_std", 0.0) for r in ratios]
        ax1.errorbar(x, ys, yerr=es, color=col, linestyle=ls, marker=mk, capsize=2.0, elinewidth=0.8, label=lbl)
    ax1.set_xticks(x); ax1.set_xticklabels(x_lbls)
    ax1.set_xlabel("Label Corruption Ratio (%)")
    ax1.set_ylabel("Binary F1-Score")
    ax1.set_ylim(0.935, 1.002)
    ax1.set_title("(a) Payload Detection — Wild-GitHub", pad=5)
    style_ax(ax1, "both")
    ax1.legend(loc="lower left", frameon=True, edgecolor="#888888", fontsize=6.6)

    fh = pa["fpad_http"]
    for mkey, ds, lbl, col, ls, mk in [
        ("SecVec_HTTPMulti_Scratch", "FPAD", "SecVec (FPAD)", C_RED, "-", "o"),
        ("SecVec_HTTPMulti_Scratch", "FPAD-OOD", "SecVec (FPAD-OOD)", C_ORANGE, "--", "D"),
        ("TFIDF_LR", "FPAD", "TF-IDF + LR (FPAD)", C_PURPLE, "-", "s"),
        ("TFIDF_LR", "FPAD-OOD", "TF-IDF + LR (OOD)", "#A569BD", ":", "P"),
        ("TextCNN_WebSpotter", "FPAD", "TextCNN (FPAD)", C_BLUE, "-", "^"),
        ("TextCNN_WebSpotter", "FPAD-OOD", "TextCNN (FPAD-OOD)", C_TEAL, "-.", "v"),
    ]:
        ys = [fh[mkey][ds][r]["bin_f1"] for r in ratios]
        es = [fh[mkey][ds][r].get("bin_f1_std", 0.0) for r in ratios]
        ax2.errorbar(x, ys, yerr=es, color=col, linestyle=ls, marker=mk, capsize=1.8, elinewidth=0.75, markersize=4.0, label=lbl)
    ax2.set_xticks(x); ax2.set_xticklabels(x_lbls)
    ax2.set_xlabel("Label Corruption Ratio (%)")
    ax2.set_ylabel("Binary F1-Score")
    ax2.set_ylim(0.985, 1.002)
    ax2.set_title("(b) HTTP Detection — FPAD & FPAD-OOD", pad=5)
    style_ax(ax2, "both")
    ax2.legend(loc="lower left", ncol=2, frameon=True, edgecolor="#888888", fontsize=5.6, columnspacing=0.6, handlelength=1.4)

    save_fig(fig, "fig6_poisoning_robustness")


def make_fig7_evasion_and_twins():
    """Fig. 7 (Sec V-B): 7-Transform Adversarial Obfuscation Evasion & Syntax/Protocol Twins."""
    d3 = json.load(open(os.path.join(RES_DIR, "exp3_robustness.json")))
    ev = d3["part_c_evasion_twins"]["evasion_suite"]
    tw = d3["part_c_evasion_twins"]["protocol_twins"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 2.85), gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.subplots_adjust(wspace=0.28, top=0.78)

    tkeys = ["0_original", "1_double_url", "2_triple_url", "3_b64_json", "4_json_unicode", "5_syntax_split", "6_ghostbits_utf16", "7_soap_cdata"]
    tlbls = ["Orig", "2xURL", "3xURL", "B64-JSON", "JSON-Uni", "SynSplit", "Ghost16", "SOAP"]
    x = np.arange(len(tkeys))
    w = 0.25
    series = [
        ("Coraza_PL1", "Coraza CRS v4", C_GRAY, "//"),
        ("TextCNN_Wild", "TextCNN", C_BLUE, ".."),
        ("SecVec_Released", "SecVec", C_RED, ""),
    ]
    for i, (mkey, lbl, col, hatch) in enumerate(series):
        vals = [ev[mkey][k]["recall"] * 100.0 for k in tkeys]
        off = (i - 1.0) * w
        ax1.bar(x + off, vals, width=w, label=lbl, color=col, edgecolor="#222222", linewidth=0.5, hatch=hatch, alpha=0.92)
    ax1.set_xticks(x)
    ax1.set_xticklabels(tlbls, fontsize=6.6, rotation=20, ha="right")
    ax1.set_ylabel("Attack Detection Recall (%)")
    ax1.set_ylim(0, 110)
    ax1.set_xlabel("(a) 7-Transform Obfuscation Suite (4,000 Requests)", fontsize=8.2, labelpad=4)
    style_ax(ax1, "y")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=True, edgecolor="#888888", fontsize=6.6, handlelength=1.3, columnspacing=0.8)

    cats = ["Twin TPR", "Twin FPR\n(Lower Better)", "Twin F1"]
    x2 = np.arange(len(cats))
    w2 = 0.24
    for i, (mkey, lbl, col, hatch) in enumerate(series):
        t = tw[mkey]
        vals = [t["recall"] * 100.0, t["fpr"] * 100.0, t["f1"] * 100.0]
        off = (i - 1.0) * w2
        ax2.bar(x2 + off, vals, width=w2, label=lbl, color=col, edgecolor="#222222", linewidth=0.5, hatch=hatch, alpha=0.92)
        if mkey == "SecVec_Released":
            for bx, v in zip(x2 + off, vals):
                ax2.text(bx + (0.04 if v < 15 else 0.0), v + 2.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.3, color=C_RED, fontweight="bold",
                         bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.85))
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=7.0)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 114)
    ax2.set_xlabel("(b) Syntax/Protocol Twins (40 Cases)", fontsize=8.2, labelpad=6)
    style_ax(ax2, "y")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=True, edgecolor="#888888", fontsize=6.4, handlelength=1.2, columnspacing=0.6)

    save_fig(fig, "fig7_evasion_and_twins")


def make_fig8_whitebox_ablation():
    """Fig. 8 (Sec VI): MSU-Free Payload White-Box Feature Groups & Multi-Field HTTP Context Ablation."""
    d5 = json.load(open(os.path.join(RES_DIR, "exp5_ablation.json")))
    wp = d5["whitebox_payload_ablation"]
    hm = d5["httpmulti_ablation"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.55, 2.95), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(wspace=0.34, top=0.77)

    ab_a = [
        ("Full_128d", "Full PVec2x (128d)"),
        ("WhiteBox_Only_100d", "White-Box Only (100d)"),
        ("wo_EncodingSyntaxBalance", "w/o Encoding/Balance"),
        ("wo_PurityAndSuppressors", "w/o Purity/Suppressors"),
        ("wo_AttackPrimitives", "w/o Attack Primitives"),
        ("OpaqueSketch_Only_12d", "Sketch Only (No WB)"),
    ]
    y1 = np.arange(len(ab_a))
    h1 = 0.26
    mac_v = [wp[k]["wild_macro14"] for k, _ in ab_a]
    ood_v = [wp[k]["ext_ood_f1"] for k, _ in ab_a]
    l5_v = [wp[k]["l5fo_f1"] for k, _ in ab_a]

    ax1.barh(y1 - h1, mac_v, height=h1, color=C_RED, edgecolor="#222222", linewidth=0.45, label="Wild Mac14")
    ax1.barh(y1, ood_v, height=h1, color=C_BLUE, edgecolor="#222222", linewidth=0.45, hatch="//", label="Ext-OOD F1")
    ax1.barh(y1 + h1, l5_v, height=h1, color=C_GREEN, edgecolor="#222222", linewidth=0.45, hatch="..", label="Open-Set L5FO")
    ax1.set_yticks(y1)
    ax1.set_yticklabels([lbl for _, lbl in ab_a], fontsize=6.9)
    ax1.invert_yaxis()
    ax1.set_xlim(0.20, 1.06)
    ax1.set_xlabel("(a) Payload White-Box Feature Groups (128d PVec2x)", fontsize=8.0, labelpad=6)
    style_ax(ax1, "x")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=True, edgecolor="#888888", fontsize=6.0, handlelength=1.1, columnspacing=0.5)

    ds_list = ["FPAD", "FPAD-OOD", "CVE"]
    x2 = np.arange(len(ds_list))
    w2 = 0.24
    ctx_specs = [
        ("Full_248d_Global+Local", "Full 248d (Global+Local)", C_RED, ""),
        ("Global_Only_128d", "Global-Only (128d)", C_BLUE, "//"),
        ("Local_Only_120d", "Local-Only (120d)", C_ORANGE, ".."),
    ]
    for i, (ckey, lbl, col, hatch) in enumerate(ctx_specs):
        vals = [hm[ds][ckey]["macro_f1"] * 100.0 for ds in ds_list]
        off = (i - 1.0) * w2
        ax2.bar(x2 + off, vals, width=w2, color=col, edgecolor="#222222", linewidth=0.5, hatch=hatch, alpha=0.92, label=lbl)
        x_nudge = -0.025 if i == 0 else (0.025 if i == 2 else 0.0)
        for bx, v in zip(x2 + off, vals):
            ax2.text(bx + x_nudge, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=5.6,
                     fontweight="bold" if i == 0 else "normal", color=col if i == 0 else "#222222")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(["FPAD\n(In-Domain)", "FPAD-OOD\n(Unseen)", "CVE\n(Zero-Day)"], fontsize=7.0)
    ax2.set_ylabel("Multi-Class Macro-F1 (%)")
    ax2.set_ylim(64, 103)
    ax2.set_xlabel("(b) HTTP Request Context (HTTPMulti)", fontsize=8.0, labelpad=6)
    style_ax(ax2, "y")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=True, edgecolor="#888888", fontsize=5.9, handlelength=1.1, columnspacing=0.5)

    save_fig(fig, "fig8_whitebox_ablation")


def make_fig9_span_compactness_carriers():
    """Fig. 9 (Appendix A): Emitted Wire-Span Compactness & Native HTTP Carrier Breakdown (44,299 HTTP Alerts)."""
    audit = json.load(open(os.path.join(RES_DIR, "native_explainability_audit.json")))
    cmap = {c["name"]: c for c in audit["corpora"]}
    agg_h = audit["aggregate_http"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 2.55))
    fig.subplots_adjust(wspace=0.32)

    # ---- Panel (a): Emitted Wire-Span Compactness (IQR & Median) ----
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

    ax1.set_yticks(y1)
    ax1.set_yticklabels(http_lbls, fontsize=6.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 82)
    ax1.set_xticks([0, 20, 40, 60])
    ax1.set_xticklabels(["0%", "20%", "40%", "60%"])
    ax1.set_xlabel("Emitted Span / Full HTTP Wire Bytes (P25–P50–P75)", fontsize=7.5, labelpad=4)
    ax1.set_title("(a) Emitted Wire-Span Compactness", pad=20, fontsize=8.3)
    style_ax(ax1, "x")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, frameon=True,
               edgecolor="#888888", fontsize=6.2, handlelength=1.1, columnspacing=0.7)

    # ---- Panel (b): Per-Corpus & Aggregate HTTP Carrier Mix (44,299 HTTP Alerts) ----
    carrier_rows = [cmap[k] for k in http_order] + [agg_h]
    carrier_lbls = [
        "CVE 0-Day",
        "FPAD",
        "FPAD-OOD",
        "WCP 20k",
        f"All HTTP\n({agg_h['native_alerts']/1000:.1f}k)",
    ]
    y2 = np.arange(len(carrier_rows))

    # Subtle separator above aggregate bar
    ax2.axhspan(3.52, 4.48, color="#F4F6F7", zorder=0)
    ax2.axhline(3.52, color="#BDC3C7", linestyle="--", linewidth=0.8, zorder=1)

    series_meta = [
        ("query", "Query", C_RED),
        ("body", "Body", C_BLUE),
        ("path", "Path", C_ORANGE),
        ("other", "Other / Multi-Field", "#95A5A6"),
    ]
    for yi, row in enumerate(carrier_rows):
        tot = float(row["native_alerts"])
        cc = row["carrier_counts"]
        q = cc.get("query", 0) / tot * 100.0
        b = cc.get("body", 0) / tot * 100.0
        p = cc.get("path", 0) / tot * 100.0
        o = max(0.0, 100.0 - q - b - p)
        vals = [q, b, p, o]
        left = 0.0
        for si, ((_, lbl, col), v) in enumerate(zip(series_meta, vals)):
            ax2.barh(yi, v, left=left, height=0.56, color=col, edgecolor="white", linewidth=0.7,
                     label=lbl if yi == 0 else None, zorder=3)
            if v >= 13.0:
                ax2.text(left + v / 2.0, yi, f"{v:.1f}%", ha="center", va="center",
                         fontsize=6.1, color="white", fontweight="bold", zorder=4)
            elif v >= 8.0:
                ax2.text(left + v / 2.0, yi, f"{v:.0f}%", ha="center", va="center",
                         fontsize=5.6, color="white", fontweight="bold", zorder=4)
            left += v

    ax2.set_yticks(y2)
    ax2.set_yticklabels(carrier_lbls, fontsize=6.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax2.set_xlabel("Share of Native HTTP Alerts (%)", fontsize=7.5, labelpad=4)
    ax2.set_title("(b) Native HTTP Carrier Distribution (44,299 Alerts)", pad=20, fontsize=8.3)
    style_ax(ax2, "x")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=4, frameon=True,
               edgecolor="#888888", fontsize=5.9, handlelength=0.95, columnspacing=0.55)

    save_fig(fig, "fig9_span_compactness_carriers")


def make_fig10_latency_and_scaling():
    """Fig. 10 (Appendix B): Pure-CPU Single-Thread Latency (log scale) & Multi-Core Scaling."""
    d4 = json.load(open(os.path.join(RES_DIR, "exp4_online_monitoring.json")))
    sv_s = d4["secvec_http_single"]
    sv_p = d4["secvec_payload_single"]
    cor = d4["coraza_b12_single"]
    py = d4["python_ml_dl_single_thread"]
    sc = d4["secvec_http_scaling"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.25, 2.75))
    fig.subplots_adjust(wspace=0.28)

    items = [
        ("SecVec HTTP (P50)", sv_s["cgo_detect"]["p50_ns"] / 1e6, C_RED, ""),
        ("SecVec HTTP (Mean)", 1e3 / sv_s["cgo_detect"]["requests_per_second"], C_ORANGE, "//"),
        ("SecVec Payload", sv_p["cgo_128d"]["mean_us"] / 1e3, "#E59866", "\\\\"),
        ("TF-IDF + LR", py["TFIDF_LR"]["mean_us"] / 1e3, C_PURPLE, ".."),
        ("Bi-LSTM", py["BiLSTM_700"]["mean_us"] / 1e3, C_TEAL, "//"),
        ("Coraza CRS v4", 1e3 / cor["PL1"]["requests_per_second"], C_GRAY, "xx"),
        ("TextCNN", py["TextCNN_512d_WebSpotter"]["mean_us"] / 1e3, C_BLUE, "\\\\"),
        ("Nomic-137M (1 MSU)", py["Nomic_137M_1MSU"]["mean_us"] / 1e3, "#5499C7", ".."),
        ("WebSpotter (IG-50)", py["WebSpotter_IG50"]["mean_us"] / 1e3, "#1B4F72", "xx"),
    ]
    x = np.arange(len(items))
    vals = [it[1] for it in items]
    cols = [it[2] for it in items]
    hatches = [it[3] for it in items]
    bars = ax1.bar(x, vals, width=0.60, color=cols, edgecolor="#222222", linewidth=0.55, alpha=0.92)
    for b, h in zip(bars, hatches):
        b.set_hatch(h)
    for xi, v in zip(x, vals):
        lbl = f"{v:.2f}" if v < 1 else (f"{v:.1f}" if v < 100 else f"{v:.0f}")
        ax1.text(xi, v * 1.28, lbl, ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#111111")

    ax1.set_yscale("log")
    ax1.set_ylim(0.08, 45000)
    ax1.set_xticks(x)
    ax1.set_xticklabels([it[0] for it in items], fontsize=6.5, rotation=32, ha="right")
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
        dy = 220 if wi != 4 else 260
        ax2.text(wi, q + dy, f"{q:,.0f}", ha="center", va="bottom", fontsize=6.5, color=C_RED, fontweight="bold")
    ax2.set_xlim(0.65, 6.35)
    ax2.set_xticks(ws)
    ax2.set_xlabel("CPU Worker Threads")
    ax2.set_ylabel("Throughput (Requests / sec)")
    ax2.set_ylim(0, 6200)
    ax2.set_title("(b) Multi-Core CPU Scaling (WCP 20k)", pad=6)
    style_ax(ax2, "both")
    ax2.legend(loc="center right", bbox_to_anchor=(0.985, 0.28), ncol=1, frameon=True, edgecolor="#888888", fontsize=6.2, handlelength=1.6, framealpha=0.95)

    save_fig(fig, "fig10_latency_and_scaling")


def main():
    for old in glob.glob(os.path.join(FIG_DIR, "*")):
        if old.endswith((".pdf", ".png")):
            os.remove(old)
    print("Generating top-conference mSecVec figures...")
    make_fig1_native_explainability_corpus()
    make_fig2_monosemantic_l5fo()
    make_fig3_longdoc_and_faithfulness()
    make_fig4_spurious_shortcut()
    make_fig5_hardneg_and_ood()
    make_fig6_poisoning_robustness()
    make_fig7_evasion_and_twins()
    make_fig8_whitebox_ablation()
    make_fig9_span_compactness_carriers()
    make_fig10_latency_and_scaling()
    print("[DONE] Figures generated in", FIG_DIR)


if __name__ == "__main__":
    main()
