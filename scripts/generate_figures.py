#!/usr/bin/env python3
"""
Generate publication-grade vector PDF/PNG figures for the mSecVec evaluation report.

Clean sequential numbering matching tex/main.tex (7 figures total, zero redundancy):
  Fig. 1 (Sec. III-A): Full-Corpus Native SecVec Interpretability Audit (45,966 Alerts, 0% MSU Labels)
  Fig. 2 (Sec. III-B): Global White-Box Monosemanticity & Open-Set L5FO TreeSHAP (INTERPRETABILITY I2)
  Fig. 3 (Sec. V-A)  : Detection-Level Label Poisoning Robustness (Raw F1 & Causal Attribution Verification)
  Fig. 4 (Sec. V-B)  : Causally Verified 7-Transform Obfuscation Evasion & Paired Benign-Wrapper / Syntax Twins
  Fig. 5 (Sec. VI)   : Core-Module Ablation (F1 & FPR across Wild-GitHub, WCP Multi-Site, and Evasion Suite)
  Fig. 6 (Appendix A): Native Emitted Wire-Span Compactness & HTTP Carrier Breakdown (44,299 HTTP Alerts)
  Fig. 7 (Appendix B): Pure-CPU Single-Thread Latency & Multi-Core Scaling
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


def make_fig3_poisoning_robustness():
    """Fig. 3 (Sec V-A): Label Poisoning Robustness (0%-20%) on Wild-GitHub & Multi-Site WCP (Unseen Sites)."""
    d3 = json.load(open(os.path.join(RES_DIR, "exp3_robustness.json")))
    ca = json.load(open(os.path.join(RES_DIR, "causal_grounded_audit.json")))
    w_det = d3["part_a_detection_poisoning"]["wild_github"]
    wcp_p = ca["part2_wcp_poisoning"]
    ratios = ["0.0", "0.01", "0.05", "0.1", "0.2"]
    x = np.arange(len(ratios))
    x_lbls = ["0", "1", "5", "10", "20"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.45, 3.05))
    fig.subplots_adjust(wspace=0.26, top=0.73)

    # Panel (a): Wild-GitHub Payload Poisoning (0%-20%)
    wild_specs = [
        ("SecVec_Scratch_128d", "SecVec 128d (C-Rec@20%: 0.193)", C_RED, "-", "o", 0.0005),
        ("TFIDF_LR", "TF-IDF + LR (C-Rec@20%: 0.000)", C_PURPLE, "--", "s", -0.0030),
        ("TextCNN_700", "TextCNN (C-Rec@20%: 0.000)", C_BLUE, "-.", "^", 0.0032),
    ]
    for mkey, lbl, col, ls, mk, y_off in wild_specs:
        ys = [w_det[mkey][r]["f1"] for r in ratios]
        es = [w_det[mkey][r].get("f1_std", 0.0) for r in ratios]
        ax1.errorbar(x, ys, yerr=es, color=col, linestyle=ls, marker=mk, capsize=2.0, elinewidth=0.8, label=lbl)
        ax1.text(x[-1] + 0.10, ys[-1] + y_off, f"{ys[-1]:.3f}", ha="left", va="center",
                 fontsize=5.7, fontweight="bold", color=col,
                 bbox=dict(facecolor="white", edgecolor="none", pad=0.12, alpha=0.90))
    ax1.set_xticks(x); ax1.set_xticklabels(x_lbls)
    ax1.set_xlim(-0.22, 4.78)
    ax1.set_xlabel("(a) Wild-GitHub Payload Poisoning Ratio (%)", fontsize=7.9, labelpad=4)
    ax1.set_ylabel("Binary F1-Score")
    ax1.set_ylim(0.935, 1.002)
    style_ax(ax1, "both")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=1, frameon=True,
               edgecolor="#888888", fontsize=5.6, handlelength=1.6)

    # Panel (b): WCP Site-Disjoint Multi-Field HTTP Poisoning (0%-20%, 275 Train -> 268 Unseen Sites)
    sv_cr = wcp_p["SecVec_HTTPMulti_248d"]["0.2"]["c_rec"]
    tf_cr = wcp_p["TFIDF_LR"]["0.2"]["c_rec"]
    tc_cr = wcp_p["TextCNN_700"]["0.2"]["c_rec"]
    nat_f1 = wcp_p["SecVec_Native"]["f1"]
    nat_cr = wcp_p["SecVec_Native"]["c_rec"]
    wcp_specs = [
        ("SecVec_HTTPMulti_248d", f"SecVec 248d (C-Rec@20%: {sv_cr:.3f})", C_RED, "-", "o", 0.0012),
        ("TFIDF_LR", f"TF-IDF + LR (C-Rec@20%: {tf_cr:.3f})", C_PURPLE, "--", "s", 0.0024),
        ("TextCNN_700", f"TextCNN (C-Rec@20%: {tc_cr:.3f})", C_BLUE, "-.", "^", -0.0022),
    ]
    for mkey, lbl, col, ls, mk, y_off in wcp_specs:
        ys = [wcp_p[mkey][r]["f1"] for r in ratios]
        es = [wcp_p[mkey][r].get("f1_std", 0.0) for r in ratios]
        ax2.errorbar(x, ys, yerr=es, color=col, linestyle=ls, marker=mk, capsize=2.0, elinewidth=0.8, label=lbl)
        ax2.text(x[-1] + 0.10, ys[-1] + y_off, f"{ys[-1]:.3f}", ha="left", va="center",
                 fontsize=5.7, fontweight="bold", color=col,
                 bbox=dict(facecolor="white", edgecolor="none", pad=0.12, alpha=0.90))
    ax2.axhline(nat_f1, color=C_EMERALD, linestyle=":", linewidth=1.25,
                label=f"SecVec Native (0% train, C-Rec: {nat_cr:.3f})")
    ax2.set_xticks(x); ax2.set_xticklabels(x_lbls)
    ax2.set_xlim(-0.22, 4.78)
    ax2.set_xlabel("(b) WCP Unseen-Site HTTP Poisoning Ratio (%)", fontsize=7.9, labelpad=4)
    ax2.set_ylabel("Binary F1-Score")
    ax2.set_ylim(0.935, 1.002)
    style_ax(ax2, "both")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=1, frameon=True,
               edgecolor="#888888", fontsize=5.35, handlelength=1.6)

    save_fig(fig, "fig3_poisoning_robustness")


def make_fig4_evasion_and_twins():
    """Fig. 4 (Sec V-B): Causally Verified 7-Transform Obfuscation Evasion & Paired Wrapper/Twin FPR."""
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

    save_fig(fig, "fig4_evasion_and_twins")


def make_fig5_whitebox_ablation():
    """Fig. 5 (Sec VI): Core-Module Ablation (Standard F1 & FPR across Wild-GitHub, WCP Multi-Site, Evasion Suite)."""
    sa = json.load(open(os.path.join(RES_DIR, "strict_ablation.json")))
    pa = sa["panel_a_native_pipeline"]
    pb_w = sa["panel_b_representation"]["wild_github"]
    pb_h = sa["panel_b_representation"]["http_wcp_evasion"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.65, 3.05), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(wspace=0.28, top=0.77)

    # Panel (a): Native Runtime Pipeline Module Ablation (F1 %)
    ds_keys = ["wild_github", "wcp_multisite", "evasion_suite"]
    ds_lbls = ["Wild-GitHub\n(3,554)", "WCP Multi-Site\n(4,000)", "Evasion Suite\n(8,000)"]
    pipe_specs = [
        ("full_native", "Full SecVec", C_RED, ""),
        ("wo_zero_truncation", "w/o Zero-Truncation", C_BLUE, "//"),
        ("wo_screening_context", "w/o Screening & Ctx", C_TEAL, ".."),
        ("wo_multifield_http", "w/o Multi-Field HTTP", C_ORANGE, "xx"),
        ("wo_recursive_decoding", "w/o Rec. Decoding", C_PURPLE, "\\\\"),
    ]
    x1 = np.array([0.0, 1.38, 2.85])
    w1 = 0.21
    for idx_ds, dk in enumerate(ds_keys):
        present = [(k, lbl, col, h) for (k, lbl, col, h) in pipe_specs if k in pa[dk]]
        m = len(present)
        for j, (k, lbl, col, h) in enumerate(present):
            val = pa[dk][k]["f1"] * 100.0
            bx = x1[idx_ds] + (j - (m - 1) / 2.0) * w1
            ax1.bar(
                bx, val, width=w1 * 0.88, color=col, edgecolor="#222222", linewidth=0.45,
                hatch=h, alpha=0.93, label=lbl if idx_ds == 1 else None,
            )
            xn = -0.025 if (idx_ds > 0 and j == 0) else (0.025 if (idx_ds > 0 and j == 1) else 0.0)
            ax1.text(
                bx + xn, val + 1.6, f"{val:.1f}", ha="center", va="bottom", fontsize=4.9,
                fontweight="bold" if k == "full_native" else "normal",
                color=C_RED if k == "full_native" else "#222222",
            )

    ax1.set_xticks(x1)
    ax1.set_xticklabels(ds_lbls, fontsize=6.9)
    ax1.set_ylabel("Detection F1 (%)")
    ax1.set_ylim(0, 113.0)
    ax1.set_xlabel("(a) Native Pipeline Modules (F1)", fontsize=7.8, labelpad=6)
    style_ax(ax1, "y")
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=3, frameon=True,
        edgecolor="#888888", fontsize=5.4, handlelength=1.0, columnspacing=0.45,
    )

    # Panel (b): White-Box Feature Representation Ablation (F1 & FPR %)
    grp_lbls = ["Wild-GH\nF1 ↑", "WCP\nF1 ↑", "Wild-GH\nFPR ↓", "WCP\nFPR ↓", "Evasion\nFPR ↓"]
    rep_specs = [
        ("full_whitebox", "Full White-Box", C_RED, ""),
        ("wo_local_context", "w/o Local Field Ctx", C_BLUE, "//"),
        ("wo_whitebox_sketch", "w/o White-Box (Sketch)", C_AMBER, "xx"),
    ]
    x2 = np.arange(len(grp_lbls)) * 1.12
    w2 = 0.28
    data_b = [
        [("full_whitebox", pb_w["full_whitebox"]["f1"] * 100.0), ("wo_whitebox_sketch", pb_w["wo_whitebox_sketch"]["f1"] * 100.0)],
        [("full_whitebox", pb_h["full_whitebox"]["wcp"]["f1"] * 100.0), ("wo_local_context", pb_h["wo_local_context"]["wcp"]["f1"] * 100.0), ("wo_whitebox_sketch", pb_h["wo_whitebox_sketch"]["wcp"]["f1"] * 100.0)],
        [("full_whitebox", pb_w["full_whitebox"]["fpr"] * 100.0), ("wo_whitebox_sketch", pb_w["wo_whitebox_sketch"]["fpr"] * 100.0)],
        [("full_whitebox", pb_h["full_whitebox"]["wcp"]["fpr"] * 100.0), ("wo_local_context", pb_h["wo_local_context"]["wcp"]["fpr"] * 100.0), ("wo_whitebox_sketch", pb_h["wo_whitebox_sketch"]["wcp"]["fpr"] * 100.0)],
        [("full_whitebox", pb_h["full_whitebox"]["evasion"]["fpr"] * 100.0), ("wo_local_context", pb_h["wo_local_context"]["evasion"]["fpr"] * 100.0), ("wo_whitebox_sketch", pb_h["wo_whitebox_sketch"]["evasion"]["fpr"] * 100.0)],
    ]
    spec_map = {k: (lbl, col, h) for k, lbl, col, h in rep_specs}
    labeled = set()
    for gi, items in enumerate(data_b):
        m = len(items)
        for j, (k, val) in enumerate(items):
            lbl, col, h = spec_map[k]
            bx = x2[gi] + (j - (m - 1) / 2.0) * w2
            use_lbl = lbl if k not in labeled else None
            labeled.add(k)
            ax2.bar(
                bx, val, width=w2 * 0.88, color=col, edgecolor="#222222", linewidth=0.45,
                hatch=h, alpha=0.93, label=use_lbl,
            )
            xn = 0.0
            if gi == 1:
                xn = -0.12 if j == 0 else (0.08 if j == 1 else 0.05)
            elif gi == 3:
                xn = -0.10 if j == 0 else (0.06 if j == 1 else 0.0)
            ax2.text(
                bx + xn, val + 1.8, f"{val:.1f}", ha="center", va="bottom", fontsize=4.8,
                fontweight="bold" if k == "full_whitebox" else "normal",
                color=C_RED if k == "full_whitebox" else "#222222",
            )

    ax2.axvline(1.68, color="#888888", linestyle=":", linewidth=0.9, zorder=1)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(grp_lbls, fontsize=6.5)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 113.0)
    ax2.set_xlabel("(b) White-Box Features (F1 & FPR)", fontsize=7.8, labelpad=6)
    style_ax(ax2, "y")
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=2, frameon=True,
        edgecolor="#888888", fontsize=5.5, handlelength=1.0, columnspacing=0.45,
    )

    save_fig(fig, "fig5_whitebox_ablation")


def make_fig6_span_compactness_carriers():
    """Fig. 6 (Appendix A): Emitted Wire-Span Compactness & Native HTTP Carrier Breakdown (44,299 HTTP Alerts)."""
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

    save_fig(fig, "fig6_span_compactness_carriers")


def make_fig7_latency_and_scaling():
    """Fig. 7 (Appendix B): Pure-CPU Single-Thread Latency (log scale) & Multi-Core Scaling."""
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

    save_fig(fig, "fig7_latency_and_scaling")


def main():
    for old in glob.glob(os.path.join(FIG_DIR, "*")):
        if old.endswith((".pdf", ".png")):
            os.remove(old)
    print("Generating top-conference mSecVec figures (7 figures, zero redundancy)...")
    make_fig1_native_explainability_corpus()
    make_fig2_monosemantic_l5fo()
    make_fig3_poisoning_robustness()
    make_fig4_evasion_and_twins()
    make_fig5_whitebox_ablation()
    make_fig6_span_compactness_carriers()
    make_fig7_latency_and_scaling()
    print("[DONE] Figures generated in", FIG_DIR)


if __name__ == "__main__":
    main()
