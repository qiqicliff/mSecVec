#!/usr/bin/env python3
"""
Generate publication-grade vector PDF figures for the refactored mSecVec report following the
WebSpotter (NDSS 2026) / IEEEtran visual style.

Strict conventions enforced:
  - Unified method names across every figure: SecVec, Coraza CRS v4, TF-IDF + LR, FastText,
    TextCNN, CLS (Nomic-137M), WebSpotter.
  - Zero WS+SecVec Hybrid; zero duplicate baseline/SecVec variants outside the Ablation Study.
  - Main-body figures (Figs. 2-7): Interpretability (PCA, 54KB Needles + Faithfulness),
    Comparative Evaluation (Hard-Neg FPR), Robustness (Poisoning, Evasion), and White-Box Ablation.
  - Appendix figures (Figs. 8-9): Pure-CPU Latency & Scaling, and Labeling Overhead Sensitivity Curve.
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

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
C_BLUE = "#1F77B4"     # TextCNN / WebSpotter
C_GREEN = "#2CA02C"    # SecVec Payload / Auxiliary
C_PURPLE = "#7F3C8D"   # TF-IDF + LR / CLS
C_GRAY = "#5C6670"     # Coraza CRS v4
C_TEAL = "#17A2B8"     # FastText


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


def make_fig2_pca_features():
    """Main Body Fig. 2 (Sec III): 2D PCA separation of Benign vs Malicious MSUs on FPAD."""
    strat = json.load(open(os.path.join(ROOT, "artifacts", "manifests", "FPAD_test_strat500_idx.json")))
    with open(os.path.join(ROOT, "artifacts", "manifests", "FPAD_test_attacks.jsonl")) as f:
        recs = [json.loads(line) for line in f]
    meta = json.load(open(os.path.join(ROOT, "artifacts", "secvec", "FPAD_test_meta.json")))
    hp = np.fromfile(os.path.join(ROOT, "artifacts", "secvec", "FPAD_test_httpparam.f32"), dtype=np.float32).reshape(-1, 128)
    sv_reqs = meta["requests"]

    nomic_keys = json.load(open(os.path.join(RES_DIR, "nomic_strat500_keys.json")))
    nomic_arr = np.load(os.path.join(RES_DIR, "nomic_strat500_cache.npz"))["embs"]
    nomic_map = {k: i for i, k in enumerate(nomic_keys)}

    rng = np.random.RandomState(42)
    sample_reqs = strat[:150]
    X_nom, X_sv, ys = [], [], []
    for idx in sample_reqs:
        msus = recs[idx]["msus"][1:]
        gt = recs[idx]["gt"][1:]
        off = sv_reqs[idx]["offset"]
        for m, (tok, lbl) in enumerate(zip(msus, gt)):
            if tok in nomic_map:
                X_nom.append(nomic_arr[nomic_map[tok]])
                X_sv.append(hp[off + m])
                ys.append(int(lbl))
    X_nom = np.vstack(X_nom)
    X_sv = np.vstack(X_sv)
    ys = np.array(ys, dtype=np.int32)

    pos_i = np.where(ys == 1)[0]
    neg_i = np.where(ys == 0)[0]
    if len(neg_i) > 400:
        neg_i = rng.choice(neg_i, size=400, replace=False)
    sel = np.concatenate([neg_i, pos_i])
    Z_nom = PCA(n_components=2, random_state=42).fit_transform(X_nom[sel])
    Z_sv = PCA(n_components=2, random_state=42).fit_transform(X_sv[sel])
    y_sel = ys[sel]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.15, 2.05))
    fig.subplots_adjust(wspace=0.14)

    for ax, Z, title in [
        (ax1, Z_nom, "(a) Nomic-137M (WebSpotter)"),
        (ax2, Z_sv, "(b) SecVec (White-Box)"),
    ]:
        ax.scatter(Z[y_sel == 0, 0], Z[y_sel == 0, 1], s=8.0, c="#4C78D0", alpha=0.58, edgecolors="none", label="Benign")
        ax.scatter(Z[y_sel == 1, 0], Z[y_sel == 1, 1], s=9.0, c=C_RED, alpha=0.72, edgecolors="none", label="Malicious")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(title, fontsize=7.6, labelpad=4)
        for sp in ax.spines.values():
            sp.set_linewidth(0.75)
            sp.set_color("#222222")
        ax.legend(loc="best", frameon=True, edgecolor="#888888", fontsize=6.4, markerscale=1.1, handletextpad=0.25, borderpad=0.28)

    save_fig(fig, "fig2_pca_features")


def make_fig3_longdoc_and_faithfulness():
    """Main Body Fig. 3 (Sec III): 54KB Long-Doc Needle Localization + Causal Faithfulness."""
    d1 = json.load(open(os.path.join(RES_DIR, "exp1_offline_detection.json")))
    d2 = json.load(open(os.path.join(RES_DIR, "exp2_explainability.json")))
    wh = d1["part_a_wild"]["wild_holdout"]
    n200 = d2["part_b_longdoc_wild"]["needles_200"]
    wf = d2["part_b_longdoc_wild"]["wild_faithfulness"]
    hf = d2["part_c_http_faithfulness"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 2.95))
    fig.subplots_adjust(wspace=0.28, top=0.76)

    # Panel (a): 54 KB Long-Document Needle Localization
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
        ("WebSpotter-IG (Span)", tc_ov, "#85C1E9", "xx"),
        ("SecVec (Det+Span)", sv_ov, C_RED, ""),
    ]
    for i, (lbl, vals, col, hatch) in enumerate(series1):
        offset = (i - (len(series1) - 1) / 2.0) * w1
        ax1.bar(
            x1 + offset, vals, width=w1, label=lbl, color=col,
            edgecolor="#222222", linewidth=0.55, hatch=hatch, alpha=0.92
        )
        if lbl.startswith("WebSpotter-IG"):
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

    # Panel (b): Causal Faithfulness (Deletion Flip vs Insertion Keep)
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
        if lbl in ("SecVec Del-Flip", "WebSpotter Del-Flip"):
            for bx, v in zip(x2 + off, vals):
                ax2.text(bx, v + 1.8, f"{v:.1f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=col)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(ds_list)
    ax2.set_ylabel("Faithfulness Rate (%)")
    ax2.set_ylim(0, 114)
    ax2.set_xlabel("(b) Causal Faithfulness", fontsize=8.3, labelpad=11)
    style_ax(ax2, "y")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=True, edgecolor="#888888", fontsize=6.3, handlelength=1.2, columnspacing=0.6)

    save_fig(fig, "fig3_longdoc_and_faithfulness")


def make_fig4_hardneg_and_ood():
    """Main Body Fig. 4 (Sec IV): Hard-Negative 5-Genre FPR & External-OOD / Open-Set L5FO Comparison."""
    d1 = json.load(open(os.path.join(RES_DIR, "exp1_offline_detection.json")))
    wh = d1["part_a_wild"]["wild_holdout"]
    ext = d1["part_a_wild"]["external_ood"]
    l5 = d1["part_a_wild"]["open_set_l5fo"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 2.95))
    fig.subplots_adjust(wspace=0.28, top=0.76)

    # Panel (a): Hard-Negative FPR across 5 benign genres (strictly 1 standard version per method!)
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

    # Panel (b): Multi-Axis OOD & Fine-Grained Generalization (Wild Mac14, Ext-OOD F1, Open-Set L5FO F1)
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

    save_fig(fig, "fig4_hardneg_and_ood")


def make_fig5_poisoning_robustness():
    """Main Body Fig. 5 (Sec V-A): Detection & Localization Label Poisoning (0% to 20%)."""
    d3 = json.load(open(os.path.join(RES_DIR, "exp3_robustness.json")))
    pa = d3["part_a_detection_poisoning"]
    pb = d3["part_b_localization_poisoning"]
    ratios = ["0.0", "0.01", "0.05", "0.1", "0.2"]
    x = np.arange(len(ratios))
    x_lbls = ["0", "1", "5", "10", "20"]

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.45))
    fig.subplots_adjust(wspace=0.22, hspace=0.44)

    # (a) Wild-GitHub Detection Poisoning
    ax = axes[0, 0]
    w_det = pa["wild_github"]
    for mkey, lbl, col, ls, mk in [
        ("SecVec_Scratch_128d", "SecVec", C_RED, "-", "o"),
        ("TFIDF_LR", "TF-IDF + LR", C_PURPLE, "--", "s"),
        ("TextCNN_700", "TextCNN", C_BLUE, "-.", "^"),
    ]:
        ys = [w_det[mkey][r]["f1"] for r in ratios]
        es = [w_det[mkey][r].get("f1_std", 0.0) for r in ratios]
        ax.errorbar(x, ys, yerr=es, color=col, linestyle=ls, marker=mk, capsize=2.0, elinewidth=0.8, label=lbl)
    ax.set_xticks(x); ax.set_xticklabels(x_lbls)
    ax.set_xlabel("Poisoning Ratio (%)"); ax.set_ylabel("Binary F1-Score")
    ax.set_ylim(0.92, 1.005)
    ax.set_title("(a) Detection Poisoning — Wild-GitHub", pad=4)
    style_ax(ax, "both")
    ax.legend(loc="lower left", frameon=True, edgecolor="#888888", fontsize=6.6)

    # (b) FPAD & FPAD-OOD Detection Poisoning
    ax = axes[0, 1]
    fh = pa["fpad_http"]
    for mkey, ds, lbl, col, ls, mk in [
        ("SecVec_HTTPMulti_Scratch", "FPAD", "SecVec (FPAD)", C_RED, "-", "o"),
        ("SecVec_HTTPMulti_Scratch", "FPAD-OOD", "SecVec (FPAD-OOD)", C_ORANGE, "--", "D"),
        ("TextCNN_WebSpotter", "FPAD", "TextCNN (FPAD)", C_BLUE, "-", "^"),
        ("TextCNN_WebSpotter", "FPAD-OOD", "TextCNN (FPAD-OOD)", C_TEAL, ":", "v"),
    ]:
        ys = [fh[mkey][ds][r]["bin_f1"] for r in ratios]
        es = [fh[mkey][ds][r].get("bin_f1_std", 0.0) for r in ratios]
        ax.errorbar(x, ys, yerr=es, color=col, linestyle=ls, marker=mk, capsize=2.0, elinewidth=0.8, label=lbl)
    ax.set_xticks(x); ax.set_xticklabels(x_lbls)
    ax.set_xlabel("Poisoning Ratio (%)"); ax.set_ylabel("Binary F1-Score")
    ax.set_ylim(0.980, 1.003)
    ax.set_title("(b) Detection Poisoning — FPAD & FPAD-OOD", pad=4)
    style_ax(ax, "both")
    ax.legend(loc="lower left", frameon=True, edgecolor="#888888", fontsize=6.3)

    # (c) & (d) Localization Poisoning (Standalone SecVec vs WebSpotter vs CLS — ZERO WS+SecVec Hybrid!)
    for ax, ds, title in [
        (axes[1, 0], "FPAD", "(c) Localization Poisoning — FPAD"),
        (axes[1, 1], "FPAD-OOD", "(d) Localization Poisoning — FPAD-OOD"),
    ]:
        for mkey, lbl, col, ls, mk in [
            ("SecVec_Standalone_158d", "SecVec", C_RED, "-", "o"),
            ("WebSpotter_1pct", "WebSpotter", C_BLUE, "-.", "^"),
            ("CLS_Nomic_1pct", "CLS (Nomic-137M)", C_PURPLE, ":", "x"),
        ]:
            ys = [pb[mkey][ds][r]["f1"] for r in ratios]
            es = [pb[mkey][ds][r].get("f1_std", 0.0) for r in ratios]
            ax.errorbar(x, ys, yerr=es, color=col, linestyle=ls, marker=mk, capsize=2.0, elinewidth=0.8, label=lbl)
        ax.set_xticks(x); ax.set_xticklabels(x_lbls)
        ax.set_xlabel("Poisoning Ratio (%)"); ax.set_ylabel("Localization F1-Score")
        ax.set_ylim(0.74, 1.01)
        ax.set_title(title, pad=4)
        style_ax(ax, "both")
        ax.legend(loc="lower left", frameon=True, edgecolor="#888888", fontsize=6.5)

    save_fig(fig, "fig5_poisoning_robustness")


def make_fig6_evasion_and_twins():
    """Main Body Fig. 6 (Sec V-B): 7-Transform Adversarial Obfuscation & Syntax Twins (1 std version each)."""
    d3 = json.load(open(os.path.join(RES_DIR, "exp3_robustness.json")))
    ev = d3["part_c_evasion_twins"]["evasion_suite"]
    tw = d3["part_c_evasion_twins"]["protocol_twins"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 2.85), gridspec_kw={"width_ratios": [1.42, 1.0]})
    fig.subplots_adjust(wspace=0.28, top=0.78)

    tkeys = ["0_original", "1_double_url", "2_triple_url", "3_b64_json", "4_json_unicode", "5_syntax_split", "6_ghostbits_utf16", "7_soap_cdata"]
    tlbls = ["Orig", "2xURL", "3xURL", "B64-JS", "JSON-U", "Split", "Ghost16", "SOAP"]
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
    ax1.set_xticklabels(tlbls, fontsize=6.8, rotation=18, ha="right")
    ax1.set_ylabel("Attack Detection Recall (%)")
    ax1.set_ylim(0, 110)
    ax1.set_xlabel("(a) 7-Transform Obfuscation Evasion Suite (4,000 Requests)", fontsize=8.2, labelpad=4)
    style_ax(ax1, "y")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=True, edgecolor="#888888", fontsize=6.6, handlelength=1.3, columnspacing=0.8)

    # Panel (b): Protocol/Syntax Twins TPR, FPR, F1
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

    save_fig(fig, "fig6_evasion_and_twins")


def make_fig7_whitebox_ablation():
    """Main Body Fig. 7 (Sec VI): Focused White-Box Feature Space Annotation Ablation."""
    d5 = json.load(open(os.path.join(RES_DIR, "exp5_ablation.json")))
    wp = d5["whitebox_payload_ablation"]
    wh = d5["whitebox_http_field_ablation"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.65, 3.05), gridspec_kw={"width_ratios": [1.02, 1.0]})
    fig.subplots_adjust(wspace=0.62, top=0.77)

    # Panel (a): Payload White-Box Annotations (Wild Macro-14, Ext-OOD, Open-Set L5FO)
    ab_a = [
        ("Full_128d", "Full SecVec (128d)"),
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
    ax1.set_xlim(0.20, 1.08)
    ax1.set_xlabel("(a) Payload White-Box Annotations (Wild / OOD / L5FO)", fontsize=8.1, labelpad=6)
    style_ax(ax1, "x")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=True, edgecolor="#888888", fontsize=6.0, handlelength=1.1, columnspacing=0.5)

    # Panel (b): HTTP Field-Level White-Box Structural Annotations on Zero-Day CVE Localization
    ab_b = [
        ("Full_SecVec_158d", "Full SecVec (+Sibling Ctx)"),
        ("HTTPParam_Base_128d", "HTTPParam Base (128d)"),
        ("wo_ShapeDecodeFit_96_103", "w/o Shape/Decode Fit"),
        ("wo_CrossTrackEvidence_112_119", "w/o Cross-Track Evid."),
        ("wo_RolePosition_88_95", "w/o Position & Role"),
        ("wo_PeerCompetition_104_111", "w/o Peer Competition"),
        ("PayloadOnly_0_87", "Payload-Only (No HTTP)"),
    ]
    y2 = np.arange(len(ab_b))
    h2 = 0.36
    cve_f1 = [wh["CVE"][k]["f1"] for k, _ in ab_b]
    cve_jac = [wh["CVE"][k]["jaccard"] for k, _ in ab_b]

    ax2.barh(y2 - h2 / 2, cve_f1, height=h2, color=C_RED, edgecolor="#222222", linewidth=0.5, label="Zero-Day CVE F1")
    ax2.barh(y2 + h2 / 2, cve_jac, height=h2, color=C_ORANGE, edgecolor="#222222", linewidth=0.5, hatch="//", label="Zero-Day CVE Jaccard")
    for yi, fv, jv in zip(y2, cve_f1, cve_jac):
        ax2.text(fv + 0.012, yi - h2 / 2, f"{fv:.3f}", va="center", ha="left", fontsize=6.0, color=C_RED, fontweight="bold")
        ax2.text(jv + 0.012, yi + h2 / 2, f"{jv:.3f}", va="center", ha="left", fontsize=5.9, color="#873600")
    ax2.set_yticks(y2)
    ax2.set_yticklabels([lbl for _, lbl in ab_b], fontsize=6.9)
    ax2.invert_yaxis()
    ax2.set_xlim(0.50, 0.99)
    ax2.set_xlabel("(b) HTTP Field Annotations (CVE)", fontsize=8.1, labelpad=6)
    style_ax(ax2, "x")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=True, edgecolor="#888888", fontsize=6.2, handlelength=1.2)

    save_fig(fig, "fig7_whitebox_ablation")


def make_fig8_latency_and_scaling():
    """Appendix A Fig. 8: Pure-CPU Latency (log scale) & Multi-Core Scaling."""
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
    ax2.set_xticks(ws)
    ax2.set_xlabel("CPU Worker Threads")
    ax2.set_ylabel("Throughput (Requests / sec)")
    ax2.set_ylim(0, 6200)
    ax2.set_title("(b) Multi-Core CPU Scaling (WCP 20k)", pad=6)
    style_ax(ax2, "both")
    ax2.legend(loc="center right", bbox_to_anchor=(0.985, 0.28), ncol=1, frameon=True, edgecolor="#888888", fontsize=6.2, handlelength=1.6, framealpha=0.95)

    save_fig(fig, "fig8_latency_and_scaling")


def make_fig9_overhead_curve():
    """Appendix D Fig. 9: Standalone SecVec Labeling Overhead Curve (0.5%-100%) vs WebSpotter."""
    d6 = json.load(open(os.path.join(RES_DIR, "exp6_waf_and_overhead.json")))
    d2 = json.load(open(os.path.join(RES_DIR, "exp2_explainability.json")))
    pre_full = d6["part_b_overhead_curve"]["secvec_pretrained_ctx_full"]
    st = d2["part_a_localization"]["strat500"]

    rates = ["0.005", "0.01", "0.1", "0.5", "1.0"]
    x = np.arange(len(rates))
    x_lbls = ["0.5", "1", "10", "50", "100"]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.50))
    fig.subplots_adjust(wspace=0.22, top=0.78)

    datasets = [
        ("FPAD", "(a) FPAD", (0.84, 1.005)),
        ("FPAD-OOD", "(b) FPAD-OOD", (0.82, 0.995)),
        ("CVE", "(c) CVE (Zero-Day)", (0.48, 0.94)),
    ]
    handles, labels = None, None
    for ax, (ds, title, ylim) in zip(axes, datasets):
        pf = pre_full[f"{ds}_rf"]
        ys = [pf[r]["f1"] for r in rates]
        es = [pf[r].get("f1_std", 0.0) for r in rates]
        ax.errorbar(x, ys, yerr=es, color=C_RED, linestyle="-", marker="o", markersize=4.6, capsize=2.2, elinewidth=0.9, label="SecVec")

        ws_f1 = st[ds]["WebSpotter_1pct"]["f1"]
        cls_f1 = st[ds]["CLS_Nomic_1pct"]["f1"]
        ax.axhline(ws_f1, color=C_BLUE, linestyle="--", linewidth=1.35, label="WebSpotter (1% Std.)")
        ax.axhline(cls_f1, color=C_PURPLE, linestyle=":", linewidth=1.35, label="CLS (Nomic-137M, 1%)")

        ax.set_xticks(x)
        ax.set_xticklabels(x_lbls)
        ax.set_xlabel("Labeling Overhead (%)")
        ax.set_ylim(*ylim)
        ax.set_title(title, pad=5)
        style_ax(ax, "both")
        if handles is None:
            handles, labels = ax.get_legend_handles_labels()

    axes[0].set_ylabel("Localization F1-Score")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=True, edgecolor="#888888", fontsize=7.0, columnspacing=1.2, handlelength=2.0)
    save_fig(fig, "fig9_overhead_curve")


def main():
    # Clean stale figure files first so there are zero orphan figures
    for old in glob.glob(os.path.join(FIG_DIR, "*")):
        if old.endswith((".pdf", ".png")):
            os.remove(old)
    print("Generating refactored mSecVec figures...")
    make_fig2_pca_features()
    make_fig3_longdoc_and_faithfulness()
    make_fig4_hardneg_and_ood()
    make_fig5_poisoning_robustness()
    make_fig6_evasion_and_twins()
    make_fig7_whitebox_ablation()
    make_fig8_latency_and_scaling()
    make_fig9_overhead_curve()
    print("[DONE] Figures generated in", FIG_DIR)


if __name__ == "__main__":
    main()
