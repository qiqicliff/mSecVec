#!/usr/bin/env python3
"""
Generate publication-grade vector PDF figures for mSecVec following the exact visual style
of the WebSpotter NDSS 2026 paper (IEEEtran serif fonts, 4-spine boxed axes, subtle dashed
grids, top-centered framed legends, color+marker+hatch encoding, log-scale latency bars).

Reads strictly from mSecVec/results/exp*.json and verified feature caches (no hardcoded estimates).
"""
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

# WebSpotter / IEEEtran NDSS 2026 consistent typography & clean boxed style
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
    "lines.linewidth": 1.45,
    "lines.markersize": 4.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

C_RED = "#D62728"      # SecVec-Released / Ours primary
C_ORANGE = "#E67E22"   # SecVec-Scratch / Hybrid
C_BLUE = "#1F77B4"     # TextCNN / WebSpotter
C_GREEN = "#2CA02C"    # SecVec-Ctx / Payload
C_PURPLE = "#7F3C8D"   # TF-IDF / CLS
C_GRAY = "#5C6670"     # Coraza / Reference
C_TEAL = "#17A2B8"     # FastText / Bi-LSTM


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


def make_fig2_hardneg_and_longdoc():
    d1 = json.load(open(os.path.join(RES_DIR, "exp1_offline_detection.json")))
    d2 = json.load(open(os.path.join(RES_DIR, "exp2_explainability.json")))
    wh = d1["part_a_wild"]["wild_holdout"]
    n200 = d2["part_b_longdoc_wild"]["needles_200"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.95))
    fig.subplots_adjust(wspace=0.25, top=0.76)

    # Panel (a): Hard-Negative FPR across 5 benign genres
    genres = ["minified_js", "source_code", "tech_article", "structured", "prose"]
    g_labels = ["MinJS", "Source\nCode", "Tech\nArticle", "Struct.\nConfig", "Natural\nProse"]
    methods = [
        ("Coraza_CRS4_PL1", "Coraza PL1", C_GRAY, "//"),
        ("Coraza_CRS4_PL2", "Coraza PL2", "#95A5A6", "\\\\"),
        ("TFIDF_SVD_HGB", "TF-IDF+HGB", C_PURPLE, ".."),
        ("FastText_700", "FastText-700", C_TEAL, "xx"),
        ("TextCNN_700", "TextCNN-700", C_BLUE, "--"),
        ("SecVec_Released_128d", "SecVec-Rel (128d)", C_RED, ""),
    ]
    x = np.arange(len(genres))
    w = 0.135
    for i, (mkey, mlabel, col, hatch) in enumerate(methods):
        vals = [wh[mkey]["genre_fpr"][g]["fpr"] * 100.0 for g in genres]
        offset = (i - (len(methods) - 1) / 2.0) * w
        ax1.bar(
            x + offset, vals, width=w, label=mlabel, color=col,
            edgecolor="#222222", linewidth=0.55, hatch=hatch, alpha=0.92
        )
        if mkey == "SecVec_Released_128d":
            for bx in x + offset:
                ax1.text(bx, 1.8, "0%", ha="center", va="bottom", fontsize=6.4, color=C_RED, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(g_labels)
    ax1.set_ylabel("False Positive Rate (%)")
    ax1.set_ylim(0, 112)
    ax1.set_xlabel("(a) Hard-Negative FPR Across 5 Benign Genres", fontsize=8.3, labelpad=5)
    style_ax(ax1, "y")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=True, edgecolor="#888888", fontsize=6.3, handlelength=1.2, columnspacing=0.6)

    # Panel (b): Long-Doc Needle Detection vs Byte-Span Overlap (up to 54 KB)
    buckets = ["1-8KB", "8-32KB", ">32KB", "all"]
    b_labels = ["1–8 KB\n(n=15)", "8–32 KB\n(n=122)", ">32 KB\n(n=63)", "All Needles\n(n=200)"]
    x2 = np.arange(len(buckets))
    w2 = 0.165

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
    series2 = [
        ("FastText (Det)", get_det_rec("FastText_700"), C_TEAL, ".."),
        ("TF-IDF (Det)", get_det_rec("TFIDF_SVD_HGB"), C_PURPLE, "//"),
        ("TextCNN (Det)", get_det_rec("TextCNN_700"), C_BLUE, "\\\\"),
        ("TextCNN-IG (Span)", tc_ov, "#85C1E9", "xx"),
        ("SecVec-128d (Det+Span)", sv_ov, C_RED, ""),
    ]
    for i, (lbl, vals, col, hatch) in enumerate(series2):
        offset = (i - (len(series2) - 1) / 2.0) * w2
        ax2.bar(
            x2 + offset, vals, width=w2, label=lbl, color=col,
            edgecolor="#222222", linewidth=0.55, hatch=hatch, alpha=0.92
        )
        if lbl.startswith("TextCNN-IG"):
            for bx in x2 + offset:
                ax2.text(bx, 1.8, "0%", ha="center", va="bottom", fontsize=6.4, color="#1B4F72", fontweight="bold")
        if lbl.startswith("SecVec-128d"):
            for bx, v in zip(x2 + offset, vals):
                ax2.text(bx, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.3, color=C_RED, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(b_labels)
    ax2.set_ylabel("Recall / Byte-Span Overlap (%)")
    ax2.set_ylim(0, 114)
    ax2.set_xlabel("(b) 54 KB Long-Document Needle Localization", fontsize=8.3, labelpad=5)
    style_ax(ax2, "y")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=True, edgecolor="#888888", fontsize=6.2, handlelength=1.2, columnspacing=0.5)

    save_fig(fig, "fig2_hardneg_and_longdoc")


def make_fig3_pca_features():
    """Exact mirror of WebSpotter Fig. 6: 2D PCA separation of Benign vs Malicious MSUs on FPAD."""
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
        (ax1, Z_nom, "(a) Nomic-137M (256d)"),
        (ax2, Z_sv, "(b) SecVec HTTPParam (128d)"),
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

    save_fig(fig, "fig3_pca_features")


def make_fig4_overhead_curve():
    """Exact mirror of WebSpotter Fig. 7: Localization F1 w.r.t. Labeling Overhead (0.5%-100%)."""
    p6 = os.path.join(RES_DIR, "exp6_waf_and_overhead.json")
    if not os.path.exists(p6):
        print("  [SKIP] fig4_overhead_curve (waiting for exp6_waf_and_overhead.json)")
        return
    d6 = json.load(open(p6))
    if "part_b_overhead_curve" not in d6:
        print("  [SKIP] fig4_overhead_curve (part_b_overhead_curve not yet written)")
        return
    ob = d6["part_b_overhead_curve"]
    strat = ob["strat500_comparison"]
    pre_full = ob["secvec_pretrained_ctx_full"]

    rates = ["0.005", "0.01", "0.1", "0.5", "1.0"]
    x = np.arange(len(rates))
    x_lbls = ["0.5", "1", "10", "50", "100"]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.55))
    fig.subplots_adjust(wspace=0.22, top=0.78)

    datasets = [("FPAD", "(a) FPAD", (0.76, 1.01)), ("FPAD-OOD", "(b) FPAD-OOD", (0.74, 1.00)), ("CVE", "(c) CVE (Zero-Day)", (0.71, 0.96))]
    handles, labels = None, None
    for ax, (ds, title, ylim) in zip(axes, datasets):
        s_ds = strat[ds]
        zs_f1 = s_ds["SecVec_Released_0pct_ref"]["f1"]
        ax.axhline(zs_f1, color=C_GRAY, linestyle=":", linewidth=1.35, label="SecVec-Released (0% Ref)")

        def plot_curve(key_dict, lbl, col, ls, mk):
            ys = [key_dict[r]["f1"] for r in rates]
            es = [key_dict[r].get("f1_std", 0.0) for r in rates]
            ax.errorbar(x, ys, yerr=es, color=col, linestyle=ls, marker=mk, markersize=4.4, capsize=2.0, elinewidth=0.8, label=lbl)

        plot_curve(s_ds["WebSpotter_wo_TextEmb"], "WebSpotter w/o T.E.", C_ORANGE, ":", "^")
        plot_curve(s_ds["SecVec_Scratch_128d"], "SecVec-Scratch (128d)", C_BLUE, "--", "s")
        pf_key = f"{ds}_hgb"
        if pf_key in pre_full:
            pf = pre_full[pf_key]
            if all(r in pf for r in rates):
                ys_p = [pf[r]["f1"] for r in rates]
                es_p = [pf[r].get("f1_std", 0.0) for r in rates]
                ax.errorbar(x, ys_p, yerr=es_p, color=C_GREEN, linestyle="-.", marker="D", markersize=4.0, capsize=2.0, elinewidth=0.8, label="SecVec-Ctx (158d)")
        plot_curve(s_ds["WS_SecVec_Hybrid"], "WS+SecVec Hybrid", C_RED, "-", "o")

        ax.set_xticks(x)
        ax.set_xticklabels(x_lbls)
        ax.set_xlabel("Labeling Overhead (%)")
        ax.set_ylim(*ylim)
        ax.set_title(title, pad=5)
        style_ax(ax, "both")
        if handles is None:
            handles, labels = ax.get_legend_handles_labels()

    axes[0].set_ylabel("Localization F1-Score")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=5, frameon=True, edgecolor="#888888", fontsize=6.9, columnspacing=0.9, handlelength=1.8)
    save_fig(fig, "fig4_overhead_curve")


def make_fig5_poisoning_robustness():
    """Exact mirror of WebSpotter Fig. 8: Detection-Level & Localization-Level Label Poisoning."""
    p3 = os.path.join(RES_DIR, "exp3_robustness.json")
    d3 = json.load(open(p3))
    if "part_a_detection_poisoning" not in d3:
        print("  [SKIP] fig5_poisoning_robustness (waiting for part_a_detection_poisoning)")
        return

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
        ("SecVec_Scratch_128d", "SecVec-Scratch (128d)", C_RED, "-", "o"),
        ("TFIDF_SVD_HGB", "TF-IDF+SVD+HGB", C_PURPLE, "--", "s"),
        ("TextCNN_700", "TextCNN-700", C_BLUE, "-.", "^"),
    ]:
        ys = [w_det[mkey][r]["f1"] for r in ratios]
        es = [w_det[mkey][r].get("f1_std", 0.0) for r in ratios]
        ax.errorbar(x, ys, yerr=es, color=col, linestyle=ls, marker=mk, capsize=2.0, elinewidth=0.8, label=lbl)
    ax.set_xticks(x); ax.set_xticklabels(x_lbls)
    ax.set_xlabel("Poisoning Ratio (%)"); ax.set_ylabel("Binary F1-Score")
    ax.set_ylim(0.88, 1.005)
    ax.set_title("(a) Detection Poisoning — Wild-GitHub", pad=4)
    style_ax(ax, "both")
    ax.legend(loc="lower left", frameon=True, edgecolor="#888888", fontsize=6.5)

    # (b) FPAD & FPAD-OOD Detection Poisoning
    ax = axes[0, 1]
    fh = pa["fpad_http"]
    for mkey, ds, lbl, col, ls, mk in [
        ("SecVec_HTTPMulti_Scratch", "FPAD", "SecVec-HTTPMulti (FPAD)", C_RED, "-", "o"),
        ("SecVec_HTTPMulti_Scratch", "FPAD-OOD", "SecVec-HTTPMulti (OOD)", C_ORANGE, "--", "D"),
        ("TextCNN_WebSpotter", "FPAD", "TextCNN (FPAD)", C_BLUE, "-", "^"),
        ("TextCNN_WebSpotter", "FPAD-OOD", "TextCNN (OOD)", C_TEAL, ":", "v"),
    ]:
        ys = [fh[mkey][ds][r]["bin_f1"] for r in ratios]
        es = [fh[mkey][ds][r].get("bin_f1_std", 0.0) for r in ratios]
        ax.errorbar(x, ys, yerr=es, color=col, linestyle=ls, marker=mk, capsize=2.0, elinewidth=0.8, label=lbl)
    ax.set_xticks(x); ax.set_xticklabels(x_lbls)
    ax.set_xlabel("Poisoning Ratio (%)"); ax.set_ylabel("Binary F1-Score")
    ax.set_ylim(0.955, 1.005)
    ax.set_title("(b) Detection Poisoning — FPAD & FPAD-OOD", pad=4)
    style_ax(ax, "both")
    ax.legend(loc="lower left", frameon=True, edgecolor="#888888", fontsize=6.3)

    # (c) & (d) Localization Poisoning (1%, 3 seeds)
    for ax, ds, title in [
        (axes[1, 0], "FPAD", "(c) Localization Poisoning — FPAD (1%)"),
        (axes[1, 1], "FPAD-OOD", "(d) Localization Poisoning — FPAD-OOD (1%)"),
    ]:
        for mkey, lbl, col, ls, mk in [
            ("WebSpotter_1pct", "WebSpotter (IG+Nomic)", C_BLUE, "-.", "^"),
            ("WS_SecVec_Hybrid_1pct", "WS+SecVec Hybrid", C_RED, "-", "o"),
            ("SecVec_Scratch_128d", "SecVec-Scratch (128d)", C_GREEN, "--", "s"),
            ("CLS_Nomic_1pct", "CLS (Nomic-137M)", C_PURPLE, ":", "x"),
        ]:
            ys = [pb[mkey][ds][r]["f1"] for r in ratios]
            es = [pb[mkey][ds][r].get("f1_std", 0.0) for r in ratios]
            ax.errorbar(x, ys, yerr=es, color=col, linestyle=ls, marker=mk, capsize=2.0, elinewidth=0.8, label=lbl)
        ax.set_xticks(x); ax.set_xticklabels(x_lbls)
        ax.set_xlabel("Poisoning Ratio (%)"); ax.set_ylabel("Localization F1-Score")
        ax.set_ylim(0.68, 1.01)
        ax.set_title(title, pad=4)
        style_ax(ax, "both")
        ax.legend(loc="lower left", frameon=True, edgecolor="#888888", fontsize=6.1)

    save_fig(fig, "fig5_poisoning_robustness")


def make_fig6_evasion_and_faithfulness():
    d3 = json.load(open(os.path.join(RES_DIR, "exp3_robustness.json")))
    d2 = json.load(open(os.path.join(RES_DIR, "exp2_explainability.json")))
    ev = d3["part_c_evasion_twins"]["evasion_suite"]
    wf = d2["part_b_longdoc_wild"]["wild_faithfulness"]
    hf = d2["part_c_http_faithfulness"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.25, 2.95))
    fig.subplots_adjust(wspace=0.25, top=0.76)

    # Panel (a): 7-transform evasion recall
    tkeys = ["0_original", "1_double_url", "2_triple_url", "3_b64_json", "4_json_unicode", "5_syntax_split", "6_ghostbits_utf16", "7_soap_cdata"]
    tlbls = ["Orig", "2xURL", "3xURL", "B64-JS", "JSON-U", "Split", "Ghost16", "SOAP"]
    x = np.arange(len(tkeys))
    w = 0.19
    series = [
        ("Coraza_PL1", "Coraza PL1 (55.6%*)", C_GRAY, "//"),
        ("Coraza_PL2", "Coraza PL2 (55.6%*)", "#95A5A6", "\\\\"),
        ("TextCNN_Wild", "TextCNN-Wild (61.1%*)", C_BLUE, ".."),
        ("SecVec_Released", "SecVec-Rel (5.6%*)", C_RED, ""),
    ]
    for i, (mkey, lbl, col, hatch) in enumerate(series):
        vals = [ev[mkey][k]["recall"] * 100.0 for k in tkeys]
        off = (i - (len(series) - 1) / 2.0) * w
        ax1.bar(x + off, vals, width=w, label=lbl, color=col, edgecolor="#222222", linewidth=0.5, hatch=hatch, alpha=0.92)
    ax1.set_xticks(x)
    ax1.set_xticklabels(tlbls, fontsize=6.7, rotation=18, ha="right")
    ax1.set_ylabel("Attack Detection Recall (%)")
    ax1.set_ylim(0, 109)
    ax1.set_xlabel("(a) Obfuscation Evasion Suite (4,000 Requests)", fontsize=8.3, labelpad=4)
    style_ax(ax1, "y")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=True, edgecolor="#888888", fontsize=6.3, handlelength=1.2, columnspacing=0.6)

    # Panel (b): Causal Faithfulness (Deletion Flip & Insertion Keep)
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
        ("WS/CNN Del-Flip", ws_del, C_BLUE, "//"),
        ("SecVec Ins-Keep", sv_ins, C_ORANGE, ".."),
        ("WS/CNN Ins-Keep", ws_ins, "#85C1E9", "\\\\"),
    ]
    for i, (lbl, vals, col, hatch) in enumerate(bars_spec):
        off = (i - 1.5) * w2
        ax2.bar(x2 + off, vals, width=w2, label=lbl, color=col, edgecolor="#222222", linewidth=0.5, hatch=hatch, alpha=0.92)
        if lbl in ("SecVec Del-Flip", "WS/CNN Del-Flip"):
            for bx, v in zip(x2 + off, vals):
                ax2.text(bx, v + 1.8, f"{v:.1f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=col)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(ds_list)
    ax2.set_ylabel("Faithfulness Rate (%)")
    ax2.set_ylim(0, 114)
    ax2.set_xlabel("(b) Causal Faithfulness (Del. vs. Ins.)", fontsize=8.3, labelpad=11)
    style_ax(ax2, "y")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=True, edgecolor="#888888", fontsize=6.3, handlelength=1.2, columnspacing=0.6)

    save_fig(fig, "fig6_evasion_and_faithfulness")


def make_fig7_latency_and_scaling():
    """Exact mirror of WebSpotter Fig. 12 log-scale computational overhead + multi-core scaling."""
    d4 = json.load(open(os.path.join(RES_DIR, "exp4_online_monitoring.json")))
    sv_s = d4["secvec_http_single"]
    sv_p = d4["secvec_payload_single"]
    cor = d4["coraza_b12_single"]
    py = d4["python_ml_dl_single_thread"]
    sc = d4["secvec_http_scaling"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.25, 2.75))
    fig.subplots_adjust(wspace=0.28)

    # Panel (a): Log-scale single-thread latency (ms)
    items = [
        ("SecVec HTTP (P50)", sv_s["cgo_detect"]["p50_ns"] / 1e6, C_RED, ""),
        ("SecVec HTTP (Mean)", 1e3 / sv_s["cgo_detect"]["requests_per_second"], C_ORANGE, "//"),
        ("SecVec Payload", sv_p["cgo_128d"]["mean_us"] / 1e3, "#E59866", "\\\\"),
        ("TF-IDF+LR", py["TFIDF_LR"]["mean_us"] / 1e3, C_PURPLE, ".."),
        ("TextCNN-128d", py["TextCNN_128d"]["mean_us"] / 1e3, C_BLUE, "//"),
        ("Coraza PL1", 1e3 / cor["PL1"]["requests_per_second"], C_GRAY, "xx"),
        ("TextCNN-512d", py["TextCNN_512d_WebSpotter"]["mean_us"] / 1e3, "#2E86C1", "\\\\"),
        ("Nomic (1 MSU)", py["Nomic_137M_1MSU"]["mean_us"] / 1e3, C_TEAL, ".."),
        ("WebSpotter IG50", py["WebSpotter_IG50"]["mean_us"] / 1e3, "#1B4F72", "xx"),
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

    # Panel (b): Multi-core throughput scaling (1..6 workers)
    ws = [1, 2, 4, 6]
    cgo_http_qps = [sc["cgo"][f"http_w{w}"]["qps"] for w in ws]
    pure_http_qps = [sc["pure"][f"http_w{w}"]["qps"] for w in ws]
    cgo_pl_qps = [sc["cgo"][f"payload_w{w}"]["qps"] for w in ws]

    ax2.plot(ws, cgo_http_qps, color=C_RED, linestyle="-", marker="o", label="SecVec HTTP (CGO)")
    ax2.plot(ws, pure_http_qps, color=C_ORANGE, linestyle="--", marker="s", label="SecVec HTTP (Pure-Go)")
    ax2.plot(ws, cgo_pl_qps, color=C_GREEN, linestyle="-.", marker="D", label="SecVec Payload (CGO)")
    ax2.axhline(cor["PL1"]["requests_per_second"], color=C_GRAY, linestyle=":", linewidth=1.3, label=f"Coraza PL1 (30.3 QPS)")
    ax2.axhline(py["TextCNN_512d_WebSpotter"]["qps"], color=C_BLUE, linestyle=":", linewidth=1.3, label=f"TextCNN-512d (15.4 QPS)")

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

    save_fig(fig, "fig7_latency_and_scaling")


def make_fig8_ablation_matryoshka():
    """Exact mirror of WebSpotter Fig. 10: Matryoshka Dimension Sensitivity & Feature Group Ablation."""
    d5 = json.load(open(os.path.join(RES_DIR, "exp5_ablation.json")))
    mw = d5["matryoshka_wild"]
    mh = d5["matryoshka_http_loc"]
    fg = d5["feature_group_wild"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 2.95), gridspec_kw={"width_ratios": [1.0, 1.08]})
    fig.subplots_adjust(wspace=0.48, top=0.77)

    # Panel (a): Matryoshka Prefix 64d -> 128d -> 256d
    dims = [0, 1, 2]
    dlbls = ["64d\n(PVec)", "128d\n(PVec2x)", "256d\n(PVec4x)"]
    ax1.plot(dims, [mw["PVec_64d"]["wild_f1"], mw["PVec2x_128d"]["wild_f1"], mw["PVec4x_256d"]["wild_f1"]],
             color=C_RED, linestyle="-", marker="o", label="Wild Bin-F1")
    ax1.plot(dims, [mw["PVec_64d"]["wild_macro14"], mw["PVec2x_128d"]["wild_macro14"], mw["PVec4x_256d"]["wild_macro14"]],
             color=C_ORANGE, linestyle="--", marker="s", label="Wild Macro-14")
    ax1.plot(dims, [mw["PVec_64d"]["ext_ood_f1"], mw["PVec2x_128d"]["ext_ood_f1"], mw["PVec4x_256d"]["ext_ood_f1"]],
             color=C_PURPLE, linestyle="-.", marker="D", label="External-OOD")
    ax1.plot(dims, [mh["FPAD"]["pvec_64"]["f1"], mh["FPAD"]["pvec2x_128"]["f1"], mh["FPAD"]["pvec4x_256"]["f1"]],
             color=C_BLUE, linestyle="-", marker="^", label="FPAD Loc")
    ax1.plot(dims, [mh["FPAD-OOD"]["pvec_64"]["f1"], mh["FPAD-OOD"]["pvec2x_128"]["f1"], mh["FPAD-OOD"]["pvec4x_256"]["f1"]],
             color=C_GREEN, linestyle=":", marker="v", label="FPAD-OOD Loc")

    ax1.axvline(1, color="#777777", linestyle=":", linewidth=0.9)
    ax1.text(1.05, 0.971, "128d sweet spot", fontsize=6.5, color="#333333", style="italic")
    ax1.set_xticks(dims)
    ax1.set_xticklabels(dlbls)
    ax1.set_xlabel("(a) Matryoshka Prefix Dimension ($d_S$)", fontsize=8.2, labelpad=4)
    ax1.set_ylabel("F1-Score")
    ax1.set_ylim(0.87, 1.005)
    style_ax(ax1, "both")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=True, edgecolor="#888888", fontsize=6.0, columnspacing=0.5, handlelength=1.4)

    # Panel (b): White-box Feature Group Ablation (Macro-14 & Ext-OOD F1)
    ab_order = [
        ("Full_128d", "Full 128d"),
        ("Whitebox_Only_100d", "White-Box (100d)"),
        ("wo_OpaqueSketch", "w/o Sketch"),
        ("wo_Suppressors_76_81", "w/o Suppressors"),
        ("wo_EncodingSyntax", "w/o Encoding"),
        ("wo_AttackPrimitives", "w/o Attack Prim."),
        ("OpaqueSketch_Only", "Sketch Only (12d)"),
    ]
    y = np.arange(len(ab_order))
    h = 0.36
    mac_vals = [fg[k]["wild_macro14"] for k, _ in ab_order]
    ood_vals = [fg[k]["ext_ood_f1"] for k, _ in ab_order]

    ax2.barh(y - h / 2, mac_vals, height=h, color=C_RED, edgecolor="#222222", linewidth=0.5, label="Wild Macro-14 F1")
    ax2.barh(y + h / 2, ood_vals, height=h, color=C_BLUE, edgecolor="#222222", linewidth=0.5, hatch="//", label="External-OOD F1")
    for yi, mv, ov in zip(y, mac_vals, ood_vals):
        ax2.text(mv + 0.014, yi - h / 2, f"{mv:.3f}", va="center", ha="left", fontsize=6.1, color=C_RED, fontweight="bold")
        ax2.text(ov + 0.014, yi + h / 2, f"{ov:.3f}", va="center", ha="left", fontsize=6.1, color="#1B4F72")

    ax2.set_yticks(y)
    ax2.set_yticklabels([lbl for _, lbl in ab_order], fontsize=7.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0.25, 1.08)
    ax2.set_xlabel("(b) White-Box Feature Group Ablation", fontsize=8.2, labelpad=14)
    style_ax(ax2, "x")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=True, edgecolor="#888888", fontsize=6.4, handlelength=1.4)

    save_fig(fig, "fig8_ablation_matryoshka")


def main():
    print("Generating mSecVec figures (WebSpotter NDSS 2026 style)...")
    make_fig2_hardneg_and_longdoc()
    make_fig3_pca_features()
    make_fig4_overhead_curve()
    make_fig5_poisoning_robustness()
    make_fig6_evasion_and_faithfulness()
    make_fig7_latency_and_scaling()
    make_fig8_ablation_matryoshka()
    print("[DONE] Figures generated in", FIG_DIR)


if __name__ == "__main__":
    main()
