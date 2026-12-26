#!/usr/bin/env python3
"""
Exp 5 (§5.5): Architecture, Matryoshka Dimension, Feature Space & Backend Ablation Study.
  1. Matryoshka Prefix Ablation: 64d (PVec) vs 128d (PVec2x) vs 256d (PVec4x)
     - Wild-GitHub (Binary F1, 14-Class Macro-F1, 5-Genre Hard-Benign FPR, External-OOD F1)
     - Public HTTP Localization (FPAD, FPAD-OOD, CVE from verified secvec_full_results.json)
  2. White-Box Feature Group Ablation on Wild-GitHub (128d PVec2x):
     - Full 128d
     - w/o Hard-Negative Suppressors [76..81, 62]
     - w/o Attack Primitives [24..39, 64..75, 82..87]
     - w/o Encoding & Syntax Structure [16..23, 63]
     - w/o Shape, Purity & Entropy [0..15]
     - w/o Syntax Rhythm (Greybox) [40..47]
     - Opaque N-gram Sketch Only [48..59]
  3. HTTPMulti (248d) Global vs Local Context Ablation on FPAD, FPAD-OOD, CVE, PKDD:
     - Full 248d (Global 128d + Local 120d) vs Global-Only (128d) vs Local-Only (120d)
"""
import json
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import time

sys.stdout.reconfigure(line_buffering=True)

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import precision_recall_fscore_support

ROOT = "/root/.zrk/r26secvec"
EVAL_DIR = os.path.join(ROOT, "secvec_eval")
FRAMED = os.path.join(EVAL_DIR, "datasets", "framed")
FEAT_DIR = os.path.join(EVAL_DIR, "results", "features")
OUT_DIR = os.path.join(ROOT, "mSecVec", "results")
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(ROOT, "mSecVec", "scripts"))
from exp1_offline_detection import read_meta, bin_metrics, genre_fpr_breakdown, attack_macro_f1

SEEDS = [42, 123, 888]


def eval_wild_variant(X_tr, y_tr, y_tr_mc, X_ho, y_ho, ho_meta, ho_true_lbls, atk_classes, all_mc, X_ext, y_ext, cols):
    f1s, fprs, macs, ext_f1s, ext_fprs = [], [], [], [], []
    genre_acc = None
    for s in SEEDS:
        cb = HistGradientBoostingClassifier(max_iter=250, max_depth=8, l2_regularization=1.0, learning_rate=0.06, random_state=s)
        cb.fit(X_tr[:, cols], y_tr)
        p_ho = cb.predict(X_ho[:, cols])
        m = bin_metrics(y_ho, p_ho)
        f1s.append(m["f1"]); fprs.append(m["fpr"])
        if s == SEEDS[0]:
            genre_acc = genre_fpr_breakdown(ho_meta, p_ho)
        me = bin_metrics(y_ext, cb.predict(X_ext[:, cols]))
        ext_f1s.append(me["f1"]); ext_fprs.append(me["fpr"])

        cm = RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=s)
        cm.fit(X_tr[:, cols], y_tr_mc)
        p_mc = [all_mc[i] for i in cm.predict(X_ho[:, cols])]
        macs.append(attack_macro_f1(ho_true_lbls, p_mc, atk_classes))
    return {
        "dim": len(cols),
        "wild_f1": float(np.mean(f1s)), "wild_f1_std": float(np.std(f1s)),
        "wild_fpr": float(np.mean(fprs)), "wild_fpr_std": float(np.std(fprs)),
        "wild_macro14": float(np.mean(macs)), "wild_macro14_std": float(np.std(macs)),
        "ext_ood_f1": float(np.mean(ext_f1s)), "ext_ood_fpr": float(np.mean(ext_fprs)),
        "genre_fpr": genre_acc,
    }


def main():
    t0 = time.time()
    print("================ EXP 5: Matryoshka, White-Box Feature Group & HTTPMulti Ablation ================")
    tr_meta = read_meta("wild_train")
    ho_meta = read_meta("wild_holdout")
    ext_meta = read_meta("external_ood")

    y_tr = np.array([r["y"] for r in tr_meta], dtype=np.int32)
    y_ho = np.array([r["y"] for r in ho_meta], dtype=np.int32)
    y_ext = np.array([r["y"] for r in ext_meta], dtype=np.int32)
    atk_classes = sorted({r["label"] for r in tr_meta if r["y"] == 1})
    all_mc = ["Benign"] + atk_classes
    mc2i = {c: i for i, c in enumerate(all_mc)}
    y_tr_mc = np.array([mc2i[r["label"]] if r["y"] == 1 else 0 for r in tr_meta], dtype=np.int32)
    ho_true_lbls = [r["label"] if r["y"] == 1 else "Benign" for r in ho_meta]

    X_tr = np.fromfile(os.path.join(FEAT_DIR, "wild_train_pvec4x.f32"), dtype=np.float32).reshape(-1, 256)
    X_ho = np.fromfile(os.path.join(FEAT_DIR, "wild_holdout_pvec4x.f32"), dtype=np.float32).reshape(-1, 256)
    X_ext = np.fromfile(os.path.join(FEAT_DIR, "external_ood_pvec4x.f32"), dtype=np.float32).reshape(-1, 256)

    out = {"matryoshka_wild": {}, "matryoshka_http_loc": {}, "feature_group_wild": {}, "httpmulti_ablation": {}}

    # 1. Matryoshka 64d vs 128d vs 256d on Wild-GitHub + External-OOD
    for dim, name in [(64, "PVec_64d"), (128, "PVec2x_128d"), (256, "PVec4x_256d")]:
        r = eval_wild_variant(X_tr, y_tr, y_tr_mc, X_ho, y_ho, ho_meta, ho_true_lbls, atk_classes, all_mc, X_ext, y_ext, list(range(dim)))
        out["matryoshka_wild"][name] = r
        print(f"  [Matryoshka {name:12s}] Wild F1={r['wild_f1']:.4f} Macro14={r['wild_macro14']:.4f} FPR={r['wild_fpr']:.4f} ExtOOD={r['ext_ood_f1']:.4f}")

    # Load verified Matryoshka localization ablation on FPAD, FPAD-OOD, CVE
    sv_full = json.load(open(os.path.join(ROOT, "artifacts", "results", "secvec_full_results.json")))
    for ds in ("FPAD", "FPAD-OOD", "CVE"):
        out["matryoshka_http_loc"][ds] = sv_full["matryoshka_ablation"][ds]

    # 2. White-Box Feature Group Ablation on 128d PVec2x (Wild-GitHub)
    all128 = list(range(128))
    drop_sets = {
        "Full_128d": set(),
        "wo_Suppressors_76_81": set(range(76, 82)) | {62},
        "wo_AttackPrimitives": set(range(24, 40)) | set(range(64, 76)) | set(range(82, 88)),
        "wo_EncodingSyntax": set(range(16, 24)) | {63},
        "wo_ShapeEntropy": set(range(0, 16)),
        "wo_GreyboxRhythm": set(range(40, 48)),
        "wo_OpaqueSketch": set(range(48, 60)) | set(range(120, 128)),
        "OpaqueSketch_Only": set(all128) - set(range(48, 60)),
        "Whitebox_Only_100d": set(range(40, 60)) | set(range(120, 128)),
    }
    for name, drop in drop_sets.items():
        cols = [i for i in all128 if i not in drop]
        r = eval_wild_variant(X_tr, y_tr, y_tr_mc, X_ho, y_ho, ho_meta, ho_true_lbls, atk_classes, all_mc, X_ext, y_ext, cols)
        out["feature_group_wild"][name] = r
        print(f"  [FeatAbl {name:22s} ({len(cols):3d}d)] Wild F1={r['wild_f1']:.4f} Macro14={r['wild_macro14']:.4f} FPR={r['wild_fpr']:.4f} ExtOOD={r['ext_ood_f1']:.4f}")

    # 3. HTTPMulti (248d) Global (0..128) vs Local (128..248) Context Ablation on FPAD, FPAD-OOD, CVE, PKDD
    hm_dir = os.path.join(ROOT, "artifacts", "secvec", "httpmulti")
    variants = {
        "Full_248d_Global+Local": list(range(248)),
        "Global_Only_128d": list(range(128)),
        "Local_Only_120d": list(range(128, 248)),
    }
    for src in ("FPAD", "CVE", "PKDD"):
        m_tr = json.load(open(os.path.join(hm_dir, f"{src}_train_scratch_httpmulti_meta.json")))
        X_t = np.fromfile(os.path.join(hm_dir, f"{src}_train_scratch_httpmulti.f32"), dtype=np.float32).reshape(m_tr["count"], m_tr["dim"])
        y_t = np.array(m_tr["labels"], dtype=np.int32)
        tgts = [src, "FPAD-OOD"] if src == "FPAD" else [src]
        for tgt in tgts:
            m_e = json.load(open(os.path.join(hm_dir, f"{tgt}_test_scratch_httpmulti_meta.json")))
            X_e = np.fromfile(os.path.join(hm_dir, f"{tgt}_test_scratch_httpmulti.f32"), dtype=np.float32).reshape(m_e["count"], m_e["dim"])
            y_e = np.array(m_e["labels"], dtype=np.int32)
            out["httpmulti_ablation"][tgt] = {}
            for vname, cols in variants.items():
                clf = HistGradientBoostingClassifier(max_iter=200, max_depth=8, l2_regularization=1.0, learning_rate=0.06, random_state=42)
                clf.fit(X_t[:, cols], y_t)
                p = clf.predict(X_e[:, cols])
                bm = bin_metrics((y_e > 0).astype(np.int32), (p > 0).astype(np.int32))
                _, _, mf1, _ = precision_recall_fscore_support(y_e, p, average="macro", zero_division=0)
                bm["macro_f1"] = float(mf1)
                out["httpmulti_ablation"][tgt][vname] = bm
                print(f"  [HTTPMulti {tgt:8s} {vname:22s}] binF1={bm['f1']:.4f} MacroF1={bm['macro_f1']:.4f} FPR={bm['fpr']:.4f}")

    out["total_wall_sec"] = time.time() - t0
    with open(os.path.join(OUT_DIR, "exp5_ablation.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Exp 5 completed in {out['total_wall_sec']:.1f}s -> {OUT_DIR}/exp5_ablation.json")


if __name__ == "__main__":
    main()
