#!/usr/bin/env python3
"""
Controlled WCP Multi-Site Ablation Audit on the exact site-disjoint split
(8,000 train requests across 275 sites -> 4,000 paired in-place test requests
across 268 strictly unseen websites) used in Table II and Fig. 3.

Evaluates:
  1. Multi-Field HTTP Context Ablation (HTTPMulti 248d: Full Global+Local vs
     Global-Only 128d vs Local-Only 120d, 3-seed means) on F1, FPR, paired
     Causally Verified Recall (C-Rec), and neutral GET /x?k=1 alert rate.
  2. Global 128d White-Box Feature-Group & 64d/128d Matryoshka Ablation on WCP
     Multi-Site (3-seed means) for cross-checking payload vs HTTP consistency.

Saves verified JSON results to mSecVec/results/wcp_ablation.json.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

sys.stdout.reconfigure(line_buffering=True)

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = "/root/.zrk/r26secvec"
OUT_JSON = os.path.join(ROOT, "mSecVec", "results", "wcp_ablation.json")
SEEDS = [42, 123, 888]

sys.path.insert(0, os.path.join(ROOT, "mSecVec", "scripts"))

from exp1_offline_detection import bin_metrics
from exp_causal_grounded_audit import build_raw_http, embed_secvec_httpmulti, run_secvec_native_http
from run_base_detection_fill import build_wcp_site_disjoint


def _eval_cols_worker(args):
    name, cols, X_tr, y_tr, X_te, y_te, X_nt = args
    os.environ["OMP_NUM_THREADS"] = "1"
    n_pair = len(y_te) // 2
    f1s, fprs, recs, cres_strict, cres_pair, neuts = [], [], [], [], [], []
    for s in SEEDS:
        clf = HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=8,
            l2_regularization=1.0,
            learning_rate=0.06,
            random_state=s,
        )
        clf.fit(X_tr[:, cols], y_tr)
        p = clf.predict(X_te[:, cols])
        pn = int(clf.predict(X_nt[:, cols])[0] > 0)
        m = bin_metrics(y_te, p)
        f1s.append(m["f1"])
        fprs.append(m["fpr"])
        recs.append(m["recall"])
        neuts.append(float(pn))
        pb, pa = p[:n_pair], p[n_pair:]
        pair_ok = float(((pa == 1) & (pb == 0)).mean())
        cres_pair.append(pair_ok)
        cres_strict.append(0.0 if pn else pair_ok)
    return name, {
        "dim": len(cols),
        "recall": float(np.mean(recs)),
        "fpr": float(np.mean(fprs)),
        "fpr_std": float(np.std(fprs)),
        "f1": float(np.mean(f1s)),
        "f1_std": float(np.std(f1s)),
        "c_rec": float(np.mean(cres_strict)),
        "c_rec_std": float(np.std(cres_strict)),
        "c_rec_paired_only": float(np.mean(cres_pair)),
        "neutral_alert_rate": float(np.mean(neuts)),
    }


def main():
    t0 = time.time()
    print("=== WCP Multi-Site Controlled Ablation (275 Train -> 268 Unseen Sites) ===")
    tr_raws, y_tr, te_raws, y_te, tr_sites, te_sites = build_wcp_site_disjoint()
    neut_raw = build_raw_http("GET", "/x?k=1", "", "")
    print(f"  Split: train={len(tr_raws)} ({tr_sites} sites), test={len(te_raws)} ({te_sites} unseen sites)")

    t_emb = time.time()
    X_all = embed_secvec_httpmulti(tr_raws + te_raws + [neut_raw])
    X_tr = X_all[: len(tr_raws)]
    X_te = X_all[len(tr_raws) : len(tr_raws) + len(te_raws)]
    X_nt = X_all[-1:]
    print(f"  Embedded {len(X_all)} HTTP requests into 248d HTTPMulti in {time.time() - t_emb:.1f}s")

    # 1. Native SecVec (0% target training) reference on exact test split
    n_pair = len(y_te) // 2
    p_nat = run_secvec_native_http(te_raws + [neut_raw])
    pn_nat = int(p_nat[-1] > 0)
    p_nat_te = p_nat[:-1]
    m_nat = bin_metrics(y_te, p_nat_te)
    pb_n, pa_n = p_nat_te[:n_pair], p_nat_te[n_pair:]
    pair_nat = float(((pa_n == 1) & (pb_n == 0)).mean())
    native_res = {
        "recall": float(m_nat["recall"]),
        "fpr": float(m_nat["fpr"]),
        "f1": float(m_nat["f1"]),
        "c_rec": 0.0 if pn_nat else pair_nat,
        "c_rec_paired_only": pair_nat,
        "neutral_alert_rate": float(pn_nat),
    }
    print(
        f"  [Native SecVec (0% train)]  F1={native_res['f1']:.4f} FPR={native_res['fpr']*100:.2f}% "
        f"C-Rec={native_res['c_rec']:.4f} Neut={native_res['neutral_alert_rate']*100:.1f}%"
    )

    # 2. Panel C: Multi-Field HTTP Context Ablation (Full 248d vs Global-Only 128d vs Local-Only 120d)
    ctx_specs = [
        ("Full_248d_Global+Local", list(range(248))),
        ("Global_Only_128d", list(range(128))),
        ("Local_Only_120d", list(range(128, 248))),
    ]

    # 3. Also audit Global 128d white-box feature groups on WCP Multi-Site
    all128 = list(range(128))
    wb_specs = [
        ("WCP_Global_128d", all128),
        ("WCP_Global_64d", list(range(64))),
        ("WCP_WhiteBox_Only_100d", [i for i in all128 if i not in (set(range(40, 60)) | set(range(120, 128)))]),
        ("WCP_wo_AttackPrimitives", [i for i in all128 if i not in (set(range(24, 40)) | set(range(64, 76)) | set(range(82, 88)))]),
        ("WCP_wo_PurityAndSuppressors", [i for i in all128 if i not in (set(range(0, 8)) | set(range(60, 63)) | set(range(76, 83)))]),
        ("WCP_wo_EncodingSyntaxBalance", [i for i in all128 if i not in (set(range(16, 24)) | {63})]),
        ("WCP_OpaqueSketch_Only_12d", list(range(48, 60))),
    ]

    jobs = [(nm, cols, X_tr, y_tr, X_te, y_te, X_nt) for nm, cols in (ctx_specs + wb_specs)]
    httpmulti_out = {}
    global_wb_out = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for nm, res in ex.map(_eval_cols_worker, jobs):
            if nm.startswith("WCP_"):
                global_wb_out[nm] = res
            else:
                httpmulti_out[nm] = res

    print("\n--- Panel C: WCP Multi-Site HTTPMulti Context Ablation ---")
    for nm, _ in ctx_specs:
        r = httpmulti_out[nm]
        print(
            f"  [{nm:24s} ({r['dim']:3d}d)] Rec={r['recall']:.4f} FPR={r['fpr']*100:.2f}% "
            f"F1={r['f1']:.4f} C-Rec={r['c_rec']:.4f} (pair={r['c_rec_paired_only']:.4f}) Neut={r['neutral_alert_rate']*100:.1f}%"
        )

    print("\n--- WCP Multi-Site Global-128d White-Box Feature-Group Check ---")
    for nm, _ in wb_specs:
        r = global_wb_out[nm]
        print(
            f"  [{nm:28s} ({r['dim']:3d}d)] Rec={r['recall']:.4f} FPR={r['fpr']*100:.2f}% "
            f"F1={r['f1']:.4f} C-Rec={r['c_rec']:.4f} Neut={r['neutral_alert_rate']*100:.1f}%"
        )

    out = {
        "meta": {
            "train_count": len(tr_raws),
            "test_count": len(te_raws),
            "train_sites": tr_sites,
            "test_sites": te_sites,
            "seeds": SEEDS,
            "wall_sec": time.time() - t0,
        },
        "native_secvec": native_res,
        "httpmulti_wcp": httpmulti_out,
        "global_wb_wcp": global_wb_out,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Saved verified WCP ablation results to {OUT_JSON} in {out['meta']['wall_sec']:.1f}s")


if __name__ == "__main__":
    main()
