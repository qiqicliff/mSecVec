#!/usr/bin/env python3
"""
Consolidated update script for mSecVec refactoring:
  1. Unconfounded White-Box Feature Space Ablation (Payload 128d + HTTP Field 128d/158d, 3 seeds)
     saved into results/exp5_ablation.json
  2. Standalone SecVec (HTTPParam+Ctx 158d, RF) Localization Poisoning (0%-20%, 3 seeds, strat500)
     + Standard TF-IDF+LR Detection Poisoning (Wild-GitHub, FPAD, FPAD-OOD, 0%-20%, 3 seeds)
     saved into results/exp3_robustness.json
  3. Standard TF-IDF+LR on FPAD, FPAD-OOD, CVE, and WCP 20k (+ TextCNN on WCP 20k)
     saved into results/exp1_offline_detection.json
  4. Standalone SecVec (HTTPParam+Ctx 158d, RF) Automated Coraza WAF Rule Synthesis (FPAD & CVE)
     + Exact single-thread CPU latency for standalone SecVec localization
     saved into results/exp6_waf_and_overhead.json and results/exp2_explainability.json
"""
import json
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import random
import struct
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = "/root/.zrk/r26secvec"
WS_DIR = os.path.join(ROOT, "WebSpotter")
EVAL_DIR = os.path.join(ROOT, "secvec_eval")
FRAMED = os.path.join(EVAL_DIR, "datasets", "framed")
FEAT_DIR = os.path.join(EVAL_DIR, "results", "features")
SV_DIR = os.path.join(ROOT, "artifacts", "secvec")
OUT_DIR = os.path.join(ROOT, "mSecVec", "results")
WAF_OUT = os.path.join(OUT_DIR, "waf_rules")
CORAZA_BIN = os.path.join(ROOT, "tools", "coraza_eval")
SEEDS = [42, 123, 888]
FRAME_HDR = struct.Struct(">IBI")

sys.path.insert(0, WS_DIR)
sys.path.insert(0, os.path.join(WS_DIR, "rule_generation"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
sys.path.insert(0, os.path.join(ROOT, "mSecVec", "scripts"))

from core.inputter import HTTPDataset
from extract_rule import cluster_large_dataset, generate_signatures
from train_webspotter_textcnn import load_fast_textcnn
from exp1_offline_detection import (
    read_framed_texts,
    read_meta,
    bin_metrics,
    genre_fpr_breakdown,
    attack_macro_f1,
    load_ws_http_texts,
    predict_torch_seq_model,
)
from exp2_explainability import load_manifest, load_strat500, eval_predictions_per_req
from exp3_robustness import flip_binary_labels, flip_multiclass_labels, poison_gt
from exp6_waf_and_overhead import (
    extract_parts_from_predictions,
    load_benign_train_corpus,
    build_seclang_rules,
)


def load_sv_split(ds, sp):
    pr = os.path.join(SV_DIR, f"{ds}_{sp}")
    meta = json.load(open(pr + "_meta.json"))
    hp = np.fromfile(pr + "_httpparam.f32", dtype=np.float32).reshape(-1, 128)
    pb = np.fromfile(pr + "_prebuilt.f32", dtype=np.float32).reshape(-1, 10)
    return meta, hp, pb


def build_sibling_scores(pb, reqs, k=10):
    out = np.zeros((pb.shape[0], k * 2), dtype=np.float32)
    for req in reqs:
        off, n = req["offset"], req["num_msus"]
        if n == 0:
            continue
        for coff, sc in ((0, pb[off : off + n, 0]), (k, pb[off : off + n, 7])):
            for i in range(n):
                out[off + i, coff] = sc[i]
                if n > 1:
                    oth = np.sort(np.delete(sc, i))[::-1]
                    m = min(k - 1, len(oth))
                    out[off + i, coff + 1 : coff + 1 + m] = oth[:m]
    return out


def eval_per_req_flat(reqs, pred_flat, subset_idx):
    pre_s = rec_s = f1_s = acc_s = jac_s = 0.0
    cnt = 0
    for i in subset_idx:
        req = reqs[i]
        off, n = req["offset"], req["num_msus"]
        gt = np.array(req["gt"], dtype=np.int32)
        pr = np.zeros(len(gt), dtype=np.int32)
        if n > 0:
            pr[1 : 1 + n] = pred_flat[off : off + n]
        tp = int(np.sum((gt == 1) & (pr == 1)))
        fp = int(np.sum((gt == 0) & (pr == 1)))
        fn = int(np.sum((gt == 1) & (pr == 0)))
        tn = int(np.sum((gt == 0) & (pr == 0)))
        pre = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * pre * rec / (pre + rec) if (pre + rec) > 0 else 0.0
        acc = (tp + tn) / len(gt) if len(gt) > 0 else 0.0
        u = tp + fp + fn
        jac = tp / u if u > 0 else 0.0
        pre_s += pre; rec_s += rec; f1_s += f1; acc_s += acc; jac_s += jac
        cnt += 1
    return {
        "precision": pre_s / max(1, cnt),
        "recall": rec_s / max(1, cnt),
        "f1": f1_s / max(1, cnt),
        "acc": acc_s / max(1, cnt),
        "jaccard": jac_s / max(1, cnt),
        "count": cnt,
    }


def _eval_payload_ablation_worker(args):
    os.environ["OMP_NUM_THREADS"] = "1"
    name, cols = args
    tr_m = read_meta("wild_train")
    ho_m = read_meta("wild_holdout")
    ex_m = read_meta("external_ood")
    y_tr = np.array([r["y"] for r in tr_m], dtype=np.int32)
    y_ho = np.array([r["y"] for r in ho_m], dtype=np.int32)
    y_ex = np.array([r["y"] for r in ex_m], dtype=np.int32)
    atk_cls = sorted({r["label"] for r in tr_m if r["y"] == 1})
    all_mc = ["Benign"] + atk_cls
    mc2i = {c: i for i, c in enumerate(all_mc)}
    y_tr_mc = np.array([mc2i[r["label"]] if r["y"] == 1 else 0 for r in tr_m], dtype=np.int32)
    ho_lbls = [r["label"] if r["y"] == 1 else "Benign" for r in ho_m]

    held = {"AtkSSTI", "AtkSSRF", "AtkXXE", "AtkCodeWebShell", "AtkDeserialization"}
    tr_keep = [i for i, r in enumerate(tr_m) if r["label"] not in held]
    ho_eval = np.array([(r["label"] in held) or (r["y"] == 0) for r in ho_m], dtype=bool)
    y_l5 = y_ho[ho_eval]

    X_tr = np.fromfile(os.path.join(FEAT_DIR, "wild_train_pvec4x.f32"), dtype=np.float32).reshape(-1, 256)[:, cols]
    X_ho = np.fromfile(os.path.join(FEAT_DIR, "wild_holdout_pvec4x.f32"), dtype=np.float32).reshape(-1, 256)[:, cols]
    X_ex = np.fromfile(os.path.join(FEAT_DIR, "external_ood_pvec4x.f32"), dtype=np.float32).reshape(-1, 256)[:, cols]

    f1s, fprs, macs, ex_f1s, ex_fprs, l5_f1s, l5_recs = [], [], [], [], [], [], []
    g_fpr = None
    for s in SEEDS:
        cb = HistGradientBoostingClassifier(max_iter=250, max_depth=8, l2_regularization=1.0, learning_rate=0.06, random_state=s)
        cb.fit(X_tr, y_tr)
        p_ho = cb.predict(X_ho)
        mh = bin_metrics(y_ho, p_ho)
        f1s.append(mh["f1"]); fprs.append(mh["fpr"])
        if s == SEEDS[0]:
            g_fpr = genre_fpr_breakdown(ho_m, p_ho)
        me = bin_metrics(y_ex, cb.predict(X_ex))
        ex_f1s.append(me["f1"]); ex_fprs.append(me["fpr"])

        cl5 = HistGradientBoostingClassifier(max_iter=300, max_depth=8, learning_rate=0.06, random_state=s)
        cl5.fit(X_tr[tr_keep], y_tr[tr_keep])
        ml5 = bin_metrics(y_l5, cl5.predict(X_ho[ho_eval]))
        l5_f1s.append(ml5["f1"]); l5_recs.append(ml5["recall"])

        cm = RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=s)
        cm.fit(X_tr, y_tr_mc)
        macs.append(attack_macro_f1(ho_lbls, [all_mc[i] for i in cm.predict(X_ho)], atk_cls))

    return name, {
        "dim": len(cols),
        "wild_f1": float(np.mean(f1s)), "wild_f1_std": float(np.std(f1s)),
        "wild_fpr": float(np.mean(fprs)), "wild_fpr_std": float(np.std(fprs)),
        "wild_macro14": float(np.mean(macs)), "wild_macro14_std": float(np.std(macs)),
        "ext_ood_f1": float(np.mean(ex_f1s)), "ext_ood_fpr": float(np.mean(ex_fprs)),
        "l5fo_f1": float(np.mean(l5_f1s)), "l5fo_recall": float(np.mean(l5_recs)),
        "genre_fpr": g_fpr,
    }


def _eval_http_ablation_worker(args):
    """Unconfounded HTTP Field White-Box Structural Annotation ablation (3 seeds, strat500)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    ds_tr, ds_te, variant, cols = args
    m_tr, hp_tr, pb_tr = load_sv_split(ds_tr, "train")
    m_te, hp_te, pb_te = load_sv_split(ds_te, "test")
    strat = load_strat500(ds_te)
    if max(cols) >= 128:
        sib_tr = build_sibling_scores(pb_tr, m_tr["requests"], k=10)
        sib_te = build_sibling_scores(pb_te, m_te["requests"], k=10)
        Xtr = np.hstack([hp_tr, pb_tr, sib_tr])[:, cols]
        Xte = np.hstack([hp_te, pb_te, sib_te])[:, cols]
    else:
        Xtr = hp_tr[:, cols]
        Xte = hp_te[:, cols]

    # Sample at 10% (or 100%)? Use 100% matching our strongest standalone SecVec RF!
    # RF on 100% takes ~4-8s per seed, fast and clean!
    ms = []
    for s in SEEDS:
        rng = random.Random(s)
        np_rng = np.random.RandomState(s)
        pos, neg = [], []
        for req in m_tr["requests"]:
            off, n, gt = req["offset"], req["num_msus"], req["gt"]
            for m in range(n):
                (pos if gt[m + 1] == 1 else neg).append(off + m)
        if len(neg) > len(pos) and len(pos) > 0:
            neg = rng.sample(neg, len(pos))
        sel = np.array(pos + neg)
        y = np.array([1] * len(pos) + [0] * len(neg), dtype=np.int32)
        perm = np_rng.permutation(len(sel))
        clf = RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=s)
        clf.fit(Xtr[sel[perm]], y[perm])
        p = clf.predict(Xte)
        ms.append(eval_per_req_flat(m_te["requests"], p, strat))
    agg = {"dim": len(cols)}
    for k in ("precision", "recall", "f1", "acc", "jaccard"):
        vals = [m[k] for m in ms]
        agg[k] = float(np.mean(vals))
        agg[f"{k}_std"] = float(np.std(vals))
    return ds_te, variant, agg


def run_step1_whitebox_ablation():
    print("\n================ [STEP 1] Clean Unconfounded White-Box Feature Space Ablation ================")
    t0 = time.time()
    # Part A: Payload White-Box Innovations (128d PVec2x)
    all128 = list(range(128))
    wb100 = [i for i in all128 if i not in (set(range(40, 60)) | set(range(120, 128)))]
    payload_specs = [
        ("Full_128d", all128),
        ("WhiteBox_Only_100d", wb100),
        ("wo_AttackPrimitives", [i for i in all128 if i not in (set(range(24, 40)) | set(range(64, 76)) | set(range(82, 88)))]),
        ("wo_PurityAndSuppressors", [i for i in all128 if i not in (set(range(0, 8)) | set(range(60, 63)) | set(range(76, 83)))]),
        ("wo_EncodingSyntaxBalance", [i for i in all128 if i not in (set(range(16, 24)) | {63})]),
        ("OpaqueSketch_Only_12d", list(range(48, 60))),
        ("Matryoshka_64d", list(range(64))),
        ("Matryoshka_256d", list(range(256))),
    ]
    payload_res = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for name, r in ex.map(_eval_payload_ablation_worker, payload_specs):
            payload_res[name] = r
            print(f"  [Payload {name:26s} ({r['dim']:3d}d)] WildF1={r['wild_f1']:.4f} FPR={r['wild_fpr']*100:.2f}% Mac14={r['wild_macro14']:.4f} ExtOOD={r['ext_ood_f1']:.4f} L5FO={r['l5fo_f1']:.4f}")

    # Part B: Unconfounded HTTP Field White-Box Structural Annotations (inside 128d HTTPParam + 158d Full)
    http_specs_base = [
        ("Full_SecVec_158d", list(range(158))),
        ("HTTPParam_Base_128d", list(range(128))),
        ("wo_RolePosition_88_95", [i for i in range(128) if not (88 <= i < 96)]),
        ("wo_ShapeDecodeFit_96_103", [i for i in range(128) if not (96 <= i < 104)]),
        ("wo_PeerCompetition_104_111", [i for i in range(128) if not (104 <= i < 112)]),
        ("wo_CrossTrackEvidence_112_119", [i for i in range(128) if not (112 <= i < 120)]),
        ("wo_OpaqueRouteSketch_120_127", [i for i in range(128) if not (120 <= i < 128)]),
        ("PayloadOnly_0_87", list(range(88))),
    ]
    http_tasks = []
    for ds_tr, ds_te in [("FPAD", "FPAD"), ("FPAD", "FPAD-OOD"), ("CVE", "CVE")]:
        for vname, cols in http_specs_base:
            http_tasks.append((ds_tr, ds_te, vname, cols))

    http_res = {"FPAD": {}, "FPAD-OOD": {}, "CVE": {}}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for ds_te, vname, r in ex.map(_eval_http_ablation_worker, http_tasks):
            http_res[ds_te][vname] = r
            print(f"  [HTTP {ds_te:8s} {vname:30s} ({r['dim']:3d}d)] F1={r['f1']:.4f}±{r['f1_std']:.4f} Jac={r['jaccard']:.4f}")

    d5_path = os.path.join(OUT_DIR, "exp5_ablation.json")
    d5 = json.load(open(d5_path))
    d5["whitebox_payload_ablation"] = payload_res
    d5["whitebox_http_field_ablation"] = http_res
    d5["refactored_wall_sec"] = time.time() - t0
    with open(d5_path, "w") as f:
        json.dump(d5, f, indent=2)
    print(f"  [Saved Step 1] -> {d5_path} ({time.time()-t0:.1f}s)")


def run_step2_standalone_secvec_poisoning_and_tfidf_lr():
    print("\n================ [STEP 2] Standalone SecVec (158d) Loc Poisoning & Standard TF-IDF+LR Baselines ================")
    t0 = time.time()
    d3_path = os.path.join(OUT_DIR, "exp3_robustness.json")
    d3 = json.load(open(d3_path))
    ratios = [0.0, 0.01, 0.05, 0.10, 0.20]

    # 2A. Standalone SecVec (HTTPParam+Ctx 158d, RF, 100%) Localization Poisoning on FPAD & FPAD-OOD (strat500, 3 seeds)
    m_tr, hp_tr, pb_tr = load_sv_split("FPAD", "train")
    m_te, hp_te, pb_te = load_sv_split("FPAD", "test")
    m_ood, hp_ood, pb_ood = load_sv_split("FPAD-OOD", "test")
    X_tr = np.hstack([hp_tr, pb_tr, build_sibling_scores(pb_tr, m_tr["requests"], k=10)])
    X_te = np.hstack([hp_te, pb_te, build_sibling_scores(pb_te, m_te["requests"], k=10)])
    X_ood = np.hstack([hp_ood, pb_ood, build_sibling_scores(pb_ood, m_ood["requests"], k=10)])
    te_idx = load_strat500("FPAD")
    ood_idx = load_strat500("FPAD-OOD")

    d3["part_b_localization_poisoning"]["SecVec_Standalone_158d"] = {"FPAD": {}, "FPAD-OOD": {}}
    for r in ratios:
        f_f1s, o_f1s = [], []
        for s in SEEDS:
            rng = random.Random(s)
            np_rng = np.random.RandomState(s)
            pos, neg = [], []
            for req in m_tr["requests"]:
                off, n = req["offset"], req["num_msus"]
                gt = poison_gt(req["gt"], r, rng)
                for m in range(n):
                    (pos if gt[m + 1] == 1 else neg).append(off + m)
            if len(neg) > len(pos) and len(pos) > 0:
                neg = rng.sample(neg, len(pos))
            sel = np.array(pos + neg)
            y = np.array([1] * len(pos) + [0] * len(neg), dtype=np.int32)
            perm = np_rng.permutation(len(sel))
            clf = RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=s)
            clf.fit(X_tr[sel[perm]], y[perm])
            f_f1s.append(eval_per_req_flat(m_te["requests"], clf.predict(X_te), te_idx)["f1"])
            o_f1s.append(eval_per_req_flat(m_ood["requests"], clf.predict(X_ood), ood_idx)["f1"])
        d3["part_b_localization_poisoning"]["SecVec_Standalone_158d"]["FPAD"][str(r)] = {
            "f1": float(np.mean(f_f1s)), "f1_std": float(np.std(f_f1s)),
        }
        d3["part_b_localization_poisoning"]["SecVec_Standalone_158d"]["FPAD-OOD"][str(r)] = {
            "f1": float(np.mean(o_f1s)), "f1_std": float(np.std(o_f1s)),
        }
        print(f"  [LocPoison SecVec_Standalone r={r:4.2f}] FPAD={np.mean(f_f1s):.4f}±{np.std(f_f1s):.4f} | OOD={np.mean(o_f1s):.4f}±{np.std(o_f1s):.4f}")

    # 2B. Standard TF-IDF + LR Detection Poisoning on Wild-GitHub & FPAD/FPAD-OOD (0%-20%, 3 seeds)
    tr_texts, y_tr_w = read_framed_texts(os.path.join(FRAMED, "wild_train.bin"))
    ho_texts, y_ho_w = read_framed_texts(os.path.join(FRAMED, "wild_holdout.bin"))
    vec_w = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=30000, sublinear_tf=True, dtype=np.float32)
    Xtr_w = vec_w.fit_transform([t[:4096] for t in tr_texts])
    Xho_w = vec_w.transform([t[:4096] for t in ho_texts])
    d3["part_a_detection_poisoning"]["wild_github"]["TFIDF_LR"] = {}
    for r in ratios:
        f1s, fprs = [], []
        for s in SEEDS:
            yp = flip_binary_labels(y_tr_w, r, s)
            clf = LogisticRegression(C=4.0, max_iter=500, random_state=s)
            clf.fit(Xtr_w, yp)
            m = bin_metrics(y_ho_w, clf.predict(Xho_w))
            f1s.append(m["f1"]); fprs.append(m["fpr"])
        d3["part_a_detection_poisoning"]["wild_github"]["TFIDF_LR"][str(r)] = {
            "f1": float(np.mean(f1s)), "f1_std": float(np.std(f1s)),
            "fpr": float(np.mean(fprs)), "fpr_std": float(np.std(fprs)),
        }
        print(f"  [WildPoison TFIDF+LR r={r:4.2f}] F1={np.mean(f1s):.4f} FPR={np.mean(fprs)*100:.2f}%")

    # FPAD & FPAD-OOD TF-IDF + LR Detection (in-domain + poisoning) + CVE + WCP 20k
    fpad_tr_t, fpad_tr_y = load_ws_http_texts("FPAD", "train")
    fpad_te_t, fpad_te_y = load_ws_http_texts("FPAD", "test")
    ood_te_t, ood_te_y = load_ws_http_texts("FPAD-OOD", "test")
    cve_tr_t, cve_tr_y = load_ws_http_texts("CVE", "train")
    cve_te_t, cve_te_y = load_ws_http_texts("CVE", "test")
    wcp_texts, wcp_y = read_framed_texts(os.path.join(FRAMED, "wcp_bench_20k.bin"))
    wcp_texts = [t[:4096] for t in wcp_texts]

    vec_f = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=30000, sublinear_tf=True, dtype=np.float32)
    Xtr_f = vec_f.fit_transform(fpad_tr_t)
    Xte_f = vec_f.transform(fpad_te_t)
    Xood_f = vec_f.transform(ood_te_t)
    Xwcp_f = vec_f.transform(wcp_texts)
    ytr_f_bin = (fpad_tr_y > 0).astype(np.int32)
    yte_f_bin = (fpad_te_y > 0).astype(np.int32)
    yood_f_bin = (ood_te_y > 0).astype(np.int32)

    d3["part_a_detection_poisoning"]["fpad_http"]["TFIDF_LR"] = {"FPAD": {}, "FPAD-OOD": {}}
    n_cls_f = int(fpad_tr_y.max()) + 1
    for r in ratios:
        ff1, ffpr, of1 = [], [], []
        for s in SEEDS:
            yp_mc = flip_multiclass_labels(fpad_tr_y, r, n_cls_f, s)
            clf = LogisticRegression(C=4.0, max_iter=400, random_state=s)
            clf.fit(Xtr_f, yp_mc)
            mf = bin_metrics(yte_f_bin, (clf.predict(Xte_f) > 0).astype(np.int32))
            mo = bin_metrics(yood_f_bin, (clf.predict(Xood_f) > 0).astype(np.int32))
            ff1.append(mf["f1"]); ffpr.append(mf["fpr"]); of1.append(mo["f1"])
        d3["part_a_detection_poisoning"]["fpad_http"]["TFIDF_LR"]["FPAD"][str(r)] = {
            "bin_f1": float(np.mean(ff1)), "bin_f1_std": float(np.std(ff1)), "fpr": float(np.mean(ffpr)),
        }
        d3["part_a_detection_poisoning"]["fpad_http"]["TFIDF_LR"]["FPAD-OOD"][str(r)] = {
            "bin_f1": float(np.mean(of1)), "bin_f1_std": float(np.std(of1)),
        }
        print(f"  [FPADPoison TFIDF+LR r={r:4.2f}] FPAD={np.mean(ff1):.4f} FPR={np.mean(ffpr)*100:.2f}% | OOD={np.mean(of1):.4f}")

    with open(d3_path, "w") as f:
        json.dump(d3, f, indent=2)

    # Save standard TF-IDF+LR HTTP detection + cross-site WCP 20k (TF-IDF+LR & TextCNN) into exp1_offline_detection.json
    d1_path = os.path.join(OUT_DIR, "exp1_offline_detection.json")
    d1 = json.load(open(d1_path))
    clf_f_clean = LogisticRegression(C=4.0, max_iter=400, random_state=42).fit(Xtr_f, ytr_f_bin)
    vec_c = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=30000, sublinear_tf=True, dtype=np.float32)
    Xtr_c = vec_c.fit_transform(cve_tr_t)
    Xte_c = vec_c.transform(cve_te_t)
    clf_c_clean = LogisticRegression(C=4.0, max_iter=400, random_state=42).fit(Xtr_c, (cve_tr_y > 0).astype(np.int32))

    # Evaluate FPAD-trained TextCNN on WCP 20k (cross-site zero-shot HTTP detection!)
    net_f, w2i_f, _, _, _ = load_fast_textcnn(os.path.join(ROOT, "artifacts", "ws_models", "textcnn-FPAD-clean.pth"))
    unk_f = w2i_f.get("<UNK>", 1)
    wcp_seqs = [[w2i_f.get(ch, unk_f) for ch in t[:700]] for t in wcp_texts]
    p_wcp_cnn, _ = predict_torch_seq_model(net_f, wcp_seqs, batch_size=256)
    m_wcp_cnn = bin_metrics(wcp_y, (p_wcp_cnn > 0).astype(np.int32))
    m_wcp_lr = bin_metrics(wcp_y, clf_f_clean.predict(Xwcp_f))

    d1["part_b_http"]["in_domain"]["TFIDF_LR"] = {
        "FPAD": bin_metrics(yte_f_bin, clf_f_clean.predict(Xte_f)),
        "FPAD-OOD": bin_metrics(yood_f_bin, clf_f_clean.predict(Xood_f)),
        "CVE": bin_metrics((cve_te_y > 0).astype(np.int32), clf_c_clean.predict(Xte_c)),
        "WCP_20k": m_wcp_lr,
    }
    d1["part_b_http"]["in_domain"]["TextCNN_WebSpotter"]["WCP_20k"] = m_wcp_cnn
    print(f"  [HTTP TFIDF+LR] FPAD={d1['part_b_http']['in_domain']['TFIDF_LR']['FPAD']['f1']:.4f} OOD={d1['part_b_http']['in_domain']['TFIDF_LR']['FPAD-OOD']['f1']:.4f} CVE={d1['part_b_http']['in_domain']['TFIDF_LR']['CVE']['f1']:.4f} WCP20k={m_wcp_lr['f1']:.4f} (FPR={m_wcp_lr['fpr']*100:.2f}%)")
    print(f"  [HTTP TextCNN ] WCP20k={m_wcp_cnn['f1']:.4f} (FPR={m_wcp_cnn['fpr']*100:.2f}%)")
    with open(d1_path, "w") as f:
        json.dump(d1, f, indent=2)
    print(f"  [Saved Step 2] ({time.time()-t0:.1f}s)")


def run_step3_standalone_secvec_waf_and_latency():
    print("\n================ [STEP 3] Standalone SecVec (158d RF) Localization Latency & WAF Rule Synthesis ================")
    t0 = time.time()
    d2_path = os.path.join(OUT_DIR, "exp2_explainability.json")
    d2 = json.load(open(d2_path))
    d6_path = os.path.join(OUT_DIR, "exp6_waf_and_overhead.json")
    d6 = json.load(open(d6_path))
    waf_res_dir = os.path.join(ROOT, "artifacts", "waf_results")
    benign_train_corpus = load_benign_train_corpus(os.path.join(WS_DIR, "datasets", "FPAD", "train.jsonl"))

    # Measure exact single-thread CPU localization latency + metrics on strat500 AND synthesize WAF rules on FPAD & CVE!
    for ds_tr, ds_te in [("FPAD", "FPAD"), ("FPAD", "FPAD-OOD"), ("CVE", "CVE")]:
        m_tr, hp_tr, pb_tr = load_sv_split(ds_tr, "train")
        m_te, hp_te, pb_te = load_sv_split(ds_te, "test")
        X_tr = np.hstack([hp_tr, pb_tr, build_sibling_scores(pb_tr, m_tr["requests"], k=10)])
        X_te = np.hstack([hp_te, pb_te, build_sibling_scores(pb_te, m_te["requests"], k=10)])
        te_idx = load_strat500(ds_te)

        # Build strat500 slice for accurate single-thread inference timing
        s_rows = []
        s_offs = {}
        cur = 0
        for idx in te_idx:
            req = m_te["requests"][idx]
            off, n = req["offset"], req["num_msus"]
            s_rows.append(X_te[off : off + n])
            s_offs[idx] = (cur, cur + n)
            cur += n
        X_te_s500 = np.vstack(s_rows)

        ms = []
        clf_ms_list = []
        clf_seed42 = None
        for s in SEEDS:
            rng = random.Random(s)
            np_rng = np.random.RandomState(s)
            pos, neg = [], []
            for req in m_tr["requests"]:
                off, n, gt = req["offset"], req["num_msus"], req["gt"]
                for m in range(n):
                    (pos if gt[m + 1] == 1 else neg).append(off + m)
            if len(neg) > len(pos) and len(pos) > 0:
                neg = rng.sample(neg, len(pos))
            sel = np.array(pos + neg)
            y = np.array([1] * len(pos) + [0] * len(neg), dtype=np.int32)
            perm = np_rng.permutation(len(sel))
            clf = RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=s)
            clf.fit(X_tr[sel[perm]], y[perm])
            if s == 42:
                clf_seed42 = clf
            t1 = time.perf_counter()
            p_s500 = clf.predict(X_te_s500)
            clf_ms_list.append((time.perf_counter() - t1) * 1000.0 / len(te_idx))
            # Map back to full-style eval
            pmap = {}
            for idx in te_idx:
                a, b = s_offs[idx]
                pmap[idx] = [0] + p_s500[a:b].tolist()
            te_recs = load_manifest(ds_te, "test")
            ms.append(eval_predictions_per_req(te_recs, pmap))

        sv_extract_ms = float(m_te.get("param_ms_per_req", 0.15)) + float(m_te.get("prebuilt_ms_per_req", 0.79))
        agg = {}
        for k in ("precision", "recall", "f1", "acc", "jaccard"):
            vals = [m[k] for m in ms]
            agg[k] = float(np.mean(vals))
            agg[f"{k}_std"] = float(np.std(vals))
        agg["clf_ms_per_req"] = float(np.mean(clf_ms_list))
        agg["explain_ms_per_req"] = sv_extract_ms + agg["clf_ms_per_req"]
        agg["count"] = 500
        d2["part_a_localization"]["strat500"][ds_te]["SecVec_Standalone_158d"] = agg
        print(f"  [Loc SecVec_Standalone {ds_te:8s}] P={agg['precision']:.4f} R={agg['recall']:.4f} F1={agg['f1']:.4f} Jac={agg['jaccard']:.4f} lat={agg['explain_ms_per_req']:.2f}ms")

        # Synthesize Coraza WAF rules on FPAD & CVE using standalone SecVec (seed 42)
        if ds_te in ("FPAD", "CVE"):
            ds_low = ds_te.lower()
            before = d6["part_a_waf_rules"][ds_te]["before"]
            missed_idx = json.load(open(os.path.join(waf_res_dir, f"{ds_low}_missed_idx.json")))
            te_recs = load_manifest(ds_te, "test")
            p_all = clf_seed42.predict(X_te)
            pmap = {}
            for idx in missed_idx:
                req = m_te["requests"][idx]
                off, n = req["offset"], req["num_msus"]
                pmap[idx] = [0] + p_all[off : off + n].tolist()
            parts, ptypes = extract_parts_from_predictions(te_recs, pmap, missed_idx)
            uniq_pairs = list(dict.fromkeys(zip(parts, ptypes)))
            u_parts = [p for p, _ in uniq_pairs]
            u_types = [t for _, t in uniq_pairs]
            clusters, tclusters = cluster_large_dataset(u_parts, u_types, chunk_size=400)
            sigs, vtypes, _ = generate_signatures(clusters, tclusters)
            base_id = 7000001 if ds_te == "FPAD" else 7100001
            rules, raw_valid, pruned_fp = build_seclang_rules(sigs, vtypes, start_id=base_id, benign_corpus=benign_train_corpus)

            tag = "SecVec_Standalone"
            rules_path = os.path.join(WAF_OUT, f"{ds_low}_{tag}_rules.conf")
            with open(rules_path, "w", encoding="utf-8") as rf:
                rf.write("\n".join(rules) + "\n")
            out_j = os.path.join(WAF_OUT, f"{ds_low}_after_{tag}.json")
            cmd = [
                CORAZA_BIN, "-workers", "4",
                "-test", os.path.join(WS_DIR, "datasets", ds_te, "test.jsonl"),
                "-rules", rules_path,
                "-out", out_j,
            ]
            if ds_te == "CVE":
                cmd.extend(["-benign", os.path.join(WS_DIR, "datasets", "FPAD", "test.jsonl")])
            subprocess.run(cmd, check=True)
            after = json.load(open(out_j))
            after["generated_rules_raw"] = raw_valid
            after["pruned_by_benign_train"] = pruned_fp
            after["generated_rules_total"] = len(rules)
            after["unique_extracted_parts"] = len(u_parts)
            d6["part_a_waf_rules"][ds_te]["after"][tag] = after
            print(f"  [WAF {ds_te:4s} +{tag}] rules={len(rules)} Pre={after['precision']:.4f} Rec={after['recall']:.4f} (+{(after['recall']-before['recall'])*100:.1f}pp) F1={after['f1']:.4f} FPR={after['fpr']*100:.3f}%")

    with open(d2_path, "w") as f:
        json.dump(d2, f, indent=2)
    with open(d6_path, "w") as f:
        json.dump(d6, f, indent=2)
    print(f"  [Saved Step 3] ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    run_step1_whitebox_ablation()
    run_step2_standalone_secvec_poisoning_and_tfidf_lr()
    run_step3_standalone_secvec_waf_and_latency()
    print("\n[ALL DONE] Refactored experiments completed!")
