#!/usr/bin/env python3
"""
Exp 3 (§5.3): Robustness Evaluation:
  Part A — Detection-Level Label Poisoning (0%, 1%, 5%, 10%, 15%, 20%):
    - Wild-GitHub (3 seeds): SecVec-Scratch (128d HGB) vs TF-IDF+SVD+HGB vs TextCNN-700
    - FPAD & FPAD-OOD: SecVec-HTTPMulti-Scratch (248d HGB, 3 seeds) vs TextCNN (WebSpotter exact poison_labels)
  Part B — Localization-Level Label Poisoning (sample_rate=0.01, poison_ratio in {0%, 1%, 5%, 10%, 20%}, 3 seeds):
    - FPAD & FPAD-OOD (strat500): SecVec-Scratch (128d HGB) vs WebSpotter (IG+Nomic+RF) vs CLS (Nomic+RF) vs WS+SecVec Hybrid
  Part C — Adversarial Evasion (7 systematic obfuscation transforms, 4,000 requests) & Protocol/Syntax Twins (40 cases):
    - Coraza CRS v4 (PL1/PL2/PL3) vs TextCNN (FPAD & Wild) vs SecVec-Released
"""
import collections
import json
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import random
import struct
import sys
import time

sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import precision_recall_fscore_support

ROOT = "/root/.zrk/r26secvec"
WS_DIR = os.path.join(ROOT, "WebSpotter")
EVAL_DIR = os.path.join(ROOT, "secvec_eval")
FRAMED = os.path.join(EVAL_DIR, "datasets", "framed")
FEAT_DIR = os.path.join(EVAL_DIR, "results", "features")
OUT_DIR = os.path.join(ROOT, "mSecVec", "results")
MODEL_DIR = os.path.join(OUT_DIR, "models")
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, WS_DIR)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
sys.path.insert(0, os.path.join(ROOT, "mSecVec", "scripts"))

from core.inputter import HTTPDataset
from core.preprocess import build_vocb
from classification.utils import get_tokenizer, poison_labels
from train_webspotter_textcnn import FastTextCNN, load_fast_textcnn, make_bucketed_batches, collate_batch
from exp1_offline_detection import read_framed_texts, read_meta, bin_metrics, encode_char_texts, train_torch_seq_model, predict_torch_seq_model
from exp2_explainability import load_manifest, load_strat500, load_attr_map, load_secvec_httpparam, score_sort_features, eval_predictions_per_req

FRAME_HDR = struct.Struct(">IBI")
SEEDS = [42, 123, 888]


def flip_binary_labels(y, ratio, seed):
    y_out = np.array(y, dtype=np.int32).copy()
    if ratio <= 0:
        return y_out
    rng = np.random.RandomState(seed)
    n = len(y_out)
    idx = rng.choice(n, size=int(round(n * ratio)), replace=False)
    y_out[idx] = 1 - y_out[idx]
    return y_out


def flip_multiclass_labels(y, ratio, num_classes, seed):
    y_out = np.array(y, dtype=np.int32).copy()
    if ratio <= 0:
        return y_out
    rng = random.Random(seed)
    n = len(y_out)
    idx = rng.sample(range(n), int(round(n * ratio)))
    for i in idx:
        cur = int(y_out[i])
        choices = [c for c in range(num_classes) if c != cur]
        y_out[i] = rng.choice(choices)
    return y_out


def poison_gt(gt_list, poison_ratio, rng):
    if poison_ratio <= 0 or rng.random() >= poison_ratio:
        return gt_list
    num_ones = sum(gt_list)
    n = len(gt_list)
    out = [0] * n
    if num_ones > 0:
        for p in rng.sample(range(n), min(num_ones, n)):
            out[p] = 1
    elif n > 0:
        out[rng.randint(0, n - 1)] = 1
    return out


def run_part_a_detection_poisoning():
    print("\n================ PART A: Detection-Level Label Poisoning (0% to 20%) ================")
    ratios = [0.0, 0.01, 0.05, 0.10, 0.20]
    out = {"wild_github": {}, "fpad_http": {}}

    # 1. Wild-GitHub (3 seeds for SecVec-Scratch & TF-IDF+SVD+HGB; seed=42 for TextCNN-700)
    tr_texts, y_tr = read_framed_texts(os.path.join(FRAMED, "wild_train.bin"))
    ho_texts, y_ho = read_framed_texts(os.path.join(FRAMED, "wild_holdout.bin"))
    X_tr = np.fromfile(os.path.join(FEAT_DIR, "wild_train_pvec4x.f32"), dtype=np.float32).reshape(-1, 256)[:, :128]
    X_ho = np.fromfile(os.path.join(FEAT_DIR, "wild_holdout_pvec4x.f32"), dtype=np.float32).reshape(-1, 256)[:, :128]

    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=30000, sublinear_tf=True, dtype=np.float32)
    svd = TruncatedSVD(n_components=128, random_state=42)
    Z_tr = svd.fit_transform(vec.fit_transform([t[:4096] for t in tr_texts]))
    Z_ho = svd.transform(vec.transform([t[:4096] for t in ho_texts]))

    tr_seqs, c2i = encode_char_texts(tr_texts, max_len=700)
    ho_seqs, _ = encode_char_texts(ho_texts, max_len=700, c2i=c2i)

    for mname in ("SecVec_Scratch_128d", "TFIDF_SVD_HGB", "TextCNN_700"):
        out["wild_github"][mname] = {}

    for r in ratios:
        sv_f1, sv_fpr, tf_f1, tf_fpr = [], [], [], []
        for s in SEEDS:
            yp = flip_binary_labels(y_tr, r, s)
            c1 = HistGradientBoostingClassifier(max_iter=250, max_depth=8, l2_regularization=1.0, learning_rate=0.06, random_state=s)
            c1.fit(X_tr, yp)
            m1 = bin_metrics(y_ho, c1.predict(X_ho))
            sv_f1.append(m1["f1"]); sv_fpr.append(m1["fpr"])

            c2 = HistGradientBoostingClassifier(max_iter=250, max_depth=8, l2_regularization=1.0, learning_rate=0.06, random_state=s)
            c2.fit(Z_tr, yp)
            m2 = bin_metrics(y_ho, c2.predict(Z_ho))
            tf_f1.append(m2["f1"]); tf_fpr.append(m2["fpr"])

        out["wild_github"]["SecVec_Scratch_128d"][str(r)] = {
            "f1": float(np.mean(sv_f1)), "f1_std": float(np.std(sv_f1)),
            "fpr": float(np.mean(sv_fpr)), "fpr_std": float(np.std(sv_fpr)),
        }
        out["wild_github"]["TFIDF_SVD_HGB"][str(r)] = {
            "f1": float(np.mean(tf_f1)), "f1_std": float(np.std(tf_f1)),
            "fpr": float(np.mean(tf_fpr)), "fpr_std": float(np.std(tf_fpr)),
        }

        # TextCNN-700 on Wild-GitHub (reuse clean at r=0.0; train 5 epochs batch_size=128 at r>0)
        if r == 0.0:
            ck0 = torch.load(os.path.join(MODEL_DIR, "textcnn_wild_mc.pth"), map_location="cpu")
            net0 = FastTextCNN(**ck0["model_args"]); net0.load_state_dict(ck0["model"])
            ho_s0, _ = encode_char_texts(ho_texts, max_len=700, c2i=ck0["c2i"])
            p0, _ = predict_torch_seq_model(net0, ho_s0)
            m3 = bin_metrics(y_ho, (p0 > 0).astype(np.int32))
        else:
            yp_cnn = flip_binary_labels(y_tr, r, 42)
            net = FastTextCNN(vocab_size=len(c2i), emb_dim=128, num_filters=64, hidden_dim=128, dropout=0.1, n_class=2)
            train_torch_seq_model(net, tr_seqs, yp_cnn.tolist(), epochs=5, lr=2.5e-3, batch_size=128, seed=42, tag=f"TextCNN-Wild-p{r}")
            p_ho, _ = predict_torch_seq_model(net, ho_seqs)
            m3 = bin_metrics(y_ho, p_ho)
        out["wild_github"]["TextCNN_700"][str(r)] = {"f1": m3["f1"], "fpr": m3["fpr"], "recall": m3["recall"], "precision": m3["precision"]}
        print(f"  [Wild poison={r:4.2f}] SecVec F1={np.mean(sv_f1):.4f} (FPR={np.mean(sv_fpr):.4f}) "
              f"| TFIDF F1={np.mean(tf_f1):.4f} (FPR={np.mean(tf_fpr):.4f}) "
              f"| TextCNN F1={m3['f1']:.4f} (FPR={m3['fpr']:.4f})")

    # 2. FPAD & FPAD-OOD HTTP Detection-Level Poisoning (SecVec-HTTPMulti-Scratch vs TextCNN)
    hm_dir = os.path.join(ROOT, "artifacts", "secvec", "httpmulti")
    m_tr = json.load(open(os.path.join(hm_dir, "FPAD_train_scratch_httpmulti_meta.json")))
    m_te = json.load(open(os.path.join(hm_dir, "FPAD_test_scratch_httpmulti_meta.json")))
    m_ood = json.load(open(os.path.join(hm_dir, "FPAD-OOD_test_scratch_httpmulti_meta.json")))
    X_fpad_tr = np.fromfile(os.path.join(hm_dir, "FPAD_train_scratch_httpmulti.f32"), dtype=np.float32).reshape(m_tr["count"], m_tr["dim"])
    X_fpad_te = np.fromfile(os.path.join(hm_dir, "FPAD_test_scratch_httpmulti.f32"), dtype=np.float32).reshape(m_te["count"], m_te["dim"])
    X_ood_te = np.fromfile(os.path.join(hm_dir, "FPAD-OOD_test_scratch_httpmulti.f32"), dtype=np.float32).reshape(m_ood["count"], m_ood["dim"])
    y_fpad_tr = np.array(m_tr["labels"], dtype=np.int32)
    y_fpad_te = np.array(m_te["labels"], dtype=np.int32)
    y_ood_te = np.array(m_ood["labels"], dtype=np.int32)
    n_cls = int(y_fpad_tr.max()) + 1

    # Load FPAD & FPAD-OOD TextCNN tokenized sequences once
    ds_tr = HTTPDataset.load_from(os.path.join(WS_DIR, "datasets", "FPAD", "train.jsonl"))
    ds_te = HTTPDataset.load_from(os.path.join(WS_DIR, "datasets", "FPAD", "test.jsonl"))
    ds_ood = HTTPDataset.load_from(os.path.join(WS_DIR, "datasets", "FPAD-OOD", "test.jsonl"))
    tok = get_tokenizer("char", "fpad", True)
    s_tr = [tok(req)[0][:700] for req in ds_tr]
    s_te = [tok(req)[0][:700] for req in ds_te]
    s_ood = [tok(req)[0][:700] for req in ds_ood]
    w2i, _ = build_vocb(s_tr)
    unk = w2i.get("<UNK>", 1)
    id_tr = [[w2i.get(c, unk) for c in s] for s in s_tr]
    id_te = [[w2i.get(c, unk) for c in s] for s in s_te]
    id_ood = [[w2i.get(c, unk) for c in s] for s in s_ood]

    out["fpad_http"] = {
        "SecVec_HTTPMulti_Scratch": {"FPAD": {}, "FPAD-OOD": {}},
        "TextCNN_WebSpotter": {"FPAD": {}, "FPAD-OOD": {}},
    }
    tcnn_clean = json.load(open(os.path.join(ROOT, "artifacts", "results", "textcnn_summary_clean.json")))["FPAD"]
    http_ratios = [0.0, 0.01, 0.05, 0.10, 0.20]
    for r in http_ratios:
        # SecVec-HTTPMulti-Scratch (3 seeds)
        f_bf1, f_mf1, f_fpr, o_bf1, o_mf1 = [], [], [], [], []
        for s in SEEDS:
            yp = flip_multiclass_labels(y_fpad_tr, r, n_cls, s)
            clf = HistGradientBoostingClassifier(max_iter=200, max_depth=8, l2_regularization=1.0, learning_rate=0.06, random_state=s)
            clf.fit(X_fpad_tr, yp)
            p_te = clf.predict(X_fpad_te)
            p_ood = clf.predict(X_ood_te)
            bm_te = bin_metrics((y_fpad_te > 0).astype(np.int32), (p_te > 0).astype(np.int32))
            bm_ood = bin_metrics((y_ood_te > 0).astype(np.int32), (p_ood > 0).astype(np.int32))
            _, _, mf_te, _ = precision_recall_fscore_support(y_fpad_te, p_te, average="macro", zero_division=0)
            _, _, mf_ood, _ = precision_recall_fscore_support(y_ood_te, p_ood, average="macro", zero_division=0)
            f_bf1.append(bm_te["f1"]); f_mf1.append(float(mf_te)); f_fpr.append(bm_te["fpr"])
            o_bf1.append(bm_ood["f1"]); o_mf1.append(float(mf_ood))
        out["fpad_http"]["SecVec_HTTPMulti_Scratch"]["FPAD"][str(r)] = {
            "bin_f1": float(np.mean(f_bf1)), "bin_f1_std": float(np.std(f_bf1)),
            "macro_f1": float(np.mean(f_mf1)), "fpr": float(np.mean(f_fpr)),
        }
        out["fpad_http"]["SecVec_HTTPMulti_Scratch"]["FPAD-OOD"][str(r)] = {
            "bin_f1": float(np.mean(o_bf1)), "bin_f1_std": float(np.std(o_bf1)),
            "macro_f1": float(np.mean(o_mf1)),
        }

        # TextCNN (reuse clean at r=0.0; train poisoned 4 epochs at r>0)
        if r == 0.0:
            net0, w2i0, _, _, _ = load_fast_textcnn(os.path.join(ROOT, "artifacts", "ws_models", "textcnn-FPAD-clean.pth"))
            unk0 = w2i0.get("<UNK>", 1)
            te_ids0 = [[w2i0.get(c, unk0) for c in s] for s in s_te]
            ood_ids0 = [[w2i0.get(c, unk0) for c in s] for s in s_ood]
            p_te0, _ = predict_torch_seq_model(net0, te_ids0)
            p_ood0, _ = predict_torch_seq_model(net0, ood_ids0)
            bm_te0 = bin_metrics((y_fpad_te > 0).astype(np.int32), (p_te0 > 0).astype(np.int32))
            bm_ood0 = bin_metrics((y_ood_te > 0).astype(np.int32), (p_ood0 > 0).astype(np.int32))
            _, _, mf_te0, _ = precision_recall_fscore_support(y_fpad_te, p_te0, average="macro", zero_division=0)
            _, _, mf_ood0, _ = precision_recall_fscore_support(y_ood_te, p_ood0, average="macro", zero_division=0)
            out["fpad_http"]["TextCNN_WebSpotter"]["FPAD"]["0.0"] = {
                "bin_f1": bm_te0["f1"],
                "macro_f1": float(mf_te0),
                "fpr": bm_te0["fpr"],
            }
            out["fpad_http"]["TextCNN_WebSpotter"]["FPAD-OOD"]["0.0"] = {
                "bin_f1": bm_ood0["f1"],
                "macro_f1": float(mf_ood0),
            }
        else:
            yp = flip_multiclass_labels(y_fpad_tr, r, n_cls, 42)
            net = FastTextCNN(vocab_size=len(w2i), emb_dim=128, num_filters=64, hidden_dim=128, dropout=0.0, n_class=n_cls)
            train_torch_seq_model(net, id_tr, yp.tolist(), epochs=4, lr=2e-3, batch_size=128, seed=42, tag=f"TextCNN-FPAD-p{r}")
            p_te, _ = predict_torch_seq_model(net, id_te)
            p_ood, _ = predict_torch_seq_model(net, id_ood)
            bm_te = bin_metrics((y_fpad_te > 0).astype(np.int32), (p_te > 0).astype(np.int32))
            bm_ood = bin_metrics((y_ood_te > 0).astype(np.int32), (p_ood > 0).astype(np.int32))
            _, _, mf_te, _ = precision_recall_fscore_support(y_fpad_te, p_te, average="macro", zero_division=0)
            _, _, mf_ood, _ = precision_recall_fscore_support(y_ood_te, p_ood, average="macro", zero_division=0)
            out["fpad_http"]["TextCNN_WebSpotter"]["FPAD"][str(r)] = {"bin_f1": bm_te["f1"], "macro_f1": float(mf_te), "fpr": bm_te["fpr"]}
            out["fpad_http"]["TextCNN_WebSpotter"]["FPAD-OOD"][str(r)] = {"bin_f1": bm_ood["f1"], "macro_f1": float(mf_ood)}

        sv_f = out["fpad_http"]["SecVec_HTTPMulti_Scratch"]["FPAD"][str(r)]
        tc_f = out["fpad_http"]["TextCNN_WebSpotter"]["FPAD"][str(r)]
        sv_o = out["fpad_http"]["SecVec_HTTPMulti_Scratch"]["FPAD-OOD"][str(r)]
        tc_o = out["fpad_http"]["TextCNN_WebSpotter"]["FPAD-OOD"][str(r)]
        print(f"  [FPAD poison={r:4.2f}] SecVec binF1={sv_f['bin_f1']:.4f} Mac={sv_f['macro_f1']:.4f} OOD={sv_o['bin_f1']:.4f} "
              f"| TextCNN binF1={tc_f['bin_f1']:.4f} Mac={tc_f['macro_f1']:.4f} OOD={tc_o['bin_f1']:.4f}")
    return out


def run_part_b_localization_poisoning():
    print("\n================ PART B: Localization-Level Label Poisoning (FPAD & FPAD-OOD, sr=1%, 3 seeds) ================")
    ratios = [0.0, 0.01, 0.05, 0.10, 0.20]
    tr_recs = load_manifest("FPAD", "train")
    te_recs = load_manifest("FPAD", "test")
    ood_recs = load_manifest("FPAD-OOD", "test")
    te_idx = load_strat500("FPAD")
    ood_idx = load_strat500("FPAD-OOD")

    ig_tr, _ = load_attr_map("FPAD", "train", "ig_all", "abs_dot")
    ig_te, _ = load_attr_map("FPAD", "test", "ig_all", "abs_dot")
    ig_ood, _ = load_attr_map("FPAD-OOD", "test", "ig_all", "abs_dot")

    sv_tr_hp, sv_tr_reqs, _ = load_secvec_httpparam("FPAD", "train")
    sv_te_hp, sv_te_reqs, _ = load_secvec_httpparam("FPAD", "test")
    sv_ood_hp, sv_ood_reqs, _ = load_secvec_httpparam("FPAD-OOD", "test")

    nomic_keys = json.load(open(os.path.join(OUT_DIR, "nomic_strat500_keys.json")))
    nomic_arr = np.load(os.path.join(OUT_DIR, "nomic_strat500_cache.npz"))["embs"]
    nomic_map = {k: i for i, k in enumerate(nomic_keys)}

    modes = [
        ("SecVec_Scratch_128d", "secvec_param", "hgb"),
        ("WebSpotter_1pct", "webspotter", "rf"),
        ("CLS_Nomic_1pct", "cls_nomic", "rf"),
        ("WS_SecVec_Hybrid_1pct", "ws_secvec", "rf"),
    ]
    out = {name: {"FPAD": {}, "FPAD-OOD": {}} for name, _, _ in modes}

    def build_X(mode, recs, idxs, sc_map, sv_hp, sv_reqs):
        rows, offs, cur = [], {}, 0
        for idx in idxs:
            msus = recs[idx]["msus"][1:]
            n_m = len(msus)
            if n_m == 0:
                offs[idx] = (cur, cur)
                continue
            parts = []
            if mode in ("webspotter", "ws_secvec"):
                parts.append(score_sort_features(sc_map[idx], k=10))
            if mode in ("cls_nomic", "webspotter"):
                parts.append(np.vstack([nomic_arr[nomic_map[t]] for t in msus]))
            if mode in ("secvec_param", "ws_secvec"):
                off = sv_reqs[idx]["offset"]
                parts.append(sv_hp[off : off + n_m])
            rows.append(np.hstack(parts) if len(parts) > 1 else parts[0])
            offs[idx] = (cur, cur + n_m)
            cur += n_m
        return np.vstack(rows).astype(np.float32), offs

    for name, mode, clf_kind in modes:
        X_te, te_offs = build_X(mode, te_recs, te_idx, ig_te, sv_te_hp, sv_te_reqs)
        X_ood, ood_offs = build_X(mode, ood_recs, ood_idx, ig_ood, sv_ood_hp, sv_ood_reqs)
        for r in ratios:
            f_f1s, o_f1s = [], []
            for s in SEEDS:
                rng = random.Random(s)
                np_rng = np.random.RandomState(s)
                chosen = rng.sample(range(len(tr_recs)), int(round(len(tr_recs) * 0.01)))
                X_tr, tr_offs = build_X(mode, tr_recs, chosen, ig_tr, sv_tr_hp, sv_tr_reqs)
                pos, neg = [], []
                for idx in chosen:
                    s0, s1 = tr_offs[idx]
                    gt = poison_gt(tr_recs[idx]["gt"], r, rng)
                    for m in range(s1 - s0):
                        (pos if gt[m + 1] == 1 else neg).append(s0 + m)
                if len(neg) > len(pos) and len(pos) > 0:
                    neg = rng.sample(neg, len(pos))
                sel = pos + neg
                y = np.array([1] * len(pos) + [0] * len(neg), dtype=np.int32)
                perm = np_rng.permutation(len(sel))
                if clf_kind == "rf":
                    clf = RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=s)
                else:
                    clf = HistGradientBoostingClassifier(max_iter=200, max_depth=8, learning_rate=0.06, random_state=s)
                clf.fit(X_tr[np.array(sel)[perm]], y[perm])

                p_te = clf.predict(X_te)
                pm_te = {idx: [0] + p_te[te_offs[idx][0] : te_offs[idx][1]].tolist() for idx in te_idx}
                f_f1s.append(eval_predictions_per_req(te_recs, pm_te)["f1"])

                p_ood = clf.predict(X_ood)
                pm_ood = {idx: [0] + p_ood[ood_offs[idx][0] : ood_offs[idx][1]].tolist() for idx in ood_idx}
                o_f1s.append(eval_predictions_per_req(ood_recs, pm_ood)["f1"])

            out[name]["FPAD"][str(r)] = {"f1": float(np.mean(f_f1s)), "f1_std": float(np.std(f_f1s))}
            out[name]["FPAD-OOD"][str(r)] = {"f1": float(np.mean(o_f1s)), "f1_std": float(np.std(o_f1s))}
            print(f"  [LocPoison {name:22s} r={r:4.2f}] FPAD F1={np.mean(f_f1s):.4f}±{np.std(f_f1s):.4f} | OOD F1={np.mean(o_f1s):.4f}±{np.std(o_f1s):.4f}")
    return out


def run_part_c_evasion_and_twins():
    print("\n================ PART C: 7-Transform Adversarial Evasion & Protocol/Syntax Twins ================")
    ev_meta = read_meta("wcp_evasion_suite")
    ev_texts, ev_y = read_framed_texts(os.path.join(FRAMED, "wcp_evasion_suite.bin"))
    tw_meta = read_meta("protocol_twins")
    tw_texts, tw_y = read_framed_texts(os.path.join(FRAMED, "protocol_twins.bin"))

    ev_names = sorted({r["evasion"] for r in ev_meta})
    out = {"evasion_suite": {}, "protocol_twins": {}}

    # 1. SecVec-Released (cached decisions)
    ev_sv_decs = json.load(open(os.path.join(FEAT_DIR, "wcp_evasion_suite_heur_decisions.json")))["decisions"]
    tw_sv_decs = json.load(open(os.path.join(FEAT_DIR, "protocol_twins_heur_decisions.json")))["decisions"]
    ev_sv_pred = np.array([1 if d["alert"] else 0 for d in ev_sv_decs], dtype=np.int32)
    tw_sv_pred = np.array([1 if d["alert"] else 0 for d in tw_sv_decs], dtype=np.int32)

    # 2. Coraza CRS v4 PL1, PL2, PL3 (cached rows)
    preds_ev = {"SecVec_Released": ev_sv_pred}
    preds_tw = {"SecVec_Released": tw_sv_pred}
    for pl in (1, 2, 3):
        preds_ev[f"Coraza_PL{pl}"] = np.array(
            [1 if (json.loads(l).get("alert") or json.loads(l).get("interrupted")) else 0
             for l in open(os.path.join(FEAT_DIR, f"coraza_wcp_evasion_suite_pl{pl}_rows.jsonl")) if l.strip()],
            dtype=np.int32,
        )
        preds_tw[f"Coraza_PL{pl}"] = np.array(
            [1 if (json.loads(l).get("alert") or json.loads(l).get("interrupted")) else 0
             for l in open(os.path.join(FEAT_DIR, f"coraza_protocol_twins_pl{pl}_rows.jsonl")) if l.strip()],
            dtype=np.int32,
        )

    # 3. TextCNN-Wild (trained on Wild-GitHub) & TextCNN-FPAD (WebSpotter FPAD checkpoint)
    ckpt_w = torch.load(os.path.join(MODEL_DIR, "textcnn_wild_mc.pth"), map_location="cpu")
    net_w = FastTextCNN(**ckpt_w["model_args"]); net_w.load_state_dict(ckpt_w["model"])
    c2i_w = ckpt_w["c2i"]
    ev_seq_w, _ = encode_char_texts(ev_texts, max_len=700, c2i=c2i_w)
    tw_seq_w, _ = encode_char_texts(tw_texts, max_len=700, c2i=c2i_w)
    pew, _ = predict_torch_seq_model(net_w, ev_seq_w)
    ptw, _ = predict_torch_seq_model(net_w, tw_seq_w)
    preds_ev["TextCNN_Wild"] = (pew > 0).astype(np.int32)
    preds_tw["TextCNN_Wild"] = (ptw > 0).astype(np.int32)

    net_f, w2i_f, _, _, _ = load_fast_textcnn(os.path.join(ROOT, "artifacts", "ws_models", "textcnn-FPAD-clean.pth"))
    unk_f = w2i_f.get("<UNK>", 1)
    ev_seq_f = [[w2i_f.get(ch, unk_f) for ch in t[:700]] for t in ev_texts]
    tw_seq_f = [[w2i_f.get(ch, unk_f) for ch in t[:700]] for t in tw_texts]
    p_ef, _ = predict_torch_seq_model(net_f, ev_seq_f)
    p_tf, _ = predict_torch_seq_model(net_f, tw_seq_f)
    preds_ev["TextCNN_FPAD"] = (p_ef > 0).astype(np.int32)
    preds_tw["TextCNN_FPAD"] = (p_tf > 0).astype(np.int32)

    for mname, p_arr in preds_ev.items():
        by_ev = {}
        for ev in ev_names:
            idx = [i for i, r in enumerate(ev_meta) if r["evasion"] == ev]
            hit = int(np.sum(p_arr[idx] == 1))
            by_ev[ev] = {"hit": hit, "total": len(idx), "recall": hit / max(1, len(idx))}
        # Mean recall across 7 obfuscated transforms (excluding 0_original)
        obf_recs = [by_ev[ev]["recall"] for ev in ev_names if not ev.startswith("0_")]
        by_ev["mean_7_obfuscated"] = float(np.mean(obf_recs))
        out["evasion_suite"][mname] = by_ev
        print(f"  [Evasion {mname:16s}] Orig={by_ev['0_original']['recall']:.4f} | Mean7Obf={by_ev['mean_7_obfuscated']:.4f} "
              f"| 2xURL={by_ev['1_double_url']['recall']:.3f} B64={by_ev['3_b64_json']['recall']:.3f} Ghost={by_ev['6_ghostbits_utf16']['recall']:.3f} SOAP={by_ev['7_soap_cdata']['recall']:.3f}")

    for mname, p_arr in preds_tw.items():
        m = bin_metrics(tw_y, p_arr)
        out["protocol_twins"][mname] = m
        print(f"  [Twins   {mname:16s}] TPR={m['recall']:.4f} ({m['tp']}/{m['tp']+m['fn']}) FPR={m['fpr']:.4f} ({m['fp']}/{m['fp']+m['tn']}) F1={m['f1']:.4f}")
    return out


def main():
    t0 = time.time()
    out_path = os.path.join(OUT_DIR, "exp3_robustness.json")
    out = json.load(open(out_path)) if os.path.exists(out_path) else {}
    if "part_b_localization_poisoning" not in out:
        out["part_b_localization_poisoning"] = run_part_b_localization_poisoning()
    else:
        print("[SKIP] Reusing already-completed part_b_localization_poisoning from exp3_robustness.json")
    if "part_c_evasion_twins" not in out:
        out["part_c_evasion_twins"] = run_part_c_evasion_and_twins()
    else:
        print("[SKIP] Reusing already-completed part_c_evasion_twins from exp3_robustness.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    if "part_a_detection_poisoning" not in out:
        out["part_a_detection_poisoning"] = run_part_a_detection_poisoning()
    else:
        print("[SKIP] Reusing already-completed part_a_detection_poisoning from exp3_robustness.json")
    out["total_wall_sec"] = time.time() - t0
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Exp 3 completed in {out['total_wall_sec']:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
