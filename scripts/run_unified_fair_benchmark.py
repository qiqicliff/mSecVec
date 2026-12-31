#!/usr/bin/env python3
"""
Unified Fair Comparative Benchmark + Core-Malicious-Payload-Removal Flip Evaluation
across ALL 5 datasets (Ordinary In-Distribution + Unseen Out-of-Distribution).

Protocol:
  1. Unified Mixed Training Corpus (`SecVec-MixTrain`, ~39,247 samples, 0% test overlap):
       - SecVec Built-in Curated Train (`secvec.BuildPayloadBenchmarkDataset()` train split: 1,268 raw + 2,536 neutral-header HTTP views)
       - Wild-GitHub `wild_train` (7,479 payloads: 3,718 atk + 3,761 hard-neg benign; `wild_holdout` excluded)
       - External-OOD train corpus (`external_ood.bin`: 19,964 cross-source payloads)
       - WCP Multi-Site Train (8,000 unconfounded in-place HTTP requests across 275 websites; 268 test websites excluded)
  2. Unified Detectors (trained ONCE on `SecVec-MixTrain`, ZERO per-dataset retraining):
       - Coraza CRS v4 (PL1)      [rule-based WAF, 0% train]
       - TF-IDF + LR              [trained once on SecVec-MixTrain]
       - FastText                 [trained once on SecVec-MixTrain]
       - WebSpotter (TextCNN)     [trained once on SecVec-MixTrain]
       - SecVec (Native)          [official SecVec v0.3.8 trained on same SecVec corpus distribution]
  3. Five Evaluation Datasets (ALL evaluated Original + Core-Malicious-Payload-Removed):
     Group I  — Ordinary / In-Distribution (training set contains same-distribution source):
       (1) Wild-GitHub Holdout (3,554: 1,709 atk + 1,845 ben)
       (2) WCP Multi-Site Test (4,000 across 268 unseen sites: 2,000 in-place atk + 2,000 ben)
     Group II — Unseen / Out-of-Distribution (0% target dataset/site/CVE in training):
       (3) FPAD (16,197: 10,609 atk + 5,588 ben; 10,593 GT-annotated attacks)
       (4) FPAD-OOD (21,180 unseen attacks; 20,995 GT-annotated attacks)
       (5) CVE Zero-Day Complete (14,836: 9,248 attacks across 499 disjoint CVEs + 5,588 ben; 9,064 GT-annotated)

Saves complete verified results to mSecVec/results/unified_fair_benchmark.json.
"""
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
import urllib.parse

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = "/root/.zrk/r26secvec"
EVAL_DIR = os.path.join(ROOT, "secvec_eval")
FRAMED = os.path.join(EVAL_DIR, "datasets", "framed")
FEAT_DIR = os.path.join(EVAL_DIR, "results", "features")
MODEL_DIR = os.path.join(ROOT, "mSecVec", "results", "models")
OUT_JSON = os.path.join(ROOT, "mSecVec", "results", "unified_fair_benchmark.json")
BUILTIN_JSONL = os.path.join(ROOT, "mSecVec", "results", "secvec_builtin_train.jsonl")
GO_HTTP_BIN = "/tmp/faithfulness_audit_bin"
GO_PAY_BIN = "/tmp/secvec_payload_batch"
CORAZA_EVAL = os.path.join(ROOT, "tools", "coraza_eval")
SEED = 42

sys.path.insert(0, os.path.join(ROOT, "mSecVec", "scripts"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from exp1_offline_detection import (
    CharFastText,
    bin_metrics,
    encode_char_texts,
    predict_torch_seq_model,
    read_framed_texts,
    read_meta,
    train_torch_seq_model,
)
from exp_causal_grounded_audit import build_raw_http, mask_gt_msus, run_coraza_pl1_raw
from run_table2_expacc_cve import build_wcp_site_disjoint_with_spans
from train_webspotter_textcnn import FastTextCNN


def parse_raw_http_to_dict(raw):
    head, _, body = raw.partition("\r\n\r\n")
    lines = head.split("\r\n")
    req_parts = lines[0].split(" ")
    method = req_parts[0] if len(req_parts) >= 1 else "GET"
    url = req_parts[1] if len(req_parts) >= 2 else "/"
    headers = "\r\n".join(lines[1:]) if len(lines) > 1 else ""
    return {"method": method, "url": url, "body": body, "headers": headers, "label": 1}


def eval_coraza_http_records(rec_dicts):
    """Run parallel coraza_eval (-workers 6) returning exact per-record binary predictions (0/1)."""
    n = len(rec_dicts)
    if n == 0:
        return np.zeros(0, dtype=np.int32)
    with tempfile.TemporaryDirectory() as td:
        in_p = os.path.join(td, "in.jsonl")
        out_p = os.path.join(td, "out.json")
        miss_p = os.path.join(td, "missed.json")
        with open(in_p, "w", encoding="utf-8") as f:
            for d in rec_dicts:
                row = {
                    "method": d["method"],
                    "url": d["url"],
                    "body": d.get("body", "") or "",
                    "headers": d.get("headers", "") or "",
                    "label": 1,  # set label=1 so missed-out lists exact indices predicted 0!
                }
                f.write(json.dumps(row) + "\n")
        subprocess.run(
            [CORAZA_EVAL, "-test", in_p, "-out", out_p, "-missed-out", miss_p, "-workers", "6"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        missed = json.load(open(miss_p)) or []
        preds = np.ones(n, dtype=np.int32)
        if missed:
            preds[np.array(missed, dtype=np.int64)] = 0
        return preds


def eval_secvec_native_http(raw_list):
    n = len(raw_list)
    if n == 0:
        return np.zeros(0, dtype=np.int32)
    with tempfile.TemporaryDirectory() as td:
        pin, pout = os.path.join(td, "in.jsonl"), os.path.join(td, "out.jsonl")
        with open(pin, "w", encoding="utf-8") as f:
            for i, rw in enumerate(raw_list):
                f.write(json.dumps({"k": str(i), "raw": rw}) + "\n")
        subprocess.run([GO_HTTP_BIN, "-mode", "http-batch", "-in", pin, "-out", pout, "-workers", "4"], check=True)
        preds = np.zeros(n, dtype=np.int32)
        for ln in open(pout):
            if ln.strip():
                o = json.loads(ln)
                preds[int(o["k"])] = 1 if o["alert"] else 0
        return preds


def eval_secvec_native_payload(raw_list):
    n = len(raw_list)
    if n == 0:
        return np.zeros(0, dtype=np.int32)
    with tempfile.TemporaryDirectory() as td:
        pin, pout = os.path.join(td, "in.jsonl"), os.path.join(td, "out.jsonl")
        with open(pin, "w", encoding="utf-8") as f:
            for i, rw in enumerate(raw_list):
                f.write(json.dumps({"k": str(i), "raw": rw}) + "\n")
        subprocess.run([GO_PAY_BIN, "-in", pin, "-out", pout, "-workers", "4"], stdout=subprocess.DEVNULL, check=True)
        preds = np.zeros(n, dtype=np.int32)
        for ln in open(pout):
            if ln.strip():
                o = json.loads(ln)
                preds[int(o["k"])] = 1 if o["alert"] else 0
        return preds


def summarize_dataset_eval(p_atk_all, p_ben, gt_mask, p_rm_gt):
    """
    Compute complete Original + Core-Malicious-Payload-Removal Flip metrics.
      p_atk_all : predictions on ALL original attacks (len = N_atk)
      p_ben     : predictions on original benign samples (len = N_ben; empty array if attack-only)
      gt_mask   : boolean mask over original attacks with valid ground-truth payload spans (len = N_atk)
      p_rm_gt   : predictions on payload-removed versions of GT-annotated attacks (len = sum(gt_mask)), true label = 0
    """
    p_atk_all = np.asarray(p_atk_all, dtype=np.int32)
    p_ben = np.asarray(p_ben, dtype=np.int32)
    gt_mask = np.asarray(gt_mask, dtype=bool)
    p_rm_gt = np.asarray(p_rm_gt, dtype=np.int32)

    n_atk = len(p_atk_all)
    n_ben = len(p_ben)
    tp_orig = int(np.sum(p_atk_all == 1))
    fn_orig = n_atk - tp_orig
    orig_rec = tp_orig / max(1, n_atk)

    if n_ben > 0:
        fp_ben = int(np.sum(p_ben == 1))
        tn_ben = n_ben - fp_ben
        orig_fpr = fp_ben / n_ben
        orig_pre = tp_orig / max(1, tp_orig + fp_ben)
        orig_f1 = (2 * orig_pre * orig_rec / (orig_pre + orig_rec)) if (orig_pre + orig_rec) > 0 else 0.0
    else:
        fp_ben = tn_ben = 0
        orig_fpr = None
        orig_f1 = None

    # Core-Malicious-Payload-Removal Flip evaluation on GT-annotated attacks
    p_atk_gt = p_atk_all[gt_mask]
    n_gt = len(p_atk_gt)
    det_gt = int(np.sum(p_atk_gt == 1))
    flipped_of_det = int(np.sum((p_atk_gt == 1) & (p_rm_gt == 0)))
    unflipped_rm_fp = int(np.sum(p_rm_gt == 1))

    flip_rate = flipped_of_det / max(1, det_gt)
    rm_fpr = unflipped_rm_fp / max(1, n_gt)
    v_rec = flipped_of_det / max(1, n_gt)

    # Paired F1 (original GT attacks [pos=1] vs. their payload-removed counterparts [neg=0])
    pair_pre = det_gt / max(1, det_gt + unflipped_rm_fp)
    pair_rec = det_gt / max(1, n_gt)
    pair_f1 = (2 * pair_pre * pair_rec / (pair_pre + pair_rec)) if (pair_pre + pair_rec) > 0 else 0.0

    # Augmented Dataset (Original attacks [pos=1] vs. Original benign U Payload-Removed attacks [neg=0])
    # Unflipped payload-removed attacks are counted strictly as False Positives!
    fp_aug = fp_ben + unflipped_rm_fp
    n_neg_aug = n_ben + n_gt
    aug_fpr = fp_aug / max(1, n_neg_aug)
    aug_pre = tp_orig / max(1, tp_orig + fp_aug)
    aug_f1 = (2 * aug_pre * orig_rec / (aug_pre + orig_rec)) if (aug_pre + orig_rec) > 0 else 0.0

    return {
        "n_atk": n_atk,
        "n_ben": n_ben,
        "n_gt_rm": n_gt,
        "orig_rec": float(orig_rec),
        "orig_fpr": None if orig_fpr is None else float(orig_fpr),
        "orig_f1": None if orig_f1 is None else float(orig_f1),
        "det_gt": det_gt,
        "flipped_of_det": flipped_of_det,
        "unflipped_rm_fp": unflipped_rm_fp,
        "flip_rate": float(flip_rate),
        "rm_fpr": float(rm_fpr),
        "v_rec": float(v_rec),
        "pair_f1": float(pair_f1),
        "aug_fpr": float(aug_fpr),
        "aug_f1": float(aug_f1),
    }


def build_unified_secvec_train():
    """Assemble SecVec-MixTrain: Built-in SecVec Train + wild_train + external_ood + WCP-train (0% test overlap)."""
    texts, ys, sources = [], [], []

    # 1. SecVec built-in curated training set (raw + neutral-header HTTP GET & POST views)
    n_bi_raw = n_bi_http = 0
    with open(BUILTIN_JSONL, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            p = r["payload"]
            y = int(r["y"])
            texts.append(p)
            ys.append(y)
            sources.append("secvec_builtin_raw")
            n_bi_raw += 1
            # Neutral-header HTTP GET query & POST form views (identical headers for both atk & ben!)
            q = urllib.parse.quote(p[:400], safe="")
            raw_get = (
                f"GET /api/v1/item?q={q} HTTP/1.1\r\n"
                f"Host: app.example.com\r\n"
                f"User-Agent: Mozilla/5.0 Chrome/131.0\r\n\r\n"
            )
            raw_post = (
                f"POST /api/v1/submit HTTP/1.1\r\n"
                f"Host: app.example.com\r\n"
                f"User-Agent: Mozilla/5.0 Chrome/131.0\r\n"
                f"Content-Type: application/x-www-form-urlencoded\r\n\r\n"
                f"data={q}"
            )
            texts.append(raw_get)
            ys.append(y)
            sources.append("secvec_builtin_http")
            texts.append(raw_post)
            ys.append(y)
            sources.append("secvec_builtin_http")
            n_bi_http += 2

    # 2. wild_train (7,479 payloads; wild_holdout strictly excluded)
    wt_txts, wt_y = read_framed_texts(os.path.join(FRAMED, "wild_train.bin"))
    texts.extend(wt_txts)
    ys.extend(wt_y.tolist())
    sources.extend(["wild_train"] * len(wt_txts))

    # 3. external_ood_train (19,964 cross-source payloads)
    ext_txts, ext_y = read_framed_texts(os.path.join(FRAMED, "external_ood.bin"))
    texts.extend(ext_txts)
    ys.extend(ext_y.tolist())
    sources.extend(["external_ood_train"] * len(ext_txts))

    # 4. WCP Multi-Site Train (8,000 site-disjoint in-place HTTP requests across 275 sites)
    wcp_tr_raws, wcp_y_tr, _, _, _, _ = build_wcp_site_disjoint_with_spans()
    texts.extend(wcp_tr_raws)
    ys.extend(wcp_y_tr.tolist())
    sources.extend(["wcp_site_train"] * len(wcp_tr_raws))

    y_arr = np.array(ys, dtype=np.int32)
    meta = {
        "total": len(texts),
        "n_attack": int(np.sum(y_arr == 1)),
        "n_benign": int(np.sum(y_arr == 0)),
        "components": {
            "secvec_builtin_raw": n_bi_raw,
            "secvec_builtin_http": n_bi_http,
            "wild_train": len(wt_txts),
            "external_ood_train": len(ext_txts),
            "wcp_site_train_275sites": len(wcp_tr_raws),
        },
    }
    return texts, y_arr, meta


def load_all_five_benchmarks():
    """Load Original + Core-Malicious-Payload-Removed splits for all 5 datasets."""
    benches = {}

    # -------------------------------------------------------------------------
    # GROUP I: Ordinary / In-Distribution Benchmarks
    # -------------------------------------------------------------------------
    # 1. Wild-GitHub Holdout (3,554: 1,709 atk + 1,845 ben)
    ho_txts, y_ho = read_framed_texts(os.path.join(FRAMED, "wild_holdout.bin"))
    ho_meta = read_meta("wild_holdout")
    wild_atk_txts, wild_ben_txts = [], []
    wild_rm_neutral, wild_rm_space = [], []
    wild_needle_mask = []
    for t, r in zip(ho_txts, ho_meta):
        if r["y"] == 1:
            wild_atk_txts.append(t)
            if r.get("is_needle"):
                wild_needle_mask.append(True)
                tb = t.encode("utf-8", errors="replace")
                ns, ne = int(r["needle_start"]), int(r["needle_end"])
                cleaned = (tb[:ns] + b" " + tb[ne:]).decode("utf-8", errors="replace")
                wild_rm_neutral.append(cleaned)
                wild_rm_space.append(cleaned)
            else:
                wild_needle_mask.append(False)
                wild_rm_neutral.append("value=1")
                wild_rm_space.append(" " * max(1, min(len(t), 64)))
        else:
            wild_ben_txts.append(t)
    benches["Wild-GitHub"] = {
        "category": "in_distribution",
        "modality": "payload",
        "atk_raws": wild_atk_txts,
        "ben_raws": wild_ben_txts,
        "gt_mask": np.ones(len(wild_atk_txts), dtype=bool),
        "rm_raws": wild_rm_neutral,
        "rm_space_raws": wild_rm_space,
        "needle_mask": np.array(wild_needle_mask, dtype=bool),
    }

    # 2. WCP Multi-Site Test (4,000 across 268 unseen sites: 2,000 paired in-place atk + 2,000 ben)
    _, _, wcp_te_raws, _, wcp_atk_raws, wcp_atk_spans = build_wcp_site_disjoint_with_spans()
    wcp_ben_raws = wcp_te_raws[:2000]
    wcp_rm_raws = []
    for rw, (gs, ge) in zip(wcp_atk_raws, wcp_atk_spans):
        rb = rw.encode("utf-8", errors="replace")
        wcp_rm_raws.append((rb[:gs] + b"1" + rb[ge:]).decode("utf-8", errors="replace"))
    benches["WCP-MultiSite"] = {
        "category": "in_distribution",
        "modality": "http",
        "atk_raws": wcp_atk_raws,
        "ben_raws": wcp_ben_raws,
        "gt_mask": np.ones(len(wcp_atk_raws), dtype=bool),
        "rm_raws": wcp_rm_raws,
        "atk_dicts": [parse_raw_http_to_dict(r) for r in wcp_atk_raws],
        "ben_dicts": [parse_raw_http_to_dict(r) for r in wcp_ben_raws],
        "rm_dicts": [parse_raw_http_to_dict(r) for r in wcp_rm_raws],
    }

    # -------------------------------------------------------------------------
    # GROUP II: Unseen / Out-of-Distribution Benchmarks (0% target in training)
    # -------------------------------------------------------------------------
    # Load FPAD/CVE shared held-out benign test set (5,588 requests)
    ben_fpad_raws, ben_fpad_dicts = [], []
    with open(os.path.join(ROOT, "WebSpotter", "datasets", "FPAD", "test.jsonl"), encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if int(r.get("label", 0)) == 0:
                m, u, b, h = r["method"], r["url"], r.get("body", "") or "", r.get("headers", "") or ""
                ben_fpad_raws.append(build_raw_http(m, u, b, h))
                ben_fpad_dicts.append({"method": m, "url": u, "body": b, "headers": h, "label": 0})

    for ds_key, ds_name, include_ben in [
        ("FPAD", "FPAD", True),
        ("FPAD-OOD", "FPAD-OOD", False),
        ("CVE", "CVE", True),
    ]:
        recs = [json.loads(ln) for ln in open(os.path.join(ROOT, "artifacts", "manifests", f"{ds_name}_test_attacks.jsonl"), encoding="utf-8")]
        atk_raws, atk_dicts, gt_mask, rm_raws, rm_dicts = [], [], [], [], []
        for r in recs:
            m, u, b, h = r["method"], r["url"], r.get("body", "") or "", r.get("headers", "") or ""
            atk_raws.append(build_raw_http(m, u, b, h))
            atk_dicts.append({"method": m, "url": u, "body": b, "headers": h, "label": 1})
            has_gt = any(g == 1 for g in r["gt"])
            gt_mask.append(has_gt)
            if has_gt:
                nm_m, nm_u, nm_b, nm_h = mask_gt_msus(r)
                rm_raws.append(build_raw_http(nm_m, nm_u, nm_b, nm_h))
                rm_dicts.append({"method": nm_m, "url": nm_u, "body": nm_b, "headers": nm_h, "label": 0})
        benches[ds_key] = {
            "category": "unseen_ood",
            "modality": "http",
            "atk_raws": atk_raws,
            "ben_raws": ben_fpad_raws if include_ben else [],
            "gt_mask": np.array(gt_mask, dtype=bool),
            "rm_raws": rm_raws,
            "atk_dicts": atk_dicts,
            "ben_dicts": ben_fpad_dicts if include_ben else [],
            "rm_dicts": rm_dicts,
        }

    return benches


def main():
    t0 = time.time()
    print("==========================================================================")
    print(" UNIFIED FAIR BENCHMARK (SecVec-MixTrain) + CORE PAYLOAD REMOVAL AUDIT")
    print("==========================================================================")

    tr_texts, y_tr, tr_meta = build_unified_secvec_train()
    print(f"[1/4] Built Unified SecVec-MixTrain: {tr_meta['total']:,} samples "
          f"(atk={tr_meta['n_attack']:,}, ben={tr_meta['n_benign']:,})")
    print("      Components:", tr_meta["components"])

    # -------------------------------------------------------------------------
    # STEP 2: Train ALL 3 Learned Baselines ONCE on exact SecVec-MixTrain
    # -------------------------------------------------------------------------
    print("\n[2/4] Training ALL learned baselines ONCE on SecVec-MixTrain (seed=42)...")

    # 2a. TF-IDF + LR
    t1 = time.time()
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=30000, sublinear_tf=True, dtype=np.float32)
    X_tr_tf = vec.fit_transform([t[:4096] for t in tr_texts])
    lr = LogisticRegression(C=4.0, max_iter=500, random_state=SEED).fit(X_tr_tf, y_tr)
    dur_lr = time.time() - t1
    with open(os.path.join(MODEL_DIR, "unified_tfidf_lr.pkl"), "wb") as f:
        pickle.dump({"vec": vec, "lr": lr}, f)
    print(f"  [TF-IDF + LR] Trained in {dur_lr:.1f}s")

    # Shared character vocab (max_len=700) for FastText & WebSpotter TextCNN
    tr_seqs, c2i = encode_char_texts(tr_texts, max_len=700)
    print(f"  [Vocab] Char vocab size = {len(c2i)}")

    # 2b. FastText
    ft = CharFastText(vocab_size=len(c2i), emb_dim=64, hidden_dim=128, n_class=2)
    dur_ft = train_torch_seq_model(ft, tr_seqs, y_tr.tolist(), epochs=10, lr=4e-3, batch_size=128, seed=SEED, tag="Unified-FastText")
    torch.save({"model": ft.state_dict(), "c2i": c2i, "max_len": 700, "model_args": {"vocab_size": len(c2i), "emb_dim": 64, "hidden_dim": 128, "n_class": 2}},
               os.path.join(MODEL_DIR, "unified_fasttext.pth"))
    print(f"  [FastText] Trained in {dur_ft:.1f}s")

    # 2c. WebSpotter (TextCNN)
    tcnn = FastTextCNN(vocab_size=len(c2i), emb_dim=128, num_filters=64, hidden_dim=128, dropout=0.1, n_class=2)
    dur_tc = train_torch_seq_model(tcnn, tr_seqs, y_tr.tolist(), epochs=6, lr=2.5e-3, batch_size=128, seed=SEED, tag="Unified-WebSpotter")
    torch.save({"model": tcnn.state_dict(), "c2i": c2i, "max_len": 700, "model_args": {"vocab_size": len(c2i), "emb_dim": 128, "num_filters": 64, "hidden_dim": 128, "dropout": 0.1, "n_class": 2}},
               os.path.join(MODEL_DIR, "unified_webspotter_textcnn.pth"))
    print(f"  [WebSpotter TextCNN] Trained in {dur_tc:.1f}s")

    # Helper predictors for the 3 unified learned models
    def pred_tfidf(raw_list):
        if not raw_list:
            return np.zeros(0, dtype=np.int32)
        return lr.predict(vec.transform([t[:4096] for t in raw_list])).astype(np.int32)

    def pred_torch(net, raw_list):
        if not raw_list:
            return np.zeros(0, dtype=np.int32)
        seqs, _ = encode_char_texts(raw_list, max_len=700, c2i=c2i)
        p, _ = predict_torch_seq_model(net, seqs, batch_size=256)
        return (p > 0).astype(np.int32)

    # -------------------------------------------------------------------------
    # STEP 3: Load ALL 5 Benchmarks & Evaluate ALL 5 Unified Methods
    # -------------------------------------------------------------------------
    print("\n[3/4] Loading all 5 benchmarks (Original + Core-Malicious-Payload-Removed)...")
    benches = load_all_five_benchmarks()
    for ds_k, b in benches.items():
        print(f"  {ds_k:14s} [{b['category']:15s}] atk={len(b['atk_raws']):6d}, ben={len(b['ben_raws']):5d}, gt_rm={len(b['rm_raws']):6d}")

    # Pre-evaluate shared FPAD/CVE benign (5,588 requests) once per method to save time
    ben_fpad_raws = benches["FPAD"]["ben_raws"]
    ben_fpad_dicts = benches["FPAD"]["ben_dicts"]
    shared_ben_preds = {
        "Coraza_CRS4_PL1": eval_coraza_http_records(ben_fpad_dicts),
        "TFIDF_LR": pred_tfidf(ben_fpad_raws),
        "FastText": pred_torch(ft, ben_fpad_raws),
        "WebSpotter": pred_torch(tcnn, ben_fpad_raws),
        "SecVec_Native": eval_secvec_native_http(ben_fpad_raws),
    }

    # Pre-load Wild-GitHub cached Coraza original predictions
    wild_meta = read_meta("wild_holdout")
    cor_wild_all = np.array(
        [1 if (json.loads(ln).get("alert") or json.loads(ln).get("interrupted")) else 0
         for ln in open(os.path.join(FEAT_DIR, "coraza_wild_pl1_rows.jsonl")) if ln.strip()],
        dtype=np.int32,
    )
    wild_y_arr = np.array([r["y"] for r in wild_meta], dtype=np.int32)
    cor_wild_atk = cor_wild_all[wild_y_arr == 1]
    cor_wild_ben = cor_wild_all[wild_y_arr == 0]

    print("\n[4/4] Evaluating all 5 unified methods across all 5 datasets...")
    results = {
        "meta": {
            "train_corpus": tr_meta,
            "train_sec": {"TFIDF_LR": dur_lr, "FastText": dur_ft, "WebSpotter": dur_tc},
            "seed": SEED,
        },
        "datasets": {},
    }

    method_order = ["Coraza_CRS4_PL1", "TFIDF_LR", "FastText", "WebSpotter", "SecVec_Native"]

    for ds_key in ["Wild-GitHub", "WCP-MultiSite", "FPAD", "FPAD-OOD", "CVE"]:
        b = benches[ds_key]
        print(f"\n--- Evaluating {ds_key} ({b['category']}) ---")
        ds_res = {"category": b["category"], "modality": b["modality"], "methods": {}}

        # Run all 5 methods on atk, ben, rm
        preds_atk, preds_ben, preds_rm = {}, {}, {}

        # 1. Coraza CRS v4 (PL1)
        if ds_key == "Wild-GitHub":
            preds_atk["Coraza_CRS4_PL1"] = cor_wild_atk
            preds_ben["Coraza_CRS4_PL1"] = cor_wild_ben
            # Run coraza-b12 on the 200 un-needled docs + 1 representative "value=1"
            ndl_mask = b["needle_mask"]
            ndl_rm_docs = [r for r, is_n in zip(b["rm_raws"], ndl_mask) if is_n]
            p_ndl_rm = run_coraza_pl1_raw(ndl_rm_docs + ["value=1"])
            p_val1 = int(p_ndl_rm[-1])
            p_cor_rm = np.full(len(b["rm_raws"]), p_val1, dtype=np.int32)
            p_cor_rm[ndl_mask] = p_ndl_rm[:-1]
            preds_rm["Coraza_CRS4_PL1"] = p_cor_rm
        else:
            preds_atk["Coraza_CRS4_PL1"] = eval_coraza_http_records(b["atk_dicts"])
            if ds_key in ("FPAD", "CVE"):
                preds_ben["Coraza_CRS4_PL1"] = shared_ben_preds["Coraza_CRS4_PL1"]
            elif ds_key == "WCP-MultiSite":
                preds_ben["Coraza_CRS4_PL1"] = eval_coraza_http_records(b["ben_dicts"])
            else:
                preds_ben["Coraza_CRS4_PL1"] = np.zeros(0, dtype=np.int32)
            preds_rm["Coraza_CRS4_PL1"] = eval_coraza_http_records(b["rm_dicts"])

        # 2. TF-IDF + LR
        preds_atk["TFIDF_LR"] = pred_tfidf(b["atk_raws"])
        preds_ben["TFIDF_LR"] = shared_ben_preds["TFIDF_LR"] if ds_key in ("FPAD", "CVE") else pred_tfidf(b["ben_raws"])
        preds_rm["TFIDF_LR"] = pred_tfidf(b["rm_raws"])

        # 3. FastText
        preds_atk["FastText"] = pred_torch(ft, b["atk_raws"])
        preds_ben["FastText"] = shared_ben_preds["FastText"] if ds_key in ("FPAD", "CVE") else pred_torch(ft, b["ben_raws"])
        preds_rm["FastText"] = pred_torch(ft, b["rm_raws"])

        # 4. WebSpotter (TextCNN)
        preds_atk["WebSpotter"] = pred_torch(tcnn, b["atk_raws"])
        preds_ben["WebSpotter"] = shared_ben_preds["WebSpotter"] if ds_key in ("FPAD", "CVE") else pred_torch(tcnn, b["ben_raws"])
        preds_rm["WebSpotter"] = pred_torch(tcnn, b["rm_raws"])

        # 5. SecVec (Native)
        if b["modality"] == "payload":
            preds_atk["SecVec_Native"] = eval_secvec_native_payload(b["atk_raws"])
            preds_ben["SecVec_Native"] = eval_secvec_native_payload(b["ben_raws"])
            preds_rm["SecVec_Native"] = eval_secvec_native_payload(b["rm_raws"])
        else:
            preds_atk["SecVec_Native"] = eval_secvec_native_http(b["atk_raws"])
            preds_ben["SecVec_Native"] = shared_ben_preds["SecVec_Native"] if ds_key in ("FPAD", "CVE") else eval_secvec_native_http(b["ben_raws"])
            preds_rm["SecVec_Native"] = eval_secvec_native_http(b["rm_raws"])

        for m in method_order:
            s = summarize_dataset_eval(preds_atk[m], preds_ben[m], b["gt_mask"], preds_rm[m])
            # Extra diagnostics for Wild-GitHub (200 needles only & space-masked standalone)
            if ds_key == "Wild-GitHub":
                nm = b["needle_mask"]
                s["needles_200"] = {
                    "orig_rec": float(np.mean(preds_atk[m][nm] == 1)),
                    "rm_fpr": float(np.mean(preds_rm[m][nm] == 1)),
                    "flip_rate": float(np.sum((preds_atk[m][nm] == 1) & (preds_rm[m][nm] == 0)) / max(1, int(np.sum(preds_atk[m][nm] == 1)))),
                    "v_rec": float(np.mean((preds_atk[m][nm] == 1) & (preds_rm[m][nm] == 0))),
                }
            # Extra diagnostic for WCP-MultiSite: restoring exact original benign value (equals preds_ben!)
            if ds_key == "WCP-MultiSite":
                pb = preds_ben[m]
                pa = preds_atk[m]
                s["restore_orig_benign"] = {
                    "rm_fpr": float(np.mean(pb == 1)),
                    "flip_rate": float(np.sum((pa == 1) & (pb == 0)) / max(1, int(np.sum(pa == 1)))),
                    "v_rec": float(np.mean((pa == 1) & (pb == 0))),
                }
            ds_res["methods"][m] = s
            fpr_s = f"{s['orig_fpr']*100:6.2f}%" if s["orig_fpr"] is not None else "    -- "
            f1_s = f"{s['orig_f1']:.3f}" if s["orig_f1"] is not None else "  -- "
            print(
                f"  {m:16s} | Orig: Rec={s['orig_rec']:.3f} FPR={fpr_s} F1={f1_s} "
                f"| Post-Removal: Flip={s['flip_rate']*100:5.1f}% RmFPR={s['rm_fpr']*100:6.2f}% "
                f"V-Rec={s['v_rec']:.3f} PairF1={s['pair_f1']:.3f} AugFPR={s['aug_fpr']*100:6.2f}% AugF1={s['aug_f1']:.3f}"
            )

        results["datasets"][ds_key] = ds_res

    results["meta"]["total_wall_sec"] = time.time() - t0
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[DONE] Saved complete unified fair benchmark to {OUT_JSON} in {results['meta']['total_wall_sec']:.1f}s")


if __name__ == "__main__":
    main()
