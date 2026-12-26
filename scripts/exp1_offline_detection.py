#!/usr/bin/env python3
"""
Exp 1 (§5.1): Offline Detection, Hard-Negative FP Suppression, Open-Set & Cross-Site Generalization.

Part A — SecVec Native Multi-Genre & Hard-Negative Benchmarks:
  - Wild-GitHub (wild_train=7,479 -> wild_holdout=3,554: 14 attack classes, 5 hard-negative genres, 200 long-doc needles up to 54KB)
  - External-OOD (19,964 unseen-source payloads, 0% target fine-tuning)
  - HackSkills/PATT (34 cross-family probes)
  - Open-Set Leave-5-Families-Out (hold out AtkSSTI, AtkSSRF, AtkXXE, AtkCodeWebShell, AtkDeserialization)
  Baselines (identical wild_train, seed=42):
    Coraza CRS v4 (PL1/PL2/PL3), TF-IDF+LR, TF-IDF+SVD+HGB, TextCNN (WebSpotter-Det, max_len=700),
    Bi-LSTM (max_len=700), SecVec-Scratch (128d HGB), SecVec-Released (64d & 128d).

Part B — Public Multi-Field HTTP Benchmarks & Cross-Site Zero-Shot Transfer:
  - FPAD (37,779 / 16,197), FPAD-OOD (21,180 unseen attacks), CVE (42,449 / 9,248; 0% CVE overlap), PKDD (40,092 / 10,024; HTTP headers)
  Baselines:
    Coraza CRS v4 (PL1), TF-IDF+SVD+HGB, TextCNN (WebSpotter-Det),
    SecVec-Released (0% target training), SecVec-HTTPMulti-Scratch (248d HGB, 0 pretrained weights).
  Also evaluates full Cross-Site Zero-Shot Transfer matrix (FPAD <-> CVE <-> PKDD).
"""
import collections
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

sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support

ROOT = "/root/.zrk/r26secvec"
WS_DIR = os.path.join(ROOT, "WebSpotter")
EVAL_DIR = os.path.join(ROOT, "secvec_eval")
FRAMED = os.path.join(EVAL_DIR, "datasets", "framed")
FEAT_DIR = os.path.join(EVAL_DIR, "results", "features")
OUT_DIR = os.path.join(ROOT, "mSecVec", "results")
MODEL_DIR = os.path.join(ROOT, "mSecVec", "results", "models")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

sys.path.insert(0, WS_DIR)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from core.inputter import HTTPDataset
from core.preprocess import build_vocb
from classification.utils import get_tokenizer
from train_webspotter_textcnn import (
    FastTextCNN,
    load_fast_textcnn,
    make_bucketed_batches,
    collate_batch,
    eval_detector,
)

FRAME_HDR = struct.Struct(">IBI")
SEED = 42


def set_seed(s=42):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def read_framed_texts(bin_path):
    texts, ys = [], []
    with open(bin_path, "rb") as f:
        while True:
            hdr = f.read(9)
            if not hdr:
                break
            _, y, n = FRAME_HDR.unpack(hdr)
            raw = f.read(n)
            texts.append(raw.decode("utf-8", errors="replace"))
            ys.append(y)
    return texts, np.array(ys, dtype=np.int32)


def read_meta(name):
    with open(os.path.join(FRAMED, f"{name}_meta.json")) as f:
        m = json.load(f)
    return m["records"] if isinstance(m, dict) else m


def bin_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.int32)
    y_pred = np.asarray(y_pred, dtype=np.int32)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    pre = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * pre * rec / (pre + rec) if (pre + rec) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    tnr = tn / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": pre, "recall": rec, "f1": f1,
        "fpr": fpr, "balanced_acc": 0.5 * (rec + tnr),
    }


def genre_fpr_breakdown(records, y_pred):
    by_g = collections.defaultdict(lambda: [0, 0])
    for r, p in zip(records, y_pred):
        if r["y"] == 0:
            g = r.get("genre") or r.get("label") or "benign"
            by_g[g][1] += 1
            if int(p) == 1:
                by_g[g][0] += 1
    out = {}
    for g, (fp, tot) in sorted(by_g.items()):
        out[g] = {"fp": fp, "total": tot, "fpr": fp / tot if tot else 0.0}
    return out


def needle_recall_by_len(records, y_pred):
    buckets = [("<1KB", 0, 1024), ("1-8KB", 1024, 8192), ("8-32KB", 8192, 32768), (">32KB", 32768, 10**9)]
    out = {}
    tot_hit, tot_n = 0, 0
    for name, lo, hi in buckets:
        hit, n = 0, 0
        for r, p in zip(records, y_pred):
            if r.get("is_needle"):
                bl = int(r["byte_len"])
                if lo <= bl < hi:
                    n += 1
                    tot_n += 1
                    if int(p) == 1:
                        hit += 1
                        tot_hit += 1
        out[name] = {"hit": hit, "total": n, "recall": hit / n if n else 0.0}
    out["all"] = {"hit": tot_hit, "total": tot_n, "recall": tot_hit / tot_n if tot_n else 0.0}
    return out


def attack_macro_f1(true_labels, pred_labels, atk_classes):
    # Compute 14-class attack Macro-F1 across all samples (evaluated strictly on attack class set)
    c2i = {c: i for i, c in enumerate(atk_classes)}
    y_t = [c2i.get(lbl, -1) for lbl in true_labels]
    y_p = [c2i.get(lbl, -1) for lbl in pred_labels]
    # Standard multi-class F1 averaged over the 14 attack classes (benign/other mapped to -1)
    f1s = []
    for i, c in enumerate(atk_classes):
        tp = sum(1 for t, p in zip(y_t, y_p) if t == i and p == i)
        fp = sum(1 for t, p in zip(y_t, y_p) if t != i and p == i)
        fn = sum(1 for t, p in zip(y_t, y_p) if t == i and p != i)
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        f1s.append(f1)
    return float(np.mean(f1s))


class CharFastText(nn.Module):
    def __init__(self, vocab_size, emb_dim=64, hidden_dim=128, n_class=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.fc1 = nn.Linear(emb_dim * 2, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, n_class)

    def forward(self, x):
        e = self.embedding(x)
        mask = (x != 0).unsqueeze(-1).float()
        avg_h = (e * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        max_h = e.masked_fill(x.unsqueeze(-1) == 0, -1e9).max(dim=1).values
        return self.fc2(F.relu(self.fc1(torch.cat([avg_h, max_h], dim=1))))


def encode_char_texts(texts, max_len=700, c2i=None):
    if c2i is None:
        freq = collections.Counter()
        for t in texts:
            freq.update(t[:max_len])
        c2i = {"<PAD>": 0, "<UNK>": 1}
        for ch, _ in freq.most_common(512):
            if ch not in c2i:
                c2i[ch] = len(c2i)
    unk = c2i["<UNK>"]
    seqs = [[c2i.get(ch, unk) for ch in t[:max_len]] for t in texts]
    return seqs, c2i


def train_torch_seq_model(model, train_seqs, train_y, epochs=8, lr=1.5e-3, batch_size=64, seed=42, tag="model"):
    set_seed(seed)
    torch.set_num_threads(4)
    opt = optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    t0 = time.time()
    for ep in range(epochs):
        ep_t0 = time.time()
        model.train()
        batches = make_bucketed_batches(train_seqs, train_y, batch_size=batch_size, shuffle=True, seed=seed + ep)
        tot_loss = 0.0
        for bidx in batches:
            xb, yb = collate_batch(train_seqs, train_y, bidx)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
        print(f"    [{tag}] ep {ep+1}/{epochs} loss={tot_loss/max(1,len(batches)):.4f} ({time.time()-ep_t0:.1f}s)")
    dur = time.time() - t0
    torch.set_num_threads(1)
    return dur


def predict_torch_seq_model(model, seqs, batch_size=128):
    torch.set_num_threads(4)
    model.eval()
    dummy_y = [0] * len(seqs)
    batches = make_bucketed_batches(seqs, dummy_y, batch_size=batch_size, shuffle=False)
    preds = np.zeros(len(seqs), dtype=np.int32)
    probs = np.zeros(len(seqs), dtype=np.float32)
    with torch.no_grad():
        for bidx in batches:
            xb, _ = collate_batch(seqs, dummy_y, bidx)
            logits = model(xb)
            p = logits.argmax(dim=1).numpy()
            pr = F.softmax(logits, dim=1)
            atk_p = (1.0 - pr[:, 0]).numpy()
            for row, i in enumerate(bidx):
                preds[i] = int(p[row])
                probs[i] = float(atk_p[row])
    torch.set_num_threads(1)
    return preds, probs


def run_part_a_wild():
    print("\n================ PART A: Wild-GitHub + External-OOD + HackSkills + Open-Set L5FO ================")
    tr_texts, y_tr = read_framed_texts(os.path.join(FRAMED, "wild_train.bin"))
    ho_texts, y_ho = read_framed_texts(os.path.join(FRAMED, "wild_holdout.bin"))
    ext_texts, y_ext = read_framed_texts(os.path.join(FRAMED, "external_ood.bin"))
    hs_texts, y_hs = read_framed_texts(os.path.join(FRAMED, "hackskills_holdout.bin"))

    tr_meta = read_meta("wild_train")
    ho_meta = read_meta("wild_holdout")
    ext_meta = read_meta("external_ood")
    hs_meta = read_meta("hackskills_holdout")

    atk_classes = sorted({r["label"] for r in tr_meta if r["y"] == 1})
    all_mc_classes = ["Benign"] + atk_classes
    mc2i = {c: i for i, c in enumerate(all_mc_classes)}
    y_tr_mc = np.array([mc2i[r["label"]] if r["y"] == 1 else 0 for r in tr_meta], dtype=np.int32)
    ho_true_lbls = [r["label"] if r["y"] == 1 else "Benign" for r in ho_meta]

    X_tr_256 = np.fromfile(os.path.join(FEAT_DIR, "wild_train_pvec4x.f32"), dtype=np.float32).reshape(-1, 256)
    X_ho_256 = np.fromfile(os.path.join(FEAT_DIR, "wild_holdout_pvec4x.f32"), dtype=np.float32).reshape(-1, 256)
    X_ext_256 = np.fromfile(os.path.join(FEAT_DIR, "external_ood_pvec4x.f32"), dtype=np.float32).reshape(-1, 256)
    X_hs_256 = np.fromfile(os.path.join(FEAT_DIR, "hackskills_holdout_pvec4x.f32"), dtype=np.float32).reshape(-1, 256)

    ho_decs = json.load(open(os.path.join(FEAT_DIR, "wild_holdout_decisions.json")))["decisions"]
    ext_decs = json.load(open(os.path.join(FEAT_DIR, "external_ood_decisions.json")))["decisions"]
    hs_decs = json.load(open(os.path.join(FEAT_DIR, "hackskills_holdout_decisions.json")))["decisions"]

    res = {"wild_holdout": {}, "external_ood": {}, "hackskills": {}, "open_set_l5fo": {}}

    # 1. Coraza CRS v4 (PL1/PL2/PL3) from cached rows
    for pl in (1, 2, 3):
        rows_path = os.path.join(FEAT_DIR, f"coraza_wild_pl{pl}_rows.jsonl")
        preds = []
        with open(rows_path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    preds.append(1 if (r.get("alert") or r.get("interrupted")) else 0)
        preds = np.array(preds, dtype=np.int32)
        m = bin_metrics(y_ho, preds)
        m["genre_fpr"] = genre_fpr_breakdown(ho_meta, preds)
        m["needle_recall"] = needle_recall_by_len(ho_meta, preds)
        m["attack_macro_f1"] = None
        res["wild_holdout"][f"Coraza_CRS4_PL{pl}"] = m
        print(f"  [Coraza PL{pl}] Wild F1={m['f1']:.4f} Rec={m['recall']:.4f} FPR={m['fpr']:.4f} NeedleRec={m['needle_recall']['all']['recall']:.4f}")

    # 2. SecVec-Released (64d & 128d)
    for dim in (64, 128):
        key_a = f"alert_{dim}"
        key_f = f"family_{dim}"
        p_ho = np.array([1 if d[key_a] else 0 for d in ho_decs], dtype=np.int32)
        f_ho = [d[key_f] if d[key_a] else "Benign" for d in ho_decs]
        m = bin_metrics(y_ho, p_ho)
        m["genre_fpr"] = genre_fpr_breakdown(ho_meta, p_ho)
        m["needle_recall"] = needle_recall_by_len(ho_meta, p_ho)
        m["attack_macro_f1"] = attack_macro_f1(ho_true_lbls, f_ho, atk_classes)
        res["wild_holdout"][f"SecVec_Released_{dim}d"] = m

        p_ext = np.array([1 if d[key_a] else 0 for d in ext_decs], dtype=np.int32)
        m_ext = bin_metrics(y_ext, p_ext)
        res["external_ood"][f"SecVec_Released_{dim}d"] = m_ext

        p_hs = np.array([1 if d[key_a] else 0 for d in hs_decs], dtype=np.int32)
        res["hackskills"][f"SecVec_Released_{dim}d"] = bin_metrics(y_hs, p_hs)
        print(f"  [SecVec-Rel {dim}d] Wild F1={m['f1']:.4f} Macro14={m['attack_macro_f1']:.4f} FPR={m['fpr']:.4f} Needle={m['needle_recall']['all']['recall']:.4f} | ExtOOD F1={m_ext['f1']:.4f} FPR={m_ext['fpr']:.4f}")

    # 3. SecVec-Scratch (128d PVec2x + HGB/RF, 0 pretrained weights)
    t0 = time.time()
    clf_sv_bin = HistGradientBoostingClassifier(max_iter=250, max_depth=8, l2_regularization=1.0, learning_rate=0.06, random_state=SEED)
    clf_sv_bin.fit(X_tr_256[:, :128], y_tr)
    sv_bin_tr_s = time.time() - t0
    clf_sv_mc = RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=SEED)
    clf_sv_mc.fit(X_tr_256[:, :128], y_tr_mc)

    # Also include SecVec-Scratch NativeGo DeepV3 (128d, 0% pretrained, trained natively in Go on wild_train)
    nat_wild_p = os.path.join(FEAT_DIR, "native_wild_128d_s42.json")
    nat_ext_p = os.path.join(FEAT_DIR, "native_ext_128d_s42.json")
    if os.path.exists(nat_wild_p):
        nw = json.load(open(nat_wild_p))
        p_nw = np.array(nw["pred_bin"], dtype=np.int32)
        m_nw = bin_metrics(y_ho, p_nw)
        m_nw["genre_fpr"] = genre_fpr_breakdown(ho_meta, p_nw)
        m_nw["needle_recall"] = needle_recall_by_len(ho_meta, p_nw)
        m_nw["attack_macro_f1"] = attack_macro_f1(ho_true_lbls, nw["pred_labels"], atk_classes)
        m_nw["train_sec"] = nw.get("train_sec", 0.0)
        m_nw["infer_us_per_rec"] = nw.get("infer_us_per_rec", 0.0)
        res["wild_holdout"]["SecVec_Scratch_NativeGo_128d"] = m_nw
        if os.path.exists(nat_ext_p):
            ne = json.load(open(nat_ext_p))
            res["external_ood"]["SecVec_Scratch_NativeGo_128d"] = bin_metrics(y_ext, np.array(ne["pred_bin"], dtype=np.int32))
        print(f"  [SecVec-NatGo 128d] Wild F1={m_nw['f1']:.4f} Macro14={m_nw['attack_macro_f1']:.4f} FPR={m_nw['fpr']:.4f} Needle={m_nw['needle_recall']['all']['recall']:.4f}")

    p_ho = clf_sv_bin.predict(X_ho_256[:, :128])
    p_ho_mc = [all_mc_classes[i] for i in clf_sv_mc.predict(X_ho_256[:, :128])]
    m = bin_metrics(y_ho, p_ho)
    m["genre_fpr"] = genre_fpr_breakdown(ho_meta, p_ho)
    m["needle_recall"] = needle_recall_by_len(ho_meta, p_ho)
    m["attack_macro_f1"] = attack_macro_f1(ho_true_lbls, p_ho_mc, atk_classes)
    m["train_sec"] = sv_bin_tr_s
    res["wild_holdout"]["SecVec_Scratch_128d"] = m

    p_ext = clf_sv_bin.predict(X_ext_256[:, :128])
    m_ext = bin_metrics(y_ext, p_ext)
    res["external_ood"]["SecVec_Scratch_128d"] = m_ext
    res["hackskills"]["SecVec_Scratch_128d"] = bin_metrics(y_hs, clf_sv_bin.predict(X_hs_256[:, :128]))
    print(f"  [SecVec-Scr 128d] Wild F1={m['f1']:.4f} Macro14={m['attack_macro_f1']:.4f} FPR={m['fpr']:.4f} Needle={m['needle_recall']['all']['recall']:.4f} | ExtOOD F1={m_ext['f1']:.4f} FPR={m_ext['fpr']:.4f}")

    # 4. Char N-gram TF-IDF (3-5) + LR & + SVD(128) + HGB
    tr_trunc = [t[:4096] for t in tr_texts]
    ho_trunc = [t[:4096] for t in ho_texts]
    ext_trunc = [t[:4096] for t in ext_texts]
    hs_trunc = [t[:4096] for t in hs_texts]

    t0 = time.time()
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=30000, sublinear_tf=True, dtype=np.float32)
    X_tr_tf = vec.fit_transform(tr_trunc)
    X_ho_tf = vec.transform(ho_trunc)
    X_ext_tf = vec.transform(ext_trunc)
    X_hs_tf = vec.transform(hs_trunc)

    lr_bin = LogisticRegression(C=4.0, max_iter=500, random_state=SEED)
    lr_bin.fit(X_tr_tf, y_tr)
    lr_tr_s = time.time() - t0
    lr_mc = LogisticRegression(C=4.0, max_iter=500, random_state=SEED)
    lr_mc.fit(X_tr_tf, y_tr_mc)

    p_ho = lr_bin.predict(X_ho_tf)
    p_ho_mc = [all_mc_classes[i] for i in lr_mc.predict(X_ho_tf)]
    m = bin_metrics(y_ho, p_ho)
    m["genre_fpr"] = genre_fpr_breakdown(ho_meta, p_ho)
    m["needle_recall"] = needle_recall_by_len(ho_meta, p_ho)
    m["attack_macro_f1"] = attack_macro_f1(ho_true_lbls, p_ho_mc, atk_classes)
    m["train_sec"] = lr_tr_s
    res["wild_holdout"]["TFIDF_LR"] = m
    m_ext = bin_metrics(y_ext, lr_bin.predict(X_ext_tf))
    res["external_ood"]["TFIDF_LR"] = m_ext
    res["hackskills"]["TFIDF_LR"] = bin_metrics(y_hs, lr_bin.predict(X_hs_tf))
    print(f"  [TF-IDF+LR]       Wild F1={m['f1']:.4f} Macro14={m['attack_macro_f1']:.4f} FPR={m['fpr']:.4f} Needle={m['needle_recall']['all']['recall']:.4f} | ExtOOD F1={m_ext['f1']:.4f} FPR={m_ext['fpr']:.4f}")

    t0 = time.time()
    svd = TruncatedSVD(n_components=128, random_state=SEED)
    X_tr_svd = svd.fit_transform(X_tr_tf)
    X_ho_svd = svd.transform(X_ho_tf)
    X_ext_svd = svd.transform(X_ext_tf)
    X_hs_svd = svd.transform(X_hs_tf)
    hgb_bin = HistGradientBoostingClassifier(max_iter=250, max_depth=8, l2_regularization=1.0, learning_rate=0.06, random_state=SEED)
    hgb_bin.fit(X_tr_svd, y_tr)
    hgb_tr_s = time.time() - t0
    hgb_mc = RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=SEED)
    hgb_mc.fit(X_tr_svd, y_tr_mc)

    p_ho = hgb_bin.predict(X_ho_svd)
    p_ho_mc = [all_mc_classes[i] for i in hgb_mc.predict(X_ho_svd)]
    m = bin_metrics(y_ho, p_ho)
    m["genre_fpr"] = genre_fpr_breakdown(ho_meta, p_ho)
    m["needle_recall"] = needle_recall_by_len(ho_meta, p_ho)
    m["attack_macro_f1"] = attack_macro_f1(ho_true_lbls, p_ho_mc, atk_classes)
    m["train_sec"] = hgb_tr_s
    res["wild_holdout"]["TFIDF_SVD_HGB"] = m
    m_ext = bin_metrics(y_ext, hgb_bin.predict(X_ext_svd))
    res["external_ood"]["TFIDF_SVD_HGB"] = m_ext
    res["hackskills"]["TFIDF_SVD_HGB"] = bin_metrics(y_hs, hgb_bin.predict(X_hs_svd))
    print(f"  [TF-IDF+SVD+HGB]  Wild F1={m['f1']:.4f} Macro14={m['attack_macro_f1']:.4f} FPR={m['fpr']:.4f} Needle={m['needle_recall']['all']['recall']:.4f} | ExtOOD F1={m_ext['f1']:.4f} FPR={m_ext['fpr']:.4f}")

    # 5. TextCNN (WebSpotter-Det, max_len=700) — reuse saved checkpoint if present
    tcnn_ckpt_p = os.path.join(MODEL_DIR, "textcnn_wild_mc.pth")
    if os.path.exists(tcnn_ckpt_p):
        ck = torch.load(tcnn_ckpt_p, map_location="cpu")
        c2i = ck["c2i"]
        tr_seqs, _ = encode_char_texts(tr_texts, max_len=700, c2i=c2i)
        ho_seqs, _ = encode_char_texts(ho_texts, max_len=700, c2i=c2i)
        ext_seqs, _ = encode_char_texts(ext_texts, max_len=700, c2i=c2i)
        hs_seqs, _ = encode_char_texts(hs_texts, max_len=700, c2i=c2i)
        tcnn_mc = FastTextCNN(**ck["model_args"])
        tcnn_mc.load_state_dict(ck["model"])
        tcnn_tr_s = float(ck.get("train_sec", 698.8))
    else:
        tr_seqs, c2i = encode_char_texts(tr_texts, max_len=700)
        ho_seqs, _ = encode_char_texts(ho_texts, max_len=700, c2i=c2i)
        ext_seqs, _ = encode_char_texts(ext_texts, max_len=700, c2i=c2i)
        hs_seqs, _ = encode_char_texts(hs_texts, max_len=700, c2i=c2i)
        tcnn_mc = FastTextCNN(vocab_size=len(c2i), emb_dim=128, num_filters=64, hidden_dim=128, dropout=0.1, n_class=len(all_mc_classes))
        tcnn_tr_s = train_torch_seq_model(tcnn_mc, tr_seqs, y_tr_mc.tolist(), epochs=8, lr=2e-3, batch_size=64, seed=SEED, tag="TextCNN-Wild")
        torch.save({
            "model": tcnn_mc.state_dict(),
            "model_args": {"vocab_size": len(c2i), "emb_dim": 128, "num_filters": 64, "hidden_dim": 128, "dropout": 0.1, "n_class": len(all_mc_classes)},
            "c2i": c2i, "max_len": 700, "classes": all_mc_classes, "train_sec": tcnn_tr_s,
        }, tcnn_ckpt_p)

    p_ho_mc_idx, _ = predict_torch_seq_model(tcnn_mc, ho_seqs)
    p_ho = (p_ho_mc_idx > 0).astype(np.int32)
    p_ho_mc = [all_mc_classes[i] for i in p_ho_mc_idx]
    m = bin_metrics(y_ho, p_ho)
    m["genre_fpr"] = genre_fpr_breakdown(ho_meta, p_ho)
    m["needle_recall"] = needle_recall_by_len(ho_meta, p_ho)
    m["attack_macro_f1"] = attack_macro_f1(ho_true_lbls, p_ho_mc, atk_classes)
    m["train_sec"] = tcnn_tr_s
    res["wild_holdout"]["TextCNN_700"] = m

    p_ext_idx, _ = predict_torch_seq_model(tcnn_mc, ext_seqs)
    m_ext = bin_metrics(y_ext, (p_ext_idx > 0).astype(np.int32))
    res["external_ood"]["TextCNN_700"] = m_ext
    p_hs_idx, _ = predict_torch_seq_model(tcnn_mc, hs_seqs)
    res["hackskills"]["TextCNN_700"] = bin_metrics(y_hs, (p_hs_idx > 0).astype(np.int32))
    print(f"  [TextCNN-700]     Wild F1={m['f1']:.4f} Macro14={m['attack_macro_f1']:.4f} FPR={m['fpr']:.4f} Needle={m['needle_recall']['all']['recall']:.4f} | ExtOOD F1={m_ext['f1']:.4f} FPR={m_ext['fpr']:.4f} (tr={tcnn_tr_s:.1f}s)")

    # 6. FastText (lightweight char-embedding neural baseline, max_len=700)
    ft_mc = CharFastText(vocab_size=len(c2i), emb_dim=64, hidden_dim=128, n_class=len(all_mc_classes))
    ft_tr_s = train_torch_seq_model(ft_mc, tr_seqs, y_tr_mc.tolist(), epochs=12, lr=4e-3, batch_size=128, seed=SEED, tag="FastText-Wild")

    p_ho_mc_idx, _ = predict_torch_seq_model(ft_mc, ho_seqs)
    p_ho = (p_ho_mc_idx > 0).astype(np.int32)
    p_ho_mc = [all_mc_classes[i] for i in p_ho_mc_idx]
    m = bin_metrics(y_ho, p_ho)
    m["genre_fpr"] = genre_fpr_breakdown(ho_meta, p_ho)
    m["needle_recall"] = needle_recall_by_len(ho_meta, p_ho)
    m["attack_macro_f1"] = attack_macro_f1(ho_true_lbls, p_ho_mc, atk_classes)
    m["train_sec"] = ft_tr_s
    res["wild_holdout"]["FastText_700"] = m

    p_ext_idx, _ = predict_torch_seq_model(ft_mc, ext_seqs)
    m_ext = bin_metrics(y_ext, (p_ext_idx > 0).astype(np.int32))
    res["external_ood"]["FastText_700"] = m_ext
    p_hs_idx, _ = predict_torch_seq_model(ft_mc, hs_seqs)
    res["hackskills"]["FastText_700"] = bin_metrics(y_hs, (p_hs_idx > 0).astype(np.int32))
    print(f"  [FastText-700]    Wild F1={m['f1']:.4f} Macro14={m['attack_macro_f1']:.4f} FPR={m['fpr']:.4f} Needle={m['needle_recall']['all']['recall']:.4f} | ExtOOD F1={m_ext['f1']:.4f} FPR={m_ext['fpr']:.4f} (tr={ft_tr_s:.1f}s)")

    # 7. Open-Set Leave-5-Families-Out (Hold out 5 CWE attack families completely during training!)
    held_out_fams = {"AtkSSTI", "AtkSSRF", "AtkXXE", "AtkCodeWebShell", "AtkDeserialization"}
    tr_keep = [i for i, r in enumerate(tr_meta) if r["label"] not in held_out_fams]
    ho_unseen_mask = np.array([r["label"] in held_out_fams for r in ho_meta], dtype=bool)
    ho_benign_mask = np.array([r["y"] == 0 for r in ho_meta], dtype=bool)
    ho_eval_mask = ho_unseen_mask | ho_benign_mask
    y_ho_l5 = y_ho[ho_eval_mask]
    print(f"\n  --- Open-Set Leave-5-Families-Out (unseen attacks={int(ho_unseen_mask.sum())}, benign={int(ho_benign_mask.sum())}) ---")

    # SecVec-Scratch 128d
    c_sv = HistGradientBoostingClassifier(max_iter=300, max_depth=8, learning_rate=0.06, random_state=SEED)
    c_sv.fit(X_tr_256[tr_keep, :128], y_tr[tr_keep])
    p = c_sv.predict(X_ho_256[ho_eval_mask, :128])
    res["open_set_l5fo"]["SecVec_Scratch_128d"] = bin_metrics(y_ho_l5, p)

    # TF-IDF+LR
    c_lr = LogisticRegression(C=4.0, max_iter=500, random_state=SEED)
    c_lr.fit(X_tr_tf[tr_keep], y_tr[tr_keep])
    res["open_set_l5fo"]["TFIDF_LR"] = bin_metrics(y_ho_l5, c_lr.predict(X_ho_tf[ho_eval_mask]))

    # TF-IDF+SVD+HGB
    c_hg = HistGradientBoostingClassifier(max_iter=300, max_depth=8, learning_rate=0.06, random_state=SEED)
    c_hg.fit(X_tr_svd[tr_keep], y_tr[tr_keep])
    res["open_set_l5fo"]["TFIDF_SVD_HGB"] = bin_metrics(y_ho_l5, c_hg.predict(X_ho_svd[ho_eval_mask]))

    # FastText-700 & TextCNN-700 on Open-Set L5FO
    ft_l5 = CharFastText(vocab_size=len(c2i), emb_dim=64, hidden_dim=128, n_class=2)
    train_torch_seq_model(ft_l5, [tr_seqs[i] for i in tr_keep], y_tr[tr_keep].tolist(), epochs=10, lr=4e-3, batch_size=128, seed=SEED, tag="FastText-L5FO")
    p_l5, _ = predict_torch_seq_model(ft_l5, [ho_seqs[i] for i in range(len(ho_seqs)) if ho_eval_mask[i]])
    res["open_set_l5fo"]["FastText_700"] = bin_metrics(y_ho_l5, p_l5)

    tcnn_l5 = FastTextCNN(vocab_size=len(c2i), emb_dim=64, num_filters=32, hidden_dim=128, dropout=0.1, n_class=2)
    train_torch_seq_model(tcnn_l5, [tr_seqs[i] for i in tr_keep], y_tr[tr_keep].tolist(), epochs=5, lr=3e-3, batch_size=128, seed=SEED, tag="TextCNN-L5FO")
    p_l5, _ = predict_torch_seq_model(tcnn_l5, [ho_seqs[i] for i in range(len(ho_seqs)) if ho_eval_mask[i]])
    res["open_set_l5fo"]["TextCNN_700"] = bin_metrics(y_ho_l5, p_l5)

    # Coraza PL1 & PL2 on same open-set subset
    for pl in (1, 2):
        rows_path = os.path.join(FEAT_DIR, f"coraza_wild_pl{pl}_rows.jsonl")
        preds = np.array([1 if (json.loads(l).get("alert") or json.loads(l).get("interrupted")) else 0 for l in open(rows_path) if l.strip()], dtype=np.int32)
        res["open_set_l5fo"][f"Coraza_CRS4_PL{pl}"] = bin_metrics(y_ho_l5, preds[ho_eval_mask])

    for k, v in res["open_set_l5fo"].items():
        print(f"    [L5FO {k:20s}] UnseenRec={v['recall']:.4f} FPR={v['fpr']:.4f} F1={v['f1']:.4f}")
    res["open_set_l5fo"]["held_out_families"] = sorted(held_out_fams)
    return res


def load_ws_http_texts(ds_name, split):
    p = os.path.join(WS_DIR, "datasets", ds_name, f"{split}.jsonl")
    ds = HTTPDataset.load_from(p)
    texts, labels = [], []
    for req in ds:
        hdr = getattr(req, "headers", "") or ""
        s = f"{req.method} {req.url}\n{hdr}\n{req.body}"
        texts.append(s[:4096])
        labels.append(int(req.label))
    return texts, np.array(labels, dtype=np.int32)


def eval_coraza_ws_dataset(ds_name, split="test"):
    """Run exact coraza_eval binary (identical to fpad_before.json / cve_before.json) on WebSpotter JSONL."""
    coraza_bin = os.path.join(ROOT, "tools", "coraza_eval")
    test_jsonl = os.path.join(WS_DIR, "datasets", ds_name, f"{split}.jsonl")
    tmp_out = os.path.join(OUT_DIR, f"_tmp_coraza_{ds_name}_{split}.json")
    subprocess.run(
        [coraza_bin, "-test", test_jsonl, "-out", tmp_out, "-workers", "4"],
        check=True,
    )
    m = json.load(open(tmp_out))
    os.remove(tmp_out)
    return m


def run_part_b_http():
    print("\n================ PART B: Public Multi-Field HTTP (FPAD, FPAD-OOD, CVE, PKDD) & Cross-Site Transfer ================")
    res = {"in_domain": {}, "cross_site": {}}
    datasets = ["FPAD", "FPAD-OOD", "CVE", "PKDD"]

    # 1. Verified SecVec-Released (0% target training)
    res["in_domain"]["SecVec_Released"] = {}
    for ds in datasets:
        d = json.load(open(os.path.join(ROOT, "artifacts", "secvec", f"{ds}_detect_bench.json")))
        res["in_domain"]["SecVec_Released"][ds] = {
            "alert_only": d["alert_only"],
            "alert_or_review": d["alert_or_review"],
            "ms_per_req": d["ms_per_req"],
        }
        print(f"  [SecVec-Released {ds:8s}] binF1={d['alert_only']['f1']:.4f} Rec={d['alert_only']['recall']:.4f} FPR={d['alert_only']['fpr']:.4f}")

    # 2. Verified Coraza CRS v4 (PL1)
    res["in_domain"]["Coraza_CRS4_PL1"] = {}
    for ds in ("FPAD", "CVE"):
        d = json.load(open(os.path.join(ROOT, "artifacts", "waf_results", f"{ds.lower()}_before.json")))
        res["in_domain"]["Coraza_CRS4_PL1"][ds] = d
        print(f"  [Coraza PL1      {ds:8s}] binF1={d['f1']:.4f} Rec={d['recall']:.4f} FPR={d['fpr']:.4f}")
    for ds in ("FPAD-OOD", "PKDD"):
        m = eval_coraza_ws_dataset(ds, "test")
        res["in_domain"]["Coraza_CRS4_PL1"][ds] = m
        print(f"  [Coraza PL1      {ds:8s}] binF1={m['f1']:.4f} Rec={m['recall']:.4f} FPR={m['fpr']:.4f}")

    # 3. SecVec-HTTPMulti-Scratch (248d HGB, 0 pretrained weights) — In-domain (verified) + Cross-site Zero-Shot Transfer!
    fair = json.load(open(os.path.join(ROOT, "artifacts", "results", "secvec_fair_results.json")))
    res["in_domain"]["SecVec_HTTPMulti_Scratch"] = {
        ds: fair["request_detection"]["clean"]["scratch"][ds] for ds in datasets
    }

    # Load cached httpmulti 248d features for fast cross-site binary transfer
    hm_feats, hm_ybin = {}, {}
    for ds in datasets:
        splits = ["train", "test"] if ds != "FPAD-OOD" else ["test"]
        for sp in splits:
            m = json.load(open(os.path.join(ROOT, "artifacts", "secvec", "httpmulti", f"{ds}_{sp}_scratch_httpmulti_meta.json")))
            X = np.fromfile(os.path.join(ROOT, "artifacts", "secvec", "httpmulti", f"{ds}_{sp}_scratch_httpmulti.f32"), dtype=np.float32).reshape(m["count"], m["dim"])
            y = np.array([0 if int(v) == 0 else 1 for v in m["labels"]], dtype=np.int32)
            hm_feats[(ds, sp)] = X
            hm_ybin[(ds, sp)] = y

    res["cross_site"]["SecVec_HTTPMulti_Scratch"] = {}
    for src in ("FPAD", "CVE", "PKDD"):
        clf = HistGradientBoostingClassifier(max_iter=300, max_depth=8, learning_rate=0.06, random_state=SEED)
        clf.fit(hm_feats[(src, "train")], hm_ybin[(src, "train")])
        for tgt in ("FPAD", "FPAD-OOD", "CVE", "PKDD"):
            if src == tgt:
                continue
            p = clf.predict(hm_feats[(tgt, "test")])
            m = bin_metrics(hm_ybin[(tgt, "test")], p)
            res["cross_site"]["SecVec_HTTPMulti_Scratch"][f"{src}->{tgt}"] = m
            print(f"  [SecVec CrossSite {src:4s}->{tgt:8s}] binF1={m['f1']:.4f} Rec={m['recall']:.4f} FPR={m['fpr']:.4f}")

    # 4. TF-IDF (3-5 char) + SVD(128) + HGB — In-domain + Cross-site Transfer
    res["in_domain"]["TFIDF_SVD_HGB"] = {}
    res["cross_site"]["TFIDF_SVD_HGB"] = {}
    http_texts, http_y = {}, {}
    for ds in datasets:
        for sp in (["train", "test"] if ds != "FPAD-OOD" else ["test"]):
            http_texts[(ds, sp)], http_y[(ds, sp)] = load_ws_http_texts(ds, sp)

    for src in ("FPAD", "CVE", "PKDD"):
        t0 = time.time()
        vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=30000, sublinear_tf=True, dtype=np.float32)
        Xtr = vec.fit_transform(http_texts[(src, "train")])
        svd = TruncatedSVD(n_components=128, random_state=SEED)
        Ztr = svd.fit_transform(Xtr)
        ytr_mc = http_y[(src, "train")]
        ytr_bin = (ytr_mc > 0).astype(np.int32)
        clf_mc = HistGradientBoostingClassifier(max_iter=250, max_depth=8, learning_rate=0.06, random_state=SEED)
        clf_mc.fit(Ztr, ytr_mc)
        clf_bin = HistGradientBoostingClassifier(max_iter=250, max_depth=8, learning_rate=0.06, random_state=SEED)
        clf_bin.fit(Ztr, ytr_bin)
        tr_s = time.time() - t0

        # In-domain (+ FPAD-OOD when src==FPAD)
        eval_tgts = [src, "FPAD-OOD"] if src == "FPAD" else [src]
        for tgt in eval_tgts:
            Zte = svd.transform(vec.transform(http_texts[(tgt, "test")]))
            yte_mc = http_y[(tgt, "test")]
            yte_bin = (yte_mc > 0).astype(np.int32)
            p_mc = clf_mc.predict(Zte)
            p_bin = clf_bin.predict(Zte)
            pre_m, rec_m, f1_m, _ = precision_recall_fscore_support(yte_mc, p_mc, average="macro", zero_division=0)
            bm = bin_metrics(yte_bin, p_bin)
            bm.update({"macro_precision": float(pre_m), "macro_recall": float(rec_m), "macro_f1": float(f1_m), "train_sec": tr_s})
            res["in_domain"]["TFIDF_SVD_HGB"][tgt] = bm
            print(f"  [TFIDF+HGB       {tgt:8s}] binF1={bm['f1']:.4f} Rec={bm['recall']:.4f} FPR={bm['fpr']:.4f} MacroF1={bm['macro_f1']:.4f}")

        # Cross-site transfer
        for tgt in ("FPAD", "FPAD-OOD", "CVE", "PKDD"):
            if tgt == src or (src == "FPAD" and tgt == "FPAD-OOD"):
                continue
            Zte = svd.transform(vec.transform(http_texts[(tgt, "test")]))
            yte_bin = (http_y[(tgt, "test")] > 0).astype(np.int32)
            bm = bin_metrics(yte_bin, clf_bin.predict(Zte))
            res["cross_site"]["TFIDF_SVD_HGB"][f"{src}->{tgt}"] = bm
            print(f"  [TFIDF CrossSite {src:4s}->{tgt:8s}] binF1={bm['f1']:.4f} Rec={bm['recall']:.4f} FPR={bm['fpr']:.4f}")

    # 5. TextCNN (WebSpotter-Det) — Reuse verified FPAD, FPAD-OOD, CVE + train clean PKDD + Cross-site Transfer!
    tcnn_clean = json.load(open(os.path.join(ROOT, "artifacts", "results", "textcnn_summary_clean.json")))
    res["in_domain"]["TextCNN_WebSpotter"] = {
        "FPAD": tcnn_clean["FPAD"]["test_metrics"],
        "FPAD-OOD": tcnn_clean["FPAD"]["ood_metrics"],
        "CVE": tcnn_clean["CVE"]["test_metrics"],
    }
    # Compute exact FPR for saved TextCNN FPAD and CVE (since textcnn_summary_clean didn't store fpr field)
    ckpts = {
        "FPAD": os.path.join(ROOT, "artifacts", "ws_models", "textcnn-FPAD-clean.pth"),
        "CVE": os.path.join(ROOT, "artifacts", "ws_models", "textcnn-CVE-clean.pth"),
    }
    # Train PKDD TextCNN (max_len=2100, fast dynamic batching, 5 epochs) if not cached
    pkdd_ckpt = os.path.join(MODEL_DIR, "textcnn-PKDD-clean.pth")
    if not os.path.exists(pkdd_ckpt):
        print("  Training clean TextCNN on PKDD (max_len=2100, 5 epochs)...")
        set_seed(0)
        ds_tr = HTTPDataset.load_from(os.path.join(WS_DIR, "datasets", "PKDD", "train.jsonl"))
        ds_te = HTTPDataset.load_from(os.path.join(WS_DIR, "datasets", "PKDD", "test.jsonl"))
        tok = get_tokenizer("char", "pkdd", True)
        tr_s = [tok(req)[0][:2100] for req in ds_tr]
        te_s = [tok(req)[0][:2100] for req in ds_te]
        tr_y = [int(req.label) for req in ds_tr]
        te_y = [int(req.label) for req in ds_te]
        w2i, i2w = build_vocb(tr_s)
        unk = w2i.get("<UNK>", 1)
        tr_id = [[w2i.get(c, unk) for c in s] for s in tr_s]
        te_id = [[w2i.get(c, unk) for c in s] for s in te_s]
        n_cls = max(tr_y) + 1
        net = FastTextCNN(vocab_size=len(w2i), emb_dim=64, num_filters=32, hidden_dim=128, dropout=0.0, n_class=n_cls)
        tr_sec = train_torch_seq_model(net, tr_id, tr_y, epochs=3, lr=3e-3, batch_size=128, seed=0, tag="TextCNN-PKDD")
        torch.save({
            "model": net.state_dict(),
            "model_args": {"vocab_size": len(w2i), "emb_dim": 64, "num_filters": 32, "hidden_dim": 128, "dropout": 0.0, "n_class": n_cls},
            "word2id": w2i, "id2word": i2w,
            "args": {"dataset": "pkdd", "max_len": 2100, "token": "char"},
            "n_class": n_cls, "train_sec": tr_sec,
        }, pkdd_ckpt)
    ckpts["PKDD"] = pkdd_ckpt

    # Evaluate exact in-domain FPR + Cross-site Transfer for all 3 TextCNN checkpoints (FPAD, CVE, PKDD)
    res["cross_site"]["TextCNN_WebSpotter"] = {}
    for src, ckpt_path in ckpts.items():
        net, w2i, _, args_d, n_cls = load_fast_textcnn(ckpt_path)
        max_len = int(args_d.get("max_len", 700))
        unk = w2i.get("<UNK>", 1)
        for tgt in datasets:
            ds_t = HTTPDataset.load_from(os.path.join(WS_DIR, "datasets", tgt, "test.jsonl"))
            tok_name = "fpad" if tgt == "FPAD-OOD" else tgt.lower()
            tok = get_tokenizer("char", tok_name, True)
            seqs = [[w2i.get(c, unk) for c in tok(req)[0][:max_len]] for req in ds_t]
            y_mc = [int(req.label) for req in ds_t]
            y_bin = [0 if y == 0 else 1 for y in y_mc]
            preds_mc, _ = predict_torch_seq_model(net, seqs, batch_size=128)
            preds_bin = (preds_mc > 0).astype(np.int32)
            bm = bin_metrics(y_bin, preds_bin)
            if src == tgt:
                pre_m, rec_m, f1_m, _ = precision_recall_fscore_support(y_mc, preds_mc, average="macro", zero_division=0)
                if src == "PKDD":
                    res["in_domain"]["TextCNN_WebSpotter"]["PKDD"] = {
                        "precision": float(pre_m), "recall": float(rec_m), "f1": float(f1_m),
                        "bin_precision": bm["precision"], "bin_recall": bm["recall"], "bin_f1": bm["f1"],
                        "fpr": bm["fpr"],
                    }
                    print(f"  [TextCNN         PKDD    ] binF1={bm['f1']:.4f} Rec={bm['recall']:.4f} FPR={bm['fpr']:.4f} MacroF1={f1_m:.4f}")
                else:
                    res["in_domain"]["TextCNN_WebSpotter"][src]["fpr"] = bm["fpr"]
                    print(f"  [TextCNN         {src:8s}] binF1={bm['f1']:.4f} Rec={bm['recall']:.4f} FPR={bm['fpr']:.4f}")
            elif src == "FPAD" and tgt == "FPAD-OOD":
                res["in_domain"]["TextCNN_WebSpotter"]["FPAD-OOD"]["fpr"] = bm["fpr"]
                res["cross_site"]["TextCNN_WebSpotter"]["FPAD->FPAD-OOD"] = bm
            else:
                res["cross_site"]["TextCNN_WebSpotter"][f"{src}->{tgt}"] = bm
                print(f"  [TextCNN Cross   {src:4s}->{tgt:8s}] binF1={bm['f1']:.4f} Rec={bm['recall']:.4f} FPR={bm['fpr']:.4f}")

    return res


def main():
    t0 = time.time()
    out_path = os.path.join(OUT_DIR, "exp1_offline_detection.json")
    out = json.load(open(out_path)) if os.path.exists(out_path) else {}
    if "part_a_wild" not in out:
        out["part_a_wild"] = run_part_a_wild()
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)
    else:
        print("[SKIP] Reusing already-completed part_a_wild from exp1_offline_detection.json")
    out["part_b_http"] = run_part_b_http()
    out["total_wall_sec"] = time.time() - t0
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Exp 1 completed in {out['total_wall_sec']:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
