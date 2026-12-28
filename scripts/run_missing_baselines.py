#!/usr/bin/env python3
"""
Clean multi-threaded completion of remaining baseline cells in Exp 1A and Exp 3A:
  1. Exp 1A: Coraza PL3 on Open-Set L5FO, NativeGo 128d on HackSkills
  2. Exp 3A: TF-IDF+SVD+HGB detection-level label poisoning on FPAD & FPAD-OOD (0%-20%, 3 seeds)
  3. Exp 1A: Bi-LSTM (max_len=700, pack_padded_sequence) on Wild-GitHub / External-OOD / HackSkills / Open-Set L5FO
"""
import json
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import precision_recall_fscore_support

ROOT = "/root/.zrk/r26secvec"
WS_DIR = os.path.join(ROOT, "WebSpotter")
EVAL_DIR = os.path.join(ROOT, "secvec_eval")
FRAMED = os.path.join(EVAL_DIR, "datasets", "framed")
FEAT_DIR = os.path.join(EVAL_DIR, "results", "features")
OUT_DIR = os.path.join(ROOT, "mSecVec", "results")

sys.path.insert(0, WS_DIR)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
sys.path.insert(0, os.path.join(ROOT, "mSecVec", "scripts"))

from train_webspotter_textcnn import make_bucketed_batches, collate_batch
from exp1_offline_detection import (
    set_seed, read_framed_texts, read_meta, bin_metrics, genre_fpr_breakdown,
    needle_recall_by_len, attack_macro_f1, encode_char_texts, load_ws_http_texts,
)
from exp3_robustness import flip_multiclass_labels

# Restore 4-thread BLAS/OpenMP after importing exp1/exp3 (which set OMP=1)
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

SEEDS = [42, 123, 888]


class PackedCharBiLSTM(nn.Module):
    def __init__(self, vocab_size, emb_dim=48, hidden_dim=48, n_class=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, n_class)

    def forward(self, x):
        lens = (x != 0).sum(dim=1).clamp(min=1)
        emb = self.embedding(x)
        packed = nn.utils.rnn.pack_padded_sequence(emb, lens.cpu(), batch_first=True, enforce_sorted=False)
        out_p, _ = self.lstm(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(out_p, batch_first=True, total_length=x.size(1))
        mask = (x == 0).unsqueeze(-1)
        h = h.masked_fill(mask, -1e9)
        return self.fc(h.max(dim=1).values)


def train_bilstm(model, train_seqs, train_y, epochs=5, lr=4e-3, batch_size=128, seed=42, tag="BiLSTM"):
    set_seed(seed)
    torch.set_num_threads(6)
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


def predict_bilstm(model, seqs, batch_size=256):
    torch.set_num_threads(6)
    model.eval()
    dummy_y = [0] * len(seqs)
    batches = make_bucketed_batches(seqs, dummy_y, batch_size=batch_size, shuffle=False)
    preds = np.zeros(len(seqs), dtype=np.int32)
    with torch.no_grad():
        for bidx in batches:
            xb, _ = collate_batch(seqs, dummy_y, bidx)
            p = model(xb).argmax(dim=1).numpy()
            for row, i in enumerate(bidx):
                preds[i] = int(p[row])
    torch.set_num_threads(1)
    return preds


def main():
    t0 = time.time()

    # Clean up temporary wcp_278site entry from exp5 if present
    d5_path = os.path.join(OUT_DIR, "exp5_ablation.json")
    d5 = json.load(open(d5_path))
    if "wcp_278site_httpmulti_ablation" in d5:
        del d5["wcp_278site_httpmulti_ablation"]
        with open(d5_path, "w") as f:
            json.dump(d5, f, indent=2)

    # 1. Instant Exp 1A fills: Coraza PL3 L5FO + NativeGo HackSkills
    print("\n=== [1] Instant Exp 1A fills: Coraza PL3 L5FO & NativeGo HackSkills ===")
    d1_path = os.path.join(OUT_DIR, "exp1_offline_detection.json")
    d1 = json.load(open(d1_path))
    tr_texts, y_tr = read_framed_texts(os.path.join(FRAMED, "wild_train.bin"))
    ho_texts, y_ho = read_framed_texts(os.path.join(FRAMED, "wild_holdout.bin"))
    ext_texts, y_ext = read_framed_texts(os.path.join(FRAMED, "external_ood.bin"))
    hs_texts, y_hs = read_framed_texts(os.path.join(FRAMED, "hackskills_holdout.bin"))
    tr_meta = read_meta("wild_train")
    ho_meta = read_meta("wild_holdout")

    held_out_fams = set(d1["part_a_wild"]["open_set_l5fo"]["held_out_families"])
    tr_keep = [i for i, r in enumerate(tr_meta) if r["label"] not in held_out_fams]
    ho_unseen_mask = np.array([r["label"] in held_out_fams for r in ho_meta], dtype=bool)
    ho_benign_mask = np.array([r["y"] == 0 for r in ho_meta], dtype=bool)
    ho_eval_mask = ho_unseen_mask | ho_benign_mask
    y_ho_l5 = y_ho[ho_eval_mask]

    rows_p3 = os.path.join(FEAT_DIR, "coraza_wild_pl3_rows.jsonl")
    preds_p3 = np.array([1 if (json.loads(l).get("alert") or json.loads(l).get("interrupted")) else 0 for l in open(rows_p3) if l.strip()], dtype=np.int32)
    d1["part_a_wild"]["open_set_l5fo"]["Coraza_CRS4_PL3"] = bin_metrics(y_ho_l5, preds_p3[ho_eval_mask])
    print(f"  [L5FO Coraza PL3] Rec={d1['part_a_wild']['open_set_l5fo']['Coraza_CRS4_PL3']['recall']:.4f} F1={d1['part_a_wild']['open_set_l5fo']['Coraza_CRS4_PL3']['f1']:.4f}")

    nat_hs_p = os.path.join(FEAT_DIR, "native_hs_128d_s42.json")
    if os.path.exists(nat_hs_p):
        nhs = json.load(open(nat_hs_p))
        d1["part_a_wild"]["hackskills"]["SecVec_Scratch_NativeGo_128d"] = bin_metrics(y_hs, np.array(nhs["pred_bin"], dtype=np.int32))
        print(f"  [HackSkills NativeGo 128d] F1={d1['part_a_wild']['hackskills']['SecVec_Scratch_NativeGo_128d']['f1']:.4f}")
    with open(d1_path, "w") as f:
        json.dump(d1, f, indent=2)

    # 2. Exp 3A: TF-IDF+SVD+HGB Detection Poisoning on FPAD & FPAD-OOD (fast 4-thread BLAS!)
    print("\n=== [2] Exp 3A TF-IDF+SVD+HGB Detection Poisoning on FPAD & FPAD-OOD ===")
    d3_path = os.path.join(OUT_DIR, "exp3_robustness.json")
    d3 = json.load(open(d3_path))
    if "TFIDF_SVD_HGB" not in d3["part_a_detection_poisoning"]["fpad_http"]:
        t_sv = time.time()
        fpad_tr_t, fpad_tr_y = load_ws_http_texts("FPAD", "train")
        fpad_te_t, fpad_te_y = load_ws_http_texts("FPAD", "test")
        ood_te_t, ood_te_y = load_ws_http_texts("FPAD-OOD", "test")
        n_cls = int(fpad_tr_y.max()) + 1

        vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=30000, sublinear_tf=True, dtype=np.float32)
        Xtr_tf = vec.fit_transform(fpad_tr_t)
        Xte_tf = vec.transform(fpad_te_t)
        Xood_tf = vec.transform(ood_te_t)
        print(f"  TF-IDF vectorized in {time.time()-t_sv:.1f}s (shape={Xtr_tf.shape})")
        t_svd = time.time()
        svd = TruncatedSVD(n_components=128, n_iter=4, random_state=42)
        Z_tr = svd.fit_transform(Xtr_tf).astype(np.float32)
        Z_te = svd.transform(Xte_tf).astype(np.float32)
        Z_ood = svd.transform(Xood_tf).astype(np.float32)
        print(f"  TruncatedSVD(128) completed in {time.time()-t_svd:.1f}s")

        d3["part_a_detection_poisoning"]["fpad_http"]["TFIDF_SVD_HGB"] = {"FPAD": {}, "FPAD-OOD": {}}
        for r in [0.0, 0.01, 0.05, 0.10, 0.20]:
            f_bf1, f_mf1, f_fpr, o_bf1, o_mf1 = [], [], [], [], []
            for s in SEEDS:
                yp = flip_multiclass_labels(fpad_tr_y, r, n_cls, s)
                clf = HistGradientBoostingClassifier(max_iter=200, max_depth=8, l2_regularization=1.0, learning_rate=0.06, random_state=s)
                clf.fit(Z_tr, yp)
                p_te = clf.predict(Z_te)
                p_ood = clf.predict(Z_ood)
                bm_te = bin_metrics((fpad_te_y > 0).astype(np.int32), (p_te > 0).astype(np.int32))
                bm_ood = bin_metrics((ood_te_y > 0).astype(np.int32), (p_ood > 0).astype(np.int32))
                _, _, mf_te, _ = precision_recall_fscore_support(fpad_te_y, p_te, average="macro", zero_division=0)
                _, _, mf_ood, _ = precision_recall_fscore_support(ood_te_y, p_ood, average="macro", zero_division=0)
                f_bf1.append(bm_te["f1"]); f_mf1.append(float(mf_te)); f_fpr.append(bm_te["fpr"])
                o_bf1.append(bm_ood["f1"]); o_mf1.append(float(mf_ood))
            d3["part_a_detection_poisoning"]["fpad_http"]["TFIDF_SVD_HGB"]["FPAD"][str(r)] = {
                "bin_f1": float(np.mean(f_bf1)), "bin_f1_std": float(np.std(f_bf1)),
                "macro_f1": float(np.mean(f_mf1)), "fpr": float(np.mean(f_fpr)),
            }
            d3["part_a_detection_poisoning"]["fpad_http"]["TFIDF_SVD_HGB"]["FPAD-OOD"][str(r)] = {
                "bin_f1": float(np.mean(o_bf1)), "bin_f1_std": float(np.std(o_bf1)),
                "macro_f1": float(np.mean(o_mf1)),
            }
            print(f"  [FPAD TFIDF poison={r:4.2f}] FPAD binF1={np.mean(f_bf1):.4f} FPR={np.mean(f_fpr):.4f} | OOD binF1={np.mean(o_bf1):.4f}")
        with open(d3_path, "w") as f:
            json.dump(d3, f, indent=2)

    # 3. Packed Bi-LSTM (max_len=700) on Wild-GitHub + External-OOD + HackSkills + Open-Set L5FO
    print("\n=== [3] Packed Bi-LSTM (max_len=700) on Wild-GitHub, External-OOD, HackSkills & L5FO ===")
    atk_classes = sorted({r["label"] for r in tr_meta if r["y"] == 1})
    all_mc_classes = ["Benign"] + atk_classes
    mc2i = {c: i for i, c in enumerate(all_mc_classes)}
    y_tr_mc = np.array([mc2i[r["label"]] if r["y"] == 1 else 0 for r in tr_meta], dtype=np.int32)
    ho_true_lbls = [r["label"] if r["y"] == 1 else "Benign" for r in ho_meta]

    tr_seqs, c2i = encode_char_texts(tr_texts, max_len=700)
    ho_seqs, _ = encode_char_texts(ho_texts, max_len=700, c2i=c2i)
    ext_seqs, _ = encode_char_texts(ext_texts, max_len=700, c2i=c2i)
    hs_seqs, _ = encode_char_texts(hs_texts, max_len=700, c2i=c2i)

    bilstm_mc = PackedCharBiLSTM(vocab_size=len(c2i), emb_dim=48, hidden_dim=48, n_class=len(all_mc_classes))
    bl_tr_s = train_bilstm(bilstm_mc, tr_seqs, y_tr_mc.tolist(), epochs=6, lr=4e-3, batch_size=128, seed=42, tag="BiLSTM-Wild")
    p_ho_mc_idx = predict_bilstm(bilstm_mc, ho_seqs)
    p_ho = (p_ho_mc_idx > 0).astype(np.int32)
    p_ho_mc = [all_mc_classes[i] for i in p_ho_mc_idx]
    m_bl = bin_metrics(y_ho, p_ho)
    m_bl["genre_fpr"] = genre_fpr_breakdown(ho_meta, p_ho)
    m_bl["needle_recall"] = needle_recall_by_len(ho_meta, p_ho)
    m_bl["attack_macro_f1"] = attack_macro_f1(ho_true_lbls, p_ho_mc, atk_classes)
    m_bl["train_sec"] = bl_tr_s
    d1["part_a_wild"]["wild_holdout"]["BiLSTM_700"] = m_bl

    p_ext_idx = predict_bilstm(bilstm_mc, ext_seqs)
    m_ext = bin_metrics(y_ext, (p_ext_idx > 0).astype(np.int32))
    d1["part_a_wild"]["external_ood"]["BiLSTM_700"] = m_ext
    p_hs_idx = predict_bilstm(bilstm_mc, hs_seqs)
    d1["part_a_wild"]["hackskills"]["BiLSTM_700"] = bin_metrics(y_hs, (p_hs_idx > 0).astype(np.int32))
    print(f"  [BiLSTM-700] Wild F1={m_bl['f1']:.4f} Macro14={m_bl['attack_macro_f1']:.4f} FPR={m_bl['fpr']:.4f} | ExtOOD F1={m_ext['f1']:.4f} FPR={m_ext['fpr']:.4f}")

    bilstm_l5 = PackedCharBiLSTM(vocab_size=len(c2i), emb_dim=48, hidden_dim=48, n_class=2)
    train_bilstm(bilstm_l5, [tr_seqs[i] for i in tr_keep], y_tr[tr_keep].tolist(), epochs=4, lr=4e-3, batch_size=128, seed=42, tag="BiLSTM-L5FO")
    p_l5 = predict_bilstm(bilstm_l5, [ho_seqs[i] for i in range(len(ho_seqs)) if ho_eval_mask[i]])
    d1["part_a_wild"]["open_set_l5fo"]["BiLSTM_700"] = bin_metrics(y_ho_l5, p_l5)
    print(f"  [L5FO BiLSTM-700] Rec={d1['part_a_wild']['open_set_l5fo']['BiLSTM_700']['recall']:.4f} F1={d1['part_a_wild']['open_set_l5fo']['BiLSTM_700']['f1']:.4f}")

    with open(d1_path, "w") as f:
        json.dump(d1, f, indent=2)
    print(f"\n[DONE] Completed run_missing_baselines.py in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
