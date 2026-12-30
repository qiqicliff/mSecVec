#!/usr/bin/env python3
"""
Fill missing canonical baseline metrics for Section IV-A (Table II: Base Dataset Detection)
so that all 5 methods (Coraza CRS v4 PL1, TF-IDF + LR, FastText, TextCNN, SecVec)
have complete, identically evaluated (Rec, FPR, F1) measurements across all three
selected base datasets:
  1. Wild-GitHub Holdout (3,554)   -> already complete in exp1_offline_detection.json
  2. WCP Site-Disjoint (4,000)     -> fill Coraza CRS v4 (PL1) & FastText on exact split from run_wcp_poisoning_audit.py
  3. FPAD HTTP Test (16,197)       -> fill FastText on exact split from exp1_offline_detection.py

Saves verified results into mSecVec/results/base_detection_baselines.json.
"""
import json
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

sys.stdout.reconfigure(line_buffering=True)

import numpy as np

ROOT = "/root/.zrk/r26secvec"
EVAL_DIR = os.path.join(ROOT, "secvec_eval")
FRAMED = os.path.join(EVAL_DIR, "datasets", "framed")
OUT_JSON = os.path.join(ROOT, "mSecVec", "results", "base_detection_baselines.json")
SEED = 42

sys.path.insert(0, os.path.join(ROOT, "mSecVec", "scripts"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from exp1_offline_detection import (
    CharFastText,
    bin_metrics,
    encode_char_texts,
    load_ws_http_texts,
    predict_torch_seq_model,
    read_framed_texts,
    read_meta,
    train_torch_seq_model,
)
from exp_causal_grounded_audit import run_coraza_pl1_raw
from run_wcp_poisoning_audit import extract_wcp_payload, replace_first_query_val


def build_wcp_site_disjoint():
    """Reproduce the exact deterministic WCP site-disjoint split from run_wcp_poisoning_audit.py."""
    tr_txts, tr_y = read_framed_texts(os.path.join(FRAMED, "wcp_site_train.bin"))
    te_txts, te_y = read_framed_texts(os.path.join(FRAMED, "wcp_site_test.bin"))
    tr_meta = read_meta("wcp_site_train")
    te_meta = read_meta("wcp_site_test")

    def has_kv(t):
        line0 = t.split("\r\n", 1)[0]
        parts = line0.split(" ")
        return len(parts) >= 3 and "?" in parts[1] and "=" in parts[1].split("?", 1)[1]

    tr_ben_q = [i for i, (t, y) in enumerate(zip(tr_txts, tr_y)) if y == 0 and has_kv(t)]
    tr_atk = [i for i, y in enumerate(tr_y) if y == 1]
    te_ben_q = [i for i, (t, y) in enumerate(zip(te_txts, te_y)) if y == 0 and has_kv(t)]
    te_atk = [i for i, y in enumerate(te_y) if y == 1]

    rng = np.random.RandomState(42)
    n_tr_half = 4000
    n_te_half = 2000
    tr_b_sel = rng.choice(tr_ben_q, 2 * n_tr_half, replace=False)
    tr_a_sel = rng.choice(tr_atk, n_tr_half, replace=False)
    te_b_sel = rng.choice(te_ben_q, n_te_half, replace=False)
    te_a_sel = rng.choice(te_atk, n_te_half, replace=False)

    tr_sites = len({tr_meta[i]["site"] for i in tr_b_sel})
    te_sites = len({te_meta[i]["site"] for i in te_b_sel})

    train_raws = [tr_txts[i] for i in tr_b_sel[:n_tr_half]] + [
        replace_first_query_val(tr_txts[bi], extract_wcp_payload(tr_txts[ai]))
        for bi, ai in zip(tr_b_sel[n_tr_half:], tr_a_sel)
    ]
    y_train = np.array([0] * n_tr_half + [1] * n_tr_half, dtype=np.int32)

    test_ben_raws = [te_txts[i] for i in te_b_sel]
    test_atk_raws = [
        replace_first_query_val(te_txts[bi], extract_wcp_payload(te_txts[ai]))
        for bi, ai in zip(te_b_sel, te_a_sel)
    ]
    test_raws = test_ben_raws + test_atk_raws
    y_test = np.array([0] * n_te_half + [1] * n_te_half, dtype=np.int32)

    return train_raws, y_train, test_raws, y_test, tr_sites, te_sites


def main():
    t0 = time.time()
    out = {"wcp_site_disjoint": {}, "fpad": {}}

    # 1. WCP Site-Disjoint: Coraza CRS v4 (PL1) & FastText
    print("=== [1/2] WCP Site-Disjoint (8,000 train -> 4,000 test) ===")
    tr_raws, y_tr, te_raws, y_te, tr_sites, te_sites = build_wcp_site_disjoint()
    print(f"  Loaded WCP split: train={len(tr_raws)} ({tr_sites} sites), test={len(te_raws)} ({te_sites} unseen sites)")

    t_cor = time.time()
    p_cor = run_coraza_pl1_raw(te_raws)
    m_cor = bin_metrics(y_te, p_cor)
    m_cor["eval_sec"] = time.time() - t_cor
    out["wcp_site_disjoint"]["Coraza_CRS4_PL1"] = m_cor
    print(
        f"  [Coraza CRS v4 PL1 on WCP] Rec={m_cor['recall']:.4f} FPR={m_cor['fpr']*100:.2f}% "
        f"F1={m_cor['f1']:.4f} ({m_cor['eval_sec']:.1f}s)"
    )

    tr_seqs, c2i = encode_char_texts(tr_raws, max_len=700)
    te_seqs, _ = encode_char_texts(te_raws, max_len=700, c2i=c2i)
    ft_wcp = CharFastText(vocab_size=len(c2i), emb_dim=64, hidden_dim=128, n_class=2)
    dur_ft_wcp = train_torch_seq_model(
        ft_wcp, tr_seqs, y_tr.tolist(), epochs=12, lr=4e-3, batch_size=128, seed=SEED, tag="FastText-WCP"
    )
    p_ft_wcp, _ = predict_torch_seq_model(ft_wcp, te_seqs)
    m_ft_wcp = bin_metrics(y_te, p_ft_wcp)
    m_ft_wcp["train_sec"] = dur_ft_wcp
    out["wcp_site_disjoint"]["FastText_700"] = m_ft_wcp
    print(
        f"  [FastText-700 on WCP]      Rec={m_ft_wcp['recall']:.4f} FPR={m_ft_wcp['fpr']*100:.2f}% "
        f"F1={m_ft_wcp['f1']:.4f} (tr={dur_ft_wcp:.1f}s)"
    )

    # 2. FPAD HTTP Test (37,779 train -> 16,197 test): FastText
    print("\n=== [2/2] FPAD HTTP (37,779 train -> 16,197 test) ===")
    fp_tr_txts, fp_tr_y_mc = load_ws_http_texts("FPAD", "train")
    fp_te_txts, fp_te_y_mc = load_ws_http_texts("FPAD", "test")
    fp_tr_y = (fp_tr_y_mc > 0).astype(np.int32)
    fp_te_y = (fp_te_y_mc > 0).astype(np.int32)

    fp_tr_seqs, fp_c2i = encode_char_texts(fp_tr_txts, max_len=700)
    fp_te_seqs, _ = encode_char_texts(fp_te_txts, max_len=700, c2i=fp_c2i)
    ft_fpad = CharFastText(vocab_size=len(fp_c2i), emb_dim=64, hidden_dim=128, n_class=2)
    dur_ft_fp = train_torch_seq_model(
        ft_fpad, fp_tr_seqs, fp_tr_y.tolist(), epochs=10, lr=4e-3, batch_size=128, seed=SEED, tag="FastText-FPAD"
    )
    p_ft_fp, _ = predict_torch_seq_model(ft_fpad, fp_te_seqs)
    m_ft_fp = bin_metrics(fp_te_y, p_ft_fp)
    m_ft_fp["train_sec"] = dur_ft_fp
    out["fpad"]["FastText_700"] = m_ft_fp
    print(
        f"  [FastText-700 on FPAD]     Rec={m_ft_fp['recall']:.4f} FPR={m_ft_fp['fpr']*100:.2f}% "
        f"F1={m_ft_fp['f1']:.4f} (tr={dur_ft_fp:.1f}s)"
    )

    out["meta"] = {
        "wcp_train": len(tr_raws),
        "wcp_test": len(te_raws),
        "wcp_train_sites": tr_sites,
        "wcp_test_sites": te_sites,
        "fpad_train": len(fp_tr_txts),
        "fpad_test": len(fp_te_txts),
        "seed": SEED,
        "wall_sec": time.time() - t0,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Saved verified baseline fill results to {OUT_JSON} in {out['meta']['wall_sec']:.1f}s")


if __name__ == "__main__":
    main()
