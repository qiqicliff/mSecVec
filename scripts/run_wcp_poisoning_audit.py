#!/usr/bin/env python3
"""
Unconfounded Multi-Site WCP Label Poisoning Benchmark (0% to 20% Random Corruption)
with Strict Paired Causal Verification across 552 Real Websites (275 Train -> 277 Unseen Test Sites).

Protocol (Zero Envelope/Host/Key Shortcuts):
  - Filters real WCP benign requests that already contain query parameters (?k=v).
  - Train split (8,000 requests across 275 train sites):
      4,000 untouched real benign requests + 4,000 attack requests created by replacing an
      existing query parameter value v IN-PLACE inside 4,000 disjoint real benign train requests
      with stratified WCP attack payloads (identical site, path, param key, and headers).
  - Test split (4,000 strictly paired requests across 277 strictly unseen sites):
      2,000 untouched real unseen-site benign requests + 2,000 paired attack requests created by
      replacing an existing query parameter value IN-PLACE inside those exact 2,000 benign requests
      with disjoint WCP test attacks.
  - Evaluates SecVec (Retrained 248d pure-scratch HTTPMulti, 3 seeds), TF-IDF+LR (3 seeds),
    TextCNN (WebSpotter max_len=700, seed 42), and Native SecVec (0% training reference) on
    Raw Binary F1, FPR, and Paired Causally Verified Recall (C-Rec).
Merges results cleanly into mSecVec/results/causal_grounded_audit.json under "part2_wcp_poisoning".
"""
import json
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import time
import urllib.parse
from concurrent.futures import ProcessPoolExecutor

sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = "/root/.zrk/r26secvec"
EVAL_DIR = os.path.join(ROOT, "secvec_eval")
FRAMED = os.path.join(EVAL_DIR, "datasets", "framed")
OUT_JSON = os.path.join(ROOT, "mSecVec", "results", "causal_grounded_audit.json")
SEEDS = [42, 123, 888]
RATIOS = [0.0, 0.01, 0.05, 0.10, 0.20]

sys.path.insert(0, os.path.join(ROOT, "mSecVec", "scripts"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from exp1_offline_detection import (
    read_framed_texts,
    read_meta,
    bin_metrics,
    encode_char_texts,
    train_torch_seq_model,
    predict_torch_seq_model,
)
from train_webspotter_textcnn import FastTextCNN
from exp_causal_grounded_audit import embed_secvec_httpmulti, run_secvec_native_http


def extract_wcp_payload(raw):
    head, _, body = raw.partition("\r\n\r\n")
    if body.startswith("p="):
        return urllib.parse.unquote(body[2:])
    first = head.split("\r\n", 1)[0]
    parts = first.split(" ")
    if len(parts) >= 2:
        url = parts[1]
        if "?p=" in url:
            return urllib.parse.unquote(url.split("?p=", 1)[1])
        if len(url) > 1:
            return urllib.parse.unquote(url[1:])
    return body or first


def replace_first_query_val(ben_raw, payload):
    """Replace the FIRST existing query parameter's value IN-PLACE (preserving site, path, key, headers)."""
    head, sep, body = ben_raw.partition("\r\n\r\n")
    lines = head.split("\r\n")
    req_parts = lines[0].split(" ")
    if len(req_parts) < 3 or "?" not in req_parts[1]:
        return ben_raw
    method, url, ver = req_parts[0], req_parts[1], req_parts[2]
    path, query = url.split("?", 1)
    kvs = query.split("&")
    q_pay = urllib.parse.quote(payload[:400], safe="")
    replaced = False
    for idx, kv in enumerate(kvs):
        if "=" in kv:
            k, _ = kv.split("=", 1)
            kvs[idx] = f"{k}={q_pay}"
            replaced = True
            break
    if not replaced:
        return ben_raw
    lines[0] = f"{method} {path}?{'&'.join(kvs)} {ver}"
    return "\r\n".join(lines) + sep + body


def flip_bin(y, ratio, seed):
    y_out = np.array(y, dtype=np.int32).copy()
    if ratio <= 0:
        return y_out
    idx = np.random.RandomState(seed).choice(len(y_out), size=int(round(len(y_out) * ratio)), replace=False)
    y_out[idx] = 1 - y_out[idx]
    return y_out


def _wcp_secvec_worker(args):
    r, X_tr, y_tr, X_te, y_te, X_nt = args
    os.environ["OMP_NUM_THREADS"] = "1"
    n_pair = len(y_te) // 2
    f1s, fprs, recs, cres, neuts = [], [], [], [], []
    for s in SEEDS:
        yp = flip_bin(y_tr, r, s)
        clf = HistGradientBoostingClassifier(max_iter=200, max_depth=8, l2_regularization=1.0, learning_rate=0.06, random_state=s)
        clf.fit(X_tr, yp)
        p = clf.predict(X_te)
        pn = int(clf.predict(X_nt)[0] > 0)
        m = bin_metrics(y_te, p)
        f1s.append(m["f1"])
        fprs.append(m["fpr"])
        recs.append(m["recall"])
        neuts.append(float(pn))
        pb, pa = p[:n_pair], p[n_pair:]
        cres.append(0.0 if pn else float(((pa == 1) & (pb == 0)).mean()))
    return r, {
        "f1": float(np.mean(f1s)),
        "f1_std": float(np.std(f1s)),
        "fpr": float(np.mean(fprs)),
        "fpr_std": float(np.std(fprs)),
        "recall": float(np.mean(recs)),
        "neutral_alert_rate": float(np.mean(neuts)),
        "c_rec": float(np.mean(cres)),
        "c_rec_std": float(np.std(cres)),
    }


def _wcp_tfidf_worker(args):
    r, X_tr, y_tr, X_te, y_te, X_nt = args
    os.environ["OMP_NUM_THREADS"] = "1"
    n_pair = len(y_te) // 2
    f1s, fprs, recs, cres, neuts = [], [], [], [], []
    for s in SEEDS:
        yp = flip_bin(y_tr, r, s)
        lr = LogisticRegression(C=4.0, max_iter=500, random_state=s)
        lr.fit(X_tr, yp)
        p = lr.predict(X_te)
        pn = int(lr.predict(X_nt)[0] > 0)
        m = bin_metrics(y_te, p)
        f1s.append(m["f1"])
        fprs.append(m["fpr"])
        recs.append(m["recall"])
        neuts.append(float(pn))
        pb, pa = p[:n_pair], p[n_pair:]
        cres.append(0.0 if pn else float(((pa == 1) & (pb == 0)).mean()))
    return r, {
        "f1": float(np.mean(f1s)),
        "f1_std": float(np.std(f1s)),
        "fpr": float(np.mean(fprs)),
        "fpr_std": float(np.std(fprs)),
        "recall": float(np.mean(recs)),
        "neutral_alert_rate": float(np.mean(neuts)),
        "c_rec": float(np.mean(cres)),
        "c_rec_std": float(np.std(cres)),
    }


def _wcp_textcnn_worker(args):
    r, tr_seqs, y_tr, te_seqs, y_te, nt_seqs, vocab_size = args
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    n_pair = len(y_te) // 2
    yp = flip_bin(y_tr, r, 42)
    net = FastTextCNN(vocab_size=vocab_size, emb_dim=128, num_filters=64, hidden_dim=128, dropout=0.1, n_class=2)
    train_torch_seq_model(net, tr_seqs, yp.tolist(), epochs=5, lr=2.5e-3, batch_size=128, seed=42, tag=f"TC-WCP-p{r}")
    p = (predict_torch_seq_model(net, te_seqs)[0] > 0).astype(np.int32)
    pn = int(predict_torch_seq_model(net, nt_seqs)[0][0] > 0)
    m = bin_metrics(y_te, p)
    pb, pa = p[:n_pair], p[n_pair:]
    crec = 0.0 if pn else float(((pa == 1) & (pb == 0)).mean())
    return r, {
        "f1": float(m["f1"]),
        "f1_std": 0.0,
        "fpr": float(m["fpr"]),
        "recall": float(m["recall"]),
        "neutral_alert_rate": float(pn),
        "c_rec": float(crec),
    }


def main():
    t0 = time.time()
    print("=== Building Unconfounded Site-Disjoint WCP Poisoning Benchmark (275 Train -> 277 Unseen Sites) ===")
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
    print(f"  Train: {2*n_tr_half} reqs ({n_tr_half} ben + {n_tr_half} in-place atk) across {tr_sites} train sites")
    print(f"  Test : {2*n_te_half} PAIRED reqs ({n_te_half} ben + {n_te_half} in-place atk) across {te_sites} unseen sites")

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
    neut_raw = "GET /x?k=1 HTTP/1.1\r\nHost: target.local\r\n\r\n"

    # 1. Embed SecVec pure scratch HTTPMulti (248d, Ranker=nil) + Native SecVec reference
    X_all = embed_secvec_httpmulti(train_raws + test_raws + [neut_raw])
    X_tr_sv = X_all[: 2 * n_tr_half]
    X_te_sv = X_all[2 * n_tr_half : 2 * n_tr_half + 2 * n_te_half]
    X_nt_sv = X_all[-1:]

    p_nat = run_secvec_native_http(test_raws + [neut_raw])
    pb_n, pa_n, pn_n = p_nat[:n_te_half], p_nat[n_te_half : 2 * n_te_half], int(p_nat[-1])
    m_nat = bin_metrics(y_test, p_nat[: 2 * n_te_half])
    nat_res = {
        "f1": float(m_nat["f1"]),
        "fpr": float(m_nat["fpr"]),
        "recall": float(m_nat["recall"]),
        "neutral_alert_rate": float(pn_n),
        "c_rec": 0.0 if pn_n else float(((pa_n == 1) & (pb_n == 0)).mean()),
    }
    print(f"  [Native SecVec (0% train, {time.time()-t0:.1f}s)] F1={nat_res['f1']:.4f} FPR={nat_res['fpr']*100:.2f}% C-Rec={nat_res['c_rec']:.4f}")

    # 2. Prepare TF-IDF features & TextCNN sequences
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=30000, sublinear_tf=True, dtype=np.float32)
    X_tr_tf = vec.fit_transform([t[:2048] for t in train_raws])
    X_te_tf = vec.transform([t[:2048] for t in test_raws])
    X_nt_tf = vec.transform([neut_raw])

    tr_seqs, c2i = encode_char_texts(train_raws, max_len=700)
    te_seqs, _ = encode_char_texts(test_raws, max_len=700, c2i=c2i)
    nt_seqs, _ = encode_char_texts([neut_raw], max_len=700, c2i=c2i)
    print(f"  [Feature prep done in {time.time()-t0:.1f}s] Launching 4-worker parallel poisoning sweep...")

    out = {
        "meta": {
            "n_train": 2 * n_tr_half,
            "n_test_paired": 2 * n_te_half,
            "train_sites": tr_sites,
            "test_unseen_sites": te_sites,
        },
        "SecVec_Native": nat_res,
        "SecVec_HTTPMulti_248d": {},
        "TFIDF_LR": {},
        "TextCNN_700": {},
    }

    with ProcessPoolExecutor(max_workers=4) as ex:
        fut_tc = [ex.submit(_wcp_textcnn_worker, (r, tr_seqs, y_train, te_seqs, y_test, nt_seqs, len(c2i))) for r in RATIOS]
        fut_sv = [ex.submit(_wcp_secvec_worker, (r, X_tr_sv, y_train, X_te_sv, y_test, X_nt_sv)) for r in RATIOS]
        fut_tf = [ex.submit(_wcp_tfidf_worker, (r, X_tr_tf, y_train, X_te_tf, y_test, X_nt_tf)) for r in RATIOS]

        for f in fut_sv:
            r, res = f.result()
            out["SecVec_HTTPMulti_248d"][str(r)] = res
        for f in fut_tf:
            r, res = f.result()
            out["TFIDF_LR"][str(r)] = res
        for f in fut_tc:
            r, res = f.result()
            out["TextCNN_700"][str(r)] = res

    print("\n=== SUMMARY: WCP SITE-DISJOINT LABEL POISONING (0% to 20%) ===")
    for r in RATIOS:
        rs = str(r)
        s = out["SecVec_HTTPMulti_248d"][rs]
        t = out["TFIDF_LR"][rs]
        c = out["TextCNN_700"][rs]
        print(
            f"  r={r:4.2f} | SecVec: F1={s['f1']:.4f}±{s['f1_std']:.4f} FPR={s['fpr']*100:4.2f}% C-Rec={s['c_rec']:.3f} "
            f"| TFIDF: F1={t['f1']:.4f}±{t['f1_std']:.4f} FPR={t['fpr']*100:4.2f}% C-Rec={t['c_rec']:.3f} "
            f"| TextCNN: F1={c['f1']:.4f} FPR={c['fpr']*100:4.2f}% C-Rec={c['c_rec']:.3f}"
        )

    full = json.load(open(OUT_JSON))
    full["part2_wcp_poisoning"] = out
    with open(OUT_JSON, "w") as f:
        json.dump(full, f, indent=2)
    print(f"\n[DONE] Merged part2_wcp_poisoning into {OUT_JSON} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
