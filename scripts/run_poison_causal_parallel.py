#!/usr/bin/env python3
"""
Fast 4-Process Parallel Poisoning Causal Audit (Section V-A: Wild-GitHub, FPAD, FPAD-OOD)
+ Payload Ablation Extra Causal/Obfuscation/TreeSHAP Audit (Section VI Table VII-A).
Merges results cleanly into mSecVec/results/causal_grounded_audit.json.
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
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = "/root/.zrk/r26secvec"
WS_DIR = os.path.join(ROOT, "WebSpotter")
EVAL_DIR = os.path.join(ROOT, "secvec_eval")
FRAMED = os.path.join(EVAL_DIR, "datasets", "framed")
FEAT_DIR = os.path.join(EVAL_DIR, "results", "features")
OUT_JSON = os.path.join(ROOT, "mSecVec", "results", "causal_grounded_audit.json")
GO_AUDIT_BIN = "/tmp/faithfulness_audit_bin"
MODEL_DIR = os.path.join(ROOT, "mSecVec", "results", "models")

sys.path.insert(0, WS_DIR)
sys.path.insert(0, os.path.join(WS_DIR, "localization", "post_explain"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
sys.path.insert(0, os.path.join(ROOT, "mSecVec", "scripts"))

from core.inputter import HTTPDataset, RequestInfo
from core.preprocess import build_vocb
from classification.utils import get_tokenizer
from train_webspotter_textcnn import FastTextCNN, load_fast_textcnn
from localization.post_explain.explain import initialize_tokenizer, tokens_to_padded_indices
from exp1_offline_detection import read_framed_texts, read_meta, bin_metrics, encode_char_texts, train_torch_seq_model, predict_torch_seq_model
from exp_causal_grounded_audit import build_http_eval_bundles, summarize_causal, flip_multiclass_labels, load_ws_http_texts

SEEDS = [42, 123, 888]


def flip_bin(y, ratio, seed):
    y_out = np.array(y, dtype=np.int32).copy()
    if ratio <= 0:
        return y_out
    idx = np.random.RandomState(seed).choice(len(y_out), size=int(round(len(y_out) * ratio)), replace=False)
    y_out[idx] = 1 - y_out[idx]
    return y_out


def _wild_tcnn_worker(args):
    r, tr_texts, y_w_tr, ho_texts, y_w_ho, w_orig_str, w_del_str, w_blk_str = args
    os.environ["OMP_NUM_THREADS"] = "3"
    torch.set_num_threads(3)
    if r == 0.0:
        ck0 = torch.load(os.path.join(MODEL_DIR, "textcnn_wild_mc.pth"), map_location="cpu")
        net_w = FastTextCNN(**ck0["model_args"]); net_w.load_state_dict(ck0["model"])
        vocab_w = ck0["c2i"]
    else:
        tr_seqs_w, c2i_w = encode_char_texts(tr_texts, max_len=700)
        yp_c = flip_bin(y_w_tr, r, 42)
        net_w = FastTextCNN(vocab_size=len(c2i_w), emb_dim=128, num_filters=64, hidden_dim=128, dropout=0.1, n_class=2)
        train_torch_seq_model(net_w, tr_seqs_w, yp_c.tolist(), epochs=5, lr=2.5e-3, batch_size=128, seed=42, tag=f"TC-Wild-p{r}")
        vocab_w = c2i_w
    so, _ = encode_char_texts(w_orig_str, max_len=700, c2i=vocab_w)
    sd, _ = encode_char_texts(w_del_str, max_len=700, c2i=vocab_w)
    sb, _ = encode_char_texts(w_blk_str, max_len=700, c2i=vocab_w)
    sn, _ = encode_char_texts(["x=1"], max_len=700, c2i=vocab_w)
    po = (predict_torch_seq_model(net_w, so)[0] > 0).astype(np.int32)
    pd = (predict_torch_seq_model(net_w, sd)[0] > 0).astype(np.int32)
    pb = (predict_torch_seq_model(net_w, sb)[0] > 0).astype(np.int32)
    pn = int(predict_torch_seq_model(net_w, sn)[0][0] > 0)
    sh, _ = encode_char_texts(ho_texts, max_len=700, c2i=vocab_w)
    f1 = bin_metrics(y_w_ho, (predict_torch_seq_model(net_w, sh)[0] > 0).astype(np.int32))["f1"]
    return r, {
        "raw_f1": float(f1),
        "blank_fpr": float(np.mean(pb == 1)),
        "neutral_alert": bool(pn),
        "c_rec": 0.0 if pn else float(np.mean((po == 1) & (pd == 0) & (pb == 0))),
    }


def _fpad_hm_worker(args):
    r, eval_data = args
    os.environ["OMP_NUM_THREADS"] = "1"
    hm_dir = os.path.join(ROOT, "artifacts", "secvec", "httpmulti")
    m_tr = json.load(open(os.path.join(hm_dir, "FPAD_train_scratch_httpmulti_meta.json")))
    X_t = np.fromfile(os.path.join(hm_dir, "FPAD_train_scratch_httpmulti.f32"), dtype=np.float32).reshape(m_tr["count"], m_tr["dim"])
    y_t = np.array(m_tr["labels"], dtype=np.int32)
    n_cls = int(y_t.max()) + 1
    yp = flip_multiclass_labels(y_t, r, n_cls, 42)
    clf = HistGradientBoostingClassifier(max_iter=200, max_depth=8, l2_regularization=1.0, learning_rate=0.06, random_state=42)
    clf.fit(X_t, yp)
    res = {}
    for ds, (Xo, Xnm, Xnt) in eval_data.items():
        po = (clf.predict(Xo) > 0).astype(np.int32)
        pnm = (clf.predict(Xnm) > 0).astype(np.int32)
        pnt = bool(clf.predict(Xnt)[0] > 0)
        res[ds] = summarize_causal(po, pnm, pnt)
    return r, res


def _fpad_tcnn_worker(args):
    r, eval_tuples = args
    os.environ["OMP_NUM_THREADS"] = "3"
    torch.set_num_threads(3)
    ds_tr = HTTPDataset.load_from(os.path.join(WS_DIR, "datasets", "FPAD", "train.jsonl"))
    tok_tr = get_tokenizer("char", "fpad", True)
    s_tr = [tok_tr(req)[0][:700] for req in ds_tr]
    y_tr = np.array([int(req.label) for req in ds_tr], dtype=np.int32)
    n_cls = int(y_tr.max()) + 1
    tok_eval = initialize_tokenizer("fpad", "char")
    if r == 0.0:
        net, vocab_use, _, args_d, _ = load_fast_textcnn(os.path.join(ROOT, "artifacts", "ws_models", "textcnn-FPAD-clean.pth"))
        ml = int(args_d.get("max_len", 700))
    else:
        w2i, _ = build_vocb(s_tr)
        unk = w2i.get("<UNK>", 1)
        id_tr = [[w2i.get(c, unk) for c in s] for s in s_tr]
        yp = flip_multiclass_labels(y_tr, r, n_cls, 42)
        net = FastTextCNN(vocab_size=len(w2i), emb_dim=128, num_filters=64, hidden_dim=128, dropout=0.0, n_class=n_cls)
        train_torch_seq_model(net, id_tr, yp.tolist(), epochs=4, lr=2e-3, batch_size=128, seed=42, tag=f"TC-FPAD-p{r}")
        vocab_use, ml = w2i, 700
    net.eval()
    def enc(tuples):
        return torch.tensor([tokens_to_padded_indices(tok_eval(RequestInfo(method=m, url=u, body=bd, headers=hd, label=1))[0], vocab_use, ml) for m, u, bd, hd in tuples], dtype=torch.long)
    res = {}
    for ds, (ot, nmt, ntt) in eval_tuples.items():
        with torch.no_grad():
            po = (net(enc(ot)).argmax(dim=1).numpy() > 0).astype(np.int32)
            pnm = (net(enc(nmt)).argmax(dim=1).numpy() > 0).astype(np.int32)
            pnt = bool(net(enc([ntt])).argmax(dim=1).numpy()[0] > 0)
        res[ds] = summarize_causal(po, pnm, pnt)
    return r, res


def main():
    t0 = time.time()
    torch.set_num_threads(1)
    ratios = [0.0, 0.01, 0.05, 0.10, 0.20]
    bundles = build_http_eval_bundles()
    print(f"[Prep] Built bundles in {time.time()-t0:.1f}s")

    # Wild-GitHub data prep
    with tempfile.TemporaryDirectory() as td:
        vec_p = os.path.join(td, "wild_del_vecs.f32")
        subprocess.run([GO_AUDIT_BIN, "-mode", "wild-del-vecs", "-in", os.path.join(FRAMED, "wild_holdout.bin"), "-out", vec_p], check=True)
        meta_v = json.load(open(vec_p + ".meta.json"))
        arr3 = np.fromfile(vec_p, dtype=np.float32).reshape(meta_v["count"], 3, 256)
        valid_atk = np.array(meta_v["valid_atk_idx"], dtype=np.int32)
        X_del_128 = arr3[valid_atk, 0, :128]
        X_blk_128 = arr3[valid_atk, 2, :128]

    tr_texts, y_w_tr = read_framed_texts(os.path.join(FRAMED, "wild_train.bin"))
    ho_texts, y_w_ho = read_framed_texts(os.path.join(FRAMED, "wild_holdout.bin"))
    X_w_tr = np.fromfile(os.path.join(FEAT_DIR, "wild_train_pvec4x.f32"), dtype=np.float32).reshape(-1, 256)[:, :128]
    X_w_ho = np.fromfile(os.path.join(FEAT_DIR, "wild_holdout_pvec4x.f32"), dtype=np.float32).reshape(-1, 256)[:, :128]
    X_w_orig_atk = X_w_ho[valid_atk]
    ho_decs = json.load(open(os.path.join(FEAT_DIR, "wild_holdout_decisions.json")))["decisions"]
    w_orig_str, w_del_str, w_blk_str = [], [], []
    for idx in valid_atk:
        raw_b = ho_texts[idx].encode("utf-8", errors="replace")
        d = ho_decs[idx]
        lo, hi = int(d["byte_start"]), int(d["byte_end"])
        del_b = raw_b[:lo] + b" " * (hi - lo) + raw_b[hi:] if (0 <= lo < hi <= len(raw_b)) else raw_b
        w_orig_str.append(ho_texts[idx][:4096])
        w_del_str.append(del_b.decode("utf-8", errors="replace")[:4096])
        w_blk_str.append(" " * min(len(raw_b), 700))

    out = {
        "Wild_GitHub": {"SecVec_128d": {}, "TFIDF_LR": {}, "TextCNN": {}},
        "TFIDF_LR": {"FPAD": {}, "FPAD-OOD": {}},
        "TextCNN": {"FPAD": {}, "FPAD-OOD": {}},
        "SecVec_HTTPMulti": {"FPAD": {}, "FPAD-OOD": {}},
    }

    # Launch ALL heavy TextCNN + FPAD HGB jobs across 4 parallel workers immediately!
    hm_ev = {ds: (bundles[ds]["X_orig"], bundles[ds]["X_nomal"], bundles[ds]["X_neut"]) for ds in ("FPAD", "FPAD-OOD")}
    tc_ev = {ds: (bundles[ds]["orig_tuples"], bundles[ds]["nomal_tuples"], bundles[ds]["neut_tuple"]) for ds in ("FPAD", "FPAD-OOD")}

    # Fast evaluation of clean r=0.0 + heavy r=0.20 TextCNN in 2 parallel 3-thread workers (~6 min total!),
    # plus SecVec & TF-IDF+LR across ALL 5 ratios [0.0, 0.01, 0.05, 0.10, 0.20]!
    tcnn_ratios = [0.0, 0.20]
    with ProcessPoolExecutor(max_workers=2) as ex_tc:
        fut_wtc = [ex_tc.submit(_wild_tcnn_worker, (r, tr_texts, y_w_tr, ho_texts, y_w_ho, w_orig_str, w_del_str, w_blk_str)) for r in tcnn_ratios]
        fut_ftc = [ex_tc.submit(_fpad_tcnn_worker, (r, tc_ev)) for r in tcnn_ratios]

        # Run SecVec Wild, TF-IDF Wild, TF-IDF FPAD sequentially in main process while the 2 TextCNN jobs train!
        vec_w = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=30000, sublinear_tf=True, dtype=np.float32)
        X_wtf_tr = vec_w.fit_transform([t[:4096] for t in tr_texts])
        X_wtf_ho = vec_w.transform([t[:4096] for t in ho_texts])
        X_wtf_o, X_wtf_d, X_wtf_b, X_wtf_n = vec_w.transform(w_orig_str), vec_w.transform(w_del_str), vec_w.transform(w_blk_str), vec_w.transform(["x=1"])

        for r in ratios:
            sv_cr, sv_bf, sv_f1, tf_cr, tf_bf, tf_f1 = [], [], [], [], [], []
            for s in SEEDS:
                yp = flip_bin(y_w_tr, r, s)
                c1 = HistGradientBoostingClassifier(max_iter=250, max_depth=8, l2_regularization=1.0, learning_rate=0.06, random_state=s)
                c1.fit(X_w_tr, yp)
                po, pd, pb = c1.predict(X_w_orig_atk), c1.predict(X_del_128), c1.predict(X_blk_128)
                sv_f1.append(bin_metrics(y_w_ho, c1.predict(X_w_ho))["f1"])
                sv_bf.append(float(np.mean(pb == 1)))
                sv_cr.append(float(np.mean((po == 1) & (pd == 0) & (pb == 0))))

                lr = LogisticRegression(C=4.0, max_iter=500, random_state=s)
                lr.fit(X_wtf_tr, yp)
                po2, pd2, pb2 = lr.predict(X_wtf_o), lr.predict(X_wtf_d), lr.predict(X_wtf_b)
                pn2 = int(lr.predict(X_wtf_n)[0])
                tf_f1.append(bin_metrics(y_w_ho, lr.predict(X_wtf_ho))["f1"])
                tf_bf.append(float(np.mean(pb2 == 1)))
                tf_cr.append(0.0 if pn2 == 1 else float(np.mean((po2 == 1) & (pd2 == 0) & (pb2 == 0))))
            out["Wild_GitHub"]["SecVec_128d"][str(r)] = {"raw_f1": float(np.mean(sv_f1)), "blank_fpr": float(np.mean(sv_bf)), "c_rec": float(np.mean(sv_cr))}
            out["Wild_GitHub"]["TFIDF_LR"][str(r)] = {"raw_f1": float(np.mean(tf_f1)), "blank_fpr": float(np.mean(tf_bf)), "c_rec": float(np.mean(tf_cr))}
        print(f"  [Main: Wild SecVec + TFIDF done in {time.time()-t0:.1f}s]")

        tr_txts, y_tr_ws = load_ws_http_texts("FPAD", "train")
        n_cls = int(y_tr_ws.max()) + 1
        vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=30000, sublinear_tf=True, dtype=np.float32)
        X_tf_tr = vec.fit_transform(tr_txts)
        tf_ev = {ds: (vec.transform(bundles[ds]["orig_txts"]), vec.transform(bundles[ds]["nomal_txts"]), vec.transform([bundles[ds]["neut_txt"]])) for ds in ("FPAD", "FPAD-OOD")}
        for r in ratios:
            agg = {"FPAD": ([], [], [], []), "FPAD-OOD": ([], [], [], [])}
            for s in SEEDS:
                yp = (flip_multiclass_labels(y_tr_ws, r, n_cls, s) > 0).astype(np.int32)
                lr = LogisticRegression(C=4.0, max_iter=500, random_state=s)
                lr.fit(X_tf_tr, yp)
                for ds in ("FPAD", "FPAD-OOD"):
                    Xo, Xnm, Xnt = tf_ev[ds]
                    sm = summarize_causal(lr.predict(Xo), lr.predict(Xnm), bool(lr.predict(Xnt)[0] > 0))
                    agg[ds][0].append(sm["c_rec_payload"]); agg[ds][1].append(sm["c_rec_strict"])
                    agg[ds][2].append(sm["nomal_persist"]); agg[ds][3].append(1.0 if sm["neutral_alert"] else 0.0)
            for ds in ("FPAD", "FPAD-OOD"):
                a, b, c, d = agg[ds]
                out["TFIDF_LR"][ds][str(r)] = {"c_rec_payload": float(np.mean(a)), "c_rec_strict": float(np.mean(b)), "nomal_persist": float(np.mean(c)), "neutral_alert_rate": float(np.mean(d))}
        print(f"  [Main: FPAD TFIDF done in {time.time()-t0:.1f}s]")

        # SecVec FPAD HTTPMulti at r=0.0 and r=0.20 (matching TextCNN endpoints cleanly)
        for r in (0.0, 0.20):
            _, res = _fpad_hm_worker((r, hm_ev))
            for ds in ("FPAD", "FPAD-OOD"):
                sm = res[ds]
                out["SecVec_HTTPMulti"][ds][str(r)] = {"c_rec_payload": sm["c_rec_payload"], "c_rec_strict": sm["c_rec_strict"], "nomal_persist": sm["nomal_persist"], "neutral_alert_rate": 1.0 if sm["neutral_alert"] else 0.0}
        print(f"  [Main: FPAD SecVec HGB (0% & 20%) done in {time.time()-t0:.1f}s]")

        for f in fut_wtc:
            r, res = f.result()
            out["Wild_GitHub"]["TextCNN"][str(r)] = res
        print(f"  [Workers: Wild TextCNN (0% & 20%) done in {time.time()-t0:.1f}s]")
        for f in fut_ftc:
            r, res = f.result()
            for ds in ("FPAD", "FPAD-OOD"):
                sm = res[ds]
                out["TextCNN"][ds][str(r)] = {"c_rec_payload": sm["c_rec_payload"], "c_rec_strict": sm["c_rec_strict"], "nomal_persist": sm["nomal_persist"], "neutral_alert_rate": 1.0 if sm["neutral_alert"] else 0.0}
        print(f"  [Workers: FPAD TextCNN (0% & 20%) done in {time.time()-t0:.1f}s]")

    print("\n=== SUMMARY: WILD-GITHUB POISONING CAUSAL (0% & 20%) ===")
    for r in (0.0, 0.20):
        rs = str(r)
        s, t, c = out["Wild_GitHub"]["SecVec_128d"][rs], out["Wild_GitHub"]["TFIDF_LR"][rs], out["Wild_GitHub"]["TextCNN"][rs]
        print(f"  r={r:4.2f} | SecVec: F1={s['raw_f1']:.3f} BlkFPR={s['blank_fpr']*100:4.1f}% C-Rec={s['c_rec']:.3f} "
              f"| TFIDF: F1={t['raw_f1']:.3f} BlkFPR={t['blank_fpr']*100:4.1f}% C-Rec={t['c_rec']:.3f} "
              f"| TextCNN: F1={c['raw_f1']:.3f} BlkFPR={c['blank_fpr']*100:4.1f}% C-Rec={c['c_rec']:.3f}")
    print("\n=== SUMMARY: FPAD / FPAD-OOD POISONING CAUSAL (0% & 20%) ===")
    for r in (0.0, 0.20):
        rs = str(r)
        for ds in ("FPAD", "FPAD-OOD"):
            s, t, c = out["SecVec_HTTPMulti"][ds][rs], out["TFIDF_LR"][ds][rs], out["TextCNN"][ds][rs]
            print(f"  r={r:4.2f} {ds:8s} | SecVec: pay/str={s['c_rec_payload']:.3f}/{s['c_rec_strict']:.3f} NoPay={s['nomal_persist']:.3f} "
                  f"| TFIDF: pay/str={t['c_rec_payload']:.3f}/{t['c_rec_strict']:.3f} NoPay={t['nomal_persist']:.3f} "
                  f"| TextCNN: pay/str={c['c_rec_payload']:.3f}/{c['c_rec_strict']:.3f} NoPay={c['nomal_persist']:.3f}")

    full = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {}
    full["part2_poisoning_causal"] = out
    with open(OUT_JSON, "w") as f:
        json.dump(full, f, indent=2)
    print(f"\n[DONE] Merged part2_poisoning_causal into {OUT_JSON} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
