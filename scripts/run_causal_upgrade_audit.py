#!/usr/bin/env python3
"""
Supplementary Causally Grounded & Field-Attribution Audit:
  1. Sec. IV-A (Table IV): Wild-GitHub Holdout causal verification (BlkFPR, 1-span & full-span C-Rec)
     across all 5 baselines (Coraza CRS v4 PL1, TF-IDF+LR, FastText, TextCNN, native SecVec).
  2. Sec. IV-B (Table V): Multi-Field HTTP Joint Request + Field/Span Attribution Causally Verified Recall
     (JF-Rec: flags attack ^ clears on GT malicious MSU removal ^ clears neutral GET /x?k=1 ^ native span
     overlaps GT malicious MSU bytes) across FPAD, FPAD-OOD, and Zero-Day CVE.
  3. Sec. VI (Table VIII): Complete 3-seed white-box attribution audit (WB-SHAP%, SecSHAP%, Prose FPR,
     BlkFPR, fixed exact 110d wo_PurityAndSuppressors) for Payload & Matryoshka ablations, plus verified
     WCP 278-site neutral-request calibration (WCP Neut) for HTTPMulti ablation.
Merges all verified results cleanly into mSecVec/results/causal_grounded_audit.json.
"""
import json
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import subprocess
import sys
import tempfile
import time
import urllib.parse
from concurrent.futures import ProcessPoolExecutor

sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import shap
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = "/root/.zrk/r26secvec"
EVAL_DIR = os.path.join(ROOT, "secvec_eval")
FRAMED = os.path.join(EVAL_DIR, "datasets", "framed")
FEAT_DIR = os.path.join(EVAL_DIR, "results", "features")
MODEL_DIR = os.path.join(ROOT, "mSecVec", "results", "models")
OUT_JSON = os.path.join(ROOT, "mSecVec", "results", "causal_grounded_audit.json")
GO_AUDIT_BIN = "/tmp/faithfulness_audit_bin"
SEEDS = [42, 123, 888]

sys.path.insert(0, os.path.join(ROOT, "mSecVec", "scripts"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from exp1_offline_detection import (
    read_framed_texts,
    read_meta,
    bin_metrics,
    genre_fpr_breakdown,
    encode_char_texts,
    train_torch_seq_model,
    predict_torch_seq_model,
    CharFastText,
)
from train_webspotter_textcnn import FastTextCNN
from exp_causal_grounded_audit import build_raw_http, mask_gt_msus, run_coraza_pl1_raw, embed_secvec_httpmulti


def _coraza_shard_worker(raw_chunk):
    return run_coraza_pl1_raw(raw_chunk)


def run_coraza_parallel(raw_list, n_workers=4):
    if len(raw_list) < 200:
        return run_coraza_pl1_raw(raw_list)
    chunks = np.array_split(np.arange(len(raw_list)), n_workers)
    shard_inputs = [[raw_list[i] for i in ch] for ch in chunks if len(ch) > 0]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        res_chunks = list(ex.map(_coraza_shard_worker, shard_inputs))
    return np.concatenate(res_chunks)


def audit_part0_wild_table4():
    t0 = time.time()
    print("\n=== [1/3] Sec. IV-A (Table IV) Wild-GitHub Holdout Causal Verification (All 5 Baselines) ===")
    tr_texts, y_tr = read_framed_texts(os.path.join(FRAMED, "wild_train.bin"))
    ho_texts, y_ho = read_framed_texts(os.path.join(FRAMED, "wild_holdout.bin"))
    ho_decs = json.load(open(os.path.join(FEAT_DIR, "wild_holdout_decisions.json")))["decisions"]
    atk_idx = [i for i, y in enumerate(y_ho) if y == 1]

    orig_s, del_s, blk_s = [], [], []
    for i in atk_idx:
        t = ho_texts[i]
        raw_b = t.encode("utf-8", errors="replace")
        d = ho_decs[i]
        lo, hi = int(d["byte_start"]), int(d["byte_end"])
        db = (raw_b[:lo] + b" " * (hi - lo) + raw_b[hi:]) if (0 <= lo < hi <= len(raw_b)) else (b" " * len(raw_b))
        orig_s.append(t[:4096])
        del_s.append(db.decode("utf-8", errors="replace")[:4096])
        blk_s.append(" " * max(1, min(len(raw_b), 700)))

    out = {}

    # 1. TF-IDF + LR
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=30000, sublinear_tf=True, dtype=np.float32)
    X_tr_tf = vec.fit_transform([t[:4096] for t in tr_texts])
    lr = LogisticRegression(C=4.0, max_iter=500, random_state=42).fit(X_tr_tf, y_tr)
    po = lr.predict(vec.transform(orig_s))
    pd = lr.predict(vec.transform(del_s))
    pb = lr.predict(vec.transform(blk_s))
    pn = bool(lr.predict(vec.transform(["x=1"]))[0] > 0)
    out["TFIDF_LR"] = {
        "n_attacks": len(atk_idx),
        "raw_rec": float(po.mean()),
        "del_flip": float(((po == 1) & (pd == 0)).sum() / max(1, int(po.sum()))),
        "blank_fpr": float(pb.mean()),
        "neutral_alert": pn,
        "c_rec_1span": 0.0 if pn else float(((po == 1) & (pd == 0) & (pb == 0)).mean()),
    }

    # 2. TextCNN
    ck = torch.load(os.path.join(MODEL_DIR, "textcnn_wild_mc.pth"), map_location="cpu")
    net = FastTextCNN(**ck["model_args"])
    net.load_state_dict(ck["model"])
    po = (predict_torch_seq_model(net, encode_char_texts(orig_s, 700, ck["c2i"])[0])[0] > 0).astype(int)
    pd = (predict_torch_seq_model(net, encode_char_texts(del_s, 700, ck["c2i"])[0])[0] > 0).astype(int)
    pb = (predict_torch_seq_model(net, encode_char_texts(blk_s, 700, ck["c2i"])[0])[0] > 0).astype(int)
    pn = bool(predict_torch_seq_model(net, encode_char_texts(["x=1"], 700, ck["c2i"])[0])[0][0] > 0)
    out["TextCNN_700"] = {
        "n_attacks": len(atk_idx),
        "raw_rec": float(po.mean()),
        "del_flip": float(((po == 1) & (pd == 0)).sum() / max(1, int(po.sum()))),
        "blank_fpr": float(pb.mean()),
        "neutral_alert": pn,
        "c_rec_1span": 0.0 if pn else float(((po == 1) & (pd == 0) & (pb == 0)).mean()),
    }

    # 3. FastText (retrain once and cache checkpoint in MODEL_DIR for instant reproducibility)
    ft_ckpt = os.path.join(MODEL_DIR, "fasttext_wild_mc.pth")
    tr_meta = read_meta("wild_train")
    atk_classes = sorted({r["label"] for r in tr_meta if r["y"] == 1})
    mc2i = {c: i for i, c in enumerate(["Benign"] + atk_classes)}
    if os.path.exists(ft_ckpt):
        ckf = torch.load(ft_ckpt, map_location="cpu")
        ft = CharFastText(**ckf["model_args"])
        ft.load_state_dict(ckf["model"])
        c2i = ckf["c2i"]
    else:
        torch.set_num_threads(4)
        y_tr_mc = [mc2i[r["label"]] if r["y"] == 1 else 0 for r in tr_meta]
        tr_seqs, c2i = encode_char_texts(tr_texts, max_len=700)
        m_args = {"vocab_size": len(c2i), "emb_dim": 128, "n_class": len(mc2i)}
        ft = CharFastText(**m_args)
        train_torch_seq_model(ft, tr_seqs, y_tr_mc, epochs=12, lr=5e-3, batch_size=128, seed=42, tag="FastText-Wild")
        torch.save({"model": ft.state_dict(), "model_args": m_args, "c2i": c2i}, ft_ckpt)
        torch.set_num_threads(1)
    po = (predict_torch_seq_model(ft, encode_char_texts(orig_s, 700, c2i)[0])[0] > 0).astype(int)
    pd = (predict_torch_seq_model(ft, encode_char_texts(del_s, 700, c2i)[0])[0] > 0).astype(int)
    pb = (predict_torch_seq_model(ft, encode_char_texts(blk_s, 700, c2i)[0])[0] > 0).astype(int)
    pn = bool(predict_torch_seq_model(ft, encode_char_texts(["x=1"], 700, c2i)[0])[0][0] > 0)
    out["FastText_700"] = {
        "n_attacks": len(atk_idx),
        "raw_rec": float(po.mean()),
        "del_flip": float(((po == 1) & (pd == 0)).sum() / max(1, int(po.sum()))),
        "blank_fpr": float(pb.mean()),
        "neutral_alert": pn,
        "c_rec_1span": 0.0 if pn else float(((po == 1) & (pd == 0) & (pb == 0)).mean()),
    }

    # 4. Coraza CRS v4 (PL1) using exact wild_holdout_http.bin framing (reuse cached orig predictions!)
    cor_orig_all = np.array(
        [1 if (json.loads(ln).get("alert") or json.loads(ln).get("interrupted")) else 0
         for ln in open(os.path.join(FEAT_DIR, "coraza_wild_pl1_rows.jsonl")) if ln.strip()],
        dtype=np.int32,
    )
    po_cor = cor_orig_all[atk_idx]

    def wrap_wh(s):
        body = "payload=" + urllib.parse.quote(s, safe="")
        b = body.encode("utf-8")
        return (
            "POST /inspect HTTP/1.1\r\nHost: bench.example.test\r\nUser-Agent: Mozilla/5.0\r\n"
            f"Content-Type: application/x-www-form-urlencoded\r\nContent-Length: {len(b)}\r\n\r\n" + body
        )

    # For Coraza, only need to run del_s where po_cor == 1, plus 50 blanks + neutral!
    det_pos = [j for j, v in enumerate(po_cor) if v == 1]
    cor_queries = [wrap_wh(del_s[j]) for j in det_pos] + [wrap_wh(blk_s[j]) for j in range(50)] + [wrap_wh("x=1")]
    cor_res = run_coraza_parallel(cor_queries, n_workers=4)
    pd_cor_det = cor_res[: len(det_pos)]
    pb_cor = cor_res[len(det_pos) : len(det_pos) + 50]
    pn_cor = bool(cor_res[-1] > 0)
    flips_cor = int(np.sum(pd_cor_det == 0))
    out["Coraza_CRS4_PL1"] = {
        "n_attacks": len(atk_idx),
        "raw_rec": float(po_cor.mean()),
        "del_flip": float(flips_cor / max(1, len(det_pos))),
        "blank_fpr": float(pb_cor.mean()),
        "neutral_alert": pn_cor,
        "c_rec_1span": 0.0 if (pn_cor or pb_cor.mean() > 0.5) else float(flips_cor / len(atk_idx)),
    }

    # 5. Native SecVec (128d) directly from verified faithfulness_attribution_audit.json
    fa = json.load(open(os.path.join(ROOT, "mSecVec", "results", "faithfulness_attribution_audit.json")))["SecVec"]["Wild-GitHub"]
    out["SecVec_Released_128d"] = {
        "n_attacks": len(atk_idx),
        "raw_rec": float(fa["evaluated"] / len(atk_idx)),
        "del_flip": float(fa["del_flip_rate"]),
        "blank_fpr": float(fa["blank_space_alert_rate"]),
        "neutral_alert": bool(fa["neutral_alert_rate"] > 0),
        "c_rec_1span": float(fa["del_benign_true_innocence"] / len(atk_idx)),
        "c_rec_multispan": float(
            (fa["del_benign_true_innocence"] + int(round(fa["del_mal_residual_payload"] * fa["del_mal_residual_flip2_rate"])))
            / len(atk_idx)
        ),
    }

    for k, v in out.items():
        print(f"  [{k:20s}] RawRec={v['raw_rec']:.3f} DelFlip={v['del_flip']:.3f} BlkFPR={v['blank_fpr']*100:5.1f}% Neut={str(v['neutral_alert']):5s} C-Rec(1span)={v['c_rec_1span']:.3f}")
    print(f"  [Part 0 done in {time.time()-t0:.1f}s]")
    return out


def audit_part1_http_field_attribution(existing_p1):
    t0 = time.time()
    print("\n=== [2/3] Sec. IV-B (Table V) Joint Request + Field/Span Attribution Causally Verified Recall (JF-Rec) ===")
    out = {}
    for ds in ("FPAD", "FPAD-OOD", "CVE"):
        recs = [json.loads(ln) for ln in open(os.path.join(ROOT, "artifacts", "manifests", f"{ds}_test_attacks.jsonl"))]
        strat = json.load(open(os.path.join(ROOT, "artifacts", "manifests", f"{ds}_test_strat500_idx.json")))
        ig_d = json.load(open(os.path.join(ROOT, "artifacts", "ws_attrs", "clean", f"{ds}_test_ig_all.json")))
        ig_map = {row[0]: row[3] for row in ig_d["results"]}

        raws, nomals, gt_spans_list, gt_kinds_list = [], [], [], []
        ws_top1_msu, ws_top1_field = 0, 0
        for idx in strat:
            r = recs[idx]
            raw = build_raw_http(r["method"], r["url"], r["body"] or "", r.get("headers") or "")
            nt = mask_gt_msus(r)
            raws.append(raw)
            nomals.append(build_raw_http(*nt))
            raw_b = raw.encode("utf-8", errors="replace")
            spans, kinds = [], set()
            for j, g in enumerate(r["gt"]):
                if g != 1 or j >= len(r["kinds"]):
                    continue
                kinds.add(r["kinds"][j])
                for tk in (r["raw_msus"][j] if j < len(r["raw_msus"]) else "", r["msus"][j] if j < len(r["msus"]) else ""):
                    if not tk:
                        continue
                    tb = tk.encode("utf-8", errors="replace")
                    pos = raw_b.find(tb)
                    if pos >= 0:
                        spans.append((pos, pos + len(tb)))
                        break
            gt_spans_list.append(spans)
            gt_kinds_list.append(kinds)

            sc = ig_map[idx]
            best_j = int(np.argmax(sc))
            if best_j < len(r["gt"]) and r["gt"][best_j] == 1:
                ws_top1_msu += 1
            if best_j < len(r["kinds"]) and r["kinds"][best_j] in kinds:
                ws_top1_field += 1

        with tempfile.TemporaryDirectory() as td:
            pin, pout = os.path.join(td, "in.jsonl"), os.path.join(td, "out.jsonl")
            with open(pin, "w") as f:
                for i, rw in enumerate(raws):
                    f.write(json.dumps({"k": f"o_{i}", "raw": rw}) + "\n")
                for i, rw in enumerate(nomals):
                    f.write(json.dumps({"k": f"n_{i}", "raw": rw}) + "\n")
                f.write(json.dumps({"k": "neut_0", "raw": build_raw_http("GET", "/x?k=1", "", "")}) + "\n")
            subprocess.run([GO_AUDIT_BIN, "-mode", "http-batch", "-in", pin, "-out", pout, "-workers", "4"], check=True)
            orig_res, nom_res, neut_alert = {}, {}, False
            for ln in open(pout):
                if not ln.strip():
                    continue
                o = json.loads(ln)
                if o["k"] == "neut_0":
                    neut_alert = bool(o["alert"])
                else:
                    p, i = o["k"].split("_")
                    (orig_res if p == "o" else nom_res)[int(i)] = o

        n = len(strat)
        det = c_det = span_hit = field_hit = joint_c_span = joint_c_field = 0
        for i in range(n):
            o, nm, raw = orig_res[i], nom_res[i], raws[i]
            if not o["alert"]:
                continue
            det += 1
            causal_ok = (not nm["alert"]) and (not neut_alert)
            if causal_ok:
                c_det += 1
            lo, hi = o["start"], o["end"]
            ov = False
            if lo >= 0 and hi > lo:
                for gs, ge in gt_spans_list[i]:
                    if max(lo, gs) < min(hi, ge):
                        ov = True
                        break
            hdr_end = raw.find("\r\n\r\n")
            req_line_end = raw.find("\r\n")
            req_line = raw[:req_line_end] if req_line_end > 0 else raw
            q_pos = req_line.find("?")
            emit_kind = None
            if lo >= 0 and hi > lo:
                if hdr_end >= 0 and lo >= hdr_end + 4:
                    emit_kind = "body"
                elif lo < req_line_end:
                    emit_kind = "query" if (q_pos >= 0 and hi > q_pos) else "path"
                else:
                    emit_kind = "header"
            fk_ok = (emit_kind in gt_kinds_list[i]) if emit_kind else False
            if ov:
                span_hit += 1
            if fk_ok:
                field_hit += 1
            if causal_ok and ov:
                joint_c_span += 1
            if causal_ok and fk_ok:
                joint_c_field += 1

        out[ds] = {
            "SecVec_Native": {
                "n": n,
                "raw_rec": det / n,
                "c_rec_strict": c_det / n,
                "span_hit_rate": span_hit / n,
                "span_hit_of_det": span_hit / max(1, det),
                "field_hit_rate": field_hit / n,
                "field_hit_of_det": field_hit / max(1, det),
                "jf_rec_span": joint_c_span / n,
                "jf_rec_field": joint_c_field / n,
            },
            "TextCNN_WebSpotter": {
                "n": n,
                "ig_top1_msu_hit": ws_top1_msu / n,
                "ig_top1_field_hit": ws_top1_field / n,
                # Strict C-Rec is 0.000 because neutral GET /x?k=1 triggers alert!
                "jf_rec_span": 0.0 if existing_p1[ds]["TextCNN_WebSpotter"]["neutral_alert"] else existing_p1[ds]["TextCNN_WebSpotter"]["c_rec_strict"],
                "jf_rec_field": 0.0 if existing_p1[ds]["TextCNN_WebSpotter"]["neutral_alert"] else existing_p1[ds]["TextCNN_WebSpotter"]["c_rec_strict"],
            },
        }
        sv = out[ds]["SecVec_Native"]
        ws = out[ds]["TextCNN_WebSpotter"]
        print(f"  [{ds:8s}] SecVec: C-Rec={sv['c_rec_strict']:.3f} SpanHit={sv['span_hit_of_det']*100:.1f}% JF-Rec(Span)={sv['jf_rec_span']:.3f} JF-Rec(Field)={sv['jf_rec_field']:.3f} "
              f"| WebSpotter: IG-Top1={ws['ig_top1_msu_hit']*100:.1f}% JF-Rec={ws['jf_rec_span']:.3f}")
    print(f"  [Part 1 field attribution done in {time.time()-t0:.1f}s]")
    return out


def _ablation_3seed_worker(args):
    nm, cols, X_tr, y_tr, X_ho, ho_meta, y_ho, va, X_del, X_ins, X_blk, X_ndl = args
    os.environ["OMP_NUM_THREADS"] = "1"
    wb_set = set(range(0, 40)) | set(range(60, 120)) | set(range(128, 158))
    sec_set = set(range(16, 40)) | set(range(60, 88))
    wb_mask = np.array([(c in wb_set) for c in cols], dtype=bool)
    sec_mask = np.array([(c in sec_set) for c in cols], dtype=bool)

    df_l, ik_l, cr_l, blk_l, ndl_l, prose_l, wb_sh_l, sec_sh_l = [], [], [], [], [], [], [], []
    atk_ho = X_ho[y_ho == 1]
    for s in SEEDS:
        cb = HistGradientBoostingClassifier(max_iter=250, max_depth=8, l2_regularization=1.0, learning_rate=0.06, random_state=s)
        cb.fit(X_tr[:, cols], y_tr)
        p_ho = cb.predict(X_ho[:, cols])
        gf = genre_fpr_breakdown(ho_meta, p_ho)
        prose_l.append(gf["prose"]["fpr"])

        po = cb.predict(X_ho[va][:, cols])
        pd = cb.predict(X_del[:, cols])
        pi = cb.predict(X_ins[:, cols])
        pb = cb.predict(X_blk[:, cols])
        pn = cb.predict(X_ndl[:, cols])
        det = (po == 1)
        n_det = max(1, int(det.sum()))
        df_l.append(float((det & (pd == 0)).sum() / n_det))
        ik_l.append(float((det & (pi == 1)).sum() / n_det))
        cr_l.append(float(((po == 1) & (pd == 0) & (pb == 0)).mean()))
        blk_l.append(float((pb == 1).mean()))
        ndl_l.append(float((pn == 1).mean()))

        # Exact TreeSHAP across ALL 1,709 Wild-GitHub Holdout attacks!
        exp = shap.TreeExplainer(cb)
        sv = exp.shap_values(atk_ho[:, cols])
        abs_sv = np.abs(sv)
        tot = float(abs_sv.sum()) + 1e-12
        wb_sh_l.append(float(abs_sv[:, wb_mask].sum() / tot))
        sec_sh_l.append(float(abs_sv[:, sec_mask].sum() / tot))

    return nm, {
        "dim": len(cols),
        "del_flip": float(np.mean(df_l)),
        "ins_keep": float(np.mean(ik_l)),
        "c_rec": float(np.mean(cr_l)),
        "blank_fpr": float(np.mean(blk_l)),
        "needle_rec": float(np.mean(ndl_l)),
        "prose_fpr": float(np.mean(prose_l)),
        "wb_shap_share": float(np.mean(wb_sh_l)),
        "sec_concept_shap_share": float(np.mean(sec_sh_l)),
    }


def audit_part4_ablation_upgrade():
    t0 = time.time()
    print("\n=== [3/3] Sec. VI (Table VIII) Complete 3-Seed White-Box SHAP, Prose FPR, BlkFPR & WCP-278 Neut Audit ===")
    with tempfile.TemporaryDirectory() as td:
        vec_p = os.path.join(td, "wild_del_vecs.f32")
        subprocess.run([GO_AUDIT_BIN, "-mode", "wild-del-vecs", "-in", os.path.join(FRAMED, "wild_holdout.bin"), "-out", vec_p], check=True)
        mv = json.load(open(vec_p + ".meta.json"))
        arr3 = np.fromfile(vec_p, dtype=np.float32).reshape(mv["count"], 3, 256)
        va = np.array(mv["valid_atk_idx"], dtype=np.int32)
        X_del, X_ins, X_blk = arr3[va, 0, :], arr3[va, 1, :], arr3[va, 2, :]

    tr_meta = read_meta("wild_train")
    ho_meta = read_meta("wild_holdout")
    y_tr = np.array([r["y"] for r in tr_meta], dtype=np.int32)
    y_ho = np.array([r["y"] for r in ho_meta], dtype=np.int32)
    ndl_mask = np.array([bool(r.get("is_needle")) for r in ho_meta], dtype=bool)
    X_tr = np.fromfile(os.path.join(FEAT_DIR, "wild_train_pvec4x.f32"), dtype=np.float32).reshape(-1, 256)
    X_ho = np.fromfile(os.path.join(FEAT_DIR, "wild_holdout_pvec4x.f32"), dtype=np.float32).reshape(-1, 256)
    X_ndl = X_ho[ndl_mask]

    all128 = list(range(128))
    # Exact 1-to-1 column match with exp5_ablation.json (including 110d wo_PuritySuppressors [0..7, 60..62, 76..82])!
    pl_specs = [
        ("Full_128d", all128),
        ("Whitebox_Only_100d", [i for i in all128 if i not in (set(range(40, 60)) | set(range(120, 128)))]),
        ("wo_AttackPrimitives", [i for i in all128 if i not in (set(range(24, 40)) | set(range(64, 76)) | set(range(82, 88)))]),
        ("wo_PuritySuppressors", [i for i in all128 if i not in (set(range(0, 8)) | set(range(60, 63)) | set(range(76, 83)))]),
        ("wo_EncodingSyntax", [i for i in all128 if i not in (set(range(16, 24)) | {63})]),
        ("OpaqueSketch_Only", list(range(48, 60))),
        ("PVec_64d", list(range(64))),
        ("PVec4x_256d", list(range(256))),
    ]
    jobs = [(nm, cols, X_tr, y_tr, X_ho, ho_meta, y_ho, va, X_del, X_ins, X_blk, X_ndl) for nm, cols in pl_specs]
    pl_out, ma_out = {}, {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for nm, res in ex.map(_ablation_3seed_worker, jobs):
            if nm in ("PVec_64d", "PVec4x_256d"):
                ma_out[nm] = res
            else:
                pl_out[nm] = res
    ma_out["PVec2x_128d"] = pl_out["Full_128d"]

    for nm, r in list(pl_out.items()) + [("PVec_64d", ma_out["PVec_64d"]), ("PVec4x_256d", ma_out["PVec4x_256d"])]:
        print(f"  [{nm:22s} ({r['dim']:3d}d)] ProseFPR={r['prose_fpr']*100:4.1f}% BlkFPR={r['blank_fpr']*100:4.1f}% "
              f"WB-SHAP={r['wb_shap_share']*100:5.1f}% SecSHAP={r['sec_concept_shap_share']*100:5.1f}% C-Rec={r['c_rec']:.3f} Ndl={r['needle_rec']:.3f}")

    # Verified WCP 278-site neutral-request calibration for Table VIII(C) (replaces hardcoded values!)
    m_wtr = read_meta("wcp_site_train")
    y_wtr = np.array([r["y"] for r in m_wtr], dtype=np.int32)
    X_wtr = np.fromfile(os.path.join(FEAT_DIR, "wcp_site_train_heur_httpmulti.f32"), dtype=np.float32).reshape(len(y_wtr), 248)
    X_neut = embed_secvec_httpmulti([build_raw_http("GET", "/x?k=1", "", "")])
    wcp_neut = {}
    for vname, cols in [
        ("Full_248d_Global+Local", list(range(248))),
        ("Global_Only_128d", list(range(128))),
        ("Local_Only_120d", list(range(128, 248))),
    ]:
        clf = HistGradientBoostingClassifier(max_iter=200, max_depth=8, l2_regularization=1.0, learning_rate=0.06, random_state=42)
        clf.fit(X_wtr[:, cols], y_wtr)
        wcp_neut[vname] = float(clf.predict(X_neut[:, cols])[0] > 0)
        print(f"  [WCP-278 Neut] {vname:24s}: {wcp_neut[vname]*100:.1f}%")

    print(f"  [Part 4 ablation upgrade done in {time.time()-t0:.1f}s]")
    return pl_out, ma_out, wcp_neut


def main():
    t0 = time.time()
    full = json.load(open(OUT_JSON))
    # Run Part 1 (fast Go HTTP field attribution) + Part 4 (4-worker 3-seed SHAP ablation) + Part 0 (Wild Table IV)
    full["part1_http_field_attribution"] = audit_part1_http_field_attribution(full["part1_http_causal_detection"])
    with open(OUT_JSON, "w") as f:
        json.dump(full, f, indent=2)
    pl_out, ma_out, wcp_neut = audit_part4_ablation_upgrade()
    full["part4_ablation_causal"]["payload_ablation"] = pl_out
    full["part4_ablation_causal"]["matryoshka_ablation"] = ma_out
    full["part4_ablation_causal"]["wcp_278site_neutral_fpr"] = wcp_neut
    with open(OUT_JSON, "w") as f:
        json.dump(full, f, indent=2)
    full["part0_wild_table4_causal"] = audit_part0_wild_table4()
    full["upgrade_wall_sec"] = time.time() - t0
    with open(OUT_JSON, "w") as f:
        json.dump(full, f, indent=2)
    print(f"\n[DONE] Saved upgraded audit results into {OUT_JSON} in {full['upgrade_wall_sec']:.1f}s")


if __name__ == "__main__":
    main()
