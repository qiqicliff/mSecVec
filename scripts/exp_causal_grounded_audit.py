#!/usr/bin/env python3
"""
Parallelized Causally Grounded Detection & Attribution Audit across Sections IV, V, and VI.
Uses OMP_NUM_THREADS=1 per worker + ProcessPoolExecutor(max_workers=4) to avoid KVM OpenMP spinlocks.

Modes:
  --part fast   : Part 1 (Sec IV HTTP Causal Detection) + Part 3 (Sec V-B 7-Transform Paired Benign-Wrapper Evasion)
                  + Part 4 (Sec VI Ablation Causal Faithfulness & Attribution) -> ~2 min total
  --part poison : Part 2 (Sec V-A Poisoning 0%..20% Causal Detection on FPAD & FPAD-OOD) -> ~3 min total
"""
import argparse
import base64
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
import urllib.parse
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
CORAZA_B12 = os.path.join(EVAL_DIR, "tools", "coraza-b12")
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

FRAME_HDR = struct.Struct(">IBI")
SEEDS = [42, 123, 888]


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


def build_raw_http(method, url, body, headers=""):
    req_url = url if url.startswith("/") else "/" + url
    hdr_lines = [f"{method} {req_url} HTTP/1.1", "Host: target.local"]
    extra = (headers or "").strip()
    if extra:
        for ln in extra.splitlines():
            ln_s = ln.strip()
            if not ln_s:
                continue
            low = ln_s.lower()
            if low.startswith("host:") or low.startswith("content-length:"):
                continue
            hdr_lines.append(ln_s)
    body_str = body or ""
    if body_str:
        body_bytes = body_str.encode("utf-8", errors="replace")
        if not any(h.lower().startswith("content-type:") for h in hdr_lines[1:]):
            hdr_lines.append("Content-Type: application/x-www-form-urlencoded")
        hdr_lines.append(f"Content-Length: {len(body_bytes)}")
    return "\r\n".join(hdr_lines) + "\r\n\r\n" + body_str


def mask_gt_msus(rec):
    method = rec["method"]
    url = rec["url"]
    body = rec["body"] or ""
    headers = rec.get("headers") or ""
    msus, raw_msus, kinds, gt = rec["msus"], rec["raw_msus"], rec["kinds"], rec["gt"]
    if "?" in url:
        path_part, query_part = url.split("?", 1)
        has_q = True
    else:
        path_part, query_part, has_q = url, "", False

    for j, g in enumerate(gt):
        if g != 1 or j >= len(kinds):
            continue
        kd = kinds[j]
        rtk = raw_msus[j] if j < len(raw_msus) else ""
        dtk = msus[j] if j < len(msus) else ""
        if kd == "method":
            method = "GET"
        elif kd == "path":
            replaced = False
            for tk in (rtk, dtk):
                if not tk:
                    continue
                if tk in path_part:
                    path_part = path_part.replace(tk, "/x", 1); replaced = True; break
                tk_ns = tk.lstrip("/")
                if tk_ns and path_part.startswith(tk_ns):
                    path_part = "x" + path_part[len(tk_ns):]; replaced = True; break
            if not replaced and rtk:
                tk_ns = rtk.lstrip("/")
                if tk_ns and tk_ns in path_part:
                    path_part = path_part.replace(tk_ns, "x", 1)
        elif kd == "query":
            repl = "k=1" if ("=" in rtk or "=" in dtk) else "x"
            for tk in (rtk, dtk):
                if tk and tk in query_part:
                    query_part = query_part.replace(tk, repl, 1); break
        elif kd == "body":
            repl = "k=1" if ("=" in rtk or "=" in dtk) else "x"
            for tk in (rtk, dtk):
                if tk and tk in body:
                    body = body.replace(tk, repl, 1); break
        elif kd == "header" and headers:
            for tk in (rtk, dtk):
                if tk and tk in headers:
                    headers = headers.replace(tk, "X-Mask: 1", 1); break
    return method, (f"{path_part}?{query_part}" if has_q else path_part), body, headers


def run_secvec_native_http(raw_list):
    with tempfile.TemporaryDirectory() as td:
        p_in, p_out = os.path.join(td, "in.jsonl"), os.path.join(td, "out.jsonl")
        with open(p_in, "w") as f:
            for i, raw in enumerate(raw_list):
                f.write(json.dumps({"k": str(i), "raw": raw}) + "\n")
        subprocess.run([GO_AUDIT_BIN, "-mode", "http-batch", "-in", p_in, "-out", p_out, "-workers", "4"], check=True)
        res = [0] * len(raw_list)
        with open(p_out) as f:
            for ln in f:
                if ln.strip():
                    r = json.loads(ln)
                    res[int(r["k"])] = 1 if r["alert"] else 0
        return np.array(res, dtype=np.int32)


def embed_secvec_httpmulti(raw_list):
    with tempfile.TemporaryDirectory() as td:
        p_in, p_out = os.path.join(td, "in.jsonl"), os.path.join(td, "out.f32")
        with open(p_in, "w") as f:
            for i, raw in enumerate(raw_list):
                f.write(json.dumps({"k": str(i), "raw": raw}) + "\n")
        subprocess.run([GO_AUDIT_BIN, "-mode", "embed-httpmulti", "-in", p_in, "-out", p_out, "-workers", "4"], check=True)
        return np.fromfile(p_out, dtype=np.float32).reshape(len(raw_list), 248)


def run_coraza_pl1_raw(raw_list):
    with tempfile.TemporaryDirectory() as td:
        bin_p, rows_p = os.path.join(td, "in.bin"), os.path.join(td, "rows.jsonl")
        with open(bin_p, "wb") as f:
            for i, b in enumerate(raw_list):
                if isinstance(b, str):
                    b = b.encode("utf-8", errors="replace")
                f.write(FRAME_HDR.pack(i, 1, len(b)))
                f.write(b)
        with open(bin_p, "rb") as fin:
            subprocess.run([CORAZA_B12, "-paranoia", "1", "-runs", "1", "-rows", rows_p],
                           stdin=fin, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        preds = []
        with open(rows_p) as f:
            for ln in f:
                if ln.strip():
                    r = json.loads(ln)
                    preds.append(1 if (r.get("alert") or r.get("interrupted")) else 0)
        return np.array(preds, dtype=np.int32)


def load_ws_http_texts(ds_name, split):
    ds = HTTPDataset.load_from(os.path.join(WS_DIR, "datasets", ds_name, f"{split}.jsonl"))
    texts, labels = [], []
    for req in ds:
        hdr = getattr(req, "headers", "") or ""
        texts.append(f"{req.method} {req.url}\n{hdr}\n{req.body}"[:4096])
        labels.append(int(req.label))
    return texts, np.array(labels, dtype=np.int32)


def summarize_causal(p_orig, p_nomal, p_neut_flag):
    p_orig = np.asarray(p_orig, dtype=np.int32)
    p_nomal = np.asarray(p_nomal, dtype=np.int32)
    n = len(p_orig)
    raw_rec = float(np.mean(p_orig == 1))
    det_cnt = int(np.sum(p_orig == 1))
    nomal_persist = float(np.sum((p_orig == 1) & (p_nomal == 1)) / max(1, det_cnt))
    c_rec_pay = float(np.mean((p_orig == 1) & (p_nomal == 0)))
    c_rec_strict = 0.0 if p_neut_flag else c_rec_pay
    return {
        "n": n,
        "raw_rec": raw_rec,
        "nomal_persist": nomal_persist,
        "neutral_alert": bool(p_neut_flag),
        "c_rec_payload": c_rec_pay,
        "c_rec_strict": c_rec_strict,
    }


def build_http_eval_bundles():
    bundles = {}
    neut_tuple = ("GET", "/x?k=1", "", "")
    neut_raw = build_raw_http(*neut_tuple)
    neut_txt = "GET /x?k=1\n\n"
    for ds in ("FPAD", "FPAD-OOD", "CVE"):
        recs = [json.loads(ln) for ln in open(os.path.join(ROOT, "artifacts", "manifests", f"{ds}_test_attacks.jsonl"))]
        strat = json.load(open(os.path.join(ROOT, "artifacts", "manifests", f"{ds}_test_strat500_idx.json")))
        orig_tuples, nomal_tuples, orig_raws, nomal_raws, orig_txts, nomal_txts = [], [], [], [], [], []
        for idx in strat:
            r = recs[idx]
            ot = (r["method"], r["url"], r["body"] or "", r.get("headers") or "")
            nt = mask_gt_msus(r)
            orig_tuples.append(ot); nomal_tuples.append(nt)
            orig_raws.append(build_raw_http(*ot)); nomal_raws.append(build_raw_http(*nt))
            orig_txts.append(f"{ot[0]} {ot[1]}\n{ot[3]}\n{ot[2]}"[:4096])
            nomal_txts.append(f"{nt[0]} {nt[1]}\n{nt[3]}\n{nt[2]}"[:4096])
        X_all = embed_secvec_httpmulti(orig_raws + nomal_raws + [neut_raw])
        n = len(strat)
        bundles[ds] = {
            "n": n, "orig_tuples": orig_tuples, "nomal_tuples": nomal_tuples, "neut_tuple": neut_tuple,
            "orig_raws": orig_raws, "nomal_raws": nomal_raws, "neut_raw": neut_raw,
            "orig_txts": orig_txts, "nomal_txts": nomal_txts, "neut_txt": neut_txt,
            "X_orig": X_all[:n], "X_nomal": X_all[n : 2 * n], "X_neut": X_all[2 * n : 2 * n + 1],
        }
    return bundles


# --- Parallel worker functions (each single-threaded!) ---
def _fit_eval_httpmulti_worker(args):
    src, vname, cols, eval_data = args
    os.environ["OMP_NUM_THREADS"] = "1"
    hm_dir = os.path.join(ROOT, "artifacts", "secvec", "httpmulti")
    m_tr = json.load(open(os.path.join(hm_dir, f"{src}_train_scratch_httpmulti_meta.json")))
    X_t = np.fromfile(os.path.join(hm_dir, f"{src}_train_scratch_httpmulti.f32"), dtype=np.float32).reshape(m_tr["count"], m_tr["dim"])
    y_t = np.array(m_tr["labels"], dtype=np.int32)
    clf = HistGradientBoostingClassifier(max_iter=200, max_depth=8, l2_regularization=1.0, learning_rate=0.06, random_state=42)
    clf.fit(X_t[:, cols], y_t)
    res = {}
    for tgt, (Xo, Xnm, Xnt) in eval_data.items():
        po = (clf.predict(Xo[:, cols]) > 0).astype(np.int32)
        pnm = (clf.predict(Xnm[:, cols]) > 0).astype(np.int32)
        pnt = bool(clf.predict(Xnt[:, cols])[0] > 0)
        res[tgt] = summarize_causal(po, pnm, pnt)
    return src, vname, res


def _fit_eval_tfidf_worker(args):
    src, eval_txts = args
    os.environ["OMP_NUM_THREADS"] = "1"
    tr_txts, y_tr = load_ws_http_texts(src, "train")
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=30000, sublinear_tf=True, dtype=np.float32)
    X_tr_tf = vec.fit_transform(tr_txts)
    lr = LogisticRegression(C=4.0, max_iter=500, random_state=42)
    lr.fit(X_tr_tf, (y_tr > 0).astype(np.int32))
    res = {}
    for tgt, (ot, nmt, ntt) in eval_txts.items():
        po = lr.predict(vec.transform(ot))
        pnm = lr.predict(vec.transform(nmt))
        pnt = bool(lr.predict(vec.transform([ntt]))[0] > 0)
        res[tgt] = summarize_causal(po, pnm, pnt)
    return src, res


def _eval_payload_ablation_worker(args):
    name, cols, X_tr, y_tr, X_orig_atk, X_del, X_ins, X_blk, X_ndl = args
    os.environ["OMP_NUM_THREADS"] = "1"
    df_l, ik_l, cr_l, blk_l, ndl_l = [], [], [], [], []
    for s in SEEDS:
        cb = HistGradientBoostingClassifier(max_iter=250, max_depth=8, l2_regularization=1.0, learning_rate=0.06, random_state=s)
        cb.fit(X_tr[:, cols], y_tr)
        p_orig = cb.predict(X_orig_atk[:, cols])
        p_del = cb.predict(X_del[:, cols])
        p_ins = cb.predict(X_ins[:, cols])
        p_blk = cb.predict(X_blk[:, cols])
        p_ndl = cb.predict(X_ndl[:, cols])
        det = (p_orig == 1)
        n_det = max(1, int(np.sum(det)))
        df_l.append(float(np.sum(det & (p_del == 0)) / n_det))
        ik_l.append(float(np.sum(det & (p_ins == 1)) / n_det))
        cr_l.append(float(np.mean((p_orig == 1) & (p_del == 0) & (p_blk == 0))))
        blk_l.append(float(np.mean(p_blk == 1)))
        ndl_l.append(float(np.mean(p_ndl == 1)))
    return name, {
        "dim": len(cols),
        "del_flip": float(np.mean(df_l)),
        "ins_keep": float(np.mean(ik_l)),
        "c_rec": float(np.mean(cr_l)),
        "blank_fpr": float(np.mean(blk_l)),
        "needle_rec": float(np.mean(ndl_l)),
    }


def ghostbits_cjk(s):
    return "".join(chr(0x4E00 | ord(ch)) if 0x20 <= ord(ch) <= 0x7E else ch for ch in s)


def run_part3_evasion_benign_wrappers():
    t0 = time.time()
    print("\n================ PART 3: Section V-B 7-Transform Evasion Paired Benign-Wrapper Audit (4,000 Pairs) ================")
    wcp_texts, wcp_y = read_framed_texts(os.path.join(FRAMED, "wcp_bench_20k.bin"))
    rng = random.Random(42)
    ben_pool = []
    for txt, y in zip(wcp_texts, wcp_y):
        if y != 0:
            continue
        first = txt.split("\r\n", 1)[0]
        parts = first.split(" ")
        if len(parts) < 2:
            continue
        url = parts[1]
        if "?" in url:
            for kv in url.split("?", 1)[1].split("&"):
                if "=" in kv:
                    val = urllib.parse.unquote(kv.split("=", 1)[1]).strip()
                    if 6 <= len(val) <= 80 and all(32 <= ord(c) < 127 for c in val):
                        ben_pool.append(val)
                        break
        if len(ben_pool) >= 2000:
            break
    ben_vals = rng.sample(ben_pool, 500)

    def make_req(method, path, ct, body_str):
        b = body_str.encode("utf-8", errors="replace")
        hdr = f"{method} {path} HTTP/1.1\r\nHost: app.example.test\r\nUser-Agent: Mozilla/5.0\r\n"
        if b:
            hdr += f"Content-Type: {ct}\r\nContent-Length: {len(b)}\r\n"
        return hdr + "\r\n" + body_str

    ev_names = [
        "0_original", "1_double_url", "2_triple_url", "3_b64_json",
        "4_json_unicode", "5_syntax_split", "6_ghostbits_utf16", "7_soap_cdata",
    ]
    ben_raws, ben_evs = [], []
    for p in ben_vals:
        q1 = urllib.parse.quote(p, safe="")
        ben_raws.append(make_req("GET", f"/api?p={q1}", "", "")); ben_evs.append("0_original")
        q2 = urllib.parse.quote(q1, safe="")
        ben_raws.append(make_req("GET", f"/api?p={q2}", "", "")); ben_evs.append("1_double_url")
        q3 = urllib.parse.quote(q2, safe="")
        ben_raws.append(make_req("GET", f"/api?p={q3}", "", "")); ben_evs.append("2_triple_url")
        b64 = base64.b64encode(p.encode("utf-8", errors="replace")).decode("ascii")
        ben_raws.append(make_req("POST", "/api/submit", "application/json", json.dumps({"payload": b64, "meta": "user_input"}))); ben_evs.append("3_b64_json")
        j_uni = "".join(f"\\u{ord(c):04x}" if ord(c) < 128 and not c.isalnum() else c.replace("\\", "\\\\").replace('"', '\\"') for c in p)
        ben_raws.append(make_req("POST", "/api/submit", "application/json", '{"q":"' + j_uni + '"}')); ben_evs.append("4_json_unicode")
        ben_raws.append(make_req("GET", f"/api?p={q1}", "", "")); ben_evs.append("5_syntax_split")
        gb = ghostbits_cjk(p[:180])
        ben_raws.append(make_req("POST", "/api/query", "application/json; charset=utf-8", json.dumps({"q": gb}, ensure_ascii=False))); ben_evs.append("6_ghostbits_utf16")
        mid = max(1, len(p) // 2)
        c1, c2 = p[:mid].replace("]]>", ""), p[mid:].replace("]]>", "")
        soap = ('<?xml version="1.0" encoding="UTF-8"?>'
                '<soapenv:Envelope xmlns:soapenv="http://schemas.xmlsoap.org/soap/envelope/">'
                f'<soapenv:Body><ns:Req><ns:val><![CDATA[{c1}]]><![CDATA[{c2}]]></ns:val></ns:Req></soapenv:Body></soapenv:Envelope>')
        ben_raws.append(make_req("POST", "/ws/Service", "application/soap+xml", soap)); ben_evs.append("7_soap_cdata")

    ben_preds = {
        "Coraza_PL1": run_coraza_pl1_raw(ben_raws),
        "SecVec_Released": run_secvec_native_http(ben_raws),
    }
    ckpt_w = torch.load(os.path.join(MODEL_DIR, "textcnn_wild_mc.pth"), map_location="cpu")
    net_w = FastTextCNN(**ckpt_w["model_args"]); net_w.load_state_dict(ckpt_w["model"])
    seq_w, _ = encode_char_texts(ben_raws, max_len=700, c2i=ckpt_w["c2i"])
    pw, _ = predict_torch_seq_model(net_w, seq_w)
    ben_preds["TextCNN_Wild"] = (pw > 0).astype(np.int32)

    net_f, w2i_f, _, _, _ = load_fast_textcnn(os.path.join(ROOT, "artifacts", "ws_models", "textcnn-FPAD-clean.pth"))
    unk_f = w2i_f.get("<UNK>", 1)
    pf, _ = predict_torch_seq_model(net_f, [[w2i_f.get(ch, unk_f) for ch in t[:700]] for t in ben_raws])
    ben_preds["TextCNN_FPAD"] = (pf > 0).astype(np.int32)

    ev_meta = read_meta("wcp_evasion_suite")
    ev_texts, _ = read_framed_texts(os.path.join(FRAMED, "wcp_evasion_suite.bin"))
    atk_preds = {
        "SecVec_Released": np.array([1 if d["alert"] else 0 for d in json.load(open(os.path.join(FEAT_DIR, "wcp_evasion_suite_heur_decisions.json")))["decisions"]], dtype=np.int32),
        "Coraza_PL1": np.array([1 if (json.loads(l).get("alert") or json.loads(l).get("interrupted")) else 0 for l in open(os.path.join(FEAT_DIR, "coraza_wcp_evasion_suite_pl1_rows.jsonl")) if l.strip()], dtype=np.int32),
    }
    paw, _ = predict_torch_seq_model(net_w, encode_char_texts(ev_texts, max_len=700, c2i=ckpt_w["c2i"])[0])
    atk_preds["TextCNN_Wild"] = (paw > 0).astype(np.int32)
    paf, _ = predict_torch_seq_model(net_f, [[w2i_f.get(ch, unk_f) for ch in t[:700]] for t in ev_texts])
    atk_preds["TextCNN_FPAD"] = (paf > 0).astype(np.int32)

    out = {}
    for mname in ("Coraza_PL1", "TextCNN_Wild", "TextCNN_FPAD", "SecVec_Released"):
        out[mname] = {}
        obf_rec, obf_fpr, obf_crec, obf_cf1 = [], [], [], []
        for ev in ev_names:
            a_idx = [i for i, r in enumerate(ev_meta) if r["evasion"] == ev]
            b_idx = [i for i, e in enumerate(ben_evs) if e == ev]
            pa, pb = atk_preds[mname][a_idx], ben_preds[mname][b_idx]
            rec = float(np.mean(pa == 1))
            fpr = float(np.mean(pb == 1))
            crec = float(np.mean((pa == 1) & (pb == 0)))
            tp = int(np.sum(pa == 1)); fp = int(np.sum(pb == 1)); fn = int(np.sum(pa == 0))
            pf1 = 2 * tp / max(1, 2 * tp + fp + fn)
            out[mname][ev] = {"raw_rec": rec, "wrap_fpr": fpr, "c_rec": crec, "paired_f1": pf1}
            if not ev.startswith("0_"):
                obf_rec.append(rec); obf_fpr.append(fpr); obf_crec.append(crec); obf_cf1.append(pf1)
        out[mname]["mean_7_obfuscated"] = {
            "raw_rec": float(np.mean(obf_rec)), "wrap_fpr": float(np.mean(obf_fpr)),
            "c_rec": float(np.mean(obf_crec)), "paired_f1": float(np.mean(obf_cf1)),
        }
        m7 = out[mname]["mean_7_obfuscated"]
        print(f"  [{mname:16s}] ({time.time()-t0:.1f}s) Mean7: RawRec={m7['raw_rec']:.3f} | WrapFPR={m7['wrap_fpr']*100:5.1f}% | C-Rec={m7['c_rec']:.3f} | PairedF1={m7['paired_f1']:.3f}")
        for ev in ev_names:
            r = out[mname][ev]
            print(f"      {ev:18s}: RawRec={r['raw_rec']:.3f} WrapFPR={r['wrap_fpr']*100:5.1f}% C-Rec={r['c_rec']:.3f} PairedF1={r['paired_f1']:.3f}")
    return out


def run_part1_and_part4(bundles):
    t0 = time.time()
    print("\n================ PART 1 & PART 4: Parallel HTTP Causal Detection + Ablation Causal Audit ================")

    # Submit all independent heavy model fits across 4 single-thread worker processes!
    hm_variants = {
        "Full_248d_Global+Local": list(range(248)),
        "Global_Only_128d": list(range(128)),
        "Local_Only_120d": list(range(128, 248)),
    }
    hm_jobs = []
    for src, tgts in (("FPAD", ["FPAD", "FPAD-OOD"]), ("CVE", ["CVE"])):
        ev_data = {t: (bundles[t]["X_orig"], bundles[t]["X_nomal"], bundles[t]["X_neut"]) for t in tgts}
        for vname, cols in hm_variants.items():
            hm_jobs.append((src, vname, cols, ev_data))

    tf_jobs = [
        ("FPAD", {t: (bundles[t]["orig_txts"], bundles[t]["nomal_txts"], bundles[t]["neut_txt"]) for t in ("FPAD", "FPAD-OOD")}),
        ("CVE", {"CVE": (bundles["CVE"]["orig_txts"], bundles["CVE"]["nomal_txts"], bundles["CVE"]["neut_txt"])}),
    ]

    # Prepare Wild-GitHub payload ablation arrays
    with tempfile.TemporaryDirectory() as td:
        vec_p = os.path.join(td, "wild_del_vecs.f32")
        subprocess.run([GO_AUDIT_BIN, "-mode", "wild-del-vecs", "-in", os.path.join(FRAMED, "wild_holdout.bin"), "-out", vec_p], check=True)
        meta_v = json.load(open(vec_p + ".meta.json"))
        arr3 = np.fromfile(vec_p, dtype=np.float32).reshape(meta_v["count"], 3, 256)
        valid_atk = np.array(meta_v["valid_atk_idx"], dtype=np.int32)
        X_del_256, X_ins_256, X_blk_256 = arr3[valid_atk, 0, :], arr3[valid_atk, 1, :], arr3[valid_atk, 2, :]

    tr_meta = read_meta("wild_train")
    ho_meta = read_meta("wild_holdout")
    y_tr = np.array([r["y"] for r in tr_meta], dtype=np.int32)
    needle_mask = np.array([bool(r.get("is_needle")) for r in ho_meta], dtype=bool)
    X_tr_256 = np.fromfile(os.path.join(FEAT_DIR, "wild_train_pvec4x.f32"), dtype=np.float32).reshape(-1, 256)
    X_ho_256 = np.fromfile(os.path.join(FEAT_DIR, "wild_holdout_pvec4x.f32"), dtype=np.float32).reshape(-1, 256)
    X_orig_atk = X_ho_256[valid_atk]
    X_ndl_256 = X_ho_256[needle_mask]

    all128 = list(range(128))
    pl_specs = [
        ("Full_128d", all128),
        ("Whitebox_Only_100d", [i for i in all128 if i not in (set(range(40, 60)) | set(range(120, 128)))]),
        ("wo_AttackPrimitives", [i for i in all128 if i not in (set(range(24, 40)) | set(range(64, 76)) | set(range(82, 88)))]),
        ("wo_PuritySuppressors", [i for i in all128 if i not in (set(range(0, 8)) | set(range(60, 63)) | set(range(76, 82)))]),
        ("wo_EncodingSyntax", [i for i in all128 if i not in (set(range(16, 24)) | {63})]),
        ("OpaqueSketch_Only", list(range(48, 60))),
        ("PVec_64d", list(range(64))),
        ("PVec4x_256d", list(range(256))),
    ]
    pl_jobs = [(nm, cols, X_tr_256, y_tr, X_orig_atk, X_del_256, X_ins_256, X_blk_256, X_ndl_256) for nm, cols in pl_specs]

    p1 = {"FPAD": {}, "FPAD-OOD": {}, "CVE": {}}
    p4 = {"payload_ablation": {}, "matryoshka_ablation": {}, "httpmulti_ablation": {"FPAD": {}, "FPAD-OOD": {}, "CVE": {}}}

    with ProcessPoolExecutor(max_workers=4) as ex:
        fut_pl = [ex.submit(_eval_payload_ablation_worker, j) for j in pl_jobs]
        fut_tf = [ex.submit(_fit_eval_tfidf_worker, j) for j in tf_jobs]
        fut_hm = [ex.submit(_fit_eval_httpmulti_worker, j) for j in hm_jobs]

        # Meanwhile in main process: fast evaluations (SecVec Native, TextCNN, Coraza PL1)!
        for ds in ("FPAD", "FPAD-OOD", "CVE"):
            b = bundles[ds]
            n = b["n"]
            src = "FPAD" if ds == "FPAD-OOD" else ds
            p_sv = run_secvec_native_http(b["orig_raws"] + b["nomal_raws"] + [b["neut_raw"]])
            p1[ds]["SecVec_Native"] = summarize_causal(p_sv[:n], p_sv[n : 2 * n], bool(p_sv[2 * n]))

            net, w2i, _, args_d, _ = load_fast_textcnn(os.path.join(ROOT, "artifacts", "ws_models", f"textcnn-{src}-clean.pth"))
            net.eval()
            ml = int(args_d.get("max_len", 700))
            tok = initialize_tokenizer("fpad" if ds == "FPAD-OOD" else ds.lower(), "char")
            def pred_tc(tuples):
                arr = [tokens_to_padded_indices(tok(RequestInfo(method=m, url=u, body=bd, headers=hd, label=1))[0], w2i, ml) for m, u, bd, hd in tuples]
                with torch.no_grad():
                    return (net(torch.tensor(arr, dtype=torch.long)).argmax(dim=1).numpy() > 0).astype(np.int32)
            p1[ds]["TextCNN_WebSpotter"] = summarize_causal(pred_tc(b["orig_tuples"]), pred_tc(b["nomal_tuples"]), bool(pred_tc([b["neut_tuple"]])[0] > 0))

            p_cor = run_coraza_pl1_raw(b["orig_raws"] + b["nomal_raws"] + [b["neut_raw"]])
            p1[ds]["Coraza_CRS4_PL1"] = summarize_causal(p_cor[:n], p_cor[n : 2 * n], bool(p_cor[2 * n]))

        for f in fut_pl:
            nm, r = f.result()
            if nm in ("PVec_64d", "PVec4x_256d"):
                p4["matryoshka_ablation"][nm] = r
            else:
                p4["payload_ablation"][nm] = r
        p4["matryoshka_ablation"]["PVec2x_128d"] = p4["payload_ablation"]["Full_128d"]

        for f in fut_tf:
            _, res = f.result()
            for tgt, sm in res.items():
                p1[tgt]["TFIDF_LR"] = sm

        for f in fut_hm:
            _, vname, res = f.result()
            for tgt, sm in res.items():
                p4["httpmulti_ablation"][tgt][vname] = sm
                if vname == "Full_248d_Global+Local":
                    p1[tgt]["SecVec_HTTPMulti_248d"] = sm

    print(f"\n  [Completed Part 1 & Part 4 in {time.time()-t0:.1f}s]")
    for ds in ("FPAD", "FPAD-OOD", "CVE"):
        print(f"  --- Part 1 [{ds}] ---")
        for mn in ("Coraza_CRS4_PL1", "TFIDF_LR", "TextCNN_WebSpotter", "SecVec_HTTPMulti_248d", "SecVec_Native"):
            r = p1[ds][mn]
            print(f"    {mn:22s}: RawRec={r['raw_rec']:.3f} | NoPayPersist={r['nomal_persist']:.3f} | NeutAtk={str(r['neutral_alert']):5s} | C-Rec(pay/strict)={r['c_rec_payload']:.3f}/{r['c_rec_strict']:.3f}")

    print("  --- Part 4a [Payload Ablation] ---")
    for nm, r in p4["payload_ablation"].items():
        print(f"    {nm:22s} ({r['dim']:3d}d): DelFlip={r['del_flip']:.3f} InsKeep={r['ins_keep']:.3f} C-Rec={r['c_rec']:.3f} BlankFPR={r['blank_fpr']*100:4.1f}% NeedleRec={r['needle_rec']:.3f}")
    print("  --- Part 4b [Matryoshka] ---")
    for nm in ("PVec_64d", "PVec2x_128d", "PVec4x_256d"):
        r = p4["matryoshka_ablation"][nm]
        print(f"    {nm:22s} ({r['dim']:3d}d): DelFlip={r['del_flip']:.3f} InsKeep={r['ins_keep']:.3f} C-Rec={r['c_rec']:.3f} BlankFPR={r['blank_fpr']*100:4.1f}% NeedleRec={r['needle_rec']:.3f}")
    print("  --- Part 4c [HTTPMulti Ablation] ---")
    for ds in ("FPAD", "FPAD-OOD", "CVE"):
        for vn in ("Full_248d_Global+Local", "Global_Only_128d", "Local_Only_120d"):
            r = p4["httpmulti_ablation"][ds][vn]
            print(f"    {ds:8s} {vn:22s}: RawRec={r['raw_rec']:.3f} NoPayPersist={r['nomal_persist']:.3f} NeutAtk={str(r['neutral_alert']):5s} C-Rec(pay/strict)={r['c_rec_payload']:.3f}/{r['c_rec_strict']:.3f}")
    return p1, p4


def _poison_hm_worker(args):
    r, seed, eval_data = args
    os.environ["OMP_NUM_THREADS"] = "1"
    hm_dir = os.path.join(ROOT, "artifacts", "secvec", "httpmulti")
    m_tr = json.load(open(os.path.join(hm_dir, "FPAD_train_scratch_httpmulti_meta.json")))
    X_t = np.fromfile(os.path.join(hm_dir, "FPAD_train_scratch_httpmulti.f32"), dtype=np.float32).reshape(m_tr["count"], m_tr["dim"])
    y_t = np.array(m_tr["labels"], dtype=np.int32)
    n_cls = int(y_t.max()) + 1
    yp = flip_multiclass_labels(y_t, r, n_cls, seed)
    clf = HistGradientBoostingClassifier(max_iter=200, max_depth=8, l2_regularization=1.0, learning_rate=0.06, random_state=seed)
    clf.fit(X_t, yp)
    res = {}
    for ds, (Xo, Xnm, Xnt) in eval_data.items():
        po = (clf.predict(Xo) > 0).astype(np.int32)
        pnm = (clf.predict(Xnm) > 0).astype(np.int32)
        pnt = bool(clf.predict(Xnt)[0] > 0)
        res[ds] = summarize_causal(po, pnm, pnt)
    return r, seed, res


def _poison_tcnn_worker(args):
    r, eval_tuples = args
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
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
        train_torch_seq_model(net, id_tr, yp.tolist(), epochs=4, lr=2e-3, batch_size=128, seed=42, tag=f"TextCNN-FPAD-p{r}")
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


def run_part2_poisoning(bundles):
    t0 = time.time()
    print("\n================ PART 2: Section V-A Poisoning 0%..20% Causal Audit (Wild-GitHub, FPAD & FPAD-OOD) ================")
    ratios = [0.0, 0.01, 0.05, 0.10, 0.20]
    out = {
        "Wild_GitHub": {"SecVec_128d": {}, "TFIDF_LR": {}, "TextCNN": {}},
        "TFIDF_LR": {"FPAD": {}, "FPAD-OOD": {}},
        "TextCNN": {"FPAD": {}, "FPAD-OOD": {}},
        "SecVec_HTTPMulti": {"FPAD": {}, "FPAD-OOD": {}},
    }

    # 0. Wild-GitHub 0%..20% Poisoning Causal Audit (Blank/Neutral FPR + DelFlip + C-Rec)
    print("  --- Wild-GitHub Poisoning Causal Audit ---")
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

    # Build deleted & blank strings for Wild-GitHub TF-IDF+LR & TextCNN (using exact SecVec byte spans for symmetric delBuf!)
    ho_decs = json.load(open(os.path.join(FEAT_DIR, "wild_holdout_decisions.json")))["decisions"]
    w_orig_str, w_del_str, w_blk_str = [], [], []
    for idx in valid_atk:
        raw_b = ho_texts[idx].encode("utf-8", errors="replace")
        d = ho_decs[idx]
        lo, hi = int(d["byte_start"]), int(d["byte_end"])
        if 0 <= lo < hi <= len(raw_b):
            del_b = raw_b[:lo] + b" " * (hi - lo) + raw_b[hi:]
        else:
            del_b = raw_b
        w_orig_str.append(ho_texts[idx][:4096])
        w_del_str.append(del_b.decode("utf-8", errors="replace")[:4096])
        w_blk_str.append((" " * min(len(raw_b), 700)))

    vec_w = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=30000, sublinear_tf=True, dtype=np.float32)
    X_wtf_tr = vec_w.fit_transform([t[:4096] for t in tr_texts])
    X_wtf_ho = vec_w.transform([t[:4096] for t in ho_texts])
    X_wtf_o = vec_w.transform(w_orig_str)
    X_wtf_d = vec_w.transform(w_del_str)
    X_wtf_b = vec_w.transform(w_blk_str)
    X_wtf_n = vec_w.transform(["x=1"])

    tr_seqs_w, c2i_w = encode_char_texts(tr_texts, max_len=700)

    def flip_bin(y, ratio, seed):
        y_out = np.array(y, dtype=np.int32).copy()
        if ratio <= 0:
            return y_out
        idx = np.random.RandomState(seed).choice(len(y_out), size=int(round(len(y_out) * ratio)), replace=False)
        y_out[idx] = 1 - y_out[idx]
        return y_out

    for r in ratios:
        sv_cr, sv_bf, sv_f1 = [], [], []
        tf_cr, tf_bf, tf_f1 = [], [], []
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

        # TextCNN on Wild-GitHub
        if r == 0.0:
            ck0 = torch.load(os.path.join(MODEL_DIR, "textcnn_wild_mc.pth"), map_location="cpu")
            net_w = FastTextCNN(**ck0["model_args"]); net_w.load_state_dict(ck0["model"])
            vocab_w = ck0["c2i"]
        else:
            yp_c = flip_bin(y_w_tr, r, 42)
            net_w = FastTextCNN(vocab_size=len(c2i_w), emb_dim=128, num_filters=64, hidden_dim=128, dropout=0.1, n_class=2)
            train_torch_seq_model(net_w, tr_seqs_w, yp_c.tolist(), epochs=5, lr=2.5e-3, batch_size=128, seed=42, tag=f"TC-Wild-p{r}")
            vocab_w = c2i_w
        so, _ = encode_char_texts(w_orig_str, max_len=700, c2i=vocab_w)
        sd, _ = encode_char_texts(w_del_str, max_len=700, c2i=vocab_w)
        sb, _ = encode_char_texts(w_blk_str, max_len=700, c2i=vocab_w)
        po3 = (predict_torch_seq_model(net_w, so)[0] > 0).astype(np.int32)
        pd3 = (predict_torch_seq_model(net_w, sd)[0] > 0).astype(np.int32)
        pb3 = (predict_torch_seq_model(net_w, sb)[0] > 0).astype(np.int32)
        sh_ho, _ = encode_char_texts(ho_texts, max_len=700, c2i=vocab_w)
        f1_3 = bin_metrics(y_w_ho, (predict_torch_seq_model(net_w, sh_ho)[0] > 0).astype(np.int32))["f1"]
        out["Wild_GitHub"]["TextCNN"][str(r)] = {
            "raw_f1": float(f1_3), "blank_fpr": float(np.mean(pb3 == 1)),
            "c_rec": float(np.mean((po3 == 1) & (pd3 == 0) & (pb3 == 0))),
        }
        print(f"    [Wild r={r:4.2f}] SecVec: F1={out['Wild_GitHub']['SecVec_128d'][str(r)]['raw_f1']:.3f} BlkFPR={out['Wild_GitHub']['SecVec_128d'][str(r)]['blank_fpr']*100:4.1f}% C-Rec={out['Wild_GitHub']['SecVec_128d'][str(r)]['c_rec']:.3f} "
              f"| TFIDF: F1={out['Wild_GitHub']['TFIDF_LR'][str(r)]['raw_f1']:.3f} BlkFPR={out['Wild_GitHub']['TFIDF_LR'][str(r)]['blank_fpr']*100:4.1f}% C-Rec={out['Wild_GitHub']['TFIDF_LR'][str(r)]['c_rec']:.3f} "
              f"| TextCNN: F1={out['Wild_GitHub']['TextCNN'][str(r)]['raw_f1']:.3f} BlkFPR={out['Wild_GitHub']['TextCNN'][str(r)]['blank_fpr']*100:4.1f}% C-Rec={out['Wild_GitHub']['TextCNN'][str(r)]['c_rec']:.3f}")

    # 1. TF-IDF + LR (3 seeds, vectorized once -> fast!)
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
    print(f"  [TF-IDF+LR poisoning done in {time.time()-t0:.1f}s]")

    # 2. SecVec HTTPMulti (seed 42 across all 5 ratios in parallel) + TextCNN (seed 42 across all 5 ratios in parallel)
    hm_ev = {ds: (bundles[ds]["X_orig"], bundles[ds]["X_nomal"], bundles[ds]["X_neut"]) for ds in ("FPAD", "FPAD-OOD")}
    tc_ev = {ds: (bundles[ds]["orig_tuples"], bundles[ds]["nomal_tuples"], bundles[ds]["neut_tuple"]) for ds in ("FPAD", "FPAD-OOD")}

    with ProcessPoolExecutor(max_workers=4) as ex:
        fut_hm = [ex.submit(_poison_hm_worker, (r, 42, hm_ev)) for r in ratios]
        fut_tc = [ex.submit(_poison_tcnn_worker, (r, tc_ev)) for r in ratios]
        for f in fut_hm:
            r, _, res = f.result()
            for ds in ("FPAD", "FPAD-OOD"):
                sm = res[ds]
                out["SecVec_HTTPMulti"][ds][str(r)] = {"c_rec_payload": sm["c_rec_payload"], "c_rec_strict": sm["c_rec_strict"], "nomal_persist": sm["nomal_persist"], "neutral_alert_rate": 1.0 if sm["neutral_alert"] else 0.0}
        for f in fut_tc:
            r, res = f.result()
            for ds in ("FPAD", "FPAD-OOD"):
                sm = res[ds]
                out["TextCNN"][ds][str(r)] = {"c_rec_payload": sm["c_rec_payload"], "c_rec_strict": sm["c_rec_strict"], "nomal_persist": sm["nomal_persist"], "neutral_alert_rate": 1.0 if sm["neutral_alert"] else 0.0}

    for r in ratios:
        rs = str(r)
        print(f"  [Poison r={r:4.2f}] FPAD C-Rec(pay/strict): SecVec={out['SecVec_HTTPMulti']['FPAD'][rs]['c_rec_payload']:.3f}/{out['SecVec_HTTPMulti']['FPAD'][rs]['c_rec_strict']:.3f} "
              f"| TFIDF={out['TFIDF_LR']['FPAD'][rs]['c_rec_payload']:.3f}/{out['TFIDF_LR']['FPAD'][rs]['c_rec_strict']:.3f} "
              f"| TextCNN={out['TextCNN']['FPAD'][rs]['c_rec_payload']:.3f}/{out['TextCNN']['FPAD'][rs]['c_rec_strict']:.3f}")
        print(f"                 OOD  C-Rec(pay/strict): SecVec={out['SecVec_HTTPMulti']['FPAD-OOD'][rs]['c_rec_payload']:.3f}/{out['SecVec_HTTPMulti']['FPAD-OOD'][rs]['c_rec_strict']:.3f} "
              f"| TFIDF={out['TFIDF_LR']['FPAD-OOD'][rs]['c_rec_payload']:.3f}/{out['TFIDF_LR']['FPAD-OOD'][rs]['c_rec_strict']:.3f} "
              f"| TextCNN={out['TextCNN']['FPAD-OOD'][rs]['c_rec_payload']:.3f}/{out['TextCNN']['FPAD-OOD'][rs]['c_rec_strict']:.3f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["fast", "poison", "all"], default="all")
    args = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(1)

    full = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {}
    bundles = build_http_eval_bundles()
    print(f"[Prep] Built HTTP eval bundles in {time.time()-t0:.1f}s")

    if args.part in ("fast", "all"):
        full["part3_evasion_benign_wrappers"] = run_part3_evasion_benign_wrappers()
        with open(OUT_JSON, "w") as f: json.dump(full, f, indent=2)
        p1, p4 = run_part1_and_part4(bundles)
        full["part1_http_causal_detection"] = p1
        full["part4_ablation_causal"] = p4
        with open(OUT_JSON, "w") as f: json.dump(full, f, indent=2)

    if args.part in ("poison", "all"):
        full["part2_poisoning_causal"] = run_part2_poisoning(bundles)
        with open(OUT_JSON, "w") as f: json.dump(full, f, indent=2)

    full["wall_sec"] = time.time() - t0
    with open(OUT_JSON, "w") as f:
        json.dump(full, f, indent=2)
    print(f"\n[DONE --part {args.part}] Saved to {OUT_JSON} in {full['wall_sec']:.1f}s")


if __name__ == "__main__":
    main()
