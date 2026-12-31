#!/usr/bin/env python3
"""
Strict Module Ablation Study for Section VI (Table VI & Fig. 5) using ONLY
standard detection metrics (F1 and FPR) across three balanced core benchmarks:
  1. Wild-GitHub (3,554 holdout: 1,709 attacks incl. 54 KB needles + 1,845 hard-negative benign)
  2. WCP Multi-Site (4,000 paired in-place requests across 268 unseen websites)
  3. Evasion Suite (8,000 paired requests: 4,000 obfuscated attacks + 4,000 wrapped benign)

Evaluates two strictly separated ablation panels:
  - Panel (A) Native Runtime Pipeline Modules (0% target training):
      * Full SecVec (Native)
      * w/o Zero-Truncation Segmentation (700B prefix cap)
      * w/o Multi-Field HTTP Parsing (flat single-stream payload scan)
      * w/o Per-Field Value Screening & Contextual Exoneration
      * w/o Bounded Recursive Decoding (MaxDecodeBytes=1; raw-byte scan active)
  - Panel (B) White-Box Feature Representation (retrained from scratch, 3-seed means):
      * Full White-Box SecVec (128d PVec2x / 248d HTTPMulti)
      * w/o Local Field Context (128d Global Request Vector Only)
      * w/o White-Box Features (12d Opaque N-gram Sketch Only)

Saves verified JSON results to mSecVec/results/strict_ablation.json.
"""
import base64
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
from concurrent.futures import ProcessPoolExecutor

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

sys.stdout.reconfigure(line_buffering=True)

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = "/root/.zrk/r26secvec"
MSEC = os.path.join(ROOT, "mSecVec")
EVAL_DIR = os.path.join(ROOT, "secvec_eval")
FRAMED = os.path.join(EVAL_DIR, "datasets", "framed")
FEAT_DIR = os.path.join(EVAL_DIR, "results", "features")
OUT_JSON = os.path.join(MSEC, "results", "strict_ablation.json")
GO_SRC = os.path.join(MSEC, "scripts", "ablation_engine")
GO_BIN = "/tmp/msecvec_ablation_engine"
SEEDS = [42, 123, 888]

sys.path.insert(0, os.path.join(MSEC, "scripts"))

from exp1_offline_detection import bin_metrics, read_framed_texts, read_meta
from exp_causal_grounded_audit import embed_secvec_httpmulti, ghostbits_cjk
from run_base_detection_fill import build_wcp_site_disjoint


def build_evasion_suite_8k():
    """Reproduce the exact 8,000 paired Evasion Suite requests (4,000 attacks + 4,000 wrapped benign)."""
    wcp20_txts, wcp20_y = read_framed_texts(os.path.join(FRAMED, "wcp_bench_20k.bin"))
    rng = random.Random(42)
    ben_pool = []
    for txt, y in zip(wcp20_txts, wcp20_y):
        if y != 0:
            continue
        first = txt.split("\r\n", 1)[0]
        parts = first.split(" ")
        if len(parts) >= 2 and "?" in parts[1]:
            for kv in parts[1].split("?", 1)[1].split("&"):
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

    ben_raws = []
    for p in ben_vals:
        q1 = urllib.parse.quote(p, safe="")
        ben_raws.append(make_req("GET", f"/api?p={q1}", "", ""))
        q2 = urllib.parse.quote(q1, safe="")
        ben_raws.append(make_req("GET", f"/api?p={q2}", "", ""))
        q3 = urllib.parse.quote(q2, safe="")
        ben_raws.append(make_req("GET", f"/api?p={q3}", "", ""))
        b64 = base64.b64encode(p.encode("utf-8", errors="replace")).decode("ascii")
        ben_raws.append(make_req("POST", "/api/submit", "application/json", json.dumps({"payload": b64, "meta": "user_input"})))
        j_uni = "".join(
            f"\\u{ord(c):04x}" if ord(c) < 128 and not c.isalnum() else c.replace("\\", "\\\\").replace('"', '\\"')
            for c in p
        )
        ben_raws.append(make_req("POST", "/api/submit", "application/json", '{"q":"' + j_uni + '"}'))
        ben_raws.append(make_req("GET", f"/api?p={q1}", "", ""))
        gb = ghostbits_cjk(p[:180])
        ben_raws.append(make_req("POST", "/api/query", "application/json; charset=utf-8", json.dumps({"q": gb}, ensure_ascii=False)))
        mid = max(1, len(p) // 2)
        c1, c2 = p[:mid].replace("]]>", ""), p[mid:].replace("]]>", "")
        soap = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<soapenv:Envelope xmlns:soapenv="http://schemas.xmlsoap.org/soap/envelope/">'
            f'<soapenv:Body><ns:Req><ns:val><![CDATA[{c1}]]><![CDATA[{c2}]]></ns:val></ns:Req></soapenv:Body></soapenv:Envelope>'
        )
        ben_raws.append(make_req("POST", "/ws/Service", "application/soap+xml", soap))

    ev_atk_raws, _ = read_framed_texts(os.path.join(FRAMED, "wcp_evasion_suite.bin"))
    raws = ev_atk_raws + ben_raws
    ys = np.array([1] * len(ev_atk_raws) + [0] * len(ben_raws), dtype=np.int32)
    return raws, ys


def _fit_http_variant(args):
    nm, cols, X_tr, y_tr, X_wcp, y_wcp, X_ev, y_ev = args
    os.environ["OMP_NUM_THREADS"] = "1"
    w_f1, w_fpr, w_rec = [], [], []
    e_f1, e_fpr, e_rec = [], [], []
    for s in SEEDS:
        clf = HistGradientBoostingClassifier(
            max_iter=200, max_depth=8, l2_regularization=1.0, learning_rate=0.06, random_state=s
        )
        clf.fit(X_tr[:, cols], y_tr)
        mw = bin_metrics(y_wcp, clf.predict(X_wcp[:, cols]))
        me = bin_metrics(y_ev, clf.predict(X_ev[:, cols]))
        w_f1.append(mw["f1"]); w_fpr.append(mw["fpr"]); w_rec.append(mw["recall"])
        e_f1.append(me["f1"]); e_fpr.append(me["fpr"]); e_rec.append(me["recall"])
    return nm, {
        "dim": len(cols),
        "wcp": {"f1": float(np.mean(w_f1)), "fpr": float(np.mean(w_fpr)), "recall": float(np.mean(w_rec))},
        "evasion": {"f1": float(np.mean(e_f1)), "fpr": float(np.mean(e_fpr)), "recall": float(np.mean(e_rec))},
    }


def _fit_wild_variant(args):
    nm, cols, X_tr, y_tr, X_ho, y_ho = args
    os.environ["OMP_NUM_THREADS"] = "1"
    f1s, fprs, recs = [], [], []
    for s in SEEDS:
        clf = HistGradientBoostingClassifier(
            max_iter=250, max_depth=8, l2_regularization=1.0, learning_rate=0.06, random_state=s
        )
        clf.fit(X_tr[:, cols], y_tr)
        m = bin_metrics(y_ho, clf.predict(X_ho[:, cols]))
        f1s.append(m["f1"]); fprs.append(m["fpr"]); recs.append(m["recall"])
    return nm, {
        "dim": len(cols),
        "f1": float(np.mean(f1s)),
        "fpr": float(np.mean(fprs)),
        "recall": float(np.mean(recs)),
    }


def main():
    t0 = time.time()
    print("=== Strict Core-Module Ablation Study (F1 & FPR across Wild-GitHub, WCP Multi-Site, Evasion Suite) ===")

    # Ensure go.mod/go.sum exist in scripts/ablation_engine and compile binary
    for fn in ("go.mod", "go.sum"):
        dst = os.path.join(GO_SRC, fn)
        if not os.path.exists(dst):
            shutil.copyfile(os.path.join(MSEC, "scripts", "faithfulness_audit", fn), dst)
    env = os.environ.copy()
    env["PATH"] = "/usr/local/go/bin:" + env.get("PATH", "")
    subprocess.run(["go", "build", "-tags", "minirehs_regions", "-o", GO_BIN, "main.go"], cwd=GO_SRC, env=env, check=True)

    wh_raws, wh_y = read_framed_texts(os.path.join(FRAMED, "wild_holdout.bin"))
    wcp_tr_raws, wcp_tr_y, wcp_te_raws, wcp_te_y, tr_sites, te_sites = build_wcp_site_disjoint()
    ev_raws, ev_y = build_evasion_suite_8k()

    # Panel (A): Native Runtime Pipeline Module Ablations
    native_out = {}
    with tempfile.TemporaryDirectory() as td:
        for ds_key, kind, raws, ys in [
            ("wild_github", "payload", wh_raws, wh_y),
            ("wcp_multisite", "http", wcp_te_raws, wcp_te_y),
            ("evasion_suite", "http", ev_raws, ev_y),
        ]:
            pin = os.path.join(td, f"{ds_key}.jsonl")
            pout = os.path.join(td, f"{ds_key}_out.json")
            with open(pin, "w") as f:
                for r, y in zip(raws, ys):
                    f.write(json.dumps({"y": int(y), "raw": r}) + "\n")
            subprocess.run([GO_BIN, "-in", pin, "-out", pout, "-kind", kind, "-workers", "4"], check=True)
            native_out[ds_key] = json.load(open(pout))

    print("\n--- Panel (A): Native Runtime Pipeline Modules (0% target training) ---")
    for ds_key in ("wild_github", "wcp_multisite", "evasion_suite"):
        print(f"  [{ds_key}]")
        for mkey, mv in native_out[ds_key].items():
            print(f"    {mkey:24s}: F1={mv['f1']:.4f}  FPR={mv['fpr']*100:5.2f}%  Rec={mv['recall']:.4f}")

    # Panel (B): White-Box Feature Representation Ablations (3-seed scratch)
    print("\n--- Panel (B): White-Box Feature Representation (3-seed scratch) ---")
    tr_meta = read_meta("wild_train")
    ho_meta = read_meta("wild_holdout")
    y_wtr = np.array([r["y"] for r in tr_meta], dtype=np.int32)
    y_who = np.array([r["y"] for r in ho_meta], dtype=np.int32)
    X_wtr = np.fromfile(os.path.join(FEAT_DIR, "wild_train_pvec4x.f32"), dtype=np.float32).reshape(-1, 256)
    X_who = np.fromfile(os.path.join(FEAT_DIR, "wild_holdout_pvec4x.f32"), dtype=np.float32).reshape(-1, 256)

    X_http_all = embed_secvec_httpmulti(wcp_tr_raws + wcp_te_raws + ev_raws)
    X_htr = X_http_all[: len(wcp_tr_raws)]
    X_hwcp = X_http_all[len(wcp_tr_raws) : len(wcp_tr_raws) + len(wcp_te_raws)]
    X_hev = X_http_all[len(wcp_tr_raws) + len(wcp_te_raws) :]

    wild_jobs = [
        ("full_whitebox", list(range(128)), X_wtr, y_wtr, X_who, y_who),
        ("compact_64d", list(range(64)), X_wtr, y_wtr, X_who, y_who),
        ("wo_whitebox_sketch", list(range(48, 60)), X_wtr, y_wtr, X_who, y_who),
    ]
    http_jobs = [
        ("full_whitebox", list(range(248)), X_htr, wcp_tr_y, X_hwcp, wcp_te_y, X_hev, ev_y),
        ("wo_local_context", list(range(128)), X_htr, wcp_tr_y, X_hwcp, wcp_te_y, X_hev, ev_y),
        ("compact_64d", list(range(64)), X_htr, wcp_tr_y, X_hwcp, wcp_te_y, X_hev, ev_y),
        ("wo_whitebox_sketch", list(range(48, 60)), X_htr, wcp_tr_y, X_hwcp, wcp_te_y, X_hev, ev_y),
    ]

    rep_wild, rep_http = {}, {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for nm, r in ex.map(_fit_wild_variant, wild_jobs):
            rep_wild[nm] = r
        for nm, r in ex.map(_fit_http_variant, http_jobs):
            rep_http[nm] = r

    for nm in ("full_whitebox", "wo_local_context", "compact_64d", "wo_whitebox_sketch"):
        w_s = f"F1={rep_wild[nm]['f1']:.4f} FPR={rep_wild[nm]['fpr']*100:5.2f}%" if nm in rep_wild else "   --            "
        c_s = f"F1={rep_http[nm]['wcp']['f1']:.4f} FPR={rep_http[nm]['wcp']['fpr']*100:5.2f}%"
        e_s = f"F1={rep_http[nm]['evasion']['f1']:.4f} FPR={rep_http[nm]['evasion']['fpr']*100:5.2f}%"
        print(f"  {nm:22s} | Wild: {w_s} | WCP: {c_s} | Evasion: {e_s}")

    out = {
        "meta": {
            "datasets": {
                "wild_github": {"n": len(wh_raws), "atk": int(wh_y.sum()), "ben": int((wh_y == 0).sum())},
                "wcp_multisite": {"train": len(wcp_tr_raws), "test": len(wcp_te_raws), "train_sites": tr_sites, "test_sites": te_sites},
                "evasion_suite": {"n": len(ev_raws), "atk": int(ev_y.sum()), "ben": int((ev_y == 0).sum())},
            },
            "seeds": SEEDS,
            "wall_sec": time.time() - t0,
        },
        "panel_a_native_pipeline": native_out,
        "panel_b_representation": {
            "wild_github": rep_wild,
            "http_wcp_evasion": rep_http,
        },
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Saved strict ablation results to {OUT_JSON} in {out['meta']['wall_sec']:.1f}s")


if __name__ == "__main__":
    main()
