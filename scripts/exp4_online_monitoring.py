#!/usr/bin/env python3
"""
Exp 4 (§5.4): Online Real-Time Monitoring, Pure-CPU Overhead, Multi-Core Scaling &
Large-Scale WCP Shadow Deployment (173,924 requests, SWIDE-style alert-fatigue triage).
"""
import collections
import json
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import struct
import subprocess
import sys
import time

sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = "/root/.zrk/r26secvec"
EVAL_DIR = os.path.join(ROOT, "secvec_eval")
FRAMED = os.path.join(EVAL_DIR, "datasets", "framed")
TOOLS = os.path.join(EVAL_DIR, "tools")
FEAT_DIR = os.path.join(EVAL_DIR, "results", "features")
OUT_DIR = os.path.join(ROOT, "mSecVec", "results")
os.makedirs(OUT_DIR, exist_ok=True)
FRAME_HDR = struct.Struct(">IBI")


def run_go_bench(bin_exe, args, stdin_path):
    with open(stdin_path, "rb") as fin:
        proc = subprocess.run([bin_exe] + args, stdin=fin, capture_output=True, text=True, check=True)
    return [json.loads(l) for l in proc.stdout.strip().splitlines() if l.strip()]


def load_frames_sample(bin_path, max_n=500, max_chars=2048):
    texts, lens = [], []
    with open(bin_path, "rb") as f:
        while len(texts) < max_n:
            hdr = f.read(9)
            if not hdr:
                break
            _, _, n = FRAME_HDR.unpack(hdr)
            raw = f.read(n)
            texts.append(raw[:max_chars].decode("utf-8", errors="replace"))
            lens.append(n)
    return texts, lens


def pcts_us(ns_list):
    arr = np.sort(np.array(ns_list, dtype=np.float64)) / 1000.0
    return {
        "mean_us": float(np.mean(arr)),
        "p50_us": float(np.percentile(arr, 50)),
        "p95_us": float(np.percentile(arr, 95)),
        "p99_us": float(np.percentile(arr, 99)),
        "qps": float(1e6 / max(1e-6, np.mean(arr))),
    }


def analyze_wcp_shadow():
    print("\n--- WCP Production Shadow Deployment (173,924 requests) & 20k Panel vs Coraza ---")
    meta_large = json.load(open(os.path.join(FRAMED, "wcp_prod_large_meta.json")))["records"]
    decs_large = json.load(open(os.path.join(FEAT_DIR, "wcp_prod_large_decisions.json")))["decisions"]

    by_fam = collections.defaultdict(lambda: collections.Counter())
    totals = collections.Counter()
    tp = fp = fn = tn = wb_tp = wb_fp = rev_b = rev_m = inc_tot = 0
    for r, d in zip(meta_large, decs_large):
        fam = "benign" if r["y"] == 0 else r.get("family", "malicious")
        act = d["shadow_action"]
        by_fam[fam][act] += 1
        by_fam[fam]["total"] += 1
        if d["alert"]:
            by_fam[fam]["alert"] += 1
        if d["would_block"]:
            by_fam[fam]["would_block"] += 1
        if d["incomplete"]:
            inc_tot += 1
        if r["y"] == 1:
            if d["alert"]:
                tp += 1
            else:
                fn += 1
            if d["would_block"]:
                wb_tp += 1
            if act == "REVIEW":
                rev_m += 1
        else:
            if d["alert"]:
                fp += 1
            else:
                tn += 1
            if d["would_block"]:
                wb_fp += 1
            if act == "REVIEW":
                rev_b += 1

    pre = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * pre * rec / max(1e-9, pre + rec)
    fpr = fp / max(1, fp + tn)
    wb_fpr = wb_fp / max(1, fp + tn)

    # Also compute WCP 20k balanced panel accuracy: SecVec vs Coraza PL1/PL2/PL3
    meta_20k = json.load(open(os.path.join(FRAMED, "wcp_bench_20k_meta.json")))["records"]
    y_20k = np.array([r["y"] for r in meta_20k], dtype=np.int32)
    sv_20k_decs = json.load(open(os.path.join(FEAT_DIR, "wcp_bench_20k_heur_decisions.json")))["decisions"]
    sv_20k_p = np.array([1 if d["alert"] else 0 for d in sv_20k_decs], dtype=np.int32)

    def m_bin(yt, yp):
        t_p = int(np.sum((yt == 1) & (yp == 1)))
        f_p = int(np.sum((yt == 0) & (yp == 1)))
        f_n = int(np.sum((yt == 1) & (yp == 0)))
        t_n = int(np.sum((yt == 0) & (yp == 0)))
        p = t_p / max(1, t_p + f_p); r = t_p / max(1, t_p + f_n)
        return {"tp": t_p, "fp": f_p, "fn": f_n, "tn": t_n, "precision": p, "recall": r, "f1": 2*p*r/max(1e-9, p+r), "fpr": f_p / max(1, f_p + t_n)}

    wcp_20k_cmp = {"SecVec_Released": m_bin(y_20k, sv_20k_p)}
    for pl in (1, 2, 3):
        p = np.array([1 if (json.loads(l).get("alert") or json.loads(l).get("interrupted")) else 0
                      for l in open(os.path.join(FEAT_DIR, f"coraza_wcp_bench_20k_pl{pl}_rows.jsonl")) if l.strip()], dtype=np.int32)
        wcp_20k_cmp[f"Coraza_CRS4_PL{pl}"] = m_bin(y_20k, p)

    print(f"  [WCP 173,924 Shadow] Alert F1={f1:.4f} Rec={rec:.4f} FPR={fpr:.5f} ({fp}/{fp+tn}) | WOULD_BLOCK FP={wb_fp} (FPR={wb_fpr:.6f}) | Review={rev_b+rev_m}")
    for k, v in wcp_20k_cmp.items():
        print(f"  [WCP 20k {k:16s}] P={v['precision']:.4f} R={v['recall']:.4f} F1={v['f1']:.4f} FPR={v['fpr']:.5f} (FP={v['fp']})")

    return {
        "wcp_173k_summary": {
            "total": len(meta_large), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": pre, "recall": rec, "f1": f1, "fpr": fpr,
            "would_block_tp": wb_tp, "would_block_fp": wb_fp, "would_block_fpr": wb_fpr,
            "review_benign": rev_b, "review_malicious": rev_m, "incomplete_total": inc_tot,
        },
        "wcp_173k_by_family": {k: dict(v) for k, v in sorted(by_fam.items())},
        "wcp_20k_comparison": wcp_20k_cmp,
    }


def main():
    t0 = time.time()
    wcp_20k = os.path.join(FRAMED, "wcp_bench_20k.bin")
    wild_ho = os.path.join(FRAMED, "wild_holdout.bin")
    res = {
        "secvec_http_single": {},
        "secvec_http_scaling": {},
        "secvec_payload_single": {},
        "coraza_b12_single": {},
        "cgo_vs_pure_parity": {},
        "python_ml_dl_single_thread": {},
        "wcp_shadow": {},
    }

    print("================ EXP 4: Online Real-Time CPU Latency, Scaling, Zero-Alloc & WCP Shadow ================")
    for backend in ("cgo", "pure"):
        exe = os.path.join(TOOLS, f"secvec-http-bench-{backend}")
        for mode_tag, extra in [("detect", []), ("shadow", ["-shadow"])]:
            runs = run_go_bench(exe, ["-format", "framed", "-wire-framing", "-runs", "3"] + extra, wcp_20k)
            med = sorted(runs, key=lambda r: r.get("requests_per_second", 0))[len(runs) // 2]
            res["secvec_http_single"][f"{backend}_{mode_tag}"] = med
            print(f"  [SecVec-HTTP {backend:4s} {mode_tag:6s}] QPS={med['requests_per_second']:8.0f} Mbps={med['input_Mbit_per_second']:6.1f} "
                  f"P50={med['p50_ns']/1000:.1f}us P95={med['p95_ns']/1000:.1f}us P99={med['p99_ns']/1000:.1f}us allocs={med['go_allocs_per_request']:.4f}")

    for backend in ("cgo", "pure"):
        exe = os.path.join(TOOLS, f"secvec-scale-bench-{backend}")
        res["secvec_http_scaling"][backend] = {}
        for w in (1, 2, 4, 6):
            r_http = run_go_bench(exe, ["-mode", "http", "-wire-framing", "-capture-complete", "-workers", str(w), "-runs", "3"], wcp_20k)[0]
            res["secvec_http_scaling"][backend][f"http_w{w}"] = r_http
            print(f"  [Scale {backend:4s} HTTP w={w}] QPS={r_http.get('requests_per_second', r_http.get('complete_requests_per_second', 0)):8.0f} "
                  f"Mbps={r_http.get('input_Mbit_per_second', r_http.get('complete_input_Mbit_per_second', 0)):6.1f}")
        if backend == "cgo":
            for w in (1, 2, 4, 6):
                r_pl = run_go_bench(exe, ["-mode", "payload", "-workers", str(w), "-runs", "3"], wild_ho)[0]
                res["secvec_http_scaling"][backend][f"payload_w{w}"] = r_pl

    for backend in ("cgo", "pure"):
        exe = os.path.join(TOOLS, f"secvec-payload-bench-{backend}")
        for dim in (64, 128):
            runs = run_go_bench(exe, ["-dim", str(dim), "-runs", "3"], wild_ho)
            med = sorted(runs, key=lambda r: r.get("elapsed_ns", 0))[len(runs) // 2]
            med["qps"] = med["records"] / (med["elapsed_ns"] / 1e9)
            med["mbps"] = med["input_bytes"] * 8 / 1e6 / (med["elapsed_ns"] / 1e9)
            med["mean_us"] = med["elapsed_ns"] / med["records"] / 1000.0
            res["secvec_payload_single"][f"{backend}_{dim}d"] = med
            print(f"  [SecVec-Payload {backend:4s} {dim:3d}d] QPS={med['qps']:7.0f} Mbps={med['mbps']:6.1f} mean={med['mean_us']:.1f}us")

    for pl in (1, 2, 3):
        med = json.load(open(os.path.join(FEAT_DIR, f"coraza_wcp_bench_20k_pl{pl}_summary.json")))
        res["coraza_b12_single"][f"PL{pl}"] = med
        print(f"  [Coraza CRS4 PL{pl}] QPS={med['requests_per_second']:7.1f} Mbps={med['input_Mbit_per_second']:5.2f} "
              f"P50={med['p50_ns']/1000:.1f}us P99={med['p99_ns']/1000:.1f}us allocs={med['go_allocs_per_request']:.0f}")

    # Exact CGO vs Pure-Go Parity Check
    for name, path, args in [
        ("wcp_bench_20k_http", wcp_20k, ["-mode", "http", "-format", "framed", "-wire-framing", "-result", "-capture", "complete"]),
        ("wild_holdout_payload_128d", wild_ho, ["-mode", "payload", "-format", "framed", "-dim", "128", "-result"]),
    ]:
        with open(path, "rb") as f1:
            o_cgo = subprocess.run([os.path.join(TOOLS, "secvec-replay-cgo")] + args, stdin=f1, capture_output=True, text=True, check=True).stdout.splitlines()
        with open(path, "rb") as f2:
            o_pure = subprocess.run([os.path.join(TOOLS, "secvec-replay-pure")] + args, stdin=f2, capture_output=True, text=True, check=True).stdout.splitlines()
        matches = sum(
            1 for lc, lp in zip(o_cgo, o_pure)
            if (lambda dc, dp: dc.get("alert") == dp.get("alert") and dc.get("review") == dp.get("review") and dc.get("family") == dp.get("family"))(json.loads(lc), json.loads(lp))
        )
        res["cgo_vs_pure_parity"][name] = {"total": len(o_cgo), "exact_matches": matches, "parity_rate": matches / max(1, len(o_cgo))}
        print(f"  [Parity {name:26s}] {matches}/{len(o_cgo)} ({matches/max(1,len(o_cgo))*100:.3f}%)")

    # Single-thread Python ML/DL latency (TF-IDF+LR, TF-IDF+SVD+HGB, TextCNN-128d, TextCNN-512d, BiLSTM, WebSpotter IG50 + Nomic-137M)
    torch.set_num_threads(1)
    sample_texts, _ = load_frames_sample(wcp_20k, max_n=300, max_chars=2048)
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=30000, sublinear_tf=True).fit(sample_texts)
    X_s = vec.transform(sample_texts)
    lr = LogisticRegression(random_state=42).fit(X_s, np.arange(len(sample_texts)) % 2)
    ns = []
    for t in sample_texts[:200]:
        t1 = time.perf_counter_ns(); _ = lr.predict(vec.transform([t])); ns.append(time.perf_counter_ns() - t1)
    res["python_ml_dl_single_thread"]["TFIDF_LR"] = pcts_us(ns)

    svd = TruncatedSVD(n_components=128, random_state=42).fit(X_s)
    hgb = HistGradientBoostingClassifier(max_iter=128, max_depth=6, random_state=42).fit(svd.transform(X_s), np.arange(len(sample_texts)) % 2)
    ns = []
    for t in sample_texts[:150]:
        t1 = time.perf_counter_ns(); _ = hgb.predict(svd.transform(vec.transform([t]))); ns.append(time.perf_counter_ns() - t1)
    res["python_ml_dl_single_thread"]["TFIDF_SVD_HGB"] = pcts_us(ns)

    class _CNN(nn.Module):
        def __init__(self, ed, nf, hd):
            super().__init__()
            self.embedding = nn.Embedding(256, ed, padding_idx=0)
            self.convs = nn.ModuleList([nn.Conv1d(ed, nf, k) for k in (3, 4, 5, 6)])
            self.fc1 = nn.Linear(nf * 4, hd); self.fc2 = nn.Linear(hd, 2)
        def forward(self, x):
            e = self.embedding(x).transpose(1, 2)
            hs = [F.max_pool1d(c(e), e.size(2) - c.kernel_size[0] + 1).squeeze(2) for c in self.convs]
            return self.fc2(self.fc1(torch.cat(hs, dim=1)))

    class _BiLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.e = nn.Embedding(256, 64, padding_idx=0)
            self.l = nn.LSTM(64, 64, batch_first=True, bidirectional=True)
            self.f = nn.Linear(128, 2)
        def forward(self, x):
            h, _ = self.l(self.e(x)); return self.f(h.max(dim=1).values)

    x_700 = [torch.randint(1, 128, (1, 700)) for _ in range(40)]
    for name, mod, xs in [
        ("TextCNN_128d", _CNN(128, 64, 128), x_700[:40]),
        ("TextCNN_512d_WebSpotter", _CNN(512, 128, 256), x_700[:25]),
        ("BiLSTM_700", _BiLSTM(), x_700[:25]),
    ]:
        mod.eval()
        with torch.no_grad():
            _ = mod(xs[0])
            ns = []
            for x in xs:
                t1 = time.perf_counter_ns(); _ = mod(x); ns.append(time.perf_counter_ns() - t1)
        res["python_ml_dl_single_thread"][name] = pcts_us(ns)
        print(f"  [1-thread {name:24s}] mean={res['python_ml_dl_single_thread'][name]['mean_us']/1000:.2f}ms QPS={res['python_ml_dl_single_thread'][name]['qps']:.1f}")

    # WebSpotter IG50 + Nomic-137M
    from captum.attr import LayerIntegratedGradients
    cnn512 = _CNN(512, 128, 256).eval()
    lig = LayerIntegratedGradients(cnn512, cnn512.embedding, multiply_by_inputs=True)
    _ = lig.attribute(x_700[0], target=1, n_steps=50, internal_batch_size=50)
    ns_ig = []
    for x in x_700[:6]:
        t1 = time.perf_counter_ns(); _ = lig.attribute(x, target=1, n_steps=50, internal_batch_size=50); ns_ig.append(time.perf_counter_ns() - t1)
    res["python_ml_dl_single_thread"]["WebSpotter_IG50"] = pcts_us(ns_ig)

    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True, device="cpu")
    _ = st.encode(["classification: " + sample_texts[0][:512]], show_progress_bar=False)
    ns_nm = []
    for t in sample_texts[:12]:
        t1 = time.perf_counter_ns(); _ = st.encode(["classification: " + t[:512]], show_progress_bar=False); ns_nm.append(time.perf_counter_ns() - t1)
    res["python_ml_dl_single_thread"]["Nomic_137M_1MSU"] = pcts_us(ns_nm)
    print(f"  [1-thread WebSpotter_IG50 ] mean={res['python_ml_dl_single_thread']['WebSpotter_IG50']['mean_us']/1000:.1f}ms")
    print(f"  [1-thread Nomic_137M_1MSU ] mean={res['python_ml_dl_single_thread']['Nomic_137M_1MSU']['mean_us']/1000:.1f}ms")

    res["wcp_shadow"] = analyze_wcp_shadow()
    res["total_wall_sec"] = time.time() - t0
    with open(os.path.join(OUT_DIR, "exp4_online_monitoring.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n[DONE] Exp 4 completed in {res['total_wall_sec']:.1f}s -> {OUT_DIR}/exp4_online_monitoring.json")


if __name__ == "__main__":
    main()
