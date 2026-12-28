#!/usr/bin/env python3
"""
Completion script adding remaining parity baselines for mSecVec:
  1. Exp 1A: Coraza CRS v4 (PL1/PL2/PL3) on External-OOD (19,964 payloads wrapped via canonical HTTP POST form)
  2. Exp 6A: Full WebSpotter (IG + Nomic-137M + RF, 1%) automated SecLang WAF rule generation on FPAD & CVE
             (WebSpotter Table VI exact full-system parity)
  3. Exp 6B: Full WebSpotter (IG + Nomic-137M + RF) localization overhead points at 0.5% and 1% (3 seeds)
             using cached Nomic embeddings (WebSpotter Fig. 7 parity)
"""
import json
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import random
import struct
import subprocess
import sys
import time
import urllib.parse
from concurrent.futures import ProcessPoolExecutor

sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier

ROOT = "/root/.zrk/r26secvec"
WS_DIR = os.path.join(ROOT, "WebSpotter")
EVAL_DIR = os.path.join(ROOT, "secvec_eval")
FRAMED = os.path.join(EVAL_DIR, "datasets", "framed")
FEAT_DIR = os.path.join(EVAL_DIR, "results", "features")
TOOLS = os.path.join(EVAL_DIR, "tools")
OUT_DIR = os.path.join(ROOT, "mSecVec", "results")
WAF_OUT = os.path.join(OUT_DIR, "waf_rules")
CORAZA_B12 = os.path.join(TOOLS, "coraza-b12")
CORAZA_EVAL = os.path.join(ROOT, "tools", "coraza_eval")
FRAME_HDR = struct.Struct(">IBI")
SEEDS = [42, 123, 888]

sys.path.insert(0, WS_DIR)
sys.path.insert(0, os.path.join(WS_DIR, "rule_generation"))
sys.path.insert(0, os.path.join(ROOT, "mSecVec", "scripts"))

from extract_rule import cluster_large_dataset, generate_signatures
from exp1_offline_detection import bin_metrics
from exp2_explainability import (
    load_manifest,
    load_strat500,
    load_attr_map,
    score_sort_features,
    eval_predictions_per_req,
)
from exp6_waf_and_overhead import (
    extract_parts_from_predictions,
    load_benign_train_corpus,
    build_seclang_rules,
)


def wrap_payload_as_http(raw_bytes):
    """Exact match to prepare_corpora.py wrap_payload_as_http used for wild_holdout_http.bin."""
    enc = urllib.parse.quote_from_bytes(raw_bytes[:65536], safe="").encode("ascii")
    body = b"payload=" + enc
    hdr = (
        f"POST /inspect HTTP/1.1\r\n"
        f"Host: bench.example.test\r\n"
        f"User-Agent: Mozilla/5.0\r\n"
        f"Content-Type: application/x-www-form-urlencoded\r\n"
        f"Content-Length: {len(body)}\r\n\r\n"
    ).encode("ascii")
    return hdr + body


def _run_coraza_pl(args):
    pl, http_bin, rows_p = args
    if os.path.exists(rows_p):
        os.remove(rows_p)
    with open(http_bin, "rb") as fin:
        proc = subprocess.run(
            [CORAZA_B12, "-paranoia", str(pl), "-runs", "1", "-rows", rows_p],
            stdin=fin, capture_output=True, text=True, check=True,
        )
    preds = []
    with open(rows_p) as rf:
        for line in rf:
            if line.strip():
                r = json.loads(line)
                preds.append(1 if (r.get("alert") or r.get("interrupted")) else 0)
    return pl, np.array(preds, dtype=np.int32)


def run_coraza_external_ood():
    print("\n================ [A] Coraza CRS v4 (PL1/PL2/PL3) on External-OOD (19,964 payloads) ================")
    ext_bin = os.path.join(FRAMED, "external_ood.bin")
    ext_http = os.path.join(FRAMED, "external_ood_http.bin")
    y_ext = []
    if not os.path.exists(ext_http):
        with open(ext_bin, "rb") as fin, open(ext_http, "wb") as fout:
            while True:
                hdr = fin.read(9)
                if not hdr:
                    break
                rid, y, n = FRAME_HDR.unpack(hdr)
                raw = fin.read(n)
                y_ext.append(y)
                wrapped = wrap_payload_as_http(raw)
                fout.write(FRAME_HDR.pack(rid, y, len(wrapped)))
                fout.write(wrapped)
    else:
        with open(ext_bin, "rb") as fin:
            while True:
                hdr = fin.read(9)
                if not hdr:
                    break
                _, y, n = FRAME_HDR.unpack(hdr)
                fin.seek(n, os.SEEK_CUR)
                y_ext.append(y)
    y_ext = np.array(y_ext, dtype=np.int32)

    tasks = [(pl, ext_http, os.path.join(FEAT_DIR, f"coraza_ext_ood_pl{pl}_rows.jsonl")) for pl in (1, 2, 3)]
    t0 = time.time()
    d1_path = os.path.join(OUT_DIR, "exp1_offline_detection.json")
    d1 = json.load(open(d1_path))
    with ProcessPoolExecutor(max_workers=3) as ex:
        for pl, preds in ex.map(_run_coraza_pl, tasks):
            m = bin_metrics(y_ext, preds)
            d1["part_a_wild"]["external_ood"][f"Coraza_CRS4_PL{pl}"] = m
            print(f"  [Ext-OOD Coraza PL{pl}] Pre={m['precision']:.4f} Rec={m['recall']:.4f} F1={m['f1']:.4f} FPR={m['fpr']:.4f}")
    with open(d1_path, "w") as f:
        json.dump(d1, f, indent=2)
    print(f"  Completed Coraza External-OOD in {time.time()-t0:.1f}s.")


_NOMIC_MODEL = None


def _init_nomic_worker():
    global _NOMIC_MODEL
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    from sentence_transformers import SentenceTransformer
    _NOMIC_MODEL = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True, device="cpu")


def _encode_nomic_chunk(chunk):
    # chunk: list of (orig_idx, text)
    idxs = [c[0] for c in chunk]
    prefixed = ["classification: " + (c[1][:512] if c[1] else "") for c in chunk]
    embs = _NOMIC_MODEL.encode(prefixed, batch_size=64, show_progress_bar=False, normalize_embeddings=False)
    embs = np.asarray(embs, dtype=np.float32)[:, :256]
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    embs = embs / norms
    return idxs, embs


def extend_nomic_cache_parallel(needed_texts, workers=5):
    cache_npz = os.path.join(OUT_DIR, "nomic_strat500_cache.npz")
    cache_keys = os.path.join(OUT_DIR, "nomic_strat500_keys.json")
    ks = json.load(open(cache_keys))
    existing_arr = np.load(cache_npz)["embs"]
    existing_map = {k: i for i, k in enumerate(ks)}

    missing = sorted({t for t in needed_texts if t not in existing_map})
    if not missing:
        print(f"  All {len(needed_texts)} MSUs already cached in Nomic cache ({len(ks)} total).")
        return existing_map, existing_arr

    print(f"  Encoding {len(missing)} missing unique MSUs with {workers} parallel length-sorted CPU workers...")
    t0 = time.time()
    # Sort by length to eliminate padding waste on short MSUs
    order = sorted(range(len(missing)), key=lambda i: len(missing[i][:512]))
    pairs = [(i, missing[i]) for i in order]
    chunks = [pairs[s : s + 64] for s in range(0, len(pairs), 64)]
    new_embs = np.zeros((len(missing), 256), dtype=np.float32)
    done = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_nomic_worker) as ex:
        for idxs, emb in ex.map(_encode_nomic_chunk, chunks):
            new_embs[idxs] = emb
            done += len(idxs)
            if done % 640 < 64 or done == len(missing):
                el = time.time() - t0
                print(f"    [Nomic] {done}/{len(missing)} ({done/max(1e-6, el):.1f} MSU/s, {el:.1f}s)")

    all_keys = ks + missing
    all_arr = np.vstack([existing_arr, new_embs])
    np.savez_compressed(cache_npz, embs=all_arr)
    with open(cache_keys, "w") as f:
        json.dump(all_keys, f)
    print(f"  Extended Nomic cache: {len(ks)} -> {len(all_keys)} MSUs in {time.time()-t0:.1f}s.")
    return {k: i for i, k in enumerate(all_keys)}, all_arr


def run_webspotter_full_waf_and_overhead():
    print("\n================ [B] Full WebSpotter (IG+Nomic, 1%) WAF Rules & Overhead Curve ================")
    waf_res_dir = os.path.join(ROOT, "artifacts", "waf_results")
    d6_path = os.path.join(OUT_DIR, "exp6_waf_and_overhead.json")
    d6 = json.load(open(d6_path))

    # Gather needed MSUs for CVE + FPAD missed attacks + 1% train (seed 42 already cached)
    needed = set()
    for ds in ("CVE", "FPAD"):
        missed_idx = json.load(open(os.path.join(waf_res_dir, f"{ds.lower()}_missed_idx.json")))
        te_recs = load_manifest(ds, "test")
        for idx in missed_idx:
            needed.update(te_recs[idx]["msus"][1:])
    nomic_map, nomic_arr = extend_nomic_cache_parallel(needed, workers=4)

    def build_ws_X(recs, idxs, ig_map):
        rows, offs, cur = [], {}, 0
        for idx in idxs:
            msus = recs[idx]["msus"][1:]
            n_m = len(msus)
            if n_m <= 0:
                offs[idx] = (cur, cur)
                continue
            ss = score_sort_features(ig_map[idx], k=10)
            em = np.vstack([nomic_arr[nomic_map[t]] for t in msus])
            rows.append(np.hstack([ss, em]))
            offs[idx] = (cur, cur + n_m)
            cur += n_m
        return np.vstack(rows).astype(np.float32), offs

    # 1. Part A: Full WebSpotter (IG+Nomic, 1%) WAF rule synthesis on FPAD & CVE
    benign_train_corpus = load_benign_train_corpus(os.path.join(WS_DIR, "datasets", "FPAD", "train.jsonl"))
    for ds, base_id in [("CVE", 6000001), ("FPAD", 6100001)]:
        ds_low = ds.lower()
        t0 = time.time()
        before = d6["part_a_waf_rules"][ds]["before"]
        missed_idx = json.load(open(os.path.join(waf_res_dir, f"{ds_low}_missed_idx.json")))
        tr_recs = load_manifest(ds, "train")
        te_recs = load_manifest(ds, "test")
        tr_ig, _ = load_attr_map(ds, "train", "ig_all", "abs_dot")
        te_ig, _ = load_attr_map(ds, "test", "ig_all", "abs_dot")

        rng = random.Random(42)
        np_rng = np.random.RandomState(42)
        chosen = rng.sample(range(len(tr_recs)), max(1, int(round(len(tr_recs) * 0.01))))
        X_tr, tr_offs = build_ws_X(tr_recs, chosen, tr_ig)
        pos, neg = [], []
        for idx in chosen:
            s0, s1 = tr_offs[idx]
            gt = tr_recs[idx]["gt"]
            for m in range(s1 - s0):
                (pos if gt[m + 1] == 1 else neg).append(s0 + m)
        if len(neg) > len(pos) and len(pos) > 0:
            neg = rng.sample(neg, len(pos))
        sel = pos + neg
        y = np.array([1] * len(pos) + [0] * len(neg), dtype=np.int32)
        perm = np_rng.permutation(len(sel))
        clf = RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=42)
        clf.fit(X_tr[np.array(sel)[perm]], y[perm])

        X_te, te_offs = build_ws_X(te_recs, missed_idx, te_ig)
        p_all = clf.predict(X_te)
        pmap = {idx: [0] + p_all[te_offs[idx][0] : te_offs[idx][1]].tolist() for idx in missed_idx}

        parts, ptypes = extract_parts_from_predictions(te_recs, pmap, missed_idx)
        uniq_pairs = list(dict.fromkeys(zip(parts, ptypes)))
        u_parts = [p for p, _ in uniq_pairs]
        u_types = [t for _, t in uniq_pairs]
        clusters, tclusters = cluster_large_dataset(u_parts, u_types, chunk_size=400)
        sigs, vtypes, _ = generate_signatures(clusters, tclusters)
        rules, raw_valid, pruned_fp = build_seclang_rules(sigs, vtypes, start_id=base_id, benign_corpus=benign_train_corpus)

        tag = "WebSpotter_IG_Nomic_1pct"
        rules_path = os.path.join(WAF_OUT, f"{ds_low}_{tag}_rules.conf")
        with open(rules_path, "w", encoding="utf-8") as rf:
            rf.write("\n".join(rules) + "\n")
        out_j = os.path.join(WAF_OUT, f"{ds_low}_after_{tag}.json")
        cmd = [
            CORAZA_EVAL, "-workers", "4",
            "-test", os.path.join(WS_DIR, "datasets", ds, "test.jsonl"),
            "-rules", rules_path,
            "-out", out_j,
        ]
        if ds == "CVE":
            cmd.extend(["-benign", os.path.join(WS_DIR, "datasets", "FPAD", "test.jsonl")])
        subprocess.run(cmd, check=True)
        after = json.load(open(out_j))
        after["generated_rules_raw"] = raw_valid
        after["pruned_by_benign_train"] = pruned_fp
        after["generated_rules_total"] = len(rules)
        after["unique_extracted_parts"] = len(u_parts)
        after["rulegen_sec"] = time.time() - t0
        d6["part_a_waf_rules"][ds]["after"][tag] = after
        print(f"  [{ds} +{tag}] rules={len(rules)} (raw={raw_valid}, pruned={pruned_fp}) Pre={after['precision']:.4f} Rec={after['recall']:.4f} (+{(after['recall']-before['recall'])*100:.1f}pp) F1={after['f1']:.4f} FPR={after['fpr']:.5f}")

    # 2. Part B: Full WebSpotter (IG+Nomic) overhead points at 0.5% and 1.0% (3 seeds, 0 missing MSUs!)
    for ds in ("FPAD", "FPAD-OOD", "CVE"):
        tr_ds = "FPAD" if ds == "FPAD-OOD" else ds
        tr_recs = load_manifest(tr_ds, "train")
        te_recs = load_manifest(ds, "test")
        te_idx = load_strat500(ds)
        tr_ig, _ = load_attr_map(tr_ds, "train", "ig_all", "abs_dot")
        te_ig, _ = load_attr_map(ds, "test", "ig_all", "abs_dot")
        X_te, te_offs = build_ws_X(te_recs, te_idx, te_ig)
        ws_ob = {}
        for sr in (0.005, 0.01):
            ms = []
            for sd in SEEDS:
                rng = random.Random(sd)
                np_rng = np.random.RandomState(sd)
                chosen = rng.sample(range(len(tr_recs)), max(1, int(round(len(tr_recs) * sr))))
                X_tr, tr_offs = build_ws_X(tr_recs, chosen, tr_ig)
                pos, neg = [], []
                for idx in chosen:
                    s0, s1 = tr_offs[idx]
                    gt = tr_recs[idx]["gt"]
                    for m in range(s1 - s0):
                        (pos if gt[m + 1] == 1 else neg).append(s0 + m)
                if len(neg) > len(pos) and len(pos) > 0:
                    neg = rng.sample(neg, len(pos))
                sel = pos + neg
                y = np.array([1] * len(pos) + [0] * len(neg), dtype=np.int32)
                perm = np_rng.permutation(len(sel))
                clf = RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=sd)
                clf.fit(X_tr[np.array(sel)[perm]], y[perm])
                p_all = clf.predict(X_te)
                pm = {idx: [0] + p_all[te_offs[idx][0] : te_offs[idx][1]].tolist() for idx in te_idx}
                ms.append(eval_predictions_per_req(te_recs, pm))
            agg = {}
            for k in ("precision", "recall", "f1", "acc", "jaccard"):
                vals = [m[k] for m in ms]
                agg[k] = float(np.mean(vals))
                agg[f"{k}_std"] = float(np.std(vals))
            ws_ob[str(sr)] = agg
            print(f"  [Overhead WebSpotter(IG+Nomic) {ds:8s} sr={sr*100:4.1f}%] F1={agg['f1']:.4f}±{agg['f1_std']:.4f}")
        d6["part_b_overhead_curve"]["strat500_comparison"][ds]["WebSpotter_IG_Nomic"] = ws_ob

    with open(d6_path, "w") as f:
        json.dump(d6, f, indent=2)
    print("\n[DONE] Saved full WebSpotter WAF rules & overhead points ->", d6_path)


if __name__ == "__main__":
    run_coraza_external_ood()
    run_webspotter_full_waf_and_overhead()
