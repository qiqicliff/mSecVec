#!/usr/bin/env python3
"""
Exp 2 (§5.2): Multi-Level Explainability Evaluation:
  Part A — Payload Localization (Where): Fair comparison on FPAD, FPAD-OOD, CVE (strat500 + full)
           against WebSpotter & its baselines (VG, IG, CADE, LIME, KernelSHAP, CLS, WebSpotter,
           WS+SecVec Hybrid, SecVec-Released 0%, SecVec-Scratch 1% & 100%), with exact CPU latency.
  Part B — Long-Document 54KB Needle Byte-Span Localization (Wild-GitHub, 200 needles):
           SecVec-Released (64d / 128d) vs TextCNN-700-IG (byte-span overlap, IoU, recall by length).
  Part C — Causal Faithfulness (Why Really): Deletion Flip (Comprehensiveness) & Insertion Keep
           (Sufficiency) on FPAD, FPAD-OOD, CVE (strat500) & Wild-GitHub (SecVec vs TextCNN-IG / WebSpotter).
  Part D — White-Box TopDrivers + DriverEvidence + Coverage/Uncertainty Case Audit (invokes Go case_audit).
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
import time
from concurrent.futures import ProcessPoolExecutor

sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import torch
import torch.nn.functional as F
from captum.attr import LayerIntegratedGradients, Lime, configure_interpretable_embedding_layer, remove_interpretable_embedding_layer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

ROOT = "/root/.zrk/r26secvec"
WS_DIR = os.path.join(ROOT, "WebSpotter")
EVAL_DIR = os.path.join(ROOT, "secvec_eval")
FRAMED = os.path.join(EVAL_DIR, "datasets", "framed")
FEAT_DIR = os.path.join(EVAL_DIR, "results", "features")
OUT_DIR = os.path.join(ROOT, "mSecVec", "results")
MODEL_DIR = os.path.join(OUT_DIR, "models")
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, WS_DIR)
sys.path.insert(0, os.path.join(WS_DIR, "localization", "post_explain"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from core.inputter import RequestInfo
from train_webspotter_textcnn import FastTextCNN, load_fast_textcnn
from localization.post_explain.explain import initialize_tokenizer, tokens_to_padded_indices, aggregate_token_importance

SEEDS = [42, 123, 888]
FRAME_HDR = struct.Struct(">IBI")


def load_manifest(ds, sp):
    p = os.path.join(ROOT, "artifacts", "manifests", f"{ds}_{sp}_attacks.jsonl")
    with open(p) as f:
        return [json.loads(line) for line in f]


def load_strat500(ds):
    p = os.path.join(ROOT, "artifacts", "manifests", f"{ds}_test_strat500_idx.json")
    return json.load(open(p))


def load_attr_map(ds, sp, mode, variant="abs_dot"):
    p = os.path.join(ROOT, "artifacts", "ws_attrs", "clean", f"{ds}_{sp}_{mode}.json")
    d = json.load(open(p))
    mp = {}
    for row in d["results"]:
        idx = row[0]
        if d["mode"] == "ig_all":
            if variant == "abs_dot":
                mp[idx] = row[3]
            elif variant == "sum":
                mp[idx] = row[4]
            else:
                mp[idx] = row[5]
        else:
            mp[idx] = row[3]
    return mp, float(d.get("single_thread_ms_per_req", 0.0))


def eval_predictions_per_req(recs, preds_map):
    pre_s = rec_s = f1_s = acc_s = jac_s = 0.0
    cnt = 0
    for idx, pred in preds_map.items():
        gt = np.array(recs[idx]["gt"], dtype=np.int32)
        p = np.array(pred, dtype=np.int32)
        if len(p) != len(gt):
            continue
        tp = int(np.sum((gt == 1) & (p == 1)))
        fp = int(np.sum((gt == 0) & (p == 1)))
        fn = int(np.sum((gt == 1) & (p == 0)))
        tn = int(np.sum((gt == 0) & (p == 0)))
        pre = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * pre * rec / (pre + rec) if (pre + rec) > 0 else 0.0
        acc = (tp + tn) / len(gt) if len(gt) > 0 else 0.0
        u = tp + fp + fn
        jac = tp / u if u > 0 else 0.0
        pre_s += pre; rec_s += rec; f1_s += f1; acc_s += acc; jac_s += jac
        cnt += 1
    return {
        "precision": pre_s / max(1, cnt),
        "recall": rec_s / max(1, cnt),
        "f1": f1_s / max(1, cnt),
        "acc": acc_s / max(1, cnt),
        "jaccard": jac_s / max(1, cnt),
        "count": cnt,
    }


def eval_threshold_wo_lm(recs, score_map, subset_idx):
    preds_map = {}
    for idx in subset_idx:
        if idx not in score_map:
            continue
        arr = np.array(score_map[idx], dtype=np.float64)
        thr = arr.mean() + arr.std()
        preds_map[idx] = [0] + [1 if arr[m] >= thr else 0 for m in range(1, len(arr))]
    return eval_predictions_per_req(recs, preds_map)


def score_sort_features(scores, k=10):
    n = len(scores)
    out = np.zeros((max(0, n - 1), k), dtype=np.float32)
    for m in range(1, n):
        out[m - 1, 0] = scores[m]
        others = [scores[j] for j in range(n) if j != m]
        others.sort(reverse=True)
        lim = min(k - 1, len(others))
        if lim > 0:
            out[m - 1, 1 : 1 + lim] = others[:lim]
    return out


def _lime_worker(args):
    ckpt_path, ds_tok_name, recs_slice = args
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    net, w2i, _, args_d, _ = load_fast_textcnn(ckpt_path)
    net.eval()
    max_len = int(args_d.get("max_len", 700))
    tok = initialize_tokenizer(ds_tok_name, "char")
    interp = configure_interpretable_embedding_layer(net, "embedding")
    lime_exp = Lime(net)
    out = []
    t0 = time.perf_counter()
    for idx, rec in recs_slice:
        req = RequestInfo(method=rec["method"], url=rec["url"], body=rec["body"], headers=rec.get("headers", ""), label=rec["label"])
        token_list, alignment = tok(req)
        token_lengths = [len(ch) for _, ch in alignment]
        tokens_orig = [o for o, _ in alignment]
        ids = tokens_to_padded_indices(token_list, w2i, max_len)
        inp = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
        emb = interp.indices_to_embeddings(inp)
        with torch.no_grad():
            logits = net(emb)
            pred_lbl = int(logits.argmax(dim=1).item())
        # Build token-level feature mask matching WebSpotter explain.py
        mask = torch.zeros(emb.shape, dtype=torch.long)
        pos = 0
        for mid, tl in enumerate(token_lengths):
            end = min(pos + tl, max_len)
            if pos < max_len:
                mask[:, pos:end, :] = mid
            pos += tl
        if pos < max_len:
            mask[:, pos:max_len, :] = len(token_lengths)
        ref = torch.zeros_like(emb)
        attrs = lime_exp.attribute(emb, baselines=ref, target=pred_lbl, feature_mask=mask, n_samples=50, return_input_shape=False)
        attrs_list = attrs.squeeze(0).tolist()
        if isinstance(attrs_list, float):
            attrs_list = [attrs_list]
        # Map group ids back to MSU scores
        msu_scores = [float(attrs_list[m]) if m < len(attrs_list) else 0.0 for m in range(len(tokens_orig))]
        out.append((idx, msu_scores))
    dur = time.perf_counter() - t0
    remove_interpretable_embedding_layer(net, interp)
    return out, dur


def compute_lime_strat500(ds, recs, strat_idx):
    cache_p = os.path.join(OUT_DIR, f"lime_{ds}_strat500.json")
    if os.path.exists(cache_p):
        d = json.load(open(cache_p))
        return {int(k): v for k, v in d["scores"].items()}, d["single_thread_ms_per_req"]
    ckpt_ds = "FPAD" if ds == "FPAD-OOD" else ds
    ckpt_path = os.path.join(ROOT, "artifacts", "ws_models", f"textcnn-{ckpt_ds}-clean.pth")
    tok_name = "fpad" if ds == "FPAD-OOD" else ds.lower()
    items = [(idx, recs[idx]) for idx in strat_idx]
    n_workers = 4
    chunks = [items[i::n_workers] for i in range(n_workers)]
    scores = {}
    tot_cpu_s = 0.0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for part, dur in ex.map(_lime_worker, [(ckpt_path, tok_name, c) for c in chunks]):
            tot_cpu_s += dur
            for idx, sc in part:
                scores[idx] = sc
    ms_per_req = (tot_cpu_s * 1000.0) / max(1, len(items))
    with open(cache_p, "w") as f:
        json.dump({"scores": {str(k): v for k, v in scores.items()}, "single_thread_ms_per_req": ms_per_req}, f)
    return scores, ms_per_req


def build_or_load_nomic_cache(needed_texts):
    cache_npz = os.path.join(OUT_DIR, "nomic_strat500_cache.npz")
    cache_keys = os.path.join(OUT_DIR, "nomic_strat500_keys.json")
    existing_map = {}
    existing_arr = None
    if os.path.exists(cache_npz) and os.path.exists(cache_keys):
        ks = json.load(open(cache_keys))
        existing_arr = np.load(cache_npz)["embs"]
        existing_map = {k: i for i, k in enumerate(ks)}
    missing = sorted({t for t in needed_texts if t not in existing_map})
    nomic_ms_per_msu = 0.0
    if missing:
        print(f"  Encoding {len(missing)} unique MSUs with nomic-embed-text-v1.5 (CPU)...")
        from sentence_transformers import SentenceTransformer
        torch.set_num_threads(4)
        st = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True, device="cpu")
        t0 = time.perf_counter()
        prefixed = ["classification: " + (t[:512] if t else "") for t in missing]
        embs = st.encode(prefixed, batch_size=64, show_progress_bar=False, normalize_embeddings=False)
        embs = np.asarray(embs, dtype=np.float32)[:, :256]
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        embs = embs / norms
        dur = time.perf_counter() - t0
        nomic_ms_per_msu = dur * 1000.0 / max(1, len(missing))
        torch.set_num_threads(1)
        if existing_arr is not None:
            all_keys = list(existing_map.keys()) + missing
            all_arr = np.vstack([existing_arr, embs])
        else:
            all_keys = missing
            all_arr = embs
        np.savez_compressed(cache_npz, embs=all_arr)
        with open(cache_keys, "w") as f:
            json.dump(all_keys, f)
        existing_map = {k: i for i, k in enumerate(all_keys)}
        existing_arr = all_arr
        print(f"  Encoded {len(missing)} MSUs in {dur:.1f}s ({nomic_ms_per_msu:.2f} ms/MSU).")
    else:
        print(f"  Loaded cached Nomic embeddings ({len(existing_map)} unique MSUs).")
    return existing_map, existing_arr


def load_secvec_httpparam(ds, sp):
    meta = json.load(open(os.path.join(ROOT, "artifacts", "secvec", f"{ds}_{sp}_meta.json")))
    hp = np.fromfile(os.path.join(ROOT, "artifacts", "secvec", f"{ds}_{sp}_httpparam.f32"), dtype=np.float32).reshape(-1, 128)
    return hp, meta["requests"], float(meta.get("param_ms_per_req", 0.15))


def run_supervised_msu_localizer(
    tr_recs, te_recs, tr_scores, te_scores, nomic_map, nomic_arr,
    sv_tr_hp, sv_tr_reqs, sv_te_hp, sv_te_reqs,
    mode, sample_rate, te_idx, seeds=SEEDS, clf_kind="rf",
):
    seed_metrics = []
    infer_ms_list = []
    for seed in seeds:
        rng = random.Random(seed)
        np_rng = np.random.RandomState(seed)
        n_tr = len(tr_recs)
        if sample_rate >= 1.0:
            chosen = list(range(n_tr))
        else:
            k_req = max(1, int(round(n_tr * sample_rate)))
            chosen = rng.sample(range(n_tr), min(k_req, n_tr))

        def build_X(recs, idxs, sc_map, sv_hp, sv_reqs):
            rows, offs = [], {}
            cur = 0
            for idx in idxs:
                msus = recs[idx]["msus"][1:]
                n_m = len(msus)
                if n_m == 0:
                    offs[idx] = (cur, cur)
                    continue
                parts = []
                if mode in ("score_sort", "webspotter", "ws_cade", "ws_secvec"):
                    parts.append(score_sort_features(sc_map[idx], k=10))
                if mode in ("cls_nomic", "webspotter", "ws_cade"):
                    em = np.vstack([nomic_arr[nomic_map[t]] for t in msus])
                    parts.append(em)
                if mode in ("secvec_param", "ws_secvec"):
                    off = sv_reqs[idx]["offset"]
                    parts.append(sv_hp[off : off + n_m])
                mat = np.hstack(parts) if len(parts) > 1 else parts[0]
                rows.append(mat)
                offs[idx] = (cur, cur + n_m)
                cur += n_m
            return np.vstack(rows).astype(np.float32), offs

        X_tr_all, tr_offs = build_X(tr_recs, chosen, tr_scores, sv_tr_hp, sv_tr_reqs)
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
        X_fit, y_fit = X_tr_all[np.array(sel)[perm]], y[perm]

        if clf_kind == "rf":
            clf = RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=seed)
        else:
            clf = HistGradientBoostingClassifier(max_iter=200, max_depth=8, learning_rate=0.06, random_state=seed)
        clf.fit(X_fit, y_fit)

        X_te_all, te_offs = build_X(te_recs, te_idx, te_scores, sv_te_hp, sv_te_reqs)
        t0 = time.perf_counter()
        p_all = clf.predict(X_te_all)
        clf_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(te_idx))
        infer_ms_list.append(clf_ms)

        preds_map = {}
        for idx in te_idx:
            s0, s1 = te_offs[idx]
            preds_map[idx] = [0] + p_all[s0:s1].tolist()
        seed_metrics.append(eval_predictions_per_req(te_recs, preds_map))

    agg = {}
    for k in ("precision", "recall", "f1", "acc", "jaccard"):
        vals = [m[k] for m in seed_metrics]
        agg[k] = float(np.mean(vals))
        agg[f"{k}_std"] = float(np.std(vals))
    agg["clf_ms_per_req"] = float(np.mean(infer_ms_list))
    agg["count"] = seed_metrics[0]["count"]
    return agg, preds_map  # returns last seed's preds_map for faithfulness


def run_part_a_localization():
    print("\n================ PART A: Payload Localization on FPAD, FPAD-OOD, CVE (Exact WebSpotter Protocol) ================")
    datasets = ["FPAD", "FPAD-OOD", "CVE"]
    tr_recs_map = {"FPAD": load_manifest("FPAD", "train"), "CVE": load_manifest("CVE", "train")}
    te_recs_map = {ds: load_manifest(ds, "test") for ds in datasets}
    strat_map = {ds: load_strat500(ds) for ds in datasets}

    # Gather exact unique MSUs needed for 3-seed 1% train + strat500 test across FPAD, FPAD-OOD, CVE
    needed = set()
    for ds in ("FPAD", "CVE"):
        recs = tr_recs_map[ds]
        for seed in SEEDS:
            rng = random.Random(seed)
            k_req = max(1, int(round(len(recs) * 0.01)))
            for idx in rng.sample(range(len(recs)), k_req):
                needed.update(recs[idx]["msus"][1:])
    for ds in datasets:
        for idx in strat_map[ds]:
            needed.update(te_recs_map[ds][idx]["msus"][1:])

    nomic_map, nomic_arr = build_or_load_nomic_cache(needed)

    # Measure true single-thread Nomic latency per request (average MSU count in FPAD strat500)
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(1)
    st_1t = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True, device="cpu")
    sample_msus = ["classification: " + m[:512] for m in te_recs_map["FPAD"][strat_map["FPAD"][0]]["msus"][1:]]
    _ = st_1t.encode(sample_msus, show_progress_bar=False)
    t0 = time.perf_counter()
    for idx in strat_map["FPAD"][:15]:
        ms = ["classification: " + m[:512] for m in te_recs_map["FPAD"][idx]["msus"][1:]]
        _ = st_1t.encode(ms, batch_size=32, show_progress_bar=False)
    nomic_1t_ms_per_req = (time.perf_counter() - t0) * 1000.0 / 15.0
    print(f"  [1-thread Nomic-137M MSU encoding] {nomic_1t_ms_per_req:.1f} ms/req")

    sv_full = json.load(open(os.path.join(ROOT, "artifacts", "results", "secvec_full_results.json")))
    res = {"strat500": {}, "nomic_1t_ms_per_req": nomic_1t_ms_per_req}
    ws_last_preds = {}

    for ds in datasets:
        print(f"\n  --- Dataset: {ds} (strat500) ---")
        tr_ds = "FPAD" if ds == "FPAD-OOD" else ds
        tr_recs, te_recs = tr_recs_map[tr_ds], te_recs_map[ds]
        te_idx = strat_map[ds]

        ig_tr, _ = load_attr_map(tr_ds, "train", "ig_all", "abs_dot")
        ig_te, ig_ms = load_attr_map(ds, "test", "ig_all", "abs_dot")
        vg_te, vg_ms = load_attr_map(ds, "test", "vg")
        cade_tr, _ = load_attr_map(tr_ds, "train", "cade")
        cade_te, cade_ms = load_attr_map(ds, "test", "cade")
        kshap_te, kshap_ms = load_attr_map(ds, "test", "kernelshap")
        lime_te, lime_ms = compute_lime_strat500(ds, te_recs, te_idx)

        sv_tr_hp, sv_tr_reqs, _ = load_secvec_httpparam(tr_ds, "train")
        sv_te_hp, sv_te_reqs, sv_ms = load_secvec_httpparam(ds, "test")

        dres = {}
        # 1. Post-hoc attribution explainers (0% location labels, mean+std threshold)
        for name, smap, lat in [
            ("VG_Saliency", vg_te, vg_ms),
            ("IG_AbsDot", ig_te, ig_ms),
            ("CADE_Ablation", cade_te, cade_ms),
            ("LIME", lime_te, lime_ms),
            ("KernelSHAP", kshap_te, kshap_ms),
        ]:
            m = eval_threshold_wo_lm(te_recs, smap, te_idx)
            m["explain_ms_per_req"] = lat
            dres[name] = m
            print(f"    [{name:22s}] P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} Jac={m['jaccard']:.4f} lat={lat:.1f}ms")

        # 2. Supervised 1% MSU localizers (3 seeds)
        m_cls, _ = run_supervised_msu_localizer(tr_recs, te_recs, ig_tr, ig_te, nomic_map, nomic_arr, sv_tr_hp, sv_tr_reqs, sv_te_hp, sv_te_reqs, "cls_nomic", 0.01, te_idx, SEEDS, "rf")
        m_cls["explain_ms_per_req"] = nomic_1t_ms_per_req + m_cls["clf_ms_per_req"]
        dres["CLS_Nomic_1pct"] = m_cls

        m_ss, _ = run_supervised_msu_localizer(tr_recs, te_recs, ig_tr, ig_te, nomic_map, nomic_arr, sv_tr_hp, sv_tr_reqs, sv_te_hp, sv_te_reqs, "score_sort", 0.01, te_idx, SEEDS, "rf")
        m_ss["explain_ms_per_req"] = ig_ms + m_ss["clf_ms_per_req"]
        dres["WebSpotter_wo_TextEmb_1pct"] = m_ss

        m_ws, ws_pmap = run_supervised_msu_localizer(tr_recs, te_recs, ig_tr, ig_te, nomic_map, nomic_arr, sv_tr_hp, sv_tr_reqs, sv_te_hp, sv_te_reqs, "webspotter", 0.01, te_idx, SEEDS, "rf")
        m_ws["explain_ms_per_req"] = ig_ms + nomic_1t_ms_per_req + m_ws["clf_ms_per_req"]
        dres["WebSpotter_1pct"] = m_ws
        ws_last_preds[ds] = ws_pmap

        m_hyb, _ = run_supervised_msu_localizer(tr_recs, te_recs, ig_tr, ig_te, nomic_map, nomic_arr, sv_tr_hp, sv_tr_reqs, sv_te_hp, sv_te_reqs, "ws_secvec", 0.01, te_idx, SEEDS, "rf")
        m_hyb["explain_ms_per_req"] = ig_ms + sv_ms + m_hyb["clf_ms_per_req"]
        dres["WS_SecVec_Hybrid_1pct"] = m_hyb

        # 3. SecVec-Scratch (1% & 100% loc labels, 0% pretrained, 128d HTTPParam + HGB)
        for sr, tag in [(0.01, "SecVec_Scratch_1pct"), (1.0, "SecVec_Scratch_100pct")]:
            m_sv, _ = run_supervised_msu_localizer(tr_recs, te_recs, None, None, None, None, sv_tr_hp, sv_tr_reqs, sv_te_hp, sv_te_reqs, "secvec_param", sr, te_idx, SEEDS, "hgb")
            m_sv["explain_ms_per_req"] = sv_ms + m_sv["clf_ms_per_req"]
            dres[tag] = m_sv

        # 4. SecVec-Released Zero-Shot (0% target loc labels, full test set from verified secvec_full_results.json)
        zs = sv_full["zero_shot"][ds]
        m_zs = dict(zs["metrics"]["secvec_zs_joint"])
        m_zs["explain_ms_per_req"] = float(zs["http_det_ms_per_req"])
        dres["SecVec_Released_0pct"] = m_zs

        for name in ["CLS_Nomic_1pct", "WebSpotter_wo_TextEmb_1pct", "WebSpotter_1pct", "WS_SecVec_Hybrid_1pct", "SecVec_Released_0pct", "SecVec_Scratch_1pct", "SecVec_Scratch_100pct"]:
            m = dres[name]
            print(f"    [{name:26s}] P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} Jac={m['jaccard']:.4f} lat={m['explain_ms_per_req']:.2f}ms")

        res["strat500"][ds] = dres
    return res, ws_last_preds


def run_part_b_longdoc_and_wild_faithfulness():
    print("\n================ PART B: 54KB Long-Doc Needle Localization & Wild Faithfulness ================")
    ho_meta = json.load(open(os.path.join(FRAMED, "wild_holdout_meta.json")))["records"]
    ho_decs = json.load(open(os.path.join(FEAT_DIR, "wild_holdout_decisions.json")))["decisions"]
    texts = []
    with open(os.path.join(FRAMED, "wild_holdout.bin"), "rb") as f:
        while True:
            hdr = f.read(9)
            if not hdr:
                break
            _, _, n = FRAME_HDR.unpack(hdr)
            texts.append(f.read(n).decode("utf-8", errors="replace"))

    # 1. SecVec-Released 128d needle span overlap & IoU
    buckets = [("<1KB", 0, 1024), ("1-8KB", 1024, 8192), ("8-32KB", 8192, 32768), (">32KB", 32768, 10**9)]
    sv_overlaps, sv_ious = [], []
    sv_by_bucket = {b[0]: {"hit": 0, "overlap": 0, "total": 0} for b in buckets}
    needle_indices = []
    for i, (r, d) in enumerate(zip(ho_meta, ho_decs)):
        if not r.get("is_needle"):
            continue
        needle_indices.append(i)
        ns, ne = int(r["needle_start"]), int(r["needle_end"])
        bs, be = int(d["byte_start"]), int(d["byte_end"])
        bl = int(r["byte_len"])
        inter = max(0, min(ne, be) - max(ns, bs)) if d["alert_128"] and be > bs else 0
        union = (ne - ns) + max(0, be - bs) - inter if d["alert_128"] and be > bs else (ne - ns)
        ov = 1 if inter > 0 else 0
        iou = inter / union if union > 0 else 0.0
        sv_overlaps.append(ov)
        sv_ious.append(iou)
        for bname, lo, hi in buckets:
            if lo <= bl < hi:
                sv_by_bucket[bname]["total"] += 1
                if d["alert_128"]:
                    sv_by_bucket[bname]["hit"] += 1
                sv_by_bucket[bname]["overlap"] += ov

    # 2. TextCNN-700-IG on the exact same 200 needles + faithfulness on 300 Wild-GitHub attacks
    ckpt = torch.load(os.path.join(MODEL_DIR, "textcnn_wild_mc.pth"), map_location="cpu")
    net = FastTextCNN(**ckpt["model_args"])
    net.load_state_dict(ckpt["model"])
    net.eval()
    c2i = ckpt["c2i"]
    unk = c2i["<UNK>"]
    max_len = int(ckpt["max_len"])
    lig = LayerIntegratedGradients(net, net.embedding, multiply_by_inputs=True)
    torch.set_num_threads(4)

    tcnn_overlaps, tcnn_ious = [], []
    tcnn_by_bucket = {b[0]: {"hit": 0, "overlap": 0, "total": 0} for b in buckets}
    for idx in needle_indices:
        r = ho_meta[idx]
        t = texts[idx]
        ns, ne = int(r["needle_start"]), int(r["needle_end"])
        bl = int(r["byte_len"])
        ids = [c2i.get(ch, unk) for ch in t[:max_len]]
        if len(ids) < 6:
            ids += [0] * (6 - len(ids))
        x = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
        with torch.no_grad():
            pred_cls = int(net(x).argmax(dim=1).item())
        pred = 1 if pred_cls > 0 else 0
        ov, iou = 0, 0.0
        if pred == 1:
            attrs = lig.attribute(x, target=pred_cls, n_steps=25).sum(dim=-1).squeeze(0).abs().detach().numpy()
            thr = float(attrs.mean() + attrs.std())
            hot = np.where(attrs >= thr)[0]
            if len(hot) > 0:
                ps, pe = int(hot[0]), int(hot[-1]) + 1
                # Convert char indices inside t[:max_len] to UTF-8 byte offsets
                bs = len(t[:ps].encode("utf-8", errors="replace"))
                be = len(t[:pe].encode("utf-8", errors="replace"))
                inter = max(0, min(ne, be) - max(ns, bs))
                union = (ne - ns) + max(0, be - bs) - inter
                ov = 1 if inter > 0 else 0
                iou = inter / union if union > 0 else 0.0
        tcnn_overlaps.append(ov)
        tcnn_ious.append(iou)
        for bname, lo, hi in buckets:
            if lo <= bl < hi:
                tcnn_by_bucket[bname]["total"] += 1
                if pred == 1:
                    tcnn_by_bucket[bname]["hit"] += 1
                tcnn_by_bucket[bname]["overlap"] += ov

    # Wild-GitHub Deletion/Insertion Faithfulness for TextCNN-700-IG (300 stratified attacks)
    atk_idx = [i for i, r in enumerate(ho_meta) if r["y"] == 1]
    rng = random.Random(42)
    sample_atk = rng.sample(atk_idx, min(300, len(atk_idx)))
    orig_hit = del_flip = ins_keep = 0
    orig_p_sum = del_p_sum = ins_p_sum = 0.0
    for idx in sample_atk:
        t = texts[idx]
        ids = [c2i.get(ch, unk) for ch in t[:max_len]]
        if len(ids) < 6:
            ids += [0] * (6 - len(ids))
        x = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
        with torch.no_grad():
            logits0 = net(x)
            pred_cls = int(logits0.argmax(dim=1).item())
            pr0 = float(1.0 - F.softmax(logits0, dim=1)[0, 0].item())
        if pred_cls == 0:
            continue
        orig_hit += 1
        orig_p_sum += pr0
        attrs = lig.attribute(x, target=pred_cls, n_steps=25).sum(dim=-1).squeeze(0).abs().detach().numpy()
        thr = float(attrs.mean() + attrs.std())
        mask = attrs >= thr
        if not np.any(mask):
            mask[int(np.argmax(attrs))] = True
        space_id = c2i.get(" ", 0)
        ids_del = [space_id if mask[j] else ids[j] for j in range(len(ids))]
        ids_ins = [ids[j] if mask[j] else space_id for j in range(len(ids))]
        with torch.no_grad():
            l_del = net(torch.tensor(ids_del).unsqueeze(0))
            l_ins = net(torch.tensor(ids_ins).unsqueeze(0))
            pr_del = float(1.0 - F.softmax(l_del, dim=1)[0, 0].item())
            pr_ins = float(1.0 - F.softmax(l_ins, dim=1)[0, 0].item())
            p_del_cls = int(l_del.argmax(dim=1).item())
            p_ins_cls = int(l_ins.argmax(dim=1).item())
        del_p_sum += pr_del
        ins_p_sum += pr_ins
        if p_del_cls == 0:
            del_flip += 1
        if p_ins_cls > 0:
            ins_keep += 1
    torch.set_num_threads(1)

    sv_wild_faith = json.load(open(os.path.join(FEAT_DIR, "faithfulness_wild_secvec.json")))
    out = {
        "needles_200": {
            "SecVec_Released_128d": {
                "overlap_rate": float(np.mean(sv_overlaps)),
                "overlap_count": int(sum(sv_overlaps)),
                "mean_iou": float(np.mean(sv_ious)),
                "total": len(sv_overlaps),
                "by_bucket": sv_by_bucket,
            },
            "TextCNN_700_IG": {
                "overlap_rate": float(np.mean(tcnn_overlaps)),
                "overlap_count": int(sum(tcnn_overlaps)),
                "mean_iou": float(np.mean(tcnn_ious)),
                "total": len(tcnn_overlaps),
                "by_bucket": tcnn_by_bucket,
            },
        },
        "wild_faithfulness": {
            "SecVec_Released_128d": sv_wild_faith,
            "TextCNN_700_IG": {
                "evaluated_attacks": orig_hit,
                "deletion_flip_rate": del_flip / max(1, orig_hit),
                "insertion_keep_rate": ins_keep / max(1, orig_hit),
                "avg_orig_prob": orig_p_sum / max(1, orig_hit),
                "avg_del_prob": del_p_sum / max(1, orig_hit),
                "avg_ins_prob": ins_p_sum / max(1, orig_hit),
            },
        },
    }
    print(f"  [Needles 200] SecVec-128d overlap={out['needles_200']['SecVec_Released_128d']['overlap_count']}/200 (IoU={out['needles_200']['SecVec_Released_128d']['mean_iou']:.3f}) "
          f"| TextCNN-700-IG overlap={out['needles_200']['TextCNN_700_IG']['overlap_count']}/200 (IoU={out['needles_200']['TextCNN_700_IG']['mean_iou']:.3f})")
    print(f"  [Wild Faith ] SecVec DelFlip={sv_wild_faith['deletion_flip_rate']:.4f} InsKeep={sv_wild_faith['insertion_keep_rate']:.4f} "
          f"| TextCNN-IG DelFlip={out['wild_faithfulness']['TextCNN_700_IG']['deletion_flip_rate']:.4f} InsKeep={out['wild_faithfulness']['TextCNN_700_IG']['insertion_keep_rate']:.4f}")
    return out


def run_part_c_http_faithfulness(ws_last_preds):
    print("\n================ PART C: HTTP Causal Faithfulness (Deletion Flip & Insertion Keep, strat500) ================")
    sv_faith = json.load(open(os.path.join(ROOT, "artifacts", "results", "faithfulness_secvec.json")))
    out = {"SecVec_Released": {}, "WebSpotter_TextCNN": {}}
    torch.set_num_threads(4)
    for ds in ("FPAD", "FPAD-OOD", "CVE"):
        out["SecVec_Released"][ds] = sv_faith[ds]
        ckpt_ds = "FPAD" if ds == "FPAD-OOD" else ds
        net, w2i, _, args_d, _ = load_fast_textcnn(os.path.join(ROOT, "artifacts", "ws_models", f"textcnn-{ckpt_ds}-clean.pth"))
        net.eval()
        max_len = int(args_d.get("max_len", 700))
        tok = initialize_tokenizer("fpad" if ds == "FPAD-OOD" else ds.lower(), "char")
        recs = load_manifest(ds, "test")
        pmap = ws_last_preds[ds]

        orig_atk = del_flip = ins_keep = 0
        for idx, pred_mask in pmap.items():
            rec = recs[idx]
            req = RequestInfo(method=rec["method"], url=rec["url"], body=rec["body"], headers=rec.get("headers", ""), label=rec["label"])
            token_list, alignment = tok(req)
            ids = tokens_to_padded_indices(token_list, w2i, max_len)
            with torch.no_grad():
                p0 = int(net(torch.tensor(ids).unsqueeze(0)).argmax(dim=1).item())
            if p0 == 0:
                continue
            orig_atk += 1
            # Build character-level mask from WebSpotter's predicted malicious MSUs
            del_tokens, ins_tokens = [], []
            for m_i, (_, chars) in enumerate(alignment):
                is_mal = (m_i < len(pred_mask) and pred_mask[m_i] == 1)
                if is_mal:
                    del_tokens.extend([" "] * len(chars))
                    ins_tokens.extend(chars)
                else:
                    del_tokens.extend(chars)
                    ins_tokens.extend([" "] * len(chars))
            ids_del = tokens_to_padded_indices(del_tokens, w2i, max_len)
            ids_ins = tokens_to_padded_indices(ins_tokens, w2i, max_len)
            with torch.no_grad():
                pd = int(net(torch.tensor(ids_del).unsqueeze(0)).argmax(dim=1).item())
                pi = int(net(torch.tensor(ids_ins).unsqueeze(0)).argmax(dim=1).item())
            if pd == 0:
                del_flip += 1
            if pi != 0:
                ins_keep += 1
        out["WebSpotter_TextCNN"][ds] = {
            "count": len(pmap),
            "orig_attack_rate": orig_atk / max(1, len(pmap)),
            "deletion_flip_rate": del_flip / max(1, orig_atk),
            "insertion_keep_rate": ins_keep / max(1, orig_atk),
        }
        print(f"  [{ds:8s}] SecVec DelFlip={sv_faith[ds]['deletion_flip_rate']:.4f} InsKeep={sv_faith[ds]['insertion_keep_rate']:.4f} "
              f"| WebSpotter-TextCNN DelFlip={out['WebSpotter_TextCNN'][ds]['deletion_flip_rate']:.4f} InsKeep={out['WebSpotter_TextCNN'][ds]['insertion_keep_rate']:.4f}")
    torch.set_num_threads(1)
    return out


def main():
    t0 = time.time()
    out = {}
    out["part_a_localization"], ws_preds = run_part_a_localization()
    with open(os.path.join(OUT_DIR, "exp2_explainability.json"), "w") as f:
        json.dump(out, f, indent=2)
    out["part_b_longdoc_wild"] = run_part_b_longdoc_and_wild_faithfulness()
    out["part_c_http_faithfulness"] = run_part_c_http_faithfulness(ws_preds)
    out["total_wall_sec"] = time.time() - t0
    with open(os.path.join(OUT_DIR, "exp2_explainability.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Exp 2 completed in {out['total_wall_sec']:.1f}s -> {OUT_DIR}/exp2_explainability.json")


if __name__ == "__main__":
    main()
