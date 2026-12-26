#!/usr/bin/env python3
"""
Exp 6 (§5.6 / WebSpotter Parity):
  Part A — Automated WAF Rule Generation & Coraza WAF v3 + OWASP CRS v4 Evaluation (WebSpotter Table VI):
           Compares Coraza+CRS Before vs After (+SecVec-Released 0%, +SecVec-Scratch 1%,
           +WS+SecVec Hybrid 1%, +WebSpotter w/o TextEmb 1%, and +WebSpotter 1%) on FPAD & CVE.
  Part B — Varying Labeling Overhead Curves (0.5%, 1%, 10%, 50%, 100%, 3 seeds; WebSpotter Fig. 7):
           Compares SecVec-Released (0% ref), SecVec-Scratch (128d HGB), SecVec-PretrainedCtx (158d HGB),
           WS+SecVec Hybrid (IG+SecVec 128d RF), and WebSpotter w/o TextEmb (IG RF) on FPAD, FPAD-OOD, CVE.
  Part C — CSIC 2010 Boundary Diagnosis (Syntactic Injection vs Business-Logic Form Anomalies).
"""
import json
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import random
import re
import subprocess
import sys
import time
import urllib.parse

sys.stdout.reconfigure(line_buffering=True)

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

ROOT = "/root/.zrk/r26secvec"
WS_DIR = os.path.join(ROOT, "WebSpotter")
OUT_DIR = os.path.join(ROOT, "mSecVec", "results")
WAF_OUT = os.path.join(OUT_DIR, "waf_rules")
os.makedirs(WAF_OUT, exist_ok=True)

sys.path.insert(0, WS_DIR)
sys.path.insert(0, os.path.join(WS_DIR, "rule_generation"))
sys.path.insert(0, os.path.join(ROOT, "mSecVec", "scripts"))

from extract_rule import cluster_large_dataset, generate_signatures
from exp2_explainability import (
    load_manifest,
    load_strat500,
    load_attr_map,
    load_secvec_httpparam,
    score_sort_features,
    eval_predictions_per_req,
)

CORAZA_BIN = os.path.join(ROOT, "tools", "coraza_eval")
SEEDS = [42, 123, 888]


def extract_parts_from_predictions(recs, preds_map, missed_indices):
    parts, ptypes = [], []
    for idx in missed_indices:
        if idx not in preds_map:
            continue
        r = recs[idx]
        pred = preds_map[idx]
        url = r["url"]
        body = r["body"]
        url_split = url.split("?", 1)
        path = url_split[0]
        query = url_split[1] if len(url_split) > 1 else ""
        msus = r["msus"]
        raw_msus = r.get("raw_msus", msus)
        for m in range(1, min(len(msus), len(pred))):
            if pred[m] != 1:
                continue
            tok = msus[m]
            rtok = raw_msus[m] if m < len(raw_msus) else tok
            if not tok:
                continue
            matched = False
            for cand in (tok, rtok):
                if body and cand in body:
                    if "=" in cand:
                        k, v = cand.split("=", 1)
                        if v:
                            parts.append(v)
                            ptypes.append(f"Body:{k}")
                    else:
                        parts.append(cand)
                        ptypes.append("Body:unknown")
                    matched = True
                    break
                elif query and cand in query:
                    if "=" in cand:
                        k, v = cand.split("=", 1)
                        if v:
                            parts.append(v)
                            ptypes.append(f"Query:{k}")
                    else:
                        parts.append(cand)
                        ptypes.append("Query:unknown")
                    matched = True
                    break
                elif path and cand in path:
                    parts.append(cand)
                    ptypes.append("Path")
                    matched = True
                    break
            if not matched:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    if v:
                        parts.append(v)
                        ptypes.append(f"Query:{k}")
                else:
                    parts.append(tok)
                    ptypes.append("Path")
    return parts, ptypes


def load_benign_train_corpus(benign_train_jsonl):
    """Load strictly training-split benign HTTP requests (label==0) for zero-leakage rule vetting."""
    uris = set()
    args_get = {}
    args_post = {}
    all_get = set()
    all_post = set()

    def norm_variants(s):
        low = s.lower()
        dec = urllib.parse.unquote_plus(low)
        return (low, dec) if dec != low else (low,)

    with open(benign_train_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if int(r.get("label", 1)) != 0:
                continue
            url = (r.get("url") or "").strip()
            parts = url.split("?", 1)
            path = parts[0]
            query = parts[1] if len(parts) > 1 else ""
            for v in norm_variants(path):
                uris.add(v)
            for v in norm_variants(url):
                uris.add(v)
            if query:
                for kv in query.split("&"):
                    if "=" in kv:
                        k, val = kv.split("=", 1)
                        kl = k.strip().lower()
                        s = args_get.setdefault(kl, set())
                        for nv in norm_variants(val):
                            s.add(nv)
                            all_get.add(nv)
                    elif kv:
                        for nv in norm_variants(kv):
                            all_get.add(nv)
            body = (r.get("body") or "").strip()
            if body:
                for kv in body.split("&"):
                    if "=" in kv:
                        k, val = kv.split("=", 1)
                        kl = k.strip().lower()
                        s = args_post.setdefault(kl, set())
                        for nv in norm_variants(val):
                            s.add(nv)
                            all_post.add(nv)
                    elif kv:
                        for nv in norm_variants(kv):
                            all_post.add(nv)
    return {
        "uris": list(uris),
        "args_get": {k: list(v) for k, v in args_get.items()},
        "args_post": {k: list(v) for k, v in args_post.items()},
        "all_get": list(all_get),
        "all_post": list(all_post),
        "all_args": list(all_get | all_post),
    }


def _matches_benign_corpus(rx, scopes, benign_corpus):
    """Return True if compiled regex matches any benign training value in any target scope."""
    for sc in scopes:
        if sc in ("REQUEST_FILENAME", "REQUEST_URI"):
            pool = benign_corpus["uris"]
        elif sc.startswith("ARGS_GET:"):
            k = sc.split(":", 1)[1].lower()
            pool = benign_corpus["args_get"].get(k, [])
        elif sc.startswith("ARGS_POST:"):
            k = sc.split(":", 1)[1].lower()
            pool = benign_corpus["args_post"].get(k, [])
        elif sc == "ARGS_GET":
            pool = benign_corpus["all_get"]
        elif sc == "ARGS_POST":
            pool = benign_corpus["all_post"]
        else:
            pool = benign_corpus["all_args"]
        for val in pool:
            if rx.search(val):
                return True
    return False


def build_seclang_rules(signatures, type_clusters, start_id=2000001, benign_corpus=None):
    """Build parameter-scoped WebSpotter SecLang rules with optional zero-leakage benign-train vetting."""
    rules = []
    seen = set()
    rid = start_id
    raw_valid = 0
    pruned_fp = 0
    valid_param_re = re.compile(r"^[a-zA-Z0-9_.-]+$")

    for sig, types in zip(signatures, type_clusters):
        if not sig or len(sig) < 4:
            continue
        # Collapse consecutive .* wildcards and strip redundant leading/trailing .*
        norm_sig = re.sub(r"(\.\*)+", ".*", sig)
        norm_sig = re.sub(r"^(\.\*)+|(\.\*)+$", "", norm_sig)
        safe_sig = norm_sig.replace('"', '\\"').lower()
        stripped = re.sub(r"\.\*", "", safe_sig)
        if len(stripped) < 4:
            continue
        # Test Python regex sanity to avoid malformed SecLang patterns
        try:
            rx = re.compile(safe_sig, re.IGNORECASE)
        except re.error:
            continue
        # Match WebSpotter extract_rule.py parameter-level scoping
        scopes = set()
        for t in types:
            if t.startswith("Query:"):
                pname = t.split(":", 1)[1].strip()
                if pname and pname != "unknown" and valid_param_re.match(pname):
                    scopes.add(f"ARGS_GET:{pname}")
                else:
                    scopes.add("ARGS_GET")
            elif t.startswith("Body:"):
                pname = t.split(":", 1)[1].strip()
                if pname and pname != "unknown" and valid_param_re.match(pname):
                    scopes.add(f"ARGS_POST:{pname}")
                else:
                    scopes.add("ARGS_POST")
            elif t == "Path":
                scopes.add("REQUEST_FILENAME")
            else:
                scopes.add("ARGS")
        if not scopes:
            scopes = {"ARGS", "REQUEST_FILENAME"}
        var_str = "|".join(sorted(scopes))
        key = (var_str, safe_sig)
        if key in seen:
            continue
        seen.add(key)
        raw_valid += 1
        if benign_corpus is not None and _matches_benign_corpus(rx, scopes, benign_corpus):
            pruned_fp += 1
            continue
        rule = f'SecRule {var_str} "@rx {safe_sig}" "id:{rid},phase:2,deny,status:403,t:none,t:urlDecodeUni,t:lowercase"'
        rules.append(rule)
        rid += 1
    return rules, raw_valid, pruned_fp


def predict_msu_full(tr_recs, te_recs, tr_ig, te_ig, sv_tr_hp, sv_tr_reqs, sv_te_hp, sv_te_reqs, mode, sample_rate=0.01, seed=42, te_idx=None):
    rng = random.Random(seed)
    np_rng = np.random.RandomState(seed)
    n_tr = len(tr_recs)
    if sample_rate >= 1.0:
        chosen = list(range(n_tr))
    else:
        chosen = rng.sample(range(n_tr), max(1, int(round(n_tr * sample_rate))))
    if te_idx is None:
        te_idx = list(range(len(te_recs)))

    def build_X(recs, idxs, ig_map, sv_hp, sv_reqs):
        rows, offs, cur = [], {}, 0
        for idx in idxs:
            n_m = len(recs[idx]["msus"]) - 1
            if n_m <= 0:
                offs[idx] = (cur, cur)
                continue
            parts = []
            if mode in ("ws_wo_text", "ws_secvec"):
                parts.append(score_sort_features(ig_map[idx], k=10))
            if mode in ("secvec_scratch", "ws_secvec"):
                off = sv_reqs[idx]["offset"]
                parts.append(sv_hp[off : off + n_m])
            rows.append(np.hstack(parts) if len(parts) > 1 else parts[0])
            offs[idx] = (cur, cur + n_m)
            cur += n_m
        return np.vstack(rows).astype(np.float32), offs

    X_tr, tr_offs = build_X(tr_recs, chosen, tr_ig, sv_tr_hp, sv_tr_reqs)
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
    if mode == "secvec_scratch":
        clf = HistGradientBoostingClassifier(max_iter=200, max_depth=8, learning_rate=0.06, random_state=seed)
    else:
        clf = RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=seed)
    clf.fit(X_tr[np.array(sel)[perm]], y[perm])

    X_te, te_offs = build_X(te_recs, te_idx, te_ig, sv_te_hp, sv_te_reqs)
    p_all = clf.predict(X_te)
    preds_map = {}
    for idx in te_idx:
        s0, s1 = te_offs[idx]
        preds_map[idx] = [0] + p_all[s0:s1].tolist()
    return preds_map


def run_part_a_waf_rules():
    print("\n================ PART A: Automated WAF Rule Generation (Coraza + OWASP CRS v4, WebSpotter Table VI) ================")
    waf_res_dir = os.path.join(ROOT, "artifacts", "waf_results")
    sv_dir = os.path.join(ROOT, "artifacts", "secvec")
    summary = {}

    benign_train_corpus = load_benign_train_corpus(os.path.join(WS_DIR, "datasets", "FPAD", "train.jsonl"))
    print(f"  [Benign-Train Vetting Corpus] {len(benign_train_corpus['uris'])} URIs, "
          f"{len(benign_train_corpus['all_get'])} GET vals, {len(benign_train_corpus['all_post'])} POST vals (strictly train.jsonl label==0)")

    for ds in ("FPAD", "CVE"):
        ds_low = ds.lower()
        before = json.load(open(os.path.join(waf_res_dir, f"{ds_low}_before.json")))
        missed_idx = json.load(open(os.path.join(waf_res_dir, f"{ds_low}_missed_idx.json")))
        tr_recs = load_manifest(ds, "train")
        te_recs = load_manifest(ds, "test")
        tr_ig, _ = load_attr_map(ds, "train", "ig_all", "abs_dot")
        te_ig, _ = load_attr_map(ds, "test", "ig_all", "abs_dot")
        sv_tr_hp, sv_tr_reqs, _ = load_secvec_httpparam(ds, "train")
        sv_te_hp, sv_te_reqs, _ = load_secvec_httpparam(ds, "test")

        # SecVec-Released (0% target loc labels) predictions on missed attacks
        pb_te = np.fromfile(os.path.join(sv_dir, f"{ds}_test_prebuilt.f32"), dtype=np.float32).reshape(-1, 10)
        sv_zs_preds = {}
        for idx in missed_idx:
            off = sv_te_reqs[idx]["offset"]
            n_m = sv_te_reqs[idx]["num_msus"]
            mask = [0]
            for m in range(n_m):
                # http_union: httpDetAttributed or paramIsAttack or payloadAlert
                is_atk = 1 if (pb_te[off + m, 4] > 0.5 or pb_te[off + m, 1] > 0.5 or pb_te[off + m, 8] > 0.5) else 0
                mask.append(is_atk)
            sv_zs_preds[idx] = mask

        # Supervised 1% localizers on missed attacks
        sv_scr_preds = predict_msu_full(tr_recs, te_recs, tr_ig, te_ig, sv_tr_hp, sv_tr_reqs, sv_te_hp, sv_te_reqs, "secvec_scratch", 0.01, 42, missed_idx)
        hyb_preds = predict_msu_full(tr_recs, te_recs, tr_ig, te_ig, sv_tr_hp, sv_tr_reqs, sv_te_hp, sv_te_reqs, "ws_secvec", 0.01, 42, missed_idx)
        ws_notext_preds = predict_msu_full(tr_recs, te_recs, tr_ig, te_ig, sv_tr_hp, sv_tr_reqs, sv_te_hp, sv_te_reqs, "ws_wo_text", 0.01, 42, missed_idx)

        summary[ds] = {"before": before, "missed_count": len(missed_idx), "after": {}}
        print(f"\n  --- {ds} (Before: Pre={before['precision']:.4f} Rec={before['recall']:.4f} F1={before['f1']:.4f} FPR={before['fpr']:.5f}, missed={len(missed_idx)}) ---")

        for tag, pmap, base_id in [
            ("SecVec_Released_0pct", sv_zs_preds, 5000001),
            ("SecVec_Scratch_1pct", sv_scr_preds, 3000001),
            ("WS_SecVec_Hybrid_1pct", hyb_preds, 4000001),
            ("WebSpotter_wo_TextEmb_1pct", ws_notext_preds, 2000001),
        ]:
            t0 = time.time()
            parts, ptypes = extract_parts_from_predictions(te_recs, pmap, missed_idx)
            uniq_pairs = list(dict.fromkeys(zip(parts, ptypes)))
            u_parts = [p for p, _ in uniq_pairs]
            u_types = [t for _, t in uniq_pairs]
            clusters, tclusters = cluster_large_dataset(u_parts, u_types, chunk_size=400)
            sigs, vtypes, _ = generate_signatures(clusters, tclusters)
            rules, raw_valid, pruned_fp = build_seclang_rules(sigs, vtypes, start_id=base_id, benign_corpus=benign_train_corpus)
            rules_path = os.path.join(WAF_OUT, f"{ds_low}_{tag}_rules.conf")
            with open(rules_path, "w", encoding="utf-8") as rf:
                rf.write("\n".join(rules) + "\n")

            out_j = os.path.join(WAF_OUT, f"{ds_low}_after_{tag}.json")
            cmd = [
                CORAZA_BIN, "-workers", "4",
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
            summary[ds]["after"][tag] = after
            print(f"    [+{tag:26s}] rules={len(rules):4d} (raw={raw_valid}, pruned={pruned_fp}) Pre={after['precision']:.4f} Rec={after['recall']:.4f} (+{(after['recall']-before['recall'])*100:.1f}pp) F1={after['f1']:.4f} FPR={after['fpr']:.5f}")

    return summary


def run_part_b_overhead_curve():
    print("\n================ PART B: Varying Labeling Overhead Curve (0.5% to 100%, 3 seeds; WebSpotter Fig. 7) ================")
    rates = [0.005, 0.01, 0.1, 0.5, 1.0]
    sv_full = json.load(open(os.path.join(ROOT, "artifacts", "results", "secvec_full_results.json")))
    out = {
        "secvec_pretrained_ctx_full": sv_full["overhead_curve"],
        "strat500_comparison": {},
    }

    for ds in ("FPAD", "FPAD-OOD", "CVE"):
        tr_ds = "FPAD" if ds == "FPAD-OOD" else ds
        tr_recs = load_manifest(tr_ds, "train")
        te_recs = load_manifest(ds, "test")
        te_idx = load_strat500(ds)
        tr_ig, _ = load_attr_map(tr_ds, "train", "ig_all", "abs_dot")
        te_ig, _ = load_attr_map(ds, "test", "ig_all", "abs_dot")
        sv_tr_hp, sv_tr_reqs, _ = load_secvec_httpparam(tr_ds, "train")
        sv_te_hp, sv_te_reqs, _ = load_secvec_httpparam(ds, "test")

        out["strat500_comparison"][ds] = {
            "SecVec_Scratch_128d": {},
            "WS_SecVec_Hybrid": {},
            "WebSpotter_wo_TextEmb": {},
            "SecVec_Released_0pct_ref": sv_full["zero_shot"][ds]["metrics"]["secvec_zs_joint"],
        }
        print(f"\n  --- Dataset: {ds} ---")
        for sr in rates:
            for tag, mode in [
                ("SecVec_Scratch_128d", "secvec_scratch"),
                ("WS_SecVec_Hybrid", "ws_secvec"),
                ("WebSpotter_wo_TextEmb", "ws_wo_text"),
            ]:
                ms = []
                for sd in SEEDS:
                    pm = predict_msu_full(tr_recs, te_recs, tr_ig, te_ig, sv_tr_hp, sv_tr_reqs, sv_te_hp, sv_te_reqs, mode, sr, sd, te_idx)
                    ms.append(eval_predictions_per_req(te_recs, pm))
                agg = {}
                for k in ("precision", "recall", "f1", "acc", "jaccard"):
                    vals = [m[k] for m in ms]
                    agg[k] = float(np.mean(vals))
                    agg[f"{k}_std"] = float(np.std(vals))
                out["strat500_comparison"][ds][tag][str(sr)] = agg
            s1 = out["strat500_comparison"][ds]["SecVec_Scratch_128d"][str(sr)]["f1"]
            s2 = out["strat500_comparison"][ds]["WS_SecVec_Hybrid"][str(sr)]["f1"]
            s3 = out["strat500_comparison"][ds]["WebSpotter_wo_TextEmb"][str(sr)]["f1"]
            print(f"    sr={sr*100:5.1f}% | SecVec-Scr={s1:.4f} | WS+SecVec={s2:.4f} | WS-wo-Text={s3:.4f}")
    return out


def run_part_c_csic_boundary():
    print("\n================ PART C: CSIC 2010 Boundary Diagnosis (Syntactic Attacks vs Business-Schema Anomalies) ================")
    csic_test = os.path.join(WS_DIR, "datasets", "CSIC", "test.jsonl")
    # Evaluate Coraza PL1 on CSIC test
    tmp_out = os.path.join(OUT_DIR, "_tmp_coraza_CSIC_test.json")
    subprocess.run([CORAZA_BIN, "-test", csic_test, "-out", tmp_out, "-workers", "4"], check=True)
    coraza_csic = json.load(open(tmp_out))
    os.remove(tmp_out)

    # Syntactic vs business-schema breakdown of CSIC attack test set
    recs = load_manifest("CSIC", "test")
    sv_det = json.load(open(os.path.join(ROOT, "artifacts", "secvec", "CSIC_detect_bench.json")))
    fair = json.load(open(os.path.join(ROOT, "artifacts", "results", "secvec_fair_results.json")))
    tcnn = json.load(open(os.path.join(ROOT, "artifacts", "results", "textcnn_summary_clean.json")))["CSIC"]

    # Classify each CSIC attack MSU into syntactic injection vs form/business anomaly
    syn_pat = re.compile(
        r"(?i)(select\s|union\s|drop\s+table|insert\s+into|or\s+['\"]?\d+['\"]?=['\"]?\d+|--|\bscript\b|alert\s*\(|onerror|onload|\.\./|\.\.\\|/etc/passwd|cmd\.exe|\|\||;|\$\(|<\s*svg|<\s*img|\bexec\b|\bwaitfor\b|%27|%3c|%3e|%00|%0d%0a|\bjavascript:|\bvbscript:|\biframe\b|\bfromcharcode\b|'\s*or\s*'|\"\s*or\s*\")"
    )
    syn_cnt = biz_cnt = 0
    for r in recs:
        atk_msus = [m for m, g in zip(r["msus"], r["gt"]) if g == 1]
        joined = " ".join(atk_msus)
        if syn_pat.search(joined):
            syn_cnt += 1
        else:
            biz_cnt += 1

    out = {
        "total_test_attacks": len(recs),
        "syntactic_attack_count": syn_cnt,
        "business_anomaly_count": biz_cnt,
        "syntactic_ratio": syn_cnt / max(1, len(recs)),
        "business_ratio": biz_cnt / max(1, len(recs)),
        "Coraza_CRS4_PL1": coraza_csic,
        "SecVec_Released": sv_det["alert_only"],
        "SecVec_HTTPMulti_Scratch": fair["request_detection"]["clean"]["scratch"]["CSIC"],
        "TextCNN_WebSpotter": tcnn["test_metrics"],
    }
    print(f"  [CSIC Breakdown] total_attacks={len(recs)} | syntactic={syn_cnt} ({syn_cnt/len(recs)*100:.1f}%) | business/schema={biz_cnt} ({biz_cnt/len(recs)*100:.1f}%)")
    print(f"  [CSIC Coraza PL1] Pre={coraza_csic['precision']:.4f} Rec={coraza_csic['recall']:.4f} F1={coraza_csic['f1']:.4f} FPR={coraza_csic['fpr']:.4f}")
    print(f"  [CSIC SecVec-Rel] Pre={sv_det['alert_only']['precision']:.4f} Rec={sv_det['alert_only']['recall']:.4f} F1={sv_det['alert_only']['f1']:.4f} FPR={sv_det['alert_only']['fpr']:.4f}")
    return out


def main():
    t0 = time.time()
    out_path = os.path.join(OUT_DIR, "exp6_waf_and_overhead.json")
    out = {}
    out["part_a_waf_rules"] = run_part_a_waf_rules()
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    out["part_b_overhead_curve"] = run_part_b_overhead_curve()
    out["part_c_csic_boundary"] = run_part_c_csic_boundary()
    out["total_wall_sec"] = time.time() - t0
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Exp 6 completed in {out['total_wall_sec']:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
