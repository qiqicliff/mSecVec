#!/usr/bin/env python3
"""
Fast 4-Process Parallel Post-Perturbation Attribution Audit for Table III & Fig. 3.
(Exact match with Table II-right perturbations across Wild-GitHub, FPAD, FPAD-OOD, CVE.)
"""
import json
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import random
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import torch
import torch.nn.functional as F
from captum.attr import LayerIntegratedGradients
from sklearn.ensemble import RandomForestClassifier

ROOT = "/root/.zrk/r26secvec"
WS_DIR = os.path.join(ROOT, "WebSpotter")
EVAL_DIR = os.path.join(ROOT, "secvec_eval")
FRAMED = os.path.join(EVAL_DIR, "datasets", "framed")
OUT_JSON = os.path.join(ROOT, "mSecVec", "results", "faithfulness_attribution_audit.json")
GO_AUDIT_DIR = os.path.join(ROOT, "mSecVec", "scripts", "faithfulness_audit")
GO_AUDIT_BIN = "/tmp/faithfulness_audit_bin"

sys.path.insert(0, WS_DIR)
sys.path.insert(0, os.path.join(WS_DIR, "localization", "post_explain"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from core.inputter import RequestInfo
from train_webspotter_textcnn import FastTextCNN, load_fast_textcnn
from localization.post_explain.explain import initialize_tokenizer, tokens_to_padded_indices

FRAME_HDR = struct.Struct(">IBI")
SEEDS = [42, 123, 888]


def ensure_go_bin():
    for fn in ("go.mod", "go.sum"):
        dst = os.path.join(GO_AUDIT_DIR, fn)
        if not os.path.exists(dst):
            shutil.copy2(os.path.join(ROOT, "mSecVec", "scripts", "native_explain_audit", fn), dst)
    subprocess.run(
        ["/usr/local/go/bin/go", "build", "-tags", "minirehs_regions", "-o", GO_AUDIT_BIN, "."],
        cwd=GO_AUDIT_DIR,
        check=True,
    )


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


def load_manifest(ds, sp):
    with open(os.path.join(ROOT, "artifacts", "manifests", f"{ds}_{sp}_attacks.jsonl")) as f:
        return [json.loads(line) for line in f]


def load_strat500(ds):
    return json.load(open(os.path.join(ROOT, "artifacts", "manifests", f"{ds}_test_strat500_idx.json")))


def load_ig_abs_dot(ds, sp):
    d = json.load(open(os.path.join(ROOT, "artifacts", "ws_attrs", "clean", f"{ds}_{sp}_ig_all.json")))
    return {row[0]: row[3] for row in d["results"]}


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


def rebuild_webspotter_seed888_preds():
    keys = json.load(open(os.path.join(ROOT, "mSecVec", "results", "nomic_strat500_keys.json")))
    nomic_map = {k: i for i, k in enumerate(keys)}
    nomic_arr = np.load(os.path.join(ROOT, "mSecVec", "results", "nomic_strat500_cache.npz"))["embs"]
    tr_recs_map = {"FPAD": load_manifest("FPAD", "train"), "CVE": load_manifest("CVE", "train")}
    ws_preds = {}
    seed = SEEDS[-1]
    for ds in ("FPAD", "FPAD-OOD", "CVE"):
        tr_ds = "FPAD" if ds == "FPAD-OOD" else ds
        tr_recs = tr_recs_map[tr_ds]
        te_recs = load_manifest(ds, "test")
        te_idx = load_strat500(ds)
        ig_tr = load_ig_abs_dot(tr_ds, "train")
        ig_te = load_ig_abs_dot(ds, "test")

        rng = random.Random(seed)
        np_rng = np.random.RandomState(seed)
        k_req = max(1, int(round(len(tr_recs) * 0.01)))
        chosen = rng.sample(range(len(tr_recs)), min(k_req, len(tr_recs)))

        def build_X(recs, idxs, sc_map):
            rows, offs, cur = [], {}, 0
            for idx in idxs:
                msus = recs[idx]["msus"][1:]
                n_m = len(msus)
                if n_m == 0:
                    offs[idx] = (cur, cur)
                    continue
                ss = score_sort_features(sc_map[idx], k=10)
                em = np.vstack([nomic_arr[nomic_map[t]] for t in msus])
                rows.append(np.hstack([ss, em]))
                offs[idx] = (cur, cur + n_m)
                cur += n_m
            return np.vstack(rows).astype(np.float32), offs

        X_tr_all, tr_offs = build_X(tr_recs, chosen, ig_tr)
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
        clf = RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=seed)
        clf.fit(X_tr_all[np.array(sel)[perm]], y[perm])
        X_te_all, te_offs = build_X(te_recs, te_idx, ig_te)
        p_all = clf.predict(X_te_all)
        ws_preds[ds] = {idx: [0] + p_all[te_offs[idx][0] : te_offs[idx][1]].tolist() for idx in te_idx}
    return ws_preds


def _ig_http_worker(args):
    ckpt_path, items = args
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    net, _, _, _, _ = load_fast_textcnn(ckpt_path)
    net.eval()
    lig = LayerIntegratedGradients(net, net.embedding, multiply_by_inputs=True)
    out = []
    for ids_del, pd, del_cat, ids_ins, pi, ins_cat in items:
        t_del = torch.tensor(ids_del, dtype=torch.long).unsqueeze(0)
        t_ins = torch.tensor(ids_ins, dtype=torch.long).unsqueeze(0)
        ad = lig.attribute(t_del, target=pd, n_steps=15, internal_batch_size=15).sum(dim=-1).squeeze(0).abs().detach().numpy()
        td = float(ad.sum()) + 1e-12
        del_cat_a = np.asarray(del_cat)
        d1 = float(ad[del_cat_a == 1].sum()) / td
        d2 = float(ad[del_cat_a == 2].sum()) / td
        d3 = float(ad[del_cat_a == 3].sum()) / td

        ai = lig.attribute(t_ins, target=pi, n_steps=15, internal_batch_size=15).sum(dim=-1).squeeze(0).abs().detach().numpy()
        ti = float(ai.sum()) + 1e-12
        ins_cat_a = np.asarray(ins_cat)
        i1 = float(ai[ins_cat_a == 1].sum()) / ti
        i2 = float(ai[ins_cat_a == 2].sum()) / ti
        i3 = float(ai[ins_cat_a == 3].sum()) / ti
        out.append((pd, d1, d2, d3, i1, i2, i3))
    return out


def _ig_wild_worker(args):
    ckpt_path, chunk = args
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    net = FastTextCNN(**ckpt["model_args"])
    net.load_state_dict(ckpt["model"])
    net.eval()
    c2i = ckpt["c2i"]
    unk = c2i["<UNK>"]
    max_len = int(ckpt["max_len"])
    space_id = c2i.get(" ", 0)
    lig = LayerIntegratedGradients(net, net.embedding, multiply_by_inputs=True)
    out = []
    for do_ig, t in chunk:
        ids = [c2i.get(ch, unk) for ch in t[:max_len]]
        if len(ids) < 6:
            ids += [0] * (6 - len(ids))
        x = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
        with torch.no_grad():
            pred_cls = int(net(x).argmax(dim=1).item())
        if pred_cls == 0:
            continue
        attrs0 = lig.attribute(x, target=pred_cls, n_steps=25, internal_batch_size=25).sum(dim=-1).squeeze(0).abs().detach().numpy()
        thr = float(attrs0.mean() + attrs0.std())
        mask = attrs0 >= thr
        if not np.any(mask):
            mask[int(np.argmax(attrs0))] = True
        ids_del = [space_id if mask[j] else ids[j] for j in range(len(ids))]
        ids_ins = [ids[j] if mask[j] else space_id for j in range(len(ids))]
        ids_blk = [space_id] * len(ids)
        x_del = torch.tensor(ids_del, dtype=torch.long).unsqueeze(0)
        x_ins = torch.tensor(ids_ins, dtype=torch.long).unsqueeze(0)
        x_blk = torch.tensor(ids_blk, dtype=torch.long).unsqueeze(0)
        with torch.no_grad():
            ld, li, lb = net(x_del), net(x_ins), net(x_blk)
            pd = int(ld.argmax(dim=1).item())
            pi = int(li.argmax(dim=1).item())
            pb = int(lb.argmax(dim=1).item())
            pr_ins = float(1.0 - F.softmax(li, dim=1)[0, 0].item())
            pr_blk = float(1.0 - F.softmax(lb, dim=1)[0, 0].item())
        ig_rec = None
        if do_ig:
            ad = lig.attribute(x_del, target=pd, n_steps=15, internal_batch_size=15).sum(dim=-1).squeeze(0).abs().detach().numpy()
            td = float(ad.sum()) + 1e-12
            ai = lig.attribute(x_ins, target=pi, n_steps=15, internal_batch_size=15).sum(dim=-1).squeeze(0).abs().detach().numpy()
            ti = float(ai.sum()) + 1e-12
            ig_rec = (float(ad[~mask].sum()) / td, float(ad[mask].sum()) / td, float(ai[mask].sum()) / ti, float(ai[~mask].sum()) / ti)
        out.append((pd, pi, pb, pr_ins, pr_blk, ig_rec))
    return out


def audit_webspotter_wild():
    t0 = time.time()
    ho_meta = json.load(open(os.path.join(FRAMED, "wild_holdout_meta.json")))["records"]
    texts = []
    with open(os.path.join(FRAMED, "wild_holdout.bin"), "rb") as f:
        while True:
            hdr = f.read(9)
            if not hdr:
                break
            _, _, n = FRAME_HDR.unpack(hdr)
            texts.append(f.read(n).decode("utf-8", errors="replace"))
    atk_idx = [i for i, r in enumerate(ho_meta) if r["y"] == 1]
    sample_atk = random.Random(42).sample(atk_idx, min(300, len(atk_idx)))
    items = [(i < 100, texts[idx]) for i, idx in enumerate(sample_atk)]
    ckpt_path = os.path.join(ROOT, "mSecVec", "results", "models", "textcnn_wild_mc.pth")
    chunks = [items[w::4] for w in range(4)]
    rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for part in ex.map(_ig_wild_worker, [(ckpt_path, c) for c in chunks]):
            rows.extend(part)

    n_eval = len(rows)
    del_flip = ins_keep = blk_alert = 0
    del_ben_true = del_ben_wl = del_mal_res = del_mal_bias = 0
    ins_mal_true = ins_mal_art = ins_ben_drop = 0
    blk_p_sum = ins_drop_sum = 0.0
    ig_ins_kept, ig_ins_sp, ig_del_ben_ctx, ig_del_ben_sp, ig_del_mal_ctx, ig_del_mal_sp = [], [], [], [], [], []
    for pd, pi, pb, pr_ins, pr_blk, ig_rec in rows:
        blk_is_atk = pb > 0
        if blk_is_atk:
            blk_alert += 1
        blk_p_sum += pr_blk
        if pd == 0:
            del_flip += 1
            if not blk_is_atk:
                del_ben_true += 1
            else:
                del_ben_wl += 1
            if ig_rec:
                ig_del_ben_ctx.append(ig_rec[0]); ig_del_ben_sp.append(ig_rec[1])
        else:
            if blk_is_atk:
                del_mal_bias += 1
            else:
                del_mal_res += 1
            if ig_rec:
                ig_del_mal_ctx.append(ig_rec[0]); ig_del_mal_sp.append(ig_rec[1])
        if pi > 0:
            ins_keep += 1
            if pr_ins > 1e-6:
                ins_drop_sum += max(0.0, pr_ins - pr_blk) / pr_ins
            if not blk_is_atk:
                ins_mal_true += 1
            else:
                ins_mal_art += 1
            if ig_rec:
                ig_ins_kept.append(ig_rec[2]); ig_ins_sp.append(ig_rec[3])
        else:
            ins_ben_drop += 1

    res = {
        "evaluated": n_eval,
        "del_flip_rate": del_flip / max(1, n_eval),
        "ins_keep_rate": ins_keep / max(1, n_eval),
        "blank_space_alert_rate": blk_alert / max(1, n_eval),
        "blank_space_mean_prob": blk_p_sum / max(1, n_eval),
        "del_benign_true_innocence": del_ben_true,
        "del_benign_spurious_wl": del_ben_wl,
        "del_mal_residual_payload": del_mal_res,
        "del_mal_spurious_bias": del_mal_bias,
        "ins_mal_true_payload_keep": ins_mal_true,
        "ins_mal_spurious_mask_art": ins_mal_art,
        "ins_benign_drop": ins_ben_drop,
        "ins_mal_causal_prob_drop": ins_drop_sum / max(1, ins_keep),
        "ig_ins_kept_token_share": float(np.mean(ig_ins_kept)) if ig_ins_kept else 0.0,
        "ig_ins_mask_space_share": float(np.mean(ig_ins_sp)) if ig_ins_sp else 0.0,
        "ig_del_ben_ctx_share": float(np.mean(ig_del_ben_ctx)) if ig_del_ben_ctx else 0.0,
        "ig_del_ben_space_share": float(np.mean(ig_del_ben_sp)) if ig_del_ben_sp else 0.0,
        "ig_del_mal_ctx_share": float(np.mean(ig_del_mal_ctx)) if ig_del_mal_ctx else 0.0,
        "ig_del_mal_space_share": float(np.mean(ig_del_mal_sp)) if ig_del_mal_sp else 0.0,
    }
    print(f"[WS Wild] ({time.time()-t0:.1f}s) eval={n_eval} DelFlip={res['del_flip_rate']:.4f} (TrueBen={del_ben_true}, WLBen={del_ben_wl}, ResMal={del_mal_res}, BiasMal={del_mal_bias}) "
          f"| InsKeep={res['ins_keep_rate']:.4f} (TruePay={ins_mal_true}, MaskArt={ins_mal_art}) | IG x_ins: kept={res['ig_ins_kept_token_share']*100:.1f}%, space={res['ig_ins_mask_space_share']*100:.1f}%")
    return res


def audit_webspotter_http(ws_preds):
    out = {}
    for ds in ("FPAD", "FPAD-OOD", "CVE"):
        t0 = time.time()
        ckpt_ds = "FPAD" if ds == "FPAD-OOD" else ds
        ckpt_path = os.path.join(ROOT, "artifacts", "ws_models", f"textcnn-{ckpt_ds}-clean.pth")
        net, w2i, _, args_d, _ = load_fast_textcnn(ckpt_path)
        net.eval()
        max_len = int(args_d.get("max_len", 700))
        tok = initialize_tokenizer("fpad" if ds == "FPAD-OOD" else ds.lower(), "char")
        recs = load_manifest(ds, "test")
        pmap = ws_preds[ds]

        neut_req = RequestInfo(method="GET", url="/x?k=1", body="", headers="", label=0)
        neut_toks, _ = tok(neut_req)
        neut_ids = tokens_to_padded_indices(neut_toks, w2i, max_len)
        with torch.no_grad():
            l_neut = net(torch.tensor(neut_ids).unsqueeze(0))
            neut_is_atk = int(l_neut.argmax(dim=1).item()) != 0
            neut_prob = float(1.0 - F.softmax(l_neut, dim=1)[0, 0].item())

        # Batch forward pass over ALL 500 requests (instant!)
        all_orig, all_del, all_ins, all_dng, all_blk, meta_list = [], [], [], [], [], []
        for idx, pred_mask in pmap.items():
            rec = recs[idx]
            gt = rec["gt"]
            req = RequestInfo(method=rec["method"], url=rec["url"], body=rec["body"], headers=rec.get("headers", ""), label=rec["label"])
            token_list, alignment = tok(req)
            del_tokens, ins_tokens, dng_tokens, blk_tokens = [], [], [], []
            del_cat, ins_cat = [], []
            has_gt_kept = False
            for m_i, (_, chars) in enumerate(alignment):
                is_pred = (m_i < len(pred_mask) and pred_mask[m_i] == 1)
                is_gt = (m_i < len(gt) and gt[m_i] == 1)
                if is_pred and is_gt:
                    has_gt_kept = True
                L_c = len(chars)
                blk_tokens.extend([" "] * L_c)
                if is_pred:
                    del_tokens.extend([" "] * L_c); ins_tokens.extend(chars)
                    del_cat.extend([3] * L_c); ins_cat.extend([1 if is_gt else 2] * L_c)
                else:
                    del_tokens.extend(chars); ins_tokens.extend([" "] * L_c)
                    del_cat.extend([1 if is_gt else 2] * L_c); ins_cat.extend([3] * L_c)
                dng_tokens.extend([" "] * L_c if (is_pred or is_gt) else chars)
            del_cat = (del_cat[:max_len] + [3] * max_len)[:max_len]
            ins_cat = (ins_cat[:max_len] + [3] * max_len)[:max_len]
            all_orig.append(tokens_to_padded_indices(token_list, w2i, max_len))
            all_del.append(tokens_to_padded_indices(del_tokens, w2i, max_len))
            all_ins.append(tokens_to_padded_indices(ins_tokens, w2i, max_len))
            all_dng.append(tokens_to_padded_indices(dng_tokens, w2i, max_len))
            all_blk.append(tokens_to_padded_indices(blk_tokens, w2i, max_len))
            meta_list.append((has_gt_kept, del_cat, ins_cat))

        with torch.no_grad():
            lo = net(torch.tensor(all_orig, dtype=torch.long))
            ld = net(torch.tensor(all_del, dtype=torch.long))
            li = net(torch.tensor(all_ins, dtype=torch.long))
            ldng = net(torch.tensor(all_dng, dtype=torch.long))
            lb = net(torch.tensor(all_blk, dtype=torch.long))
            p0s = lo.argmax(dim=1).numpy()
            pds = ld.argmax(dim=1).numpy()
            pis = li.argmax(dim=1).numpy()
            pdngs = ldng.argmax(dim=1).numpy()
            pbs = lb.argmax(dim=1).numpy()
            pr_ins_all = (1.0 - F.softmax(li, dim=1)[:, 0]).numpy()
            pr_blk_all = (1.0 - F.softmax(lb, dim=1)[:, 0]).numpy()

        n_eval = del_flip = ins_keep = blk_alert = ins_gt_ov = 0
        del_ben_true_sp = del_ben_wl_sp = del_mal_res = del_mal_bias = 0
        del_ben_true_neut = del_ben_wl_neut = 0
        ins_mal_true_sp = ins_mal_art_sp = ins_ben_drop = 0
        ins_mal_true_neut = ins_mal_art_neut = 0
        blk_p_sum = drop_sp_sum = drop_neut_sum = 0.0
        ig_jobs = []

        for i in range(len(meta_list)):
            if int(p0s[i]) == 0:
                continue
            n_eval += 1
            pd, pi, pdng, pb = int(pds[i]), int(pis[i]), int(pdngs[i]), int(pbs[i])
            pr_ins, pr_blk = float(pr_ins_all[i]), float(pr_blk_all[i])
            has_gt_kept, del_cat, ins_cat = meta_list[i]
            blk_is_atk = (pb != 0)
            if blk_is_atk:
                blk_alert += 1
            blk_p_sum += pr_blk

            if pd == 0:
                del_flip += 1
                if not blk_is_atk: del_ben_true_sp += 1
                else: del_ben_wl_sp += 1
                if not neut_is_atk: del_ben_true_neut += 1
                else: del_ben_wl_neut += 1
            else:
                if pdng == 0: del_mal_res += 1
                else: del_mal_bias += 1

            if pi != 0:
                ins_keep += 1
                if has_gt_kept: ins_gt_ov += 1
                if pr_ins > 1e-6:
                    drop_sp_sum += max(0.0, pr_ins - pr_blk) / pr_ins
                    drop_neut_sum += max(0.0, pr_ins - neut_prob) / pr_ins
                if not blk_is_atk: ins_mal_true_sp += 1
                else: ins_mal_art_sp += 1
                if not neut_is_atk: ins_mal_true_neut += 1
                else: ins_mal_art_neut += 1
            else:
                ins_ben_drop += 1

            if len(ig_jobs) < 80:
                ig_jobs.append((all_del[i], pd, del_cat, all_ins[i], pi, ins_cat))

        ig_del_ben_gt, ig_del_ben_ctx, ig_del_ben_mp = [], [], []
        ig_del_mal_gt, ig_del_mal_ctx, ig_del_mal_mp = [], [], []
        ig_ins_gt, ig_ins_ben, ig_ins_mp = [], [], []
        chunks = [ig_jobs[w::4] for w in range(4)]
        with ProcessPoolExecutor(max_workers=4) as ex:
            for part in ex.map(_ig_http_worker, [(ckpt_path, c) for c in chunks]):
                for pd, d1, d2, d3, i1, i2, i3 in part:
                    if pd == 0:
                        ig_del_ben_gt.append(d1); ig_del_ben_ctx.append(d2); ig_del_ben_mp.append(d3)
                    else:
                        ig_del_mal_gt.append(d1); ig_del_mal_ctx.append(d2); ig_del_mal_mp.append(d3)
                    ig_ins_gt.append(i1); ig_ins_ben.append(i2); ig_ins_mp.append(i3)

        dres = {
            "evaluated": n_eval,
            "del_flip_rate": del_flip / max(1, n_eval),
            "ins_keep_rate": ins_keep / max(1, n_eval),
            "blank_space_alert_rate": blk_alert / max(1, n_eval),
            "blank_space_mean_prob": blk_p_sum / max(1, n_eval),
            "neutral_http_alert": neut_is_atk,
            "neutral_http_prob": neut_prob,
            "space_baseline": {
                "del_benign_true_innocence": del_ben_true_sp,
                "del_benign_spurious_wl": del_ben_wl_sp,
                "del_mal_residual_payload": del_mal_res,
                "del_mal_spurious_bias": del_mal_bias,
                "ins_mal_true_payload_keep": ins_mal_true_sp,
                "ins_mal_spurious_mask_art": ins_mal_art_sp,
                "ins_benign_drop": ins_ben_drop,
                "ins_mal_causal_prob_drop": drop_sp_sum / max(1, ins_keep),
            },
            "neutral_http_baseline": {
                "del_benign_true_innocence": del_ben_true_neut,
                "del_benign_spurious_wl": del_ben_wl_neut,
                "del_mal_residual_payload": del_mal_res,
                "del_mal_spurious_bias": del_mal_bias,
                "ins_mal_true_payload_keep": ins_mal_true_neut,
                "ins_mal_spurious_mask_art": ins_mal_art_neut,
                "ins_benign_drop": ins_ben_drop,
                "ins_mal_causal_prob_drop": drop_neut_sum / max(1, ins_keep),
            },
            "ins_kept_gt_overlap_rate": ins_gt_ov / max(1, ins_keep),
            "ig_direct_shares_n80": {
                "ins_gt_mal": float(np.mean(ig_ins_gt)) if ig_ins_gt else 0.0,
                "ins_kept_benign": float(np.mean(ig_ins_ben)) if ig_ins_ben else 0.0,
                "ins_mask_pad": float(np.mean(ig_ins_mp)) if ig_ins_mp else 0.0,
                "del_ben_n": len(ig_del_ben_ctx),
                "del_ben_gt_mal": float(np.mean(ig_del_ben_gt)) if ig_del_ben_gt else 0.0,
                "del_ben_ctx": float(np.mean(ig_del_ben_ctx)) if ig_del_ben_ctx else 0.0,
                "del_ben_mask_pad": float(np.mean(ig_del_ben_mp)) if ig_del_ben_mp else 0.0,
                "del_mal_n": len(ig_del_mal_ctx),
                "del_mal_gt_mal": float(np.mean(ig_del_mal_gt)) if ig_del_mal_gt else 0.0,
                "del_mal_ctx": float(np.mean(ig_del_mal_ctx)) if ig_del_mal_ctx else 0.0,
                "del_mal_mask_pad": float(np.mean(ig_del_mal_mp)) if ig_del_mal_mp else 0.0,
            },
        }
        out[ds] = dres
        ig = dres["ig_direct_shares_n80"]
        print(f"[WS {ds}] ({time.time()-t0:.1f}s) eval={n_eval} DelFlip={dres['del_flip_rate']:.4f} InsKeep={dres['ins_keep_rate']:.4f} | blank_sp={dres['blank_space_alert_rate']*100:.1f}% neut_http={neut_prob:.4f}")
        print(f"  Space-base Del: TrueBen={del_ben_true_sp}, WLBen={del_ben_wl_sp}, ResMal={del_mal_res}, BiasMal={del_mal_bias} | Ins: TruePay={ins_mal_true_sp}, MaskArt={ins_mal_art_sp}")
        print(f"  NeutHTTP   Del: TrueBen={del_ben_true_neut}, WLBen={del_ben_wl_neut}, ResMal={del_mal_res}, BiasMal={del_mal_bias} | Ins: TruePay={ins_mal_true_neut}, MaskArt={ins_mal_art_neut}")
        print(f"  IG x_ins: GT_Mal={ig['ins_gt_mal']*100:.1f}%, KeptBen={ig['ins_kept_benign']*100:.1f}%, Mask/Pad={ig['ins_mask_pad']*100:.1f}%")
        print(f"  IG x_del(Ben n={ig['del_ben_n']}): ResGT={ig['del_ben_gt_mal']*100:.1f}%, BenCtx={ig['del_ben_ctx']*100:.1f}%, Mask/Pad={ig['del_ben_mask_pad']*100:.1f}%")
        print(f"  IG x_del(Mal n={ig['del_mal_n']}): ResGT={ig['del_mal_gt_mal']*100:.1f}%, BenCtx={ig['del_mal_ctx']*100:.1f}%, Mask/Pad={ig['del_mal_mask_pad']*100:.1f}%")
    return out


def audit_secvec_http():
    out = {}
    faith_dir = os.path.join(ROOT, "artifacts", "faithfulness")
    neutral_raw = build_raw_http("GET", "/x?k=1", "", "")
    for ds in ("FPAD", "FPAD-OOD", "CVE"):
        recs_full = load_manifest(ds, "test")
        strat_idx = load_strat500(ds)
        orig_rows = [json.loads(ln) for ln in open(os.path.join(faith_dir, f"{ds}_orig.jsonl"))]
        del_rows = [json.loads(ln) for ln in open(os.path.join(faith_dir, f"{ds}_del.jsonl"))]
        ins_rows = [json.loads(ln) for ln in open(os.path.join(faith_dir, f"{ds}_ins.jsonl"))]
        batch = [("neutral", neutral_raw)]
        for i, idx in enumerate(strat_idx):
            ro, rd, ri = orig_rows[i], del_rows[i], ins_rows[i]
            r_man = recs_full[idx]
            url_m, body_m, hdr_m = ro["url"], ro["body"], ro.get("headers") or ""
            for j, g in enumerate(r_man["gt"]):
                if g != 1:
                    continue
                for tk in (r_man["raw_msus"][j], r_man["msus"][j]):
                    if not tk:
                        continue
                    for cand in (tk, tk.lstrip("/")):
                        if not cand:
                            continue
                        if cand in body_m: body_m = body_m.replace(cand, "x=1")
                        if cand in url_m: url_m = url_m.replace(cand, "/x" if cand.startswith("/") else "x=1")
                        if hdr_m and cand in hdr_m: hdr_m = hdr_m.replace(cand, "X-Mask: 1")
            batch.append((f"{i}:orig", build_raw_http(ro["method"], ro["url"], ro["body"], ro.get("headers", ""))))
            batch.append((f"{i}:del", build_raw_http(rd["method"], rd["url"], rd["body"], rd.get("headers", ""))))
            batch.append((f"{i}:ins", build_raw_http(ri["method"], ri["url"], ri["body"], ri.get("headers", ""))))
            batch.append((f"{i}:del_nogt", build_raw_http(ro["method"], url_m, body_m, hdr_m)))
        with tempfile.TemporaryDirectory() as td:
            p_in, p_out = os.path.join(td, "in.jsonl"), os.path.join(td, "out.jsonl")
            with open(p_in, "w") as f:
                for k, raw in batch:
                    f.write(json.dumps({"k": k, "raw": raw}) + "\n")
            subprocess.run([GO_AUDIT_BIN, "-mode", "http-batch", "-in", p_in, "-out", p_out, "-workers", "4"], check=True)
            res_map = {r["k"]: r for r in (json.loads(ln) for ln in open(p_out) if ln.strip())}

        neut = res_map["neutral"]
        neut_is_atk, neut_risk = bool(neut["alert"]), float(neut["risk"])
        n_eval = del_flip = ins_keep = 0
        del_ben_true = del_ben_wl = del_mal_res = del_mal_bias = 0
        ins_mal_true = ins_mal_art = ins_ben_drop = 0
        ins_prim_cnt = del_mal_prim_cnt = 0
        ins_atk_share_sum = ins_wb3_sum = ins_drop_sum = 0.0
        for i in range(len(strat_idx)):
            r0 = res_map[f"{i}:orig"]
            if not r0["alert"]:
                continue
            n_eval += 1
            rd, ri, rdng = res_map[f"{i}:del"], res_map[f"{i}:ins"], res_map[f"{i}:del_nogt"]
            if not rd["alert"]:
                del_flip += 1
                if not neut_is_atk: del_ben_true += 1
                else: del_ben_wl += 1
            else:
                if rd["has_atk_prim"]: del_mal_prim_cnt += 1
                if not rdng["alert"]: del_mal_res += 1
                else: del_mal_bias += 1
            if ri["alert"]:
                ins_keep += 1
                if ri["has_atk_prim"]: ins_prim_cnt += 1
                ins_atk_share_sum += ri["atk_drv_share"]
                ins_wb3_sum += ri["wb_top3_share"]
                if ri["risk"] > 1e-6:
                    ins_drop_sum += max(0.0, ri["risk"] - neut_risk) / ri["risk"]
                if not neut_is_atk: ins_mal_true += 1
                else: ins_mal_art += 1
            else:
                ins_ben_drop += 1
        dres = {
            "evaluated": n_eval,
            "del_flip_rate": del_flip / max(1, n_eval),
            "ins_keep_rate": ins_keep / max(1, n_eval),
            "neutral_http_alert": neut_is_atk,
            "neutral_http_risk": neut_risk,
            "del_benign_true_innocence": del_ben_true,
            "del_benign_spurious_wl": del_ben_wl,
            "del_mal_residual_payload": del_mal_res,
            "del_mal_spurious_bias": del_mal_bias,
            "del_mal_atk_prim_rate": del_mal_prim_cnt / max(1, n_eval - del_flip),
            "ins_mal_true_payload_keep": ins_mal_true,
            "ins_mal_spurious_mask_art": ins_mal_art,
            "ins_benign_drop": ins_ben_drop,
            "ins_mal_atk_prim_active_rate": ins_prim_cnt / max(1, ins_keep),
            "ins_mal_wb_atk_driver_share": ins_atk_share_sum / max(1, ins_keep),
            "ins_mal_wb_top3_share": ins_wb3_sum / max(1, ins_keep),
            "ins_mal_causal_risk_drop": ins_drop_sum / max(1, ins_keep),
        }
        out[ds] = dres
        print(f"[SV {ds}] eval={n_eval} DelFlip={dres['del_flip_rate']:.4f} (TrueBen={del_ben_true}, WLBen={del_ben_wl}, ResMal={del_mal_res}, BiasMal={del_mal_bias}) "
              f"| InsKeep={dres['ins_keep_rate']:.4f} (TruePay={ins_mal_true}, MaskArt={ins_mal_art}, Drop={ins_ben_drop})")
    return out


def main():
    t0 = time.time()
    torch.set_num_threads(1)
    ensure_go_bin()
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        wild_sv_json = tf.name
    subprocess.run([GO_AUDIT_BIN, "-mode", "wild", "-in", os.path.join(FRAMED, "wild_holdout.bin"), "-out", wild_sv_json], check=True)
    sv_wild = json.load(open(wild_sv_json))
    os.unlink(wild_sv_json)
    sv_http = audit_secvec_http()
    ws_wild = audit_webspotter_wild()
    ws_preds = rebuild_webspotter_seed888_preds()
    ws_http = audit_webspotter_http(ws_preds)
    full = {"SecVec": {"Wild-GitHub": sv_wild, **sv_http}, "WebSpotter": {"Wild-GitHub": ws_wild, **ws_http}, "wall_sec": time.time() - t0}
    with open(OUT_JSON, "w") as f:
        json.dump(full, f, indent=2)
    print(f"\n[DONE] Saved to {OUT_JSON} in {full['wall_sec']:.1f}s")


if __name__ == "__main__":
    main()
