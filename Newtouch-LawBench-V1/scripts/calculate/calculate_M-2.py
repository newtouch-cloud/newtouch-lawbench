#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluate pre-generated LLM responses on open-ended QA with semantic scoring.

Usage:
  pip install -r requirements.txt
  python evaluate_open_gen.py --eval /path/to/predictions.jsonl --out_dir ./eval_out

Optional:
  --embed_model shibing624/text2vec-base-chinese   # embedding model (or local path)
  --max_items 1000
  --no_embed   # force fallback without sentence-transformers
  --progress_every 50  # print progress every K items
"""
import os, sys, json, math, argparse, re, unicodedata, time
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np

def try_import_st():
    import importlib
    try:
        return importlib.import_module("sentence_transformers")
    except Exception:
        return None

def normalize_text(s: str) -> str:
    if not isinstance(s, str): return ""
    s = unicodedata.normalize("NFKC", s).strip()
    s = re.sub(r"\s+", " ", s)
    return s

def split_keywords_zh(text: str, k: int = 8) -> List[str]:
    """
    Extract up to k Chinese keywords from a reference text.
    Prefers jieba if available; falls back to character bigrams.
    Robust to environments without jieba and avoids unstable sort keys.
    """
    toks = []
    try:
        import jieba  # type: ignore
        toks = [t.strip() for t in jieba.lcut(text) if t and t.strip()]
        # filter pure punctuations and very short tokens
        toks = [t for t in toks if len(t) >= 2 and not re.fullmatch(r"[，,。；;：:、!！?？\"…()\[\]\{\}]+", t)]
    except Exception:
        pass

    if not toks:
        # fallback: character bigrams
        t = re.sub(r"\s+", "", text)
        toks = [t[i:i+2] for i in range(max(0, len(t)-1))]

    # de-dup while preserving first occurrence order
    seen, uniq = set(), []
    for t in toks:
        if t not in seen:
            seen.add(t)
            uniq.append(t)

    if not uniq:
        return []

    # sort by length desc, then by original order using a precomputed index map
    order = {tok: idx for idx, tok in enumerate(uniq)}
    uniq.sort(key=lambda x: (-len(x), order.get(x, 10**9)))
    return uniq[:k]

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a) + 1e-8
    nb = np.linalg.norm(b) + 1e-8
    return float(np.dot(a, b) / (na * nb))

def safe_mean(xs: List[float]) -> float:
    return float(np.mean(xs)) if xs else 0.0

def load_embedder(name_or_path: str):
    ST = try_import_st()
    if ST is None:
        print("[WARN] sentence-transformers not found; will fallback to token-overlap similarity.", file=sys.stderr)
        return None
    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer(name_or_path, device="cpu")
    return emb

def embed_texts(emb_model, texts: List[str]) -> np.ndarray:
    if emb_model is None:
        dim = 1024
        vecs = []
        for t in texts:
            v = np.zeros(dim, dtype=np.float32)
            for w in re.findall(r"\w+|[\u4e00-\u9fa5]", t):
                h = hash(w) % dim
                v[h] += 1.0
            vecs.append(v)
        return np.vstack(vecs)
    return emb_model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)

def s_emb(ans: str, ref: str, emb_model) -> float:
    a, r = normalize_text(ans), normalize_text(ref)
    vecs = embed_texts(emb_model, [a, r])
    return cosine_sim(vecs[0], vecs[1])

def s_kw(ans: str, ref: str) -> float:
    ref_norm = normalize_text(ref)
    ans_norm = normalize_text(ans)
    kws = split_keywords_zh(ref_norm, k=8)
    if not kws:
        return 1.0 if len(ans_norm) >= 1 else 0.0
    hits = sum(1 for kw in kws if kw in ans_norm)
    return hits / len(kws)

def s_fmt(ans: str, min_len=8, max_len=160) -> float:
    ans = ans.strip()
    if not ans: return 0.0
    L = len(ans)
    base = 1.0 if (min_len <= L <= max_len) else 0.6
    sents = re.split(r"[。.!！?？]", ans)
    sents = [s for s in sents if s.strip()]
    sent_bonus = 1.0 if len(sents) <= 2 else 0.7
    return base * sent_bonus

def overall_score(ans: str, ref: str, emb_model):
    se = s_emb(ans, ref, emb_model)
    sk = s_kw(ans, ref)
    sf = s_fmt(ans)
    score = 0.4*se + 0.5*sk + 0.1*sf
    return {"S_emb": se, "S_kw": sk, "S_fmt": sf, "Score": score}

def load_eval(path: Path):
    """
    Load evaluation data from JSONL file with format:
    {"question": "...", "ground_truth": "...", "model_response": "..."}
    """
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            q = obj.get("question", "").strip()
            gt = obj.get("ground_truth", "").strip()
            mr = obj.get("model_response", "").strip()
            if q and gt and mr:
                items.append({
                    "question": q,
                    "answer": gt,  # ground_truth as reference answer
                    "pred": mr     # model_response as prediction
                })
    return items

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", type=str, required=True, help="path to eval jsonl with ground_truth and model_response")
    ap.add_argument("--out_dir", type=str, required=True, help="output directory")
    ap.add_argument("--embed_model", type=str, default="shibing624/text2vec-base-chinese")
    ap.add_argument("--no_embed", action="store_true", help="force disable sentence-transformers and use hash BOW fallback")
    ap.add_argument("--max_items", type=int, default=None, help="limit number of items to evaluate")
    ap.add_argument("--progress_every", type=int, default=50, help="print progress every K items")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scored_path = out_dir / "scored_predictions.jsonl"
    report_path = out_dir / "report.csv"

    items = load_eval(Path(args.eval))
    if args.max_items and len(items) > args.max_items:
        items = items[:args.max_items]

    # Load embedder (or fallback disabled)
    emb_model = None if (args.no_embed or str(args.embed_model).lower() in {"none","off","disable"}) else load_embedder(args.embed_model)

    # Scoring loop (no model generation needed)
    n = len(items)
    stats_sum = {"S_emb":0.0, "S_kw":0.0, "S_fmt":0.0, "Score":0.0}
    t0 = time.time()

    with open(scored_path, "w", encoding="utf-8") as f:
        for i, it in enumerate(items, 1):
            pred = it["pred"]
            ref = it["answer"]
            
            metrics = overall_score(pred, ref, emb_model)
            stats_sum["S_emb"] += metrics["S_emb"]
            stats_sum["S_kw"]  += metrics["S_kw"]
            stats_sum["S_fmt"] += metrics["S_fmt"]
            stats_sum["Score"] += metrics["Score"]

            f.write(json.dumps({
                "idx": i,
                "question": it["question"],
                "ground_truth": ref,
                "model_response": pred,
                **metrics
            }, ensure_ascii=False) + "\n")
            if i % 10 == 0: f.flush()

            if args.progress_every and (i % args.progress_every == 0 or i == n):
                elapsed = time.time() - t0
                mean_S = stats_sum["Score"]/i
                print(f"[PROGRESS] {i}/{n} | mean Score={mean_S:.4f} | elapsed={elapsed:.1f}s", flush=True)

    # Final report
    mean_Semb = stats_sum["S_emb"]/n if n else 0.0
    mean_Skw  = stats_sum["S_kw"]/n  if n else 0.0
    mean_Sfmt = stats_sum["S_fmt"]/n if n else 0.0
    mean_S    = stats_sum["Score"]/n if n else 0.0
    import csv
    with open(report_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["N","mean_Score","mean_S_emb","mean_S_kw","mean_S_fmt"])
        writer.writerow([n, f"{mean_S:.4f}", f"{mean_Semb:.4f}", f"{mean_Skw:.4f}", f"{mean_Sfmt:.4f}"])

    print(f"[DONE] Saved scored predictions -> {scored_path}")
    print(f"[DONE] Saved report -> {report_path}")
    print(f"[STATS] N={n} | Score={mean_S:.4f} (S_emb={mean_Semb:.4f}, S_kw={mean_Skw:.4f}, S_fmt={mean_Sfmt:.4f})")

if __name__ == "__main__":
    main()