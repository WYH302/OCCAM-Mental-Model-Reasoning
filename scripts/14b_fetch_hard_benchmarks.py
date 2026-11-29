#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 14B (CPU-Only, 0.00 GB GPU VRAM):
Downloads & standardizes 3 official frontier reasoning benchmarks for Surgery 7:
  1. AIME 2024 (N=30, competition Olympiad math, integer answers 0..999)
  2. AMC 2023  (N=40, competition high-school math)
  3. GPQA-Diamond (N=198, PhD-level scientific 4-way multiple choice)
Total: N=268 official frontier test problems, strictly checked for 0.00% 13-gram overlap
against OCCAM-2K training seeds.
"""
import json
import os
import random
import re
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SYNTH_PATH = BASE_DIR / "data" / "synthesized_pairs" / "synthesized_pairs_1600.jsonl"
OUT_DIR = BASE_DIR / "data" / "hard_benchmarks"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "hard_frontier_3suites.jsonl"


def fetch_hf_parquet_rows(dataset_id: str, config: str = "default", split: str = "train", limit: int = 500):
    """Uses HF Datasets Server API (no login needed, works cleanly through proxy/mirrors!)."""
    rows = []
    offset = 0
    while offset < limit:
        length = min(100, limit - offset)
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={urllib.request.quote(dataset_id)}"
            f"&config={urllib.request.quote(config)}"
            f"&split={urllib.request.quote(split)}"
            f"&offset={offset}&length={length}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "OCCAM-Research/1.0"})
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        batch = [r["row"] for r in data.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
        if len(batch) < length:
            break
    return rows


def try_fetch_suite(candidates):
    last_err = None
    for ds_id, cfg, sp in candidates:
        try:
            rows = fetch_hf_parquet_rows(ds_id, cfg, sp, limit=400)
            if rows:
                print(f"  [Fetched] {ds_id} ({cfg}/{sp}) -> {len(rows)} rows")
                return ds_id, rows
        except Exception as e:
            last_err = e
            print(f"  [Fallback] {ds_id} ({cfg}/{sp}) failed: {e}")
    raise RuntimeError(f"All candidates failed; last error: {last_err}")


def ngrams_13(text: str):
    toks = re.findall(r"[a-z0-9]+", text.lower())
    if len(toks) < 13:
        return set()
    return {" ".join(toks[i : i + 13]) for i in range(len(toks) - 12)}


def main():
    if OUT_PATH.exists():
        cur = [json.loads(ln) for ln in OUT_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(cur) >= 260:
            print(f"[Cached] {OUT_PATH} already has {len(cur)} frontier problems.")
            return

    all_items = []

    # 1. AIME 2024 (N=30)
    print("\n--- Fetching AIME 2024 ---")
    _, aime_rows = try_fetch_suite([
        ("HuggingFaceH4/aime_2024", "default", "train"),
        ("Maxwell-Jia/AIME_2024", "default", "train"),
        ("AI-MO/aimo-validation-aime", "default", "train"),
    ])
    for i, r in enumerate(aime_rows[:30]):
        q = str(r.get("problem") or r.get("Problem") or r.get("question") or "").strip()
        ans = str(r.get("answer") or r.get("Answer") or "").strip()
        all_items.append({
            "uid": f"AIME24_{r.get('id', i)}",
            "benchmark": "AIME-2024",
            "split_group": "Hard_Frontier",
            "question": q,
            "ground_truth": ans,
            "metadata": {"type": "math_int"},
        })

    # 2. AMC 2023 (N=40)
    print("\n--- Fetching AMC 2023 ---")
    _, amc_rows = try_fetch_suite([
        ("math-ai/amc23", "default", "test"),
        ("knoveleng/AMC-23", "default", "train"),
        ("AI-MO/aimo-validation-amc", "default", "train"),
    ])
    for i, r in enumerate(amc_rows[:40]):
        q = str(r.get("question") or r.get("problem") or "").strip()
        ans = str(r.get("answer") or "").strip()
        all_items.append({
            "uid": f"AMC23_{r.get('id', i)}",
            "benchmark": "AMC-2023",
            "split_group": "Hard_Frontier",
            "question": q,
            "ground_truth": ans,
            "metadata": {"type": "math_expr"},
        })

    # 3. GPQA-Diamond (N=198)
    print("\n--- Fetching GPQA-Diamond ---")
    _, gpqa_rows = try_fetch_suite([
        ("fingertap/GPQA-Diamond", "default", "test"),
        ("hendrydong/gpqa_diamond", "default", "test"),
        ("Idavidrein/gpqa", "gpqa_diamond", "train"),
    ])
    rng = random.Random(2026)
    for i, r in enumerate(gpqa_rows):
        if "question" in r and "answer" in r and str(r["answer"]).strip() in ("A", "B", "C", "D"):
            q = str(r["question"]).strip()
            ans = str(r["answer"]).strip()
        elif "Question" in r and "Correct Answer" in r:
            choices = [
                (str(r["Correct Answer"]).strip(), True),
                (str(r["Incorrect Answer 1"]).strip(), False),
                (str(r["Incorrect Answer 2"]).strip(), False),
                (str(r["Incorrect Answer 3"]).strip(), False),
            ]
            rng.shuffle(choices)
            letters = ["A", "B", "C", "D"]
            ans = next(letters[idx] for idx, (_, is_c) in enumerate(choices) if is_c)
            opt_block = "\n".join(f"({letters[idx]}) {txt}" for idx, (txt, _) in enumerate(choices))
            q = f"{str(r['Question']).strip()}\n\nOptions:\n{opt_block}\nRespond with the single option letter (A, B, C, or D)."
        else:
            q = str(r.get("question") or r.get("problem") or "").strip()
            ans = str(r.get("answer") or r.get("solution") or "").strip()
        all_items.append({
            "uid": f"GPQA_D_{i:03d}",
            "benchmark": "GPQA-Diamond",
            "split_group": "Hard_Frontier",
            "question": q,
            "ground_truth": ans,
            "metadata": {"type": "mcq4"},
        })

    # Strict 13-gram decontamination check against all 1,570 OCCAM-2K training seeds
    train_rows = [json.loads(ln) for ln in SYNTH_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    train_13 = set()
    for tr in train_rows:
        train_13 |= ngrams_13(tr["question"])

    overlaps = 0
    for it in all_items:
        if ngrams_13(it["question"]) & train_13:
            overlaps += 1
    assert overlaps == 0, f"13-gram overlap detected with OCCAM-2K: {overlaps}"

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for it in all_items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    counts = {}
    for it in all_items:
        counts[it["benchmark"]] = counts.get(it["benchmark"], 0) + 1
    print(f"\n[STAGE 14B COMPLETE] Saved {len(all_items)} frontier test items -> {OUT_PATH}")
    print(f"  Breakdown: {counts} | 13-gram overlap with OCCAM-2K: {overlaps} (0.00%)")


if __name__ == "__main__":
    main()
