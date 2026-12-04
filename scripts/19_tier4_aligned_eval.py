#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 19 (Tier-4 Aligned Protocol Evaluation for Pillar B: Qwen3-8B & Pillar C: Meta-Llama-3.1-8B-Instruct):
Fixes the prompt-suffix alignment bug caught during raw-trace auditing of Stage 16/18, so EVERY backbone
across the entire paper (Qwen2.5-3B, Qwen2.5-7B, DeepSeek-R1-7B, Qwen3-8B, Meta-Llama-3.1-8B-Instruct)
is evaluated under the 100% IDENTICAL standardized task-format wrapper (`strip_direct_only_clause` +
`build_task_format_suffix`) used during both self-distillation/training and `04a_vllm_eval_runner.py`.

Zero retraining needed: all native self-distilled LoRA checkpoints from Stage 18 were already trained on
the aligned wrapper and emit authentic `<cog_router>...</cog_router><cog_trace>...</cog_trace><answer>...</answer>`
traces once evaluated with the matching wrapper!

Stages:
  1. `eval_llama31_aligned`:
     - Refits 4,096-dim Llama-3.1-8B prefill linear gate with aligned prompts on BOTH train and test.
     - Evaluates `Llama31-8B-Base-Aligned` (fair `zeroshot_cot` baseline matching `Base-7B`), plus
       `OCCAM-Llama31-8B-Native-{SFT,SimPO,DecWiSE-f25,DecWiSE-f15}-Aligned` (zero system prompt!)
       and their Single-Engine Adaptive combinations on all N=4,526 core + N=268 frontier hard items.
  2. `eval_qwen3_aligned`:
     - Evaluates `Qwen3-8B-NoThink-Aligned` (fair `/no_think` baseline with aligned suffix),
       `OCCAM-Qwen3-8B-CrossDistill-SimPO-Aligned` (old Qwen2.5-distilled teacher control!), and
       `OCCAM-Qwen3-8B-Native-{SFT,SimPO,DecWiSE-f25,DecWiSE-f15}-Aligned` (native process-filtered
       self-distillation!) plus Single-Engine Adaptive combinations on all N=4,526 core + N=268 hard items.
  3. `all`: runs both stages in isolated OS subprocesses for 100% CUDA memory reclamation.
"""
import argparse
import collections
import gc
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"

import numpy as np
import torch
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils_grader import grade_prediction

eval_mod = importlib.import_module("04a_vllm_eval_runner")
s1_mod = importlib.import_module("14_tier2_s1_s2_s5_s7")
t3_mod = importlib.import_module("16_tier3_qwen3_8b_suite")
t4_mod = importlib.import_module("18_tier4_generalization_and_distill")

BASE_DIR = Path(__file__).resolve().parent.parent
SPLITS_DIR = BASE_DIR / "data" / "final_splits"
HARD_PATH = BASE_DIR / "data" / "hard_benchmarks" / "hard_frontier_3suites.jsonl"
TIER3_DATA = BASE_DIR / "data" / "tier3_qwen3"
TIER4_DATA = BASE_DIR / "data" / "tier4_generalization"
CKPT_ROOT = BASE_DIR / "outputs" / "checkpoints_occam"
TRACES_DIR = BASE_DIR / "outputs" / "eval_traces"
ASSETS_DIR = BASE_DIR / "outputs" / "paper_assets"
MODELS_ROOT = Path("./models")
SUMMARY_PATH = ASSETS_DIR / "tier4_aligned_summary.json"


def cleanup_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def load_jsonl(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def save_jsonl(path: Path, rows: List[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def update_summary(section: str, payload: dict):
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8")) if SUMMARY_PATH.exists() else {}
    data[section] = payload
    SUMMARY_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def aligned_user_question(item: dict) -> str:
    """Idempotent standardized prompt matching `04a_vllm_eval_runner.py` and training seeds."""
    q = item.get("question", item.get("prompt", ""))
    if "<answer>" in q and "wrap ONLY" in q:
        return q.strip()
    return eval_mod.strip_direct_only_clause(q) + eval_mod.build_task_format_suffix(item)


def build_chat_prompt(tok, item: dict, family: str, mode: str = "occam_zero_prompt", thinking: bool = False) -> str:
    q_full = aligned_user_question(item)
    msgs = []
    if mode == "zeroshot_cot":
        msgs.append({
            "role": "system",
            "content": "Think step by step to solve the problem, then conclude your final answer inside <answer>...</answer>.",
        })
    msgs.append({"role": "user", "content": q_full})
    if family == "qwen3":
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def paired_mcnemar_p(rows_a: List[dict], rows_b: List[dict], uids: set = None) -> float:
    ma = {r["uid"]: bool(r["correct"]) for r in rows_a if (uids is None or r["uid"] in uids)}
    mb = {r["uid"]: bool(r["correct"]) for r in rows_b if (uids is None or r["uid"] in uids)}
    n10 = sum(1 for u in ma if ma[u] and not mb[u])
    n01 = sum(1 for u in ma if (not ma[u]) and mb[u])
    if n10 + n01 == 0:
        return 1.0
    return float(binomtest(min(n10, n01), n10 + n01, 0.5, alternative="two-sided").pvalue)


def summarize_8bm_audited(trace_id: str, kv_mib_per_tok: float) -> dict:
    rows = load_jsonl(TRACES_DIR / f"{trace_id}.jsonl")
    by_bm = collections.defaultdict(list)
    for r in rows:
        by_bm[r["benchmark"]].append(r)
    bacc = {bm: round(100.0 * np.mean([r["correct"] for r in rs]), 2) for bm, rs in by_bm.items()}
    rt_bm = {bm: round(100.0 * np.mean(["<cog_router>" in r.get("output", "") for r in rs]), 1) for bm, rs in by_bm.items()}
    an_bm = {bm: round(100.0 * np.mean(["<answer>" in r.get("output", "") for r in rs]), 1) for bm, rs in by_bm.items()}
    id_rows = [r for r in rows if r.get("split_group") == "ID"]
    fr4_bms = ["CLadder", "BBH-Hard", "ARC-Challenge", "LogiQA"]
    ood_bms = ["GSM8K", "FOLIO", "StrategyQA"]
    avg_tok_id = float(np.mean([r["tokens"] for r in id_rows]))
    avg_tok_all = float(np.mean([r["tokens"] for r in rows]))
    pct_router = round(100.0 * np.mean(["<cog_router>" in r.get("output", "") for r in rows]), 2)
    pct_answer = round(100.0 * np.mean(["<answer>" in r.get("output", "") for r in rows]), 2)
    res = {
        "n_items": len(rows),
        "micro_id_acc": round(100.0 * np.mean([r["correct"] for r in id_rows]), 2),
        "macro_id_acc": round(float(np.mean([bacc[b] for b in fr4_bms + ["MATH-500"]])), 2),
        "framing_macro_acc": round(float(np.mean([bacc[b] for b in fr4_bms])), 2),
        "macro_ood_acc": round(float(np.mean([bacc[b] for b in ood_bms])), 2),
        "micro_all_acc": round(100.0 * np.mean([r["correct"] for r in rows]), 2),
        "avg_tokens_id": round(avg_tok_id, 1),
        "avg_tokens_all": round(avg_tok_all, 1),
        "kv_cache_mb_id": round(avg_tok_id * kv_mib_per_tok, 1),
        "pct_router_all": pct_router,
        "pct_answer_all": pct_answer,
        "router_rate_by_bm": rt_bm,
        "answer_rate_by_bm": an_bm,
        "benchmark_acc": bacc,
    }
    print(
        f"  [8BM] {trace_id:<44} | ID={res['micro_id_acc']:5.2f} Fr4={res['framing_macro_acc']:5.2f} "
        f"OOD={res['macro_ood_acc']:5.2f} All8={res['micro_all_acc']:5.2f} | TokID={res['avg_tokens_id']:6.1f} "
        f"KV={res['kv_cache_mb_id']:5.1f}MiB | Rtr={pct_router:5.1f}% Ans={pct_answer:5.1f}% | "
        f"CL={bacc['CLadder']:4.1f} BBH={bacc['BBH-Hard']:4.1f} ARC={bacc['ARC-Challenge']:4.1f} "
        f"Logi={bacc['LogiQA']:4.1f} MATH={bacc['MATH-500']:4.1f} GSM={bacc['GSM8K']:4.1f} "
        f"FOL={bacc['FOLIO']:4.1f} Str={bacc['StrategyQA']:4.1f}",
        flush=True,
    )
    return res


def summarize_hard_audited(trace_name: str) -> dict:
    rows = load_jsonl(TRACES_DIR / f"HARD_{trace_name}.jsonl")
    by_bm = collections.defaultdict(list)
    for r in rows:
        by_bm[r["benchmark"]].append(r)
    res = {
        bm: {
            "acc": round(100.0 * np.mean([r["correct"] for r in rs]), 2),
            "avg_tokens": round(float(np.mean([r["tokens"] for r in rs])), 1),
        }
        for bm, rs in by_bm.items()
    }
    res["overall_acc"] = round(100.0 * np.mean([r["correct"] for r in rows]), 2)
    res["overall_tokens"] = round(float(np.mean([r["tokens"] for r in rows])), 1)
    res["pct_router"] = round(100.0 * np.mean(["<cog_router>" in r.get("output", "") for r in rows]), 1)
    res["pct_answer"] = round(100.0 * np.mean(["<answer>" in r.get("output", "") for r in rows]), 1)
    print(
        f"  [HARD] {trace_name:<43} | AIME24={res['AIME-2024']['acc']:5.1f}% AMC23={res['AMC-2023']['acc']:5.1f}% "
        f"GPQA-D={res['GPQA-Diamond']['acc']:5.1f}% | All={res['overall_acc']:5.1f}% Tok={res['overall_tokens']:6.1f} "
        f"| Rtr={res['pct_router']:4.1f}% Ans={res['pct_answer']:4.1f}%",
        flush=True,
    )
    return res


# =========================================================================
# STAGE 1: META-LLAMA-3.1-8B-INSTRUCT (ALIGNED PROTOCOL — PILLAR C)
# =========================================================================
def run_eval_llama31_aligned(test_items: List[dict], hard_items: List[dict], min_free_gb: float = 19.5):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    mdir = MODELS_ROOT / "Meta-Llama-3.1-8B-Instruct"
    gate_path = TIER4_DATA / "llama31_prefill_gate_aligned.json"

    # 1. Fit 4,096-dim prefill linear gate with 100% aligned prompts on BOTH train and test
    if not gate_path.exists():
        print("\n" + "=" * 78)
        print("[STAGE 19-C1] Fitting Aligned 4K Prefill Gate on Meta-Llama-3.1-8B-Instruct")
        print("=" * 78, flush=True)
        t4_mod.wait_for_truly_idle_vram(min_free_gb=min_free_gb, poll_sec=30, stable_checks=2)
        seeds = t4_mod.load_locked_seeds()
        tok = AutoTokenizer.from_pretrained(str(mdir), trust_remote_code=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        mdl = AutoModelForCausalLM.from_pretrained(
            str(mdir), dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda", trust_remote_code=True
        )
        mdl.eval()

        def extract_hid(items_list: List[dict], bs: int = 8) -> np.ndarray:
            feats = []
            with torch.no_grad():
                for i in range(0, len(items_list), bs):
                    txts = [build_chat_prompt(tok, it, family="llama3", mode="occam_zero_prompt") for it in items_list[i : i + bs]]
                    enc = tok(txts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
                    out = mdl.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
                    feats.append(out.last_hidden_state[:, -1, :].float().cpu().numpy())
            return np.concatenate(feats, axis=0)

        t0 = time.perf_counter()
        X_tr = extract_hid(seeds)
        y_tr = np.array([1 if s["regime"] == "Symbolic_Rollout" else 0 for s in seeds])
        X_te8 = extract_hid(test_items)
        X_teh = extract_hid(hard_items)
        wall_s = time.perf_counter() - t0
        del mdl
        cleanup_gpu()

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
        best_c, best_f1 = 0.05, 0.0
        for c in (0.01, 0.05, 0.2, 1.0):
            f1 = float(np.mean(cross_val_score(LogisticRegression(C=c, max_iter=500, random_state=2026), X_tr, y_tr, cv=cv, scoring="f1")))
            if f1 > best_f1:
                best_f1, best_c = f1, c
        clf = LogisticRegression(C=best_c, max_iter=500, random_state=2026).fit(X_tr, y_tr)
        p8 = clf.predict(X_te8).tolist()
        ph = clf.predict(X_teh).tolist()
        sr8 = collections.defaultdict(list)
        for it, pr in zip(test_items, p8):
            sr8[it["benchmark"]].append(pr)
        srh = collections.defaultdict(list)
        for it, pr in zip(hard_items, ph):
            srh[it["benchmark"]].append(pr)
        payload = {
            "train_5fold_cv_f1_pct": round(100.0 * best_f1, 2), "best_C": best_c, "extract_sec": round(wall_s, 1),
            "sym_rate_8bm": {b: round(100.0 * np.mean(v), 1) for b, v in sorted(sr8.items())},
            "sym_rate_hard": {b: round(100.0 * np.mean(v), 1) for b, v in sorted(srh.items())},
            "preds_8bm": {it["uid"]: ("Symbolic_Rollout" if pr == 1 else "Structural_Framing") for it, pr in zip(test_items, p8)},
            "preds_hard": {it["uid"]: ("Symbolic_Rollout" if pr == 1 else "Structural_Framing") for it, pr in zip(hard_items, ph)},
        }
        gate_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"  [Aligned Llama-3.1 Gate] CV-F1={payload['train_5fold_cv_f1_pct']}% | 8BM={payload['sym_rate_8bm']} | HARD={payload['sym_rate_hard']}", flush=True)

    # 2. Evaluate Base + all 4 OCCAM Llama-3.1 checkpoints in ONE vLLM engine load
    ckpts = [
        ("OCCAM-Llama31-8B-Native-SFT-Aligned", CKPT_ROOT / "OCCAM-Llama31-8B-Native-SFT", 991),
        ("OCCAM-Llama31-8B-Native-SimPO-Aligned", CKPT_ROOT / "OCCAM-Llama31-8B-Native-SimPO", 992),
        ("OCCAM-Llama31-8B-Native-DecWiSE-f25-Aligned", CKPT_ROOT / "OCCAM-Llama31-8B-Native-DecWiSE-f25", 993),
        ("OCCAM-Llama31-8B-Native-DecWiSE-f15-Aligned", CKPT_ROOT / "OCCAM-Llama31-8B-Native-DecWiSE-f15", 994),
    ]
    need_base8 = not eval_mod.trace_file_complete("Llama31-8B-Base-Aligned", len(test_items))
    need_baseh = not eval_mod.trace_file_complete("HARD_Llama31-8B-Base-Aligned", len(hard_items))
    need_any = need_base8 or need_baseh or any(
        (not eval_mod.trace_file_complete(nm, len(test_items)))
        or (not eval_mod.trace_file_complete(f"HARD_{nm}", len(hard_items)))
        for nm, _, _ in ckpts
    )

    if need_any:
        print("\n" + "=" * 78)
        print("[STAGE 19-C2] Aligned vLLM Eval: Meta-Llama-3.1-8B-Instruct Base + 4 OCCAM Adapters")
        print("=" * 78, flush=True)
        tok = AutoTokenizer.from_pretrained(str(mdir), trust_remote_code=True)
        util = s1_mod.safe_vllm_util(min_free_gb=min_free_gb, default_cap=0.83, headroom_gb=1.40)
        llm = LLM(
            model=str(mdir), trust_remote_code=True, dtype="bfloat16",
            max_model_len=4096, max_num_batched_tokens=1536, max_num_seqs=32,
            gpu_memory_utilization=util, enable_lora=True, max_loras=4, max_lora_rank=32,
            enable_prefix_caching=True, enforce_eager=True,
        )
        # Fair Base-Llama-3.1-8B using identical zeroshot_cot system prompt as Base-7B / Base-3B!
        if need_base8:
            p_b8 = [build_chat_prompt(tok, it, family="llama3", mode="zeroshot_cot") for it in test_items]
            t3_mod.generate_resumable_chunks(llm, test_items, p_b8, SamplingParams(temperature=0.0, max_tokens=1024), TRACES_DIR / "Llama31-8B-Base-Aligned.jsonl", chunk_size=512)
        if need_baseh:
            p_bh = [build_chat_prompt(tok, it, family="llama3", mode="zeroshot_cot") for it in hard_items]
            t3_mod.generate_resumable_chunks(llm, hard_items, p_bh, SamplingParams(temperature=0.0, max_tokens=1536), TRACES_DIR / "HARD_Llama31-8B-Base-Aligned.jsonl", chunk_size=268, is_hard=True)

        # OCCAM-Llama-3.1-8B using ZERO system prompt (occam_zero_prompt) + aligned task suffix!
        p_o8 = [build_chat_prompt(tok, it, family="llama3", mode="occam_zero_prompt") for it in test_items]
        p_oh = [build_chat_prompt(tok, it, family="llama3", mode="occam_zero_prompt") for it in hard_items]
        sp8 = SamplingParams(temperature=0.0, max_tokens=1024, stop=["</answer>"])
        sph = SamplingParams(temperature=0.0, max_tokens=1536, stop=["</answer>"])
        for nm, cdir, lid in ckpts:
            lr_req = LoRARequest(nm, lid, str(cdir))
            t3_mod.generate_resumable_chunks(llm, test_items, p_o8, sp8, TRACES_DIR / f"{nm}.jsonl", lora_request=lr_req, chunk_size=512, append_close_ans=True)
            t3_mod.generate_resumable_chunks(llm, hard_items, p_oh, sph, TRACES_DIR / f"HARD_{nm}.jsonl", lora_request=lr_req, chunk_size=268, is_hard=True, append_close_ans=True)
        del llm
        cleanup_gpu()

    # 3. Summarize + Single-Engine Adaptive + Paired McNemar Tests
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    b8_rows = load_jsonl(TRACES_DIR / "Llama31-8B-Base-Aligned.jsonl")
    bh_rows = load_jsonl(TRACES_DIR / "HARD_Llama31-8B-Base-Aligned.jsonl")
    b8 = {r["uid"]: r for r in b8_rows}
    bh = {r["uid"]: r for r in bh_rows}
    id_uids = {it["uid"] for it in test_items if it.get("split_group") == "ID"}
    fr4_uids = {it["uid"] for it in test_items if it["benchmark"] in ("CLadder", "BBH-Hard", "ARC-Challenge", "LogiQA")}

    res_8 = {"Llama31-8B-Base-Aligned": summarize_8bm_audited("Llama31-8B-Base-Aligned", kv_mib_per_tok=0.1250)}
    res_h = {"Llama31-8B-Base-Aligned": summarize_hard_audited("Llama31-8B-Base-Aligned")}
    pvals = {}

    for nm, _, _ in ckpts:
        res_8[nm] = summarize_8bm_audited(nm, kv_mib_per_tok=0.1250)
        res_h[nm] = summarize_hard_audited(nm)
        d8_rows = load_jsonl(TRACES_DIR / f"{nm}.jsonl")
        dh_rows = load_jsonl(TRACES_DIR / f"HARD_{nm}.jsonl")
        d8 = {r["uid"]: r for r in d8_rows}
        dh = {r["uid"]: r for r in dh_rows}
        ad8 = [dict(b8[it["uid"]] if gate["preds_8bm"][it["uid"]] == "Symbolic_Rollout" else d8[it["uid"]]) for it in test_items]
        adh = [dict(bh[it["uid"]] if gate["preds_hard"][it["uid"]] == "Symbolic_Rollout" else dh[it["uid"]]) for it in hard_items]
        se_nm = f"{nm}-SingleEngine"
        save_jsonl(TRACES_DIR / f"{se_nm}.jsonl", ad8)
        save_jsonl(TRACES_DIR / f"HARD_{se_nm}.jsonl", adh)
        res_8[se_nm] = summarize_8bm_audited(se_nm, kv_mib_per_tok=0.1250)
        res_h[se_nm] = summarize_hard_audited(se_nm)
        pvals[nm] = {
            "vs_base_id": round(paired_mcnemar_p(d8_rows, b8_rows, id_uids), 6),
            "vs_base_fr4": round(paired_mcnemar_p(d8_rows, b8_rows, fr4_uids), 6),
            "vs_base_all8": round(paired_mcnemar_p(d8_rows, b8_rows), 6),
            "se_vs_base_id": round(paired_mcnemar_p(ad8, b8_rows, id_uids), 6),
            "se_vs_base_fr4": round(paired_mcnemar_p(ad8, b8_rows, fr4_uids), 6),
            "se_vs_base_all8": round(paired_mcnemar_p(ad8, b8_rows), 6),
        }

    update_summary("pillar_c_llama31_aligned", {
        "gate": {k: v for k, v in gate.items() if not k.startswith("preds_")},
        "8bm": res_8,
        "hard": res_h,
        "mcnemar": pvals,
    })


# =========================================================================
# STAGE 2: QWEN3-8B NATIVE SELF-DISTILLATION VS CROSS-DISTILLED (PILLAR B)
# =========================================================================
def run_eval_qwen3_aligned(test_items: List[dict], hard_items: List[dict], min_free_gb: float = 19.5):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    mdir = MODELS_ROOT / "Qwen3-8B"
    ckpts = [
        ("OCCAM-Qwen3-8B-CrossDistill-SimPO-Aligned", CKPT_ROOT / "OCCAM-Qwen3-8B-SingleKing-SimPO", 984),
        ("OCCAM-Qwen3-8B-Native-SFT-Aligned", CKPT_ROOT / "OCCAM-Qwen3-8B-Native-SFT", 986),
        ("OCCAM-Qwen3-8B-Native-SimPO-Aligned", CKPT_ROOT / "OCCAM-Qwen3-8B-Native-SimPO", 987),
        ("OCCAM-Qwen3-8B-Native-DecWiSE-f25-Aligned", CKPT_ROOT / "OCCAM-Qwen3-8B-Native-DecWiSE-f25", 988),
        ("OCCAM-Qwen3-8B-Native-DecWiSE-f15-Aligned", CKPT_ROOT / "OCCAM-Qwen3-8B-Native-DecWiSE-f15", 989),
    ]
    need_nt8 = not eval_mod.trace_file_complete("Qwen3-8B-NoThink-Aligned", len(test_items))
    need_nth = not eval_mod.trace_file_complete("HARD_Qwen3-8B-NoThink-Aligned", len(hard_items))
    need_any = need_nt8 or need_nth or any(
        (not eval_mod.trace_file_complete(nm, len(test_items)))
        or (not eval_mod.trace_file_complete(f"HARD_{nm}", len(hard_items)))
        for nm, _, _ in ckpts
    )

    if need_any:
        print("\n" + "=" * 78)
        print("[STAGE 19-B] Aligned vLLM Eval: Qwen3-8B /no_think + CrossDistill + 4 Native OCCAM Adapters")
        print("=" * 78, flush=True)
        tok = AutoTokenizer.from_pretrained(str(mdir), trust_remote_code=True)
        util = s1_mod.safe_vllm_util(min_free_gb=min_free_gb, default_cap=0.83, headroom_gb=1.40)
        llm = LLM(
            model=str(mdir), trust_remote_code=True, dtype="bfloat16",
            max_model_len=3584, max_num_batched_tokens=1536, max_num_seqs=24,
            gpu_memory_utilization=util, enable_lora=True, max_loras=2, max_lora_rank=32,
            enable_prefix_caching=True, enforce_eager=True,
        )
        p8 = [build_chat_prompt(tok, it, family="qwen3", mode="occam_zero_prompt", thinking=False) for it in test_items]
        ph = [build_chat_prompt(tok, it, family="qwen3", mode="occam_zero_prompt", thinking=False) for it in hard_items]

        if need_nt8:
            t3_mod.generate_resumable_chunks(llm, test_items, p8, SamplingParams(temperature=0.0, max_tokens=1024), TRACES_DIR / "Qwen3-8B-NoThink-Aligned.jsonl", chunk_size=512)
        if need_nth:
            t3_mod.generate_resumable_chunks(llm, hard_items, ph, SamplingParams(temperature=0.0, max_tokens=1536), TRACES_DIR / "HARD_Qwen3-8B-NoThink-Aligned.jsonl", chunk_size=268, is_hard=True)

        sp8 = SamplingParams(temperature=0.0, max_tokens=1024, stop=["</answer>"])
        sph = SamplingParams(temperature=0.0, max_tokens=1536, stop=["</answer>"])
        for nm, cdir, lid in ckpts:
            lr_req = LoRARequest(nm, lid, str(cdir))
            t3_mod.generate_resumable_chunks(llm, test_items, p8, sp8, TRACES_DIR / f"{nm}.jsonl", lora_request=lr_req, chunk_size=512, append_close_ans=True)
            t3_mod.generate_resumable_chunks(llm, hard_items, ph, sph, TRACES_DIR / f"HARD_{nm}.jsonl", lora_request=lr_req, chunk_size=268, is_hard=True, append_close_ans=True)
        del llm
        cleanup_gpu()

    # Summarize + Single-Engine Adaptive (Framing -> OCCAM LoRA ON; Symbolic -> native /think) + Paired McNemar
    gate = json.loads((TIER3_DATA / "qwen3_prefill_gate_preds.json").read_text(encoding="utf-8"))
    th8 = {r["uid"]: r for r in load_jsonl(TRACES_DIR / "Qwen3-8B-Think.jsonl")}
    thh = {r["uid"]: r for r in load_jsonl(TRACES_DIR / "HARD_Qwen3-8B-Think.jsonl")}
    nt8_rows = load_jsonl(TRACES_DIR / "Qwen3-8B-NoThink-Aligned.jsonl")
    nth_rows = load_jsonl(TRACES_DIR / "HARD_Qwen3-8B-NoThink-Aligned.jsonl")
    cross8_rows = load_jsonl(TRACES_DIR / "OCCAM-Qwen3-8B-CrossDistill-SimPO-Aligned.jsonl")
    id_uids = {it["uid"] for it in test_items if it.get("split_group") == "ID"}
    fr4_uids = {it["uid"] for it in test_items if it["benchmark"] in ("CLadder", "BBH-Hard", "ARC-Challenge", "LogiQA")}

    # Also build aligned HybridGate (NoThink-Aligned on Framing + Think on Symbolic)
    nt8_map = {r["uid"]: r for r in nt8_rows}
    nth_map = {r["uid"]: r for r in nth_rows}
    hyb8 = [dict(th8[it["uid"]] if gate["preds_8bm"][it["uid"]] == "Symbolic_Rollout" else nt8_map[it["uid"]]) for it in test_items]
    hybh = [dict(thh[it["uid"]] if gate["preds_hard"][it["uid"]] == "Symbolic_Rollout" else nth_map[it["uid"]]) for it in hard_items]
    save_jsonl(TRACES_DIR / "Qwen3-8B-HybridGate-Aligned.jsonl", hyb8)
    save_jsonl(TRACES_DIR / "HARD_Qwen3-8B-HybridGate-Aligned.jsonl", hybh)

    res_8 = {
        "Qwen3-8B-NoThink-Aligned": summarize_8bm_audited("Qwen3-8B-NoThink-Aligned", kv_mib_per_tok=0.1406),
        "Qwen3-8B-HybridGate-Aligned": summarize_8bm_audited("Qwen3-8B-HybridGate-Aligned", kv_mib_per_tok=0.1406),
    }
    res_h = {
        "Qwen3-8B-NoThink-Aligned": summarize_hard_audited("Qwen3-8B-NoThink-Aligned"),
        "Qwen3-8B-HybridGate-Aligned": summarize_hard_audited("Qwen3-8B-HybridGate-Aligned"),
    }
    pvals = {}

    for nm, _, _ in ckpts:
        res_8[nm] = summarize_8bm_audited(nm, kv_mib_per_tok=0.1406)
        res_h[nm] = summarize_hard_audited(nm)
        d8_rows = load_jsonl(TRACES_DIR / f"{nm}.jsonl")
        dh_rows = load_jsonl(TRACES_DIR / f"HARD_{nm}.jsonl")
        d8 = {r["uid"]: r for r in d8_rows}
        dh = {r["uid"]: r for r in dh_rows}
        sk8 = [dict(th8[it["uid"]] if gate["preds_8bm"][it["uid"]] == "Symbolic_Rollout" else d8[it["uid"]]) for it in test_items]
        skh = [dict(thh[it["uid"]] if gate["preds_hard"][it["uid"]] == "Symbolic_Rollout" else dh[it["uid"]]) for it in hard_items]
        se_nm = f"{nm}-SingleEngine"
        save_jsonl(TRACES_DIR / f"{se_nm}.jsonl", sk8)
        save_jsonl(TRACES_DIR / f"HARD_{se_nm}.jsonl", skh)
        res_8[se_nm] = summarize_8bm_audited(se_nm, kv_mib_per_tok=0.1406)
        res_h[se_nm] = summarize_hard_audited(se_nm)
        pvals[nm] = {
            "vs_nothink_id": round(paired_mcnemar_p(d8_rows, nt8_rows, id_uids), 6),
            "vs_nothink_fr4": round(paired_mcnemar_p(d8_rows, nt8_rows, fr4_uids), 6),
            "vs_nothink_all8": round(paired_mcnemar_p(d8_rows, nt8_rows), 6),
            "vs_cross_id": round(paired_mcnemar_p(d8_rows, cross8_rows, id_uids), 6),
            "vs_cross_all8": round(paired_mcnemar_p(d8_rows, cross8_rows), 6),
            "se_vs_hyb_all8": round(paired_mcnemar_p(sk8, hyb8), 6),
        }

    update_summary("pillar_b_qwen3_aligned", {
        "8bm": res_8,
        "hard": res_h,
        "mcnemar": pvals,
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["eval_llama31_aligned", "eval_qwen3_aligned", "all"])
    parser.add_argument("--min-free-gb", type=float, default=19.5)
    args = parser.parse_args()

    test_items = load_jsonl(SPLITS_DIR / "test_all_8benchmarks.jsonl")
    hard_items = load_jsonl(HARD_PATH)

    if args.stage == "all":
        self_py = str(Path(__file__).resolve())
        for st in ("eval_llama31_aligned", "eval_qwen3_aligned"):
            print(f"\n{'#'*78}\n[STAGE 19 ISOLATED] --stage {st}\n{'#'*78}", flush=True)
            rc = subprocess.run([sys.executable, self_py, "--stage", st, "--min-free-gb", str(args.min_free_gb)]).returncode
            if rc != 0:
                raise RuntimeError(f"Stage {st} failed with rc={rc}")
        print(f"\n[STAGE 19 ALIGNED EVAL COMPLETE] -> {SUMMARY_PATH}", flush=True)
    elif args.stage == "eval_llama31_aligned":
        run_eval_llama31_aligned(test_items, hard_items, args.min_free_gb)
    elif args.stage == "eval_qwen3_aligned":
        run_eval_qwen3_aligned(test_items, hard_items, args.min_free_gb)


if __name__ == "__main__":
    main()
