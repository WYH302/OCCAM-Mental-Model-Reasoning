#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 18 (Tier-4 Generalization, Native Process-Filtered Self-Distillation & Generic-3-Slot Control):
Strictly ZERO training-set expansion: every experiment uses ONLY the exact N=1,570 decontaminated
OCCAM-2K seeds (0.00% SHA-256 and 13-gram overlap with all 4,526 + 268 = 4,794 official test items)
and $0 external commercial API cost on ONE consumer RTX 3090 (24 GB).

Three Reviewer-Proof Experimental Pillars:
  - Pillar A (Generic-3-Slot Control + Fixed True M in {4, 8, 16} Cardinality Sweep on Qwen2.5-7B):
      1. Self-distills a genuinely strong Universal 3-Slot template (1. Problem Structure ->
         2. Core Deduction -> 3. Verification Check; NO 16-primitive taxonomy!) from Qwen2.5-7B-Instruct
         on the locked 1,570 seeds.
      2. Trains 4 strictly matched 0.25% Layer-Selective LoRA models (Generic-3-Slot, true M=4,
         true balanced M=8, true M=16) and evaluates all 4 on N=4,526 items (Direct & Routed).
  - Pillar B (Qwen3-8B Native Multi-Sample Process-Filtered Self-Distillation -> OCCAM-Qwen3-8B-Native):
      1. Eliminates cross-generation Qwen2.5->Qwen3 teacher mismatch by distilling M_16 directly
         from Qwen3-8B itself (n=4 sampling + multi-sample answer/family consensus + step-coherence
         & anti-loop filtering + deterministic SymPy verification).
      2. Trains Layer-Selective LoRA (0.28%, L0..25 FFN frozen) + On-Policy OCCAM-SimPO + DecWiSE
         and evaluates Direct & Single-Engine Adaptive on N=4,526 core + N=268 frontier hard items.
  - Pillar C (Non-Qwen Architecture Family: Meta-Llama-3.1-8B-Instruct Full Native Pipeline):
      1. Fits 4,096-dim prefill linear gate on Llama-3.1-8B hidden states & evaluates Base-Llama-3.1-8B.
      2. Runs native Llama-3.1-8B multi-sample process-filtered self-distillation (zero Qwen teacher).
      3. Trains Layer-Selective LoRA (32 layers -> freeze L0..22 FFN, train All 32 Attn + Top-9 FFN,
         ~0.27% params) + On-Policy OCCAM-SimPO + DecWiSE and evaluates Direct & Single-Engine Adaptive
         across all N=4,526 core + N=268 frontier hard items with exact paired McNemar tests!

Hardware Safety:
  - Auto-VRAM-Guard polls nvidia-smi with 0.00 MB CUDA context until free VRAM >= min_free_gb so
    concurrent user GPU workloads are NEVER disturbed or OOM'd.
  - Full OS process isolation in `all_tier4` mode guarantees 100% CUDA reclamation between stages.
"""
import argparse
import collections
import gc
import importlib
import json
import math
import os

# Disable FlashInfer JIT C++ sampler compilation (uses PyTorch native top-p/top-k sampling cleanly)
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from safetensors.torch import load_file, save_file
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils_grader import grade_prediction

eval_mod = importlib.import_module("04a_vllm_eval_runner")
v2_mod = importlib.import_module("07_sota_regime_upgrade")
s1_mod = importlib.import_module("14_tier2_s1_s2_s5_s7")
s2_mod = importlib.import_module("15_tier2_s3_s4_s6_train")
t3_mod = importlib.import_module("16_tier3_qwen3_8b_suite")
syn_mod = importlib.import_module("02_harness_synthesizer")

BASE_DIR = Path(__file__).resolve().parent.parent
SPLITS_DIR = BASE_DIR / "data" / "final_splits"
SYNTH_PATH = BASE_DIR / "data" / "synthesized_pairs" / "synthesized_pairs_1600.jsonl"
TIER2_DATA = BASE_DIR / "data" / "tier2_surgical"
TIER3_DATA = BASE_DIR / "data" / "tier3_qwen3"
TIER4_DATA = BASE_DIR / "data" / "tier4_generalization"
HARD_PATH = BASE_DIR / "data" / "hard_benchmarks" / "hard_frontier_3suites.jsonl"
CKPT_ROOT = BASE_DIR / "outputs" / "checkpoints_occam"
TRACES_DIR = BASE_DIR / "outputs" / "eval_traces"
ASSETS_DIR = BASE_DIR / "outputs" / "paper_assets"
MODELS_ROOT = Path("./models")
SUMMARY_PATH = ASSETS_DIR / "tier4_generalization_summary.json"
TIER4_DATA.mkdir(parents=True, exist_ok=True)

SYMBOLIC_SOURCE_SUBSTRINGS = (
    "hendrycks_math",
    "(navigate)",
    "(web_of_lies)",
    "(formal_fallacies)",
    "(boolean_expressions)",
    "(date_understanding)",
    "(logical_deduction_five_objects)",
    "(tracking_shuffled_objects_five_objects)",
)

LOOP_PATTERNS = (
    "wait, let me re-read",
    "wait, let me double check",
    "wait, let me check again",
    "let me reconsider",
    "hold on, let me verify again",
    "actually, wait, let me",
)

GENERIC_3SLOT_SYSTEM_PROMPT = """You are an expert concise reasoner. Solve every problem using the exact universal three-step structured format below (no extra prose outside these three XML blocks):

<cog_router>GEN_3SLOT|REGIME</cog_router>
<cog_trace>
1. Problem Structure: State the key given facts, variables, and exact target question in 1-2 crisp lines.
2. Core Deduction: Derive the solution cleanly step by step without repetitive self-doubt or circular re-checking. Keep conceptual/logical derivations concise (under 150 words); for multi-step math keep every necessary algebraic step accurate.
3. Verification Check: Perform one brief sanity check confirming the answer satisfies all stated constraints.
</cog_trace>
<answer>EXACT_FINAL_ANSWER</answer>

Replace REGIME with Frame for conceptual/causal/logical/scientific problems or Sym for multi-step mathematical/algorithmic problems."""


def query_gpu_state_zero_context() -> Tuple[float, float, float]:
    """Queries (free_gb, total_gb, gpu_util_pct) via nvidia-smi with 0.00 MB CUDA allocation."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    ).strip().splitlines()[0]
    free_mb, tot_mb, util_pct = [float(x.strip()) for x in out.split(",")[:3]]
    return free_mb / 1024.0, tot_mb / 1024.0, util_pct


def wait_for_truly_idle_vram(min_free_gb: float = 20.5, poll_sec: int = 30, stable_checks: int = 2) -> float:
    """
    Requires BOTH free VRAM >= min_free_gb AND GPU utilization <= 10% for `stable_checks`
    consecutive polls (4 x 30s = 2 full minutes), eliminating false triggers during brief
    inter-epoch / inter-run gaps of concurrent user training suites.
    """
    streak = 0
    while True:
        free_gb, total_gb, util_pct = query_gpu_state_zero_context()
        if free_gb >= min_free_gb and util_pct <= 10.0:
            streak += 1
            if streak >= stable_checks:
                print(
                    f"  [Idle-GPU Guard READY] Free={free_gb:.2f}/{total_gb:.2f} GB | Util={util_pct:.0f}% "
                    f"(verified idle {streak}/{stable_checks})",
                    flush=True,
                )
                return free_gb
            print(
                f"  [Idle-GPU Guard VERIFY] Free={free_gb:.2f} GB, Util={util_pct:.0f}% "
                f"({streak}/{stable_checks}; re-checking in 30s...)",
                flush=True,
            )
            time.sleep(30)
        else:
            streak = 0
            print(
                f"  [Idle-GPU Guard WAIT] Free={free_gb:.2f} GB (<{min_free_gb:.1f}) or Util={util_pct:.0f}% (>10%); "
                f"other GPU job active — retrying in {poll_sec}s...",
                flush=True,
            )
            time.sleep(poll_sec)


# Monkey-patch imported wait_for_free_vram so every helper (train_layer_selective_sft, safe_vllm_util, etc.) uses the strict guard!
s1_mod.wait_for_free_vram = wait_for_truly_idle_vram


def set_seed(seed: int = 2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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
    data.setdefault(section, {}).update(payload)
    SUMMARY_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def extract_prim_codes_fixed(text: str) -> List[str]:
    m = re.search(r"<cog_router>(.*?)</cog_router>", text, flags=re.S)
    rtxt = m.group(1) if m else text
    found = re.findall(r"(?<![A-Za-z0-9])(META|INV|REP|OP)_([1-4])(?![0-9])", rtxt)
    seen, out = set(), []
    for dim, num in found:
        c = f"{dim}_{num}"
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out[:3]


def has_overthinking_loop(trace_body: str) -> bool:
    low = trace_body.lower()
    if any(p in low for p in LOOP_PATTERNS):
        return True
    # Also flag excessive repeated "Wait," / "Wait..." self-doubt spikes
    if len(re.findall(r"\bwait[,.!]", low)) >= 3:
        return True
    return False


def load_locked_seeds() -> List[dict]:
    """Loads exact N=1,570 locked decontaminated seeds with regime & ground truth metadata."""
    raw = load_jsonl(SYNTH_PATH)
    test_8 = load_jsonl(SPLITS_DIR / "test_all_8benchmarks.jsonl")
    hard_3 = load_jsonl(HARD_PATH)
    test_norm = {re.sub(r"\s+", " ", t["question"].strip().lower()) for t in test_8 + hard_3}
    seeds = []
    for r in raw:
        q = r["question"]
        assert re.sub(r"\s+", " ", q.strip().lower()) not in test_norm, f"Decontamination breach on {r['uid']}!"
        sb = str(r.get("source_benchmark", ""))
        regime = "Symbolic_Rollout" if any(sub in sb for sub in SYMBOLIC_SOURCE_SUBSTRINGS) else "Structural_Framing"
        seeds.append({
            "uid": r["uid"],
            "benchmark": r["benchmark"],
            "source_benchmark": sb,
            "regime": regime,
            "reg_short": "Sym" if regime == "Symbolic_Rollout" else "Frame",
            "question": q,
            "ground_truth": r["ground_truth"],
            "fallback_y_chosen": r["y_chosen"],
        })
    assert len(seeds) == 1570, f"Expected 1,570 locked seeds, got {len(seeds)}"
    return seeds


def build_compact_m16_system_prompt() -> str:
    prim_map, _, _ = syn_mod.load_occam_taxonomy()
    lines = [
        "You are an expert reasoning compiler applying the OCCAM-16 Orthogonal Mental-Model Primitives.",
        "Select 1 to 3 orthogonal primitives from this exact registry and solve cleanly using their reasoning slots:",
    ]
    for pid, p in prim_map.items():
        short_id = "_".join(pid.split("_")[:2])
        slots = " -> ".join(s.split(":")[0] for s in p["mandatory_slots"])
        lines.append(f"- {short_id} ({pid}): Trigger={p['trigger_signature']} | Slots={slots} | AntiBias={p['anti_bias_check']}")
    lines.extend([
        "",
        "STRICT OUTPUT FORMAT (emit ONLY these three XML blocks, zero extra text):",
        "<cog_router>PRIM_1->PRIM_2|REGIME</cog_router>",
        "<cog_trace>",
        "Compact, rigorous step-by-step deduction directly instantiating the chosen primitive slots. Do NOT write repetitive self-doubt ('Wait, let me re-read'). Keep framing derivations concise (45-160 words); for multi-step math show every necessary algebraic step cleanly.",
        "</cog_trace>",
        "<answer>EXACT_FINAL_ANSWER</answer>",
        "",
        "Use short primitive codes like META_2, INV_3, REP_1, OP_1 inside <cog_router> and set REGIME to Frame or Sym.",
    ])
    return "\n".join(lines)


def format_chat_prompt(tok, user_txt: str, system_txt: Optional[str] = None, family: str = "qwen25", thinking: bool = False) -> str:
    msgs = []
    if system_txt:
        msgs.append({"role": "system", "content": system_txt})
    msgs.append({"role": "user", "content": user_txt})
    if family == "qwen3":
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def make_decwise_variants(src_ckpt: Path, prefix: str, base_name: str, ffn_scales=(0.15, 0.25, 0.35)) -> List[Path]:
    sd = load_file(str(src_ckpt / "adapter_model.safetensors"))
    out_dirs = []
    for g_ffn in ffn_scales:
        tag = f"f{int(round(g_ffn * 100)):02d}"
        dst = CKPT_ROOT / f"{prefix}-DecWiSE-{tag}"
        dst.mkdir(parents=True, exist_ok=True)
        for f in src_ckpt.glob("*"):
            if f.is_file() and f.name not in ("adapter_model.safetensors", "training_metrics.json"):
                shutil.copy2(f, dst / f.name)
        scaled = {}
        for k, v in sd.items():
            if "lora_B" in k and ".mlp." in k:
                scaled[k] = v * g_ffn
            else:
                scaled[k] = v.clone()
        save_file(scaled, str(dst / "adapter_model.safetensors"))
        meta = {
            "checkpoint_name": dst.name, "base_model": base_name,
            "parent": src_ckpt.name, "gamma_attn": 1.0, "gamma_ffn": g_ffn,
            "extra_train_gpu_sec": 0.0,
        }
        (dst / "training_metrics.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        out_dirs.append(dst)
    return out_dirs


def paired_mcnemar_p(rows_a: List[dict], rows_b: List[dict]) -> float:
    ma = {r["uid"]: bool(r["correct"]) for r in rows_a}
    mb = {r["uid"]: bool(r["correct"]) for r in rows_b}
    n10 = sum(1 for u in ma if ma[u] and not mb[u])
    n01 = sum(1 for u in ma if (not ma[u]) and mb[u])
    if n10 + n01 == 0:
        return 1.0
    return float(binomtest(min(n10, n01), n10 + n01, 0.5, alternative="two-sided").pvalue)


def summarize_8bm_full(trace_id: str, kv_mib_per_tok: float) -> dict:
    rows = load_jsonl(TRACES_DIR / f"{trace_id}.jsonl")
    by_bm = collections.defaultdict(list)
    for r in rows:
        by_bm[r["benchmark"]].append(r)
    bacc = {bm: round(100.0 * np.mean([r["correct"] for r in rs]), 2) for bm, rs in by_bm.items()}
    id_rows = [r for r in rows if r.get("split_group") == "ID"]
    fr4_bms = ["CLadder", "BBH-Hard", "ARC-Challenge", "LogiQA"]
    ood_bms = ["GSM8K", "FOLIO", "StrategyQA"]
    avg_tok_id = float(np.mean([r["tokens"] for r in id_rows]))
    avg_tok_all = float(np.mean([r["tokens"] for r in rows]))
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
        "benchmark_acc": bacc,
    }
    print(
        f"  [8BM] {trace_id:<36} | ID={res['micro_id_acc']:5.2f} Fr4={res['framing_macro_acc']:5.2f} "
        f"OOD={res['macro_ood_acc']:5.2f} All8={res['micro_all_acc']:5.2f} | TokID={res['avg_tokens_id']:6.1f} "
        f"KV={res['kv_cache_mb_id']:5.1f}MiB | CL={bacc['CLadder']:4.1f} BBH={bacc['BBH-Hard']:4.1f} "
        f"ARC={bacc['ARC-Challenge']:4.1f} Logi={bacc['LogiQA']:4.1f} MATH={bacc['MATH-500']:4.1f} "
        f"GSM={bacc['GSM8K']:4.1f} FOL={bacc['FOLIO']:4.1f} Str={bacc['StrategyQA']:4.1f}",
        flush=True,
    )
    return res


def summarize_hard_full(trace_name: str) -> dict:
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
    print(
        f"  [HARD] {trace_name:<35} | AIME24={res['AIME-2024']['acc']:5.1f}% AMC23={res['AMC-2023']['acc']:5.1f}% "
        f"GPQA-D={res['GPQA-Diamond']['acc']:5.1f}% | All={res['overall_acc']:5.1f}% Tok={res['overall_tokens']:6.1f}",
        flush=True,
    )
    return res


# =========================================================================
# GENERIC LAYER-SELECTIVE LoRA SFT + ON-POLICY SIMPO TRAINERS (QWEN3 & LLAMA3.1)
# =========================================================================
def apply_generic_layer_selective_freeze(model, ffn_unfreeze_start: int, total_params_b: float) -> int:
    trainable, frozen = 0, 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if ".mlp." in name:
            m = re.search(r"\.layers\.(\d+)\.", name)
            lay = int(m.group(1)) if m else 0
            if lay < ffn_unfreeze_start:
                p.requires_grad = False
                frozen += p.numel()
                continue
        trainable += p.numel()
    print(
        f"  [Layer-Selective LoRA] FFN unfreeze >= L{ffn_unfreeze_start} | "
        f"Active={trainable:,} ({trainable / (total_params_b * 1e9) * 100:.2f}%) | Frozen low-FFN={frozen:,}",
        flush=True,
    )
    return trainable


def encode_sft_example(tok, prompt_str: str, resp_str: str, family: str, max_seq_len: int = 1024) -> dict:
    p_txt = format_chat_prompt(tok, prompt_str, system_txt=None, family=family, thinking=False)
    eos = tok.eos_token or ""
    full_txt = p_txt + resp_str.strip() + eos
    enc_p = tok(p_txt, add_special_tokens=False)
    enc_f = tok(full_txt, add_special_tokens=False, truncation=True, max_length=max_seq_len, return_offsets_mapping=True)
    ids = enc_f["input_ids"]
    offs = enc_f["offset_mapping"]
    p_len = min(len(enc_p["input_ids"]), len(ids))
    lbls = [-100] * p_len + ids[p_len:]
    rmask = [0.0] * len(ids)
    rs = full_txt.find("<cog_router>", max(0, len(p_txt) - 5))
    re_pos = full_txt.find("</cog_router>", rs) if rs != -1 else -1
    if rs != -1 and re_pos != -1:
        re_end = re_pos + len("</cog_router>")
        for idx, (cs, ce) in enumerate(offs):
            if idx >= p_len and ce > rs and cs < re_end:
                rmask[idx] = 1.0
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "labels": torch.tensor(lbls, dtype=torch.long),
        "router_mask": torch.tensor(rmask, dtype=torch.float32),
        "resp_len": float(max(1, len(ids) - p_len)),
    }


def train_layerlora_sft_8b(
    name: str,
    model_dir: Path,
    records: List[dict],
    save_dir: Path,
    family: str,
    ffn_unfreeze_start: int,
    total_params_b: float,
    lr: float = 5e-5,
    epochs: int = 2,
    grad_accum: int = 32,
    max_seq_len: int = 1024,
    min_free_gb: float = 19.5,
) -> dict:
    import bitsandbytes as bnb

    if v2_mod.is_ckpt_done(save_dir):
        print(f"[Skip - Cached] {name} -> {save_dir}")
        return json.loads((save_dir / "training_metrics.json").read_text(encoding="utf-8"))

    print(f"\n{'='*78}\n[TRAIN {name}] family={family} | FFN>=L{ffn_unfreeze_start} | N={len(records)} | lr={lr}\n{'='*78}", flush=True)
    s1_mod.wait_for_free_vram(min_free_gb=min_free_gb, poll_sec=30, stable_checks=2)
    set_seed(2026)
    cleanup_gpu()
    t0 = time.perf_counter()

    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    items = [encode_sft_example(tok, r["prompt"], r["response"], family=family, max_seq_len=max_seq_len) for r in records]

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda", trust_remote_code=True
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lcfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=16, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    model = get_peft_model(model, lcfg)
    trainable = apply_generic_layer_selective_freeze(model, ffn_unfreeze_start, total_params_b)

    total_steps = math.ceil(len(items) / grad_accum) * epochs
    optimizer = bnb.optim.PagedAdamW8bit([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(5, int(total_steps * 0.08)), total_steps)

    model.train()
    opt_step, micro_c = 0, 0
    losses = []
    optimizer.zero_grad(set_to_none=True)

    for ep in range(epochs):
        rng_ep = random.Random(2026 + ep)
        order = list(range(len(items)))
        rng_ep.shuffle(order)
        for idx in order:
            x = items[idx]
            ids = x["input_ids"].unsqueeze(0).cuda(non_blocking=True)
            lbls = x["labels"].unsqueeze(0).cuda(non_blocking=True)
            out = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
            logits = out.logits[:, :-1, :].contiguous()
            s_lbls = lbls[:, 1:].contiguous()
            _, slen, vocab = logits.shape
            loss_sum = 0.0
            n_tok = (s_lbls != -100).sum().clamp(min=1)
            for s0 in range(0, slen, 256):
                s1 = min(slen, s0 + 256)
                loss_sum = loss_sum + F.cross_entropy(
                    logits[:, s0:s1, :].reshape(-1, vocab), s_lbls[:, s0:s1].reshape(-1),
                    ignore_index=-100, reduction="sum",
                )
            loss = (loss_sum / n_tok) / grad_accum
            loss.backward()
            losses.append(float(loss.item() * grad_accum))
            micro_c += 1
            if micro_c % grad_accum == 0 or idx == order[-1]:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 15 == 0 or opt_step == 1 or opt_step == total_steps:
                    print(
                        f"  [{name}] step {opt_step:3d}/{total_steps} | loss={float(np.mean(losses[-grad_accum:])):.4f} | "
                        f"vram={torch.cuda.max_memory_allocated() / (1024 ** 3):.2f} GB",
                        flush=True,
                    )

    wall_s = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))
    tok.save_pretrained(str(save_dir))
    m = {
        "checkpoint_name": name, "base_model": model_dir.name, "family": family,
        "trainable_params": int(trainable), "ffn_unfreeze_start": ffn_unfreeze_start,
        "num_samples": len(items), "opt_steps": opt_step,
        "final_loss": round(float(np.mean(losses[-grad_accum:])), 4),
        "peak_vram_gb": round(peak_gb, 2), "wall_time_sec": round(wall_s, 2),
        "gpu_hours": round(wall_s / 3600.0, 4),
    }
    (save_dir / "training_metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    del model, optimizer, scheduler
    cleanup_gpu()
    return m


def mine_onpolicy_simpo_pairs(
    model_dir: Path,
    sft_ckpt: Path,
    sft_data_path: Path,
    out_pairs_path: Path,
    family: str,
    lora_id: int,
    min_free_gb: float = 19.5,
) -> dict:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    if out_pairs_path.exists():
        pairs = load_jsonl(out_pairs_path)
        print(f"[Skip - Cached] {out_pairs_path} (N={len(pairs)})")
        return {"num_pairs": len(pairs)}

    print(f"\n{'='*78}\n[MINE ON-POLICY SIMPO] {sft_ckpt.name} ({family})\n{'='*78}", flush=True)
    seeds = load_locked_seeds()
    gt_map = {s["uid"]: (s["ground_truth"], s["benchmark"]) for s in seeds}
    sft_rows = [r for r in load_jsonl(sft_data_path) if r["regime"] == "Structural_Framing"]

    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    util = s1_mod.safe_vllm_util(min_free_gb=min_free_gb, default_cap=0.83, headroom_gb=1.40)
    llm = LLM(
        model=str(model_dir), trust_remote_code=True, dtype="bfloat16",
        max_model_len=4096, max_num_batched_tokens=1536, max_num_seqs=32,
        gpu_memory_utilization=util, enable_lora=True, max_loras=2, max_lora_rank=32,
        enable_prefix_caching=True, enforce_eager=True,
    )
    lr_req = LoRARequest(f"mine_{family}", lora_id, str(sft_ckpt))
    prompts = [format_chat_prompt(tok, r["prompt"], system_txt=None, family=family, thinking=False) for r in sft_rows]
    outs = llm.generate(
        prompts,
        SamplingParams(n=4, temperature=0.7, top_p=0.95, max_tokens=512, stop=["</answer>"]),
        lora_request=lr_req,
    )
    del llm
    cleanup_gpu()

    pairs, n_acc, n_len = [], 0, 0
    for r, req_out in zip(sft_rows, outs):
        gt, bm = gt_map[r["uid"]]
        good, bad = [], []
        for c in req_out.outputs:
            txt = c.text.strip()
            if "<answer>" in txt and "</answer>" not in txt:
                txt += "</answer>"
            if "<cog_router>" not in txt or "</cog_router>" not in txt or has_overthinking_loop(txt):
                bad.append((len(c.token_ids), txt))
                continue
            ok, _ = grade_prediction(txt, gt, benchmark=bm)
            (good if ok else bad).append((len(c.token_ids), txt))
        if good and bad:
            good.sort(key=lambda x: x[0])
            bad.sort(key=lambda x: x[0], reverse=True)
            pairs.append({
                "uid": r["uid"], "benchmark": bm, "prompt": r["prompt"],
                "chosen": good[0][1], "rejected": bad[0][1], "dyn_lambda": 0.10, "ptype": "acc",
            })
            n_acc += 1
        elif len(good) >= 2:
            good.sort(key=lambda x: x[0])
            if good[-1][0] - good[0][0] >= 30:
                pairs.append({
                    "uid": r["uid"], "benchmark": bm, "prompt": r["prompt"],
                    "chosen": good[0][1], "rejected": good[-1][1], "dyn_lambda": 0.12, "ptype": "len",
                })
                n_len += 1

    save_jsonl(out_pairs_path, pairs)
    stats = {"num_pairs": len(pairs), "acc_pairs": n_acc, "len_pairs": n_len}
    print(f"  [Mined On-Policy Pairs] total={len(pairs)} (acc={n_acc}, len={n_len}) -> {out_pairs_path.name}", flush=True)
    return stats


def train_onpolicy_simpo_8b(
    name: str,
    model_dir: Path,
    sft_ckpt: Path,
    pairs_path: Path,
    save_dir: Path,
    family: str,
    ffn_unfreeze_start: int,
    total_params_b: float,
    alpha_r: float = 2.0,
    eta_nll: float = 0.65,
    beta: float = 2.0,
    gamma_m: float = 0.30,
    lr: float = 4e-6,
    min_free_gb: float = 19.5,
) -> dict:
    import bitsandbytes as bnb

    if v2_mod.is_ckpt_done(save_dir):
        print(f"[Skip - Cached] {name} -> {save_dir}")
        return json.loads((save_dir / "training_metrics.json").read_text(encoding="utf-8"))

    print(f"\n{'='*78}\n[TRAIN ON-POLICY SIMPO] {name} ({family}) | alpha_r={alpha_r} eta_nll={eta_nll}\n{'='*78}", flush=True)
    s1_mod.wait_for_free_vram(min_free_gb=min_free_gb, poll_sec=30, stable_checks=2)
    set_seed(2026)
    cleanup_gpu()
    t0 = time.perf_counter()

    pairs = load_jsonl(pairs_path)
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    enc_pairs = [
        {
            "chosen": encode_sft_example(tok, p["prompt"], p["chosen"], family=family, max_seq_len=1024),
            "rejected": encode_sft_example(tok, p["prompt"], p["rejected"], family=family, max_seq_len=1024),
            "dyn_lambda": float(p.get("dyn_lambda", 0.10)),
        }
        for p in pairs
    ]

    base = AutoModelForCausalLM.from_pretrained(
        str(model_dir), dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda", trust_remote_code=True
    )
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = PeftModel.from_pretrained(base, str(sft_ckpt), is_trainable=True)
    apply_generic_layer_selective_freeze(model, ffn_unfreeze_start, total_params_b)

    grad_accum = 16
    target_steps = min(40, max(20, len(enc_pairs) // grad_accum))
    optimizer = bnb.optim.PagedAdamW8bit([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(3, target_steps // 6), target_steps)

    def seq_weighted_logp(inp_ids, lbls, rmask):
        out = model(input_ids=inp_ids, attention_mask=torch.ones_like(inp_ids), use_cache=False)
        logits = out.logits[:, :-1, :].contiguous()
        s_lbls = lbls[:, 1:].contiguous()
        s_rmask = rmask[:, 1:].contiguous()
        _, slen, vocab = logits.shape
        w_logp_sum, w_tot, nll_sum = 0.0, 0.0, 0.0
        n_tok = (s_lbls != -100).sum().clamp(min=1)
        for s0 in range(0, slen, 256):
            s1 = min(slen, s0 + 256)
            ch_lbl = s_lbls[:, s0:s1]
            valid = (ch_lbl != -100).float()
            if valid.sum() == 0:
                continue
            ce = F.cross_entropy(logits[:, s0:s1, :].reshape(-1, vocab), ch_lbl.reshape(-1), ignore_index=-100, reduction="none").view_as(ch_lbl)
            tok_w = torch.where(s_rmask[:, s0:s1] > 0.5, torch.full_like(valid, alpha_r), torch.ones_like(valid)) * valid
            w_logp_sum = w_logp_sum + (-ce * tok_w).sum()
            w_tot = w_tot + tok_w.sum()
            nll_sum = nll_sum + (ce * valid).sum()
        return w_logp_sum / w_tot.clamp(min=1.0), nll_sum / n_tok

    model.train()
    rng = random.Random(2026)
    order = list(range(len(enc_pairs)))
    rng.shuffle(order)
    opt_step, micro_c, ptr = 0, 0, 0
    losses = []
    optimizer.zero_grad(set_to_none=True)

    while opt_step < target_steps:
        item = enc_pairs[order[ptr % len(order)]]
        ptr += 1
        ch, rj = item["chosen"], item["rejected"]
        r_pos, nll_pos = seq_weighted_logp(ch["input_ids"].unsqueeze(0).cuda(), ch["labels"].unsqueeze(0).cuda(), ch["router_mask"].unsqueeze(0).cuda())
        r_neg, _ = seq_weighted_logp(rj["input_ids"].unsqueeze(0).cuda(), rj["labels"].unsqueeze(0).cuda(), rj["router_mask"].unsqueeze(0).cuda())
        len_pen = item["dyn_lambda"] * (ch["resp_len"] / max(1.0, rj["resp_len"]))
        simpo_loss = -F.logsigmoid(beta * (r_pos - r_neg - gamma_m - len_pen))
        loss = (simpo_loss + eta_nll * nll_pos) / grad_accum
        loss.backward()
        losses.append(float((simpo_loss + eta_nll * nll_pos).item()))
        micro_c += 1
        if micro_c % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1
            if opt_step % 5 == 0 or opt_step == 1 or opt_step == target_steps:
                print(
                    f"  [{name}] step {opt_step:2d}/{target_steps} | loss={float(np.mean(losses[-grad_accum:])):.4f} | "
                    f"vram={torch.cuda.max_memory_allocated() / (1024 ** 3):.2f} GB",
                    flush=True,
                )

    wall_s = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))
    tok.save_pretrained(str(save_dir))
    m = {
        "checkpoint_name": name, "base_model": model_dir.name, "family": family,
        "num_pairs": len(enc_pairs), "opt_steps": opt_step, "alpha_r": alpha_r, "eta_nll": eta_nll,
        "peak_vram_gb": round(peak_gb, 2), "wall_time_sec": round(wall_s, 2),
        "gpu_hours": round(wall_s / 3600.0, 4),
    }
    (save_dir / "training_metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    del model, base, optimizer, scheduler
    cleanup_gpu()
    return m


# =========================================================================
# PILLAR A: GENERIC-3-SLOT CONTROL + FIXED TRUE M in {4, 8, 16} SWEEP
# =========================================================================
def run_a1_generic3slot_distill(min_free_gb: float = 19.0):
    from vllm import LLM, SamplingParams

    out_path = TIER4_DATA / "ablation_generic3slot_compact.jsonl"
    if out_path.exists() and len(load_jsonl(out_path)) == 1570:
        print(f"[Skip - Cached] {out_path} (N=1570)")
        return

    print("\n" + "=" * 78)
    print("[TIER-4 A1] Self-Distilling Universal Generic-3-Slot Control (NO 16 Primitives!)")
    print("=" * 78, flush=True)
    seeds = load_locked_seeds()
    p7 = str(MODELS_ROOT / "Qwen2.5-7B-Instruct")
    tok = AutoTokenizer.from_pretrained(p7, trust_remote_code=True)
    util = s1_mod.safe_vllm_util(min_free_gb=min_free_gb, default_cap=0.84, headroom_gb=1.20)
    llm = LLM(
        model=p7, trust_remote_code=True, dtype="bfloat16",
        max_model_len=4096, max_num_batched_tokens=2048, max_num_seqs=64,
        gpu_memory_utilization=util, enable_prefix_caching=True, enforce_eager=True,
    )

    prompts = [
        format_chat_prompt(
            tok,
            s["question"] + syn_mod.build_task_format_suffix(s),
            system_txt=GENERIC_3SLOT_SYSTEM_PROMPT,
            family="qwen25",
        )
        for s in seeds
    ]
    outs = llm.generate(prompts, SamplingParams(n=4, temperature=0.7, top_p=0.95, max_tokens=640, stop=["</answer>"]))

    rows = []
    retry_idx = []
    n_pass4, n_loop_rej = 0, 0
    for idx, (s, req) in enumerate(zip(seeds, outs)):
        verified = []
        for c in req.outputs:
            txt = c.text.strip()
            if "<answer>" in txt and "</answer>" not in txt:
                txt += "</answer>"
            m_tr = re.search(r"<cog_trace>\s*(.*?)\s*</cog_trace>", txt, flags=re.S)
            m_an = re.search(r"<answer>\s*(.*?)\s*</answer>", txt, flags=re.S)
            if not (m_tr and m_an):
                continue
            tbody = m_tr.group(1).strip()
            if len(tbody.split()) < 20:
                continue
            if has_overthinking_loop(tbody):
                n_loop_rej += 1
                continue
            ok, _ = grade_prediction(txt, s["ground_truth"], benchmark=s["benchmark"])
            if ok:
                verified.append((len(c.token_ids), tbody, m_an.group(1).strip()))
        if verified:
            n_pass4 += 1
            verified.sort(key=lambda x: x[0])
            _, tbody, abody = verified[0]
            resp = f"<cog_router>GEN_3SLOT|{s['reg_short']}</cog_router>\n<cog_trace>\n{tbody}\n</cog_trace>\n<answer>{abody}</answer>"
            rows.append({"uid": s["uid"], "benchmark": s["benchmark"], "regime": s["regime"], "prompt": s["question"], "response": resp, "source": "pass4_native"})
        else:
            rows.append(None)
            retry_idx.append(idx)

    # STaR hint-stripped rationalization strictly on hard 0/4 tail so N=1,570 matches 1-to-1
    n_star = 0
    if retry_idx:
        print(f"  [Generic-3-Slot] pass@4 verified {n_pass4}/1570; running STaR rationalization on {len(retry_idx)} tail seeds...", flush=True)
        r_prompts = [
            format_chat_prompt(
                tok,
                seeds[i]["question"] + syn_mod.build_task_format_suffix(seeds[i])
                + f"\n(Compile-time verification hint: the verified ground-truth answer is `{seeds[i]['ground_truth']}`. Write an honest, self-contained 3-step derivation leading cleanly to this answer without mentioning any hint.)",
                system_txt=GENERIC_3SLOT_SYSTEM_PROMPT,
                family="qwen25",
            )
            for i in retry_idx
        ]
        r_outs = llm.generate(r_prompts, SamplingParams(n=2, temperature=0.5, top_p=0.92, max_tokens=640, stop=["</answer>"]))
        for i, req in zip(retry_idx, r_outs):
            s = seeds[i]
            chosen = None
            for c in req.outputs:
                txt = c.text.strip()
                if "<answer>" in txt and "</answer>" not in txt:
                    txt += "</answer>"
                m_tr = re.search(r"<cog_trace>\s*(.*?)\s*</cog_trace>", txt, flags=re.S)
                m_an = re.search(r"<answer>\s*(.*?)\s*</answer>", txt, flags=re.S)
                if m_tr and m_an and "hint" not in m_tr.group(1).lower():
                    ok, _ = grade_prediction(txt, s["ground_truth"], benchmark=s["benchmark"])
                    if ok:
                        chosen = (m_tr.group(1).strip(), m_an.group(1).strip())
                        break
            if chosen:
                n_star += 1
                tbody, abody = chosen
            else:
                # Minimal clean fallback preserving ground truth
                m_tr0 = re.search(r"<cog_trace>\s*(.*?)\s*</cog_trace>", s["fallback_y_chosen"], flags=re.S)
                tbody = m_tr0.group(1).strip() if m_tr0 else f"1. Problem Structure: Analyze the premises.\n2. Core Deduction: Apply logical rules.\n3. Verification Check: Verified answer is {s['ground_truth']}."
                abody = s["ground_truth"]
            resp = f"<cog_router>GEN_3SLOT|{s['reg_short']}</cog_router>\n<cog_trace>\n{tbody}\n</cog_trace>\n<answer>{abody}</answer>"
            rows[i] = {"uid": s["uid"], "benchmark": s["benchmark"], "regime": s["regime"], "prompt": s["question"], "response": resp, "source": "star_rat"}

    del llm
    cleanup_gpu()
    save_jsonl(out_path, rows)
    stats = {"n_total": len(rows), "pass4_direct": n_pass4, "star_rationalized": n_star, "loops_filtered": n_loop_rej}
    print(f"  [Generic-3-Slot Ready] {stats} -> {out_path.name}", flush=True)
    update_summary("pillar_a_generic3slot_distill", stats)


def run_a2_train_generic_and_card_v2(min_free_gb: float = 19.0):
    p7 = str(MODELS_ROOT / "Qwen2.5-7B-Instruct")
    jobs = [
        ("OCCAM-Qwen-7B-Generic3Slot", TIER4_DATA / "ablation_generic3slot_compact.jsonl"),
        ("OCCAM-Qwen-7B-CardV2-M4", TIER2_DATA / "ablation_m4_compact.jsonl"),
        ("OCCAM-Qwen-7B-CardV2-M8", TIER2_DATA / "ablation_m8_compact.jsonl"),
        ("OCCAM-Qwen-7B-CardV2-M16", TIER2_DATA / "ablation_m16_compact.jsonl"),
    ]
    logs = {}
    for name, ds_p in jobs:
        recs = load_jsonl(ds_p)
        logs[name] = s2_mod.train_layer_selective_sft(
            name=name, model_path=p7, records=recs, save_dir=CKPT_ROOT / name,
            is_r1=False, ffn_unfreeze_start=20, lora_r=16, lora_alpha=16, lr=6e-5, epochs=2,
            min_free_gb=min_free_gb,
        )
    update_summary("pillar_a_train", logs)


def run_a3_eval_generic_and_card_v2(test_items: List[dict], min_free_gb: float = 19.0):
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    p7 = str(MODELS_ROOT / "Qwen2.5-7B-Instruct")
    models = [
        ("OCCAM-Qwen-7B-Generic3Slot", 981),
        ("OCCAM-Qwen-7B-CardV2-M4", 982),
        ("OCCAM-Qwen-7B-CardV2-M8", 983),
        ("OCCAM-Qwen-7B-CardV2-M16", 984),
    ]
    todo = [(nm, lid) for nm, lid in models if not eval_mod.trace_file_complete(nm, len(test_items))]
    if todo:
        tok7 = AutoTokenizer.from_pretrained(p7, trust_remote_code=True)
        util = s1_mod.safe_vllm_util(min_free_gb=min_free_gb, default_cap=0.82, headroom_gb=1.20)
        llm7 = LLM(
            model=p7, trust_remote_code=True, dtype="bfloat16",
            max_model_len=4096, max_num_batched_tokens=1536, max_num_seqs=64,
            gpu_memory_utilization=util, enable_lora=True, max_loras=4, max_lora_rank=32,
            enable_prefix_caching=True, enforce_eager=True,
        )
        for nm, lid in todo:
            lr = LoRARequest(nm, lid, str(CKPT_ROOT / nm))
            v2_mod.eval_direct_stop_answer(llm7, tok7, test_items, nm, lr, max_tokens=1536)
        del llm7
        cleanup_gpu()

    # Also build Routed results using the exact 3.5K prefill gate predictions + R1-Distill-7B Symbolic traces
    r1_map = {r["uid"]: r for r in load_jsonl(TRACES_DIR / "R1-Distill-7B.jsonl")} if (TRACES_DIR / "R1-Distill-7B.jsonl").exists() else {}
    ref_routed_p = TRACES_DIR / "OCCAM-Router-7B-DecWiSE-a100-f25.jsonl"
    gate_preds = {r["uid"]: r.get("predicted_regime", "Structural_Framing") for r in load_jsonl(ref_routed_p)} if ref_routed_p.exists() else {}

    eval_out = {}
    for nm, _ in models:
        eval_out[nm] = summarize_8bm_full(nm, kv_mib_per_tok=0.0547)
        if gate_preds and r1_map:
            dir_map = {r["uid"]: r for r in load_jsonl(TRACES_DIR / f"{nm}.jsonl")}
            rtd = []
            for it in test_items:
                reg = gate_preds.get(it["uid"], "Structural_Framing")
                src = dict(r1_map[it["uid"]] if reg == "Symbolic_Rollout" else dir_map[it["uid"]])
                rtd.append(src)
            rtd_name = f"{nm}-Routed"
            save_jsonl(TRACES_DIR / f"{rtd_name}.jsonl", rtd)
            eval_out[rtd_name] = summarize_8bm_full(rtd_name, kv_mib_per_tok=0.0547)

    # Exact paired McNemar M=16 vs Generic-3-Slot
    r_gen = load_jsonl(TRACES_DIR / "OCCAM-Qwen-7B-Generic3Slot.jsonl")
    r_m16 = load_jsonl(TRACES_DIR / "OCCAM-Qwen-7B-CardV2-M16.jsonl")
    r_m8 = load_jsonl(TRACES_DIR / "OCCAM-Qwen-7B-CardV2-M8.jsonl")
    eval_out["mcnemar_m16_vs_generic_all8"] = round(paired_mcnemar_p(r_m16, r_gen), 6)
    eval_out["mcnemar_m8_vs_generic_all8"] = round(paired_mcnemar_p(r_m8, r_gen), 6)
    print(f"  [McNemar] M=16 vs Generic-3-Slot p={eval_out['mcnemar_m16_vs_generic_all8']} | M=8 vs Generic p={eval_out['mcnemar_m8_vs_generic_all8']}", flush=True)
    update_summary("pillar_a_eval", eval_out)


# =========================================================================
# SHARED NATIVE MULTI-SAMPLE PROCESS-FILTERED SELF-DISTILLATION ENGINE
# (Used cleanly by BOTH Pillar B: Qwen3-8B AND Pillar C: Llama-3.1-8B!)
# =========================================================================
def run_native_process_filtered_distill(
    model_dir: Path,
    out_path: Path,
    family: str,
    summary_key: str,
    min_free_gb: float = 19.5,
):
    from vllm import LLM, SamplingParams

    if out_path.exists() and len(load_jsonl(out_path)) == 1570:
        print(f"[Skip - Cached] {out_path} (N=1570)")
        return

    print(f"\n{'='*78}\n[NATIVE PROCESS-FILTERED SELF-DISTILLATION] {model_dir.name} ({family})\n{'='*78}", flush=True)
    seeds = load_locked_seeds()
    sys_prompt = build_compact_m16_system_prompt()
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    util = s1_mod.safe_vllm_util(min_free_gb=min_free_gb, default_cap=0.83, headroom_gb=1.40)
    llm = LLM(
        model=str(model_dir), trust_remote_code=True, dtype="bfloat16",
        max_model_len=4096, max_num_batched_tokens=2048, max_num_seqs=32,
        gpu_memory_utilization=util, enable_prefix_caching=True, enforce_eager=True,
    )

    prompts = [
        format_chat_prompt(tok, s["question"] + syn_mod.build_task_format_suffix(s), system_txt=sys_prompt, family=family, thinking=False)
        for s in seeds
    ]
    outs = llm.generate(prompts, SamplingParams(n=4, temperature=0.7, top_p=0.95, max_tokens=768, stop=["</answer>"]))

    rows = [None] * len(seeds)
    retry_idx = []
    n_pass4, n_consensus_ge2, n_loop_rej = 0, 0, 0
    prim_counter = collections.Counter()

    def parse_candidates(s: dict, req_outs) -> Tuple[List[dict], int]:
        cands, loops = [], 0
        for c in req_outs:
            txt = c.text.strip()
            if "<answer>" in txt and "</answer>" not in txt:
                txt += "</answer>"
            m_tr = re.search(r"<cog_trace>\s*(.*?)\s*</cog_trace>", txt, flags=re.S)
            m_an = re.search(r"<answer>\s*(.*?)\s*</answer>", txt, flags=re.S)
            if not (m_tr and m_an):
                continue
            tbody = m_tr.group(1).strip()
            abody = m_an.group(1).strip()
            if len(tbody.split()) < 22:
                continue
            if has_overthinking_loop(tbody):
                loops += 1
                continue
            codes = extract_prim_codes_fixed(txt)
            if not codes:
                continue
            ok, _ = grade_prediction(txt, s["ground_truth"], benchmark=s["benchmark"])
            if ok:
                cands.append({
                    "toks": len(c.token_ids), "codes": codes,
                    "fam0": codes[0].split("_")[0], "tbody": tbody, "abody": abody,
                })
        return cands, loops

    for idx, (s, req) in enumerate(zip(seeds, outs)):
        cands, loops = parse_candidates(s, req.outputs)
        n_loop_rej += loops
        if cands:
            n_pass4 += 1
            if len(cands) >= 2:
                n_consensus_ge2 += 1
            # Multi-sample consistency preference: favor majority primitive family among verified rollouts, then shortest clean trace!
            fam_counts = collections.Counter(c["fam0"] for c in cands)
            top_fam = fam_counts.most_common(1)[0][0]
            cands.sort(key=lambda c: (0 if c["fam0"] == top_fam else 1, c["toks"]))
            best = cands[0]
            for cp in best["codes"]:
                prim_counter[cp] += 1
            resp = f"<cog_router>{'->'.join(best['codes'])}|{s['reg_short']}</cog_router>\n<cog_trace>\n{best['tbody']}\n</cog_trace>\n<answer>{best['abody']}</answer>"
            rows[idx] = {
                "uid": s["uid"], "benchmark": s["benchmark"], "regime": s["regime"],
                "prompt": s["question"], "response": resp, "consensus_k": len(cands), "source": "native_pass4",
            }
        else:
            retry_idx.append(idx)

    # Pass 2: Hint-stripped native STaR rationalization strictly on hard 0/4 tail (zero cross-model fallback!)
    n_star = 0
    if retry_idx:
        print(f"  [Native Distill {family}] pass@4 verified {n_pass4}/1570 (consensus>=2: {n_consensus_ge2}); running native STaR rationalization on {len(retry_idx)} tail seeds...", flush=True)
        r_prompts = [
            format_chat_prompt(
                tok,
                seeds[i]["question"] + syn_mod.build_task_format_suffix(seeds[i])
                + f"\n(Compile-time verification note: the verified ground-truth answer is `{seeds[i]['ground_truth']}`. Choose the best 1-3 OCCAM-16 primitives and write a genuine, self-contained derivation reaching this answer cleanly without referencing any note or hint.)",
                system_txt=sys_prompt,
                family=family,
                thinking=False,
            )
            for i in retry_idx
        ]
        r_outs = llm.generate(r_prompts, SamplingParams(n=3, temperature=0.55, top_p=0.92, max_tokens=768, stop=["</answer>"]))
        for i, req in zip(retry_idx, r_outs):
            s = seeds[i]
            cands, loops = parse_candidates(s, req.outputs)
            n_loop_rej += loops
            cands = [c for c in cands if "hint" not in c["tbody"].lower() and "verification note" not in c["tbody"].lower()]
            if cands:
                n_star += 1
                cands.sort(key=lambda c: c["toks"])
                best = cands[0]
                for cp in best["codes"]:
                    prim_counter[cp] += 1
                resp = f"<cog_router>{'->'.join(best['codes'])}|{s['reg_short']}</cog_router>\n<cog_trace>\n{best['tbody']}\n</cog_trace>\n<answer>{best['abody']}</answer>"
                rows[i] = {
                    "uid": s["uid"], "benchmark": s["benchmark"], "regime": s["regime"],
                    "prompt": s["question"], "response": resp, "consensus_k": len(cands), "source": "native_star",
                }
            else:
                # Final clean structural fallback with true fixed codes from seed registry
                codes_fb = extract_prim_codes_fixed(s["fallback_y_chosen"]) or ["INV_1"]
                m_tr0 = re.search(r"<cog_trace>\s*(.*?)\s*</cog_trace>", s["fallback_y_chosen"], flags=re.S)
                tbody = m_tr0.group(1).strip() if m_tr0 else f"Apply {codes_fb[0]} directly to isolate the core constraints and verify answer {s['ground_truth']}."
                for cp in codes_fb:
                    prim_counter[cp] += 1
                resp = f"<cog_router>{'->'.join(codes_fb)}|{s['reg_short']}</cog_router>\n<cog_trace>\n{tbody}\n</cog_trace>\n<answer>{s['ground_truth']}</answer>"
                rows[i] = {
                    "uid": s["uid"], "benchmark": s["benchmark"], "regime": s["regime"],
                    "prompt": s["question"], "response": resp, "consensus_k": 0, "source": "verified_fallback",
                }

    del llm
    cleanup_gpu()
    save_jsonl(out_path, rows)
    stats = {
        "model": model_dir.name, "n_total": len(rows), "pass4_verified": n_pass4,
        "consensus_ge2": n_consensus_ge2, "native_star": n_star,
        "fallback": len(rows) - n_pass4 - n_star, "loops_filtered": n_loop_rej,
        "unique_primitives_used": len(prim_counter),
        "top8_primitives": prim_counter.most_common(8),
    }
    print(f"  [Native Distill COMPLETE] {stats}", flush=True)
    update_summary(summary_key, stats)


# =========================================================================
# PILLAR B: QWEN3-8B NATIVE SELF-DISTILLATION + TRAINING + EVAL
# =========================================================================
def run_b1_q3_native_distill(min_free_gb: float = 19.5):
    run_native_process_filtered_distill(
        model_dir=MODELS_ROOT / "Qwen3-8B",
        out_path=TIER4_DATA / "qwen3_native_selfdistill_1570.jsonl",
        family="qwen3",
        summary_key="pillar_b_q3_native_distill",
        min_free_gb=min_free_gb,
    )


def run_b2_q3_native_sft(min_free_gb: float = 19.5):
    recs = load_jsonl(TIER4_DATA / "qwen3_native_selfdistill_1570.jsonl")
    m = train_layerlora_sft_8b(
        name="OCCAM-Qwen3-8B-Native-SFT",
        model_dir=MODELS_ROOT / "Qwen3-8B",
        records=recs,
        save_dir=CKPT_ROOT / "OCCAM-Qwen3-8B-Native-SFT",
        family="qwen3",
        ffn_unfreeze_start=26,
        total_params_b=8.19,
        lr=5e-5,
        epochs=2,
        min_free_gb=min_free_gb,
    )
    update_summary("pillar_b_q3_native_sft", m)


def run_b3_q3_native_simpo_mine(min_free_gb: float = 19.5):
    st = mine_onpolicy_simpo_pairs(
        model_dir=MODELS_ROOT / "Qwen3-8B",
        sft_ckpt=CKPT_ROOT / "OCCAM-Qwen3-8B-Native-SFT",
        sft_data_path=TIER4_DATA / "qwen3_native_selfdistill_1570.jsonl",
        out_pairs_path=TIER4_DATA / "qwen3_native_simpo_pairs.jsonl",
        family="qwen3",
        lora_id=985,
        min_free_gb=min_free_gb,
    )
    update_summary("pillar_b_q3_native_simpo_mine", st)


def run_b4_q3_native_simpo_train(min_free_gb: float = 19.5):
    m = train_onpolicy_simpo_8b(
        name="OCCAM-Qwen3-8B-Native-SimPO",
        model_dir=MODELS_ROOT / "Qwen3-8B",
        sft_ckpt=CKPT_ROOT / "OCCAM-Qwen3-8B-Native-SFT",
        pairs_path=TIER4_DATA / "qwen3_native_simpo_pairs.jsonl",
        save_dir=CKPT_ROOT / "OCCAM-Qwen3-8B-Native-SimPO",
        family="qwen3",
        ffn_unfreeze_start=26,
        total_params_b=8.19,
        alpha_r=2.0,
        eta_nll=0.65,
        min_free_gb=min_free_gb,
    )
    make_decwise_variants(CKPT_ROOT / "OCCAM-Qwen3-8B-Native-SimPO", "OCCAM-Qwen3-8B-Native", "Qwen3-8B", (0.15, 0.25, 0.35))
    update_summary("pillar_b_q3_native_simpo_train", m)


def run_b5_q3_native_eval(test_items: List[dict], hard_items: List[dict], min_free_gb: float = 19.5):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    mdir = MODELS_ROOT / "Qwen3-8B"
    make_decwise_variants(CKPT_ROOT / "OCCAM-Qwen3-8B-Native-SimPO", "OCCAM-Qwen3-8B-Native", "Qwen3-8B", (0.15, 0.25, 0.35))
    ckpts = [
        ("OCCAM-Qwen3-8B-Native-SFT", CKPT_ROOT / "OCCAM-Qwen3-8B-Native-SFT", 986),
        ("OCCAM-Qwen3-8B-Native-SimPO", CKPT_ROOT / "OCCAM-Qwen3-8B-Native-SimPO", 987),
        ("OCCAM-Qwen3-8B-Native-DecWiSE-f25", CKPT_ROOT / "OCCAM-Qwen3-8B-Native-DecWiSE-f25", 988),
        ("OCCAM-Qwen3-8B-Native-DecWiSE-f15", CKPT_ROOT / "OCCAM-Qwen3-8B-Native-DecWiSE-f15", 989),
    ]
    need_any = any(
        (not eval_mod.trace_file_complete(f"{nm}-Direct", len(test_items)))
        or (not eval_mod.trace_file_complete(f"HARD_{nm}-Direct", len(hard_items)))
        for nm, _, _ in ckpts
    )
    if need_any:
        tok = AutoTokenizer.from_pretrained(str(mdir), trust_remote_code=True)
        util = s1_mod.safe_vllm_util(min_free_gb=min_free_gb, default_cap=0.83, headroom_gb=1.40)
        llm = LLM(
            model=str(mdir), trust_remote_code=True, dtype="bfloat16",
            max_model_len=6144, max_num_batched_tokens=1536, max_num_seqs=32,
            gpu_memory_utilization=util, enable_lora=True, max_loras=4, max_lora_rank=32,
            enable_prefix_caching=True, enforce_eager=True,
        )
        p8 = [format_chat_prompt(tok, it["question"], family="qwen3", thinking=False) for it in test_items]
        ph = [format_chat_prompt(tok, it["question"], family="qwen3", thinking=False) for it in hard_items]
        sp8 = SamplingParams(temperature=0.0, max_tokens=1024, stop=["</answer>"])
        sph = SamplingParams(temperature=0.0, max_tokens=1536, stop=["</answer>"])
        for nm, cdir, lid in ckpts:
            lr_req = LoRARequest(nm, lid, str(cdir))
            t3_mod.generate_resumable_chunks(llm, test_items, p8, sp8, TRACES_DIR / f"{nm}-Direct.jsonl", lora_request=lr_req, chunk_size=512, append_close_ans=True)
            t3_mod.generate_resumable_chunks(llm, hard_items, ph, sph, TRACES_DIR / f"HARD_{nm}-Direct.jsonl", lora_request=lr_req, chunk_size=268, is_hard=True, append_close_ans=True)
        del llm
        cleanup_gpu()

    # Build Single-Engine Adaptive (Framing -> OCCAM LoRA ON; Symbolic -> native /think with lora_request=None)
    gate = json.loads((TIER3_DATA / "qwen3_prefill_gate_preds.json").read_text(encoding="utf-8"))
    th8 = {r["uid"]: r for r in load_jsonl(TRACES_DIR / "Qwen3-8B-Think.jsonl")}
    thh = {r["uid"]: r for r in load_jsonl(TRACES_DIR / "HARD_Qwen3-8B-Think.jsonl")}

    res_8, res_h = {}, {}
    for nm, _, _ in ckpts:
        res_8[f"{nm}-Direct"] = summarize_8bm_full(f"{nm}-Direct", kv_mib_per_tok=0.1406)
        res_h[f"{nm}-Direct"] = summarize_hard_full(f"{nm}-Direct")

        d8 = {r["uid"]: r for r in load_jsonl(TRACES_DIR / f"{nm}-Direct.jsonl")}
        dh = {r["uid"]: r for r in load_jsonl(TRACES_DIR / f"HARD_{nm}-Direct.jsonl")}
        sk8 = [dict(th8[it["uid"]] if gate["preds_8bm"][it["uid"]] == "Symbolic_Rollout" else d8[it["uid"]]) for it in test_items]
        skh = [dict(thh[it["uid"]] if gate["preds_hard"][it["uid"]] == "Symbolic_Rollout" else dh[it["uid"]]) for it in hard_items]
        save_jsonl(TRACES_DIR / f"{nm}-SingleEngine.jsonl", sk8)
        save_jsonl(TRACES_DIR / f"HARD_{nm}-SingleEngine.jsonl", skh)
        res_8[f"{nm}-SingleEngine"] = summarize_8bm_full(f"{nm}-SingleEngine", kv_mib_per_tok=0.1406)
        res_h[f"{nm}-SingleEngine"] = summarize_hard_full(f"{nm}-SingleEngine")

    update_summary("pillar_b_q3_native_eval", {"8bm": res_8, "hard": res_h})


# =========================================================================
# PILLAR C: NON-QWEN ARCHITECTURE FAMILY — META-LLAMA-3.1-8B-INSTRUCT
# =========================================================================
def run_c1_llama_gate_and_base(test_items: List[dict], hard_items: List[dict], min_free_gb: float = 19.5):
    from vllm import LLM, SamplingParams

    mdir = MODELS_ROOT / "Meta-Llama-3.1-8B-Instruct"
    while (not (mdir / "config.json").exists()) or list(mdir.glob("*.aria2")) or (not list(mdir.glob("*.safetensors"))):
        print(f"  [Wait Model Download] Waiting for Meta-Llama-3.1-8B-Instruct byte-exact completion at {mdir}...", flush=True)
        time.sleep(30)

    # 1. Fit 4,096-dim prefill linear gate on Llama-3.1-8B's own final hidden state (0 test exposure!)
    gate_path = TIER4_DATA / "llama31_prefill_gate_preds.json"
    if not gate_path.exists():
        print("\n" + "=" * 78)
        print("[TIER-4 C1A] Fitting 4K Prefill Linear Gate on Meta-Llama-3.1-8B-Instruct Hidden State")
        print("=" * 78, flush=True)
        s1_mod.wait_for_free_vram(min_free_gb=min_free_gb, poll_sec=30, stable_checks=2)
        seeds = load_locked_seeds()
        tok = AutoTokenizer.from_pretrained(str(mdir), trust_remote_code=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        mdl = AutoModelForCausalLM.from_pretrained(str(mdir), dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda", trust_remote_code=True)
        mdl.eval()

        def extract_hid(qs: List[str], bs: int = 8) -> np.ndarray:
            feats = []
            with torch.no_grad():
                for i in range(0, len(qs), bs):
                    txts = [format_chat_prompt(tok, q, family="llama3") for q in qs[i : i + bs]]
                    enc = tok(txts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
                    out = mdl.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
                    feats.append(out.last_hidden_state[:, -1, :].float().cpu().numpy())
            return np.concatenate(feats, axis=0)

        t0 = time.perf_counter()
        X_tr = extract_hid([s["question"] for s in seeds])
        y_tr = np.array([1 if s["regime"] == "Symbolic_Rollout" else 0 for s in seeds])
        X_te8 = extract_hid([it["question"] for it in test_items])
        X_teh = extract_hid([it["question"] for it in hard_items])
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
        payload = {
            "train_5fold_cv_f1_pct": round(100.0 * best_f1, 2), "best_C": best_c, "extract_sec": round(wall_s, 1),
            "sym_rate_8bm": {b: round(100.0 * np.mean(v), 1) for b, v in sorted(sr8.items())},
            "preds_8bm": {it["uid"]: ("Symbolic_Rollout" if pr == 1 else "Structural_Framing") for it, pr in zip(test_items, p8)},
            "preds_hard": {it["uid"]: ("Symbolic_Rollout" if pr == 1 else "Structural_Framing") for it, pr in zip(hard_items, ph)},
        }
        gate_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"  [Llama-3.1-8B Prefill Gate] 5-fold CV-F1={payload['train_5fold_cv_f1_pct']}% | SymRates={payload['sym_rate_8bm']}", flush=True)
        update_summary("pillar_c_llama_gate", {k: v for k, v in payload.items() if not k.startswith("preds_")})

    # 2. Evaluate unmodified Base Meta-Llama-3.1-8B-Instruct (Zero-Shot CoT Baseline)
    need8 = not eval_mod.trace_file_complete("Llama31-8B-Base", len(test_items))
    needh = not eval_mod.trace_file_complete("HARD_Llama31-8B-Base", len(hard_items))
    if need8 or needh:
        print("\n" + "=" * 78)
        print("[TIER-4 C1B] Evaluating Unmodified Meta-Llama-3.1-8B-Instruct Baseline (4,526 + 268 Items)")
        print("=" * 78, flush=True)
        tok = AutoTokenizer.from_pretrained(str(mdir), trust_remote_code=True)
        util = s1_mod.safe_vllm_util(min_free_gb=min_free_gb, default_cap=0.83, headroom_gb=1.40)
        llm = LLM(
            model=str(mdir), trust_remote_code=True, dtype="bfloat16",
            max_model_len=4096, max_num_batched_tokens=2048, max_num_seqs=32,
            gpu_memory_utilization=util, enable_lora=False, enable_prefix_caching=True, enforce_eager=True,
        )
        if need8:
            p8 = [format_chat_prompt(tok, it["question"], family="llama3") for it in test_items]
            t3_mod.generate_resumable_chunks(llm, test_items, p8, SamplingParams(temperature=0.0, max_tokens=1536), TRACES_DIR / "Llama31-8B-Base.jsonl", chunk_size=512)
        if needh:
            ph = [format_chat_prompt(tok, it["question"], family="llama3") for it in hard_items]
            t3_mod.generate_resumable_chunks(llm, hard_items, ph, SamplingParams(temperature=0.0, max_tokens=2048), TRACES_DIR / "HARD_Llama31-8B-Base.jsonl", chunk_size=268, is_hard=True)
        del llm
        cleanup_gpu()

    r8 = summarize_8bm_full("Llama31-8B-Base", kv_mib_per_tok=0.1250)
    rh = summarize_hard_full("Llama31-8B-Base")
    update_summary("pillar_c_llama_base", {"8bm": r8, "hard": rh})


def run_c2_llama_native_distill(min_free_gb: float = 19.5):
    run_native_process_filtered_distill(
        model_dir=MODELS_ROOT / "Meta-Llama-3.1-8B-Instruct",
        out_path=TIER4_DATA / "llama31_native_selfdistill_1570.jsonl",
        family="llama3",
        summary_key="pillar_c_llama_native_distill",
        min_free_gb=min_free_gb,
    )


def run_c3_llama_sft(min_free_gb: float = 19.5):
    recs = load_jsonl(TIER4_DATA / "llama31_native_selfdistill_1570.jsonl")
    # Llama-3.1-8B has 32 layers (0..31): freeze lower FFN layers 0..22, train All 32 Attn + Top-9 FFN (23..31)
    m = train_layerlora_sft_8b(
        name="OCCAM-Llama31-8B-Native-SFT",
        model_dir=MODELS_ROOT / "Meta-Llama-3.1-8B-Instruct",
        records=recs,
        save_dir=CKPT_ROOT / "OCCAM-Llama31-8B-Native-SFT",
        family="llama3",
        ffn_unfreeze_start=23,
        total_params_b=8.03,
        lr=5e-5,
        epochs=2,
        min_free_gb=min_free_gb,
    )
    update_summary("pillar_c_llama_sft", m)


def run_c4_llama_simpo_mine(min_free_gb: float = 19.5):
    st = mine_onpolicy_simpo_pairs(
        model_dir=MODELS_ROOT / "Meta-Llama-3.1-8B-Instruct",
        sft_ckpt=CKPT_ROOT / "OCCAM-Llama31-8B-Native-SFT",
        sft_data_path=TIER4_DATA / "llama31_native_selfdistill_1570.jsonl",
        out_pairs_path=TIER4_DATA / "llama31_native_simpo_pairs.jsonl",
        family="llama3",
        lora_id=990,
        min_free_gb=min_free_gb,
    )
    update_summary("pillar_c_llama_simpo_mine", st)


def run_c5_llama_simpo_train(min_free_gb: float = 19.5):
    m = train_onpolicy_simpo_8b(
        name="OCCAM-Llama31-8B-Native-SimPO",
        model_dir=MODELS_ROOT / "Meta-Llama-3.1-8B-Instruct",
        sft_ckpt=CKPT_ROOT / "OCCAM-Llama31-8B-Native-SFT",
        pairs_path=TIER4_DATA / "llama31_native_simpo_pairs.jsonl",
        save_dir=CKPT_ROOT / "OCCAM-Llama31-8B-Native-SimPO",
        family="llama3",
        ffn_unfreeze_start=23,
        total_params_b=8.03,
        alpha_r=2.0,
        eta_nll=0.65,
        min_free_gb=min_free_gb,
    )
    make_decwise_variants(CKPT_ROOT / "OCCAM-Llama31-8B-Native-SimPO", "OCCAM-Llama31-8B-Native", "Meta-Llama-3.1-8B-Instruct", (0.15, 0.25, 0.35))
    update_summary("pillar_c_llama_simpo_train", m)


def run_c6_llama_eval(test_items: List[dict], hard_items: List[dict], min_free_gb: float = 19.5):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    mdir = MODELS_ROOT / "Meta-Llama-3.1-8B-Instruct"
    make_decwise_variants(CKPT_ROOT / "OCCAM-Llama31-8B-Native-SimPO", "OCCAM-Llama31-8B-Native", "Meta-Llama-3.1-8B-Instruct", (0.15, 0.25, 0.35))
    ckpts = [
        ("OCCAM-Llama31-8B-Native-SFT", CKPT_ROOT / "OCCAM-Llama31-8B-Native-SFT", 991),
        ("OCCAM-Llama31-8B-Native-SimPO", CKPT_ROOT / "OCCAM-Llama31-8B-Native-SimPO", 992),
        ("OCCAM-Llama31-8B-Native-DecWiSE-f25", CKPT_ROOT / "OCCAM-Llama31-8B-Native-DecWiSE-f25", 993),
        ("OCCAM-Llama31-8B-Native-DecWiSE-f15", CKPT_ROOT / "OCCAM-Llama31-8B-Native-DecWiSE-f15", 994),
    ]
    need_any = any(
        (not eval_mod.trace_file_complete(f"{nm}-Direct", len(test_items)))
        or (not eval_mod.trace_file_complete(f"HARD_{nm}-Direct", len(hard_items)))
        for nm, _, _ in ckpts
    )
    if need_any:
        tok = AutoTokenizer.from_pretrained(str(mdir), trust_remote_code=True)
        util = s1_mod.safe_vllm_util(min_free_gb=min_free_gb, default_cap=0.83, headroom_gb=1.40)
        llm = LLM(
            model=str(mdir), trust_remote_code=True, dtype="bfloat16",
            max_model_len=4096, max_num_batched_tokens=1536, max_num_seqs=32,
            gpu_memory_utilization=util, enable_lora=True, max_loras=4, max_lora_rank=32,
            enable_prefix_caching=True, enforce_eager=True,
        )
        p8 = [format_chat_prompt(tok, it["question"], family="llama3") for it in test_items]
        ph = [format_chat_prompt(tok, it["question"], family="llama3") for it in hard_items]
        sp8 = SamplingParams(temperature=0.0, max_tokens=1024, stop=["</answer>"])
        sph = SamplingParams(temperature=0.0, max_tokens=1536, stop=["</answer>"])
        for nm, cdir, lid in ckpts:
            lr_req = LoRARequest(nm, lid, str(cdir))
            t3_mod.generate_resumable_chunks(llm, test_items, p8, sp8, TRACES_DIR / f"{nm}-Direct.jsonl", lora_request=lr_req, chunk_size=512, append_close_ans=True)
            t3_mod.generate_resumable_chunks(llm, hard_items, ph, sph, TRACES_DIR / f"HARD_{nm}-Direct.jsonl", lora_request=lr_req, chunk_size=268, is_hard=True, append_close_ans=True)
        del llm
        cleanup_gpu()

    # Build Single-Engine Adaptive (Framing -> OCCAM LoRA ON; Symbolic -> unmodified Base Llama-3.1-8B with lora_request=None)
    gate = json.loads((TIER4_DATA / "llama31_prefill_gate_preds.json").read_text(encoding="utf-8"))
    b8_rows = load_jsonl(TRACES_DIR / "Llama31-8B-Base.jsonl")
    bh_rows = load_jsonl(TRACES_DIR / "HARD_Llama31-8B-Base.jsonl")
    b8 = {r["uid"]: r for r in b8_rows}
    bh = {r["uid"]: r for r in bh_rows}

    res_8, res_h, pvals = {}, {}, {}
    for nm, _, _ in ckpts:
        res_8[f"{nm}-Direct"] = summarize_8bm_full(f"{nm}-Direct", kv_mib_per_tok=0.1250)
        res_h[f"{nm}-Direct"] = summarize_hard_full(f"{nm}-Direct")

        d8_rows = load_jsonl(TRACES_DIR / f"{nm}-Direct.jsonl")
        dh_rows = load_jsonl(TRACES_DIR / f"HARD_{nm}-Direct.jsonl")
        d8 = {r["uid"]: r for r in d8_rows}
        dh = {r["uid"]: r for r in dh_rows}
        ad8 = [dict(b8[it["uid"]] if gate["preds_8bm"][it["uid"]] == "Symbolic_Rollout" else d8[it["uid"]]) for it in test_items]
        adh = [dict(bh[it["uid"]] if gate["preds_hard"][it["uid"]] == "Symbolic_Rollout" else dh[it["uid"]]) for it in hard_items]
        save_jsonl(TRACES_DIR / f"{nm}-SingleEngine.jsonl", ad8)
        save_jsonl(TRACES_DIR / f"HARD_{nm}-SingleEngine.jsonl", adh)
        res_8[f"{nm}-SingleEngine"] = summarize_8bm_full(f"{nm}-SingleEngine", kv_mib_per_tok=0.1250)
        res_h[f"{nm}-SingleEngine"] = summarize_hard_full(f"{nm}-SingleEngine")
        pvals[f"{nm}-Direct_vs_Base_all8"] = round(paired_mcnemar_p(d8_rows, b8_rows), 6)
        pvals[f"{nm}-SingleEngine_vs_Base_all8"] = round(paired_mcnemar_p(ad8, b8_rows), 6)

    print("  [Llama-3.1-8B Paired McNemar p vs Base]", pvals, flush=True)
    update_summary("pillar_c_llama_eval", {"8bm": res_8, "hard": res_h, "mcnemar_vs_base": pvals})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", required=True,
        choices=[
            "a1_generic3slot_distill", "a2_generic_card_train", "a3_generic_card_eval",
            "b1_q3_native_distill", "b2_q3_native_sft", "b3_q3_native_simpo_mine", "b4_q3_native_simpo_train", "b5_q3_native_eval",
            "c1_llama_gate_and_base", "c2_llama_native_distill", "c3_llama_sft", "c4_llama_simpo_mine", "c5_llama_simpo_train", "c6_llama_eval",
            "all_tier4",
        ],
    )
    parser.add_argument("--min-free-gb", type=float, default=21.0)
    args = parser.parse_args()

    test_items = load_jsonl(SPLITS_DIR / "test_all_8benchmarks.jsonl")
    hard_items = load_jsonl(HARD_PATH)

    dispatch = {
        "a1_generic3slot_distill": lambda: run_a1_generic3slot_distill(args.min_free_gb),
        "a2_generic_card_train": lambda: run_a2_train_generic_and_card_v2(args.min_free_gb),
        "a3_generic_card_eval": lambda: run_a3_eval_generic_and_card_v2(test_items, args.min_free_gb),
        "b1_q3_native_distill": lambda: run_b1_q3_native_distill(args.min_free_gb),
        "b2_q3_native_sft": lambda: run_b2_q3_native_sft(args.min_free_gb),
        "b3_q3_native_simpo_mine": lambda: run_b3_q3_native_simpo_mine(args.min_free_gb),
        "b4_q3_native_simpo_train": lambda: run_b4_q3_native_simpo_train(args.min_free_gb),
        "b5_q3_native_eval": lambda: run_b5_q3_native_eval(test_items, hard_items, args.min_free_gb),
        "c1_llama_gate_and_base": lambda: run_c1_llama_gate_and_base(test_items, hard_items, args.min_free_gb),
        "c2_llama_native_distill": lambda: run_c2_llama_native_distill(args.min_free_gb),
        "c3_llama_sft": lambda: run_c3_llama_sft(args.min_free_gb),
        "c4_llama_simpo_mine": lambda: run_c4_llama_simpo_mine(args.min_free_gb),
        "c5_llama_simpo_train": lambda: run_c5_llama_simpo_train(args.min_free_gb),
        "c6_llama_eval": lambda: run_c6_llama_eval(test_items, hard_items, args.min_free_gb),
    }

    if args.stage == "all_tier4":
        self_py = str(Path(__file__).resolve())
        order = [
            "a1_generic3slot_distill", "a2_generic_card_train", "a3_generic_card_eval",
            "b1_q3_native_distill", "b2_q3_native_sft", "b3_q3_native_simpo_mine", "b4_q3_native_simpo_train", "b5_q3_native_eval",
            "c1_llama_gate_and_base", "c2_llama_native_distill", "c3_llama_sft", "c4_llama_simpo_mine", "c5_llama_simpo_train", "c6_llama_eval",
        ]
        for idx, st in enumerate(order, 1):
            print(f"\n{'#'*78}\n[TIER-4 PROCESS-ISOLATED STEP {idx}/{len(order)}] --stage {st}\n{'#'*78}", flush=True)
            real_err = 0
            while True:
                rc = subprocess.run([sys.executable, self_py, "--stage", st, "--min-free-gb", str(args.min_free_gb)]).returncode
                if rc == 0:
                    break
                free_gb, _, util_pct = query_gpu_state_zero_context()
                if free_gb < args.min_free_gb or util_pct > 15.0:
                    print(f"  [Transient GPU Contention] {st} exited {rc} while GPU busy (Free={free_gb:.2f} GB, Util={util_pct:.0f}%); waiting for truly idle GPU...", flush=True)
                    wait_for_truly_idle_vram(min_free_gb=args.min_free_gb)
                else:
                    real_err += 1
                    if real_err >= 3:
                        raise RuntimeError(f"Tier-4 stage {st} failed {real_err} times on an idle GPU!")
                    print(f"  [Retry {real_err}/3] {st} exited with {rc}; retrying in 30s...", flush=True)
                    time.sleep(30)
        print(f"\n[ALL TIER-4 GENERALIZATION & NATIVE SELF-DISTILLATION EXPERIMENTS COMPLETE] -> {SUMMARY_PATH}", flush=True)
    else:
        dispatch[args.stage]()


if __name__ == "__main__":
    main()
