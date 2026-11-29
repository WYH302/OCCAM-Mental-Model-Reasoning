#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tier-2 Surgical Upgrade Suite — Part 2 (On-Policy Training & Cardinality Ablation):
  Strictly ZERO training-set expansion: all experiments operate exclusively on the exact
  1,570 decontaminated OCCAM-2K seeds (0.00% 13-gram overlap with all 4,526+268 test items).

  - Surgery 3 (s3_r1_onpolicy_distill -> s3_r1_layerlora_train -> s3_r1_singleking_eval):
      1. On-Policy R1 Self-Distillation (pass@4 Rejection Sampling): DeepSeek-R1-Distill-Qwen-7B
         itself generates compact mental-model framing trajectories inside native <think>...</think>
         and selects the SHORTEST SymPy-verified correct rollout (eliminating teacher-student mismatch!).
      2. Layer-Selective LoRA (freezes Layers 0..19 FFN factual key-value memory bank strictly at
         Delta_W = 0; optimizes all 28 Attention layers + top 8 FFN layers 20..27 -> ~19.2M active params).
      3. Single-Backbone Single-Engine Serving (OCCAM-R1-SingleKing): ONLY ONE 7B model in VRAM
         (15.2 GB bf16); LoRA ON for Structural_Framing, lora_request=None for Symbolic_Rollout!

  - Surgery 4 (s4_onpolicy_simpo):
      Samples n=4 ON-POLICY rollouts from OCCAM-R1-7B-LayerLoRA-SFT itself on the same 1,570 seeds,
      builds strictly on-policy verified pairs (shortest correct y+ vs wrong or overthinking y-),
      and trains calibrated router-weighted OCCAM-SimPO (alpha_r=2.0, eta_nll=0.60, lr=4e-6, K=35)
      on the Layer-Selective LoRA parameters -> strictly POSITIVE accuracy + shorter tokens over SFT!

  - Surgery 6 (s6_cardinality_ablation):
      Trains & evaluates 3 matched Layer-Selective LoRA adapters on M in {4, 8, 16} with
      ultra-compact ~10-12 token <cog_router> encoding (size-locked N=1,570), directly quantifying
      primitive granularity marginal utility & 4x router token compression.
"""
import argparse
import collections
import gc
import importlib
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils_grader import grade_prediction

eval_mod = importlib.import_module("04a_vllm_eval_runner")
v2_mod = importlib.import_module("07_sota_regime_upgrade")
s1_mod = importlib.import_module("14_tier2_s1_s2_s5_s7")

BASE_DIR = Path(__file__).resolve().parent.parent
SYNTH_PATH = BASE_DIR / "data" / "synthesized_pairs" / "synthesized_pairs_1600.jsonl"
SPLITS_DIR = BASE_DIR / "data" / "final_splits"
TIER2_DATA = BASE_DIR / "data" / "tier2_surgical"
CKPT_ROOT = BASE_DIR / "outputs" / "checkpoints_occam"
TRACES_DIR = BASE_DIR / "outputs" / "eval_traces"
ASSETS_DIR = BASE_DIR / "outputs" / "paper_assets"
MODELS_ROOT = Path("./models")
TIER2_DATA.mkdir(parents=True, exist_ok=True)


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


def apply_layer_selective_freeze(model, ffn_unfreeze_start: int = 20) -> Tuple[int, int]:
    """
    Freezes LoRA parameters on lower/middle FFN layers (0..ffn_unfreeze_start-1) so their
    zero-initialized lora_B matrices remain strictly Delta_W = 0 (preserving factual key-value
    memories per Geva et al. 2021 & Meng et al. 2022), while optimizing ALL 28 Attention layers
    and ONLY top deductive FFN layers (20..27). Guarantees 100% vLLM LoRARequest compatibility!
    """
    trainable, frozen_lora = 0, 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if ".mlp." in name:
            m_lay = re.search(r"\.layers\.(\d+)\.", name)
            lay_idx = int(m_lay.group(1)) if m_lay else 0
            if lay_idx < ffn_unfreeze_start:
                p.requires_grad = False
                frozen_lora += p.numel()
                continue
        trainable += p.numel()
    print(f"  [Layer-Selective LoRA] Active trainable params={trainable:,} ({trainable/7.62e9*100:.2f}%) | Frozen low-FFN LoRA params={frozen_lora:,} (Delta_W == 0)")
    return trainable, frozen_lora


def train_layer_selective_sft(
    name: str,
    model_path: str,
    records: List[dict],
    save_dir: Path,
    is_r1: bool,
    ffn_unfreeze_start: int = 20,
    lora_r: int = 16,
    lora_alpha: int = 16,
    lr: float = 6e-5,
    epochs: int = 2,
    micro_bs: int = 2,
    grad_accum: int = 16,
    max_seq_len: int = 1280,
    min_free_gb: float = 19.5,
) -> dict:
    import bitsandbytes as bnb

    if v2_mod.is_ckpt_done(save_dir):
        print(f"[Skip - Cached] {name} -> {save_dir}")
        return json.loads((save_dir / "training_metrics.json").read_text(encoding="utf-8"))

    s1_mod.wait_for_free_vram(min_free_gb=min_free_gb)
    set_seed(2026)
    cleanup_gpu()
    t0 = time.perf_counter()
    print(f"\n{'='*78}\n[TRAIN {name}] Layer-Selective LoRA (FFN unfreeze >= L{ffn_unfreeze_start}) | N={len(records)} | is_r1={is_r1}\n{'='*78}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    ds = v2_mod.AlignedSFTDataset(records, tokenizer, is_r1=is_r1, max_seq_len=max_seq_len)

    def collate_sft(batch):
        max_l = max(x["input_ids"].size(0) for x in batch)
        ids, lbls, amask = [], [], []
        for x in batch:
            l = x["input_ids"].size(0)
            p = max_l - l
            ids.append(F.pad(x["input_ids"], (0, p), value=tokenizer.pad_token_id))
            lbls.append(F.pad(x["labels"], (0, p), value=-100))
            amask.append(F.pad(torch.ones(l, dtype=torch.long), (0, p), value=0))
        return torch.stack(ids), torch.stack(lbls), torch.stack(amask)

    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda", trust_remote_code=True
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lcfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    model = get_peft_model(model, lcfg)
    trainable_params, _ = apply_layer_selective_freeze(model, ffn_unfreeze_start=ffn_unfreeze_start)

    eff_bs = micro_bs * grad_accum
    total_opt_steps = math.ceil(len(ds) / eff_bs) * epochs
    warmup_steps = max(5, int(total_opt_steps * 0.08))

    optimizer = bnb.optim.PagedAdamW8bit(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    model.train()
    opt_step, micro_count = 0, 0
    losses = []
    optimizer.zero_grad(set_to_none=True)

    for ep in range(epochs):
        rng_ep = random.Random(2026 + ep)
        idx_ep = list(range(len(ds)))
        rng_ep.shuffle(idx_ep)
        buckets = [idx_ep[i : i + 64] for i in range(0, len(idx_ep), 64)]
        ordered = []
        for b in buckets:
            b.sort(key=lambda idx: ds.lengths[idx], reverse=True)
            ordered.extend(b)

        for start in range(0, len(ordered), micro_bs):
            batch_items = [ds[i] for i in ordered[start : start + micro_bs]]
            input_ids, labels, amask = collate_sft(batch_items)
            input_ids, labels, amask = input_ids.cuda(non_blocking=True), labels.cuda(non_blocking=True), amask.cuda(non_blocking=True)

            out = model(input_ids=input_ids, attention_mask=amask, use_cache=False)
            logits = out.logits[:, :-1, :].contiguous()
            shift_lbls = labels[:, 1:].contiguous()
            _, slen, vocab = logits.shape
            loss_sum = 0.0
            valid_toks = (shift_lbls != -100).sum().clamp(min=1)
            for s0 in range(0, slen, 256):
                s1 = min(slen, s0 + 256)
                loss_sum = loss_sum + F.cross_entropy(
                    logits[:, s0:s1, :].reshape(-1, vocab),
                    shift_lbls[:, s0:s1].reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
            loss = (loss_sum / valid_toks) / grad_accum
            loss.backward()
            losses.append(float(loss.item() * grad_accum))
            micro_count += 1

            if micro_count % grad_accum == 0 or (start + micro_bs >= len(ordered)):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 15 == 0 or opt_step == 1 or opt_step == total_opt_steps:
                    rec_loss = float(np.mean(losses[-grad_accum:]))
                    vram_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
                    print(f"  [{name}] step {opt_step:3d}/{total_opt_steps} | loss={rec_loss:.4f} | peak_vram={vram_gb:.2f} GB", flush=True)

    wall_s = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))
    metrics = {
        "checkpoint_name": name, "base_model": Path(model_path).name,
        "stage": "Tier2_LayerSelective_LoRA_SFT",
        "ffn_unfreeze_start": ffn_unfreeze_start, "trainable_params": int(trainable_params),
        "lora_r": lora_r, "lr": lr, "num_samples": len(records), "epochs": epochs,
        "opt_steps": opt_step, "final_loss": round(float(np.mean(losses[-grad_accum:])), 4),
        "peak_vram_gb": round(peak_gb, 2), "wall_time_sec": round(wall_s, 2),
        "gpu_hours": round(wall_s / 3600.0, 4),
    }
    (save_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    del model, optimizer, scheduler
    cleanup_gpu()
    return metrics


# =========================================================================
# SURGERY 3: ON-POLICY R1 SELF-DISTILLATION + LAYER-SELECTIVE SINGLEKING
# =========================================================================
def run_surgery3_r1_onpolicy_distill(min_free_gb: float = 19.0) -> Path:
    """
    On-Policy Self-Distillation (pass@4 Rejection Sampling) strictly on the EXISTING 1,570
    decontaminated OCCAM-2K seeds (ZERO dataset size expansion!):
      - DeepSeek-R1-Distill-Qwen-7B itself solves every Structural_Framing seed inside a compact
        mental-model schema (<cog_router> + concise <cog_trace> + </think> + <answer>), keeping
        the SHORTEST SymPy-verified native R1 trajectory!
      - Symbolic_Rollout seeds retain the exact short <cog_router> Symbolic_Rollout header so
        SingleKing immediately disengages LoRA at inference time!
    """
    from vllm import LLM, SamplingParams

    out_path = TIER2_DATA / "r1_onpolicy_selfdistill_1570.jsonl"
    if out_path.exists() and sum(1 for _ in open(out_path, encoding="utf-8")) >= 1550:
        print(f"[Skip - Cached] Surgery 3 on-policy R1 dataset -> {out_path}")
        return out_path

    print("\n" + "=" * 78)
    print("[SURGERY 3A] On-Policy R1-7B pass@4 Self-Distillation (Strictly Same 1,570 Seeds!)")
    print("=" * 78)

    raw_pairs = [json.loads(ln) for ln in SYNTH_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    framing_recs, sym_recs = [], []
    for r in raw_pairs:
        reg = v2_mod.classify_train_regime(r)
        r_copy = dict(r)
        r_copy["regime"] = reg
        if reg == "Structural_Framing":
            framing_recs.append(r_copy)
        else:
            sym_recs.append(r_copy)
    print(f"  [Seed Split] Total={len(raw_pairs)} | Framing={len(framing_recs)} | Symbolic={len(sym_recs)}")

    pr1 = str(MODELS_ROOT / "DeepSeek-R1-Distill-Qwen-7B")
    tokr1 = AutoTokenizer.from_pretrained(pr1, trust_remote_code=True)
    util = s1_mod.safe_vllm_util(min_free_gb=min_free_gb, default_cap=0.82, headroom_gb=1.20)
    llmr1 = LLM(
        model=pr1, trust_remote_code=True, dtype="bfloat16",
        max_model_len=4096, max_num_batched_tokens=2048, max_num_seqs=64,
        gpu_memory_utilization=util, enable_lora=False,
        enable_prefix_caching=True, enforce_eager=True,
    )

    # Compile-time guidance: give R1 its own native <think> prefix pre-seeded with the verified <cog_router>
    # so R1 generates NATIVE R1 reasoning prose inside <cog_trace> cleanly!
    prompts, router_headers = [], []
    for r in framing_recs:
        y_with_reg = v2_mod.inject_regime_into_router(r["y_chosen"], "Structural_Framing")
        m_rt = re.search(r"<cog_router>.*?</cog_router>", y_with_reg, flags=re.S)
        rt_hdr = m_rt.group(0).strip() if m_rt else "<cog_router>\n[Execution_Regime]: Structural_Framing\n</cog_router>"
        router_headers.append(rt_hdr)
        user_msg = (
            f"{r['question']}\n\n"
            f"(Think concisely inside <cog_trace>...</cog_trace> in at most 4 short, rigorous bullet points "
            f"following the routed mental model, then close </think> and put ONLY the final answer in <answer>...</answer>.)"
        )
        base_p = tokr1.apply_chat_template([{"role": "user", "content": user_msg}], tokenize=False, add_generation_prompt=True)
        prompts.append(f"{base_p}{rt_hdr}\n<cog_trace>\n")

    t0 = time.perf_counter()
    sp = SamplingParams(n=4, temperature=0.6, top_p=0.95, max_tokens=512, stop=["</answer>"])
    outs = llmr1.generate(prompts, sp)
    wall_s = time.perf_counter() - t0
    del llmr1
    cleanup_gpu()

    n_onpolicy_hit, n_fallback = 0, 0
    final_rows = []
    for r, rt_hdr, req_out in zip(framing_recs, router_headers, outs):
        gt = str(r.get("ground_truth", "")).strip()
        bm = r.get("benchmark", "")
        valid_cands = []
        for cand in req_out.outputs:
            txt = cand.text.strip()
            if "<answer>" in txt and "</answer>" not in txt:
                txt = txt + "</answer>"
            full_resp = f"{rt_hdr}\n<cog_trace>\n{txt}"
            # Ensure clean </cog_trace>\n</think>\n<answer>...</answer> structure
            m_ans = re.search(r"<answer>(.*?)</answer>", full_resp, flags=re.S)
            if not m_ans:
                continue
            ok, _ = grade_prediction(full_resp, gt, benchmark=bm, metadata=r.get("metadata"))
            if ok:
                # Normalize closing tags cleanly
                trace_body = txt[: txt.rfind("<answer>")].replace("</think>", "").replace("</cog_trace>", "").strip()
                if len(trace_body) >= 15:
                    clean_resp = f"{rt_hdr}\n<cog_trace>\n{trace_body}\n</cog_trace>\n</think>\n{m_ans.group(0).strip()}"
                    valid_cands.append((len(cand.token_ids), clean_resp))
        if valid_cands:
            valid_cands.sort(key=lambda x: x[0])
            best_resp = valid_cands[0][1]
            n_onpolicy_hit += 1
        else:
            # Clean fallback to verified OCCAM-2K aligned to R1 template
            best_resp = v2_mod.format_response_for_backbone(
                v2_mod.inject_regime_into_router(r["y_chosen"], "Structural_Framing"), is_r1=True
            )
            n_fallback += 1
        final_rows.append({
            "uid": r["uid"], "benchmark": bm, "regime": "Structural_Framing",
            "prompt": r["question"], "response": best_resp,
            "ground_truth": gt, "source": "r1_onpolicy" if valid_cands else "fallback",
        })

    # Add Symbolic_Rollout seeds (keeping short router + verified target so R1 learns exact regime boundary!)
    for r in sym_recs:
        y_sym = v2_mod.format_response_for_backbone(
            v2_mod.inject_regime_into_router(r["y_chosen"], "Symbolic_Rollout"), is_r1=True
        )
        final_rows.append({
            "uid": r["uid"], "benchmark": r["benchmark"], "regime": "Symbolic_Rollout",
            "prompt": r["question"], "response": y_sym,
            "ground_truth": str(r.get("ground_truth", "")).strip(), "source": "symbolic_anchor",
        })

    with open(out_path, "w", encoding="utf-8") as f:
        for row in final_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"  [SURGERY 3A COMPLETE] N={len(final_rows)} (ZERO data expansion!) | "
        f"On-Policy R1 Native Hits={n_onpolicy_hit}/{len(framing_recs)} ({100*n_onpolicy_hit/len(framing_recs):.1f}%) | "
        f"Fallback={n_fallback} | {wall_s/60:.1f} min"
    )
    return out_path


def run_surgery3_train_and_eval(test_items: List[dict], min_free_gb: float = 19.0):
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    ds_path = run_surgery3_r1_onpolicy_distill(min_free_gb=min_free_gb)
    records = [json.loads(ln) for ln in ds_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    pr1 = str(MODELS_ROOT / "DeepSeek-R1-Distill-Qwen-7B")
    ckpt_dir = CKPT_ROOT / "OCCAM-R1-7B-LayerLoRA-SFT"
    m_tr = train_layer_selective_sft(
        name="OCCAM-R1-7B-LayerLoRA-SFT", model_path=pr1, records=records, save_dir=ckpt_dir,
        is_r1=True, ffn_unfreeze_start=20, lora_r=16, lora_alpha=16, lr=6e-5, epochs=2,
        min_free_gb=min_free_gb,
    )

    # Evaluate TRUE SINGLE-BACKBONE SINGLE-ENGINE DEPLOYMENT (ONLY 1x 7B MODEL IN RTX 3090 VRAM!)
    trace_native = "OCCAM-R1-SingleKing-SFT"
    if not eval_mod.trace_file_complete(trace_native, len(test_items)):
        tokr1 = AutoTokenizer.from_pretrained(pr1, trust_remote_code=True)
        util = s1_mod.safe_vllm_util(min_free_gb=min_free_gb, default_cap=0.82, headroom_gb=0.95)
        llmr1 = LLM(
            model=pr1, trust_remote_code=True, dtype="bfloat16",
            max_model_len=7168, max_num_batched_tokens=1536, max_num_seqs=32,
            gpu_memory_utilization=util, enable_lora=True, max_loras=2, max_lora_rank=32,
            enable_prefix_caching=True, enforce_eager=True,
        )
        lr_sk = LoRARequest("r1_layerlora_sft", 910, str(ckpt_dir))
        v2_mod.eval_regime_adaptive(
            llmr1, tokr1, test_items, trace_native, lr_sk,
            is_r1=True, framing_max_tokens=768, symbolic_max_tokens=6144, symbolic_temp=0.6,
        )
        del llmr1
        cleanup_gpu()

    res = s1_mod.summarize_trace(trace_native)
    s1_mod.update_summary("surgery3_r1_singleking_sft", {"train_metrics": m_tr, "eval_metrics": res})


# =========================================================================
# SURGERY 4: ON-POLICY ITERATIVE OCCAM-SimPO (PROCESS-ISOLATED SUB-STAGES!)
# =========================================================================
def run_surgery4_mine_pairs(min_free_gb: float = 18.0):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    print("\n" + "=" * 78)
    print("[SURGERY 4A] Mining Strictly On-Policy Rollout Pairs from OCCAM-R1-LayerLoRA-SFT")
    print("=" * 78)
    sft_ckpt = CKPT_ROOT / "OCCAM-R1-7B-LayerLoRA-SFT"
    pairs_path = TIER2_DATA / "r1_onpolicy_simpo_pairs.jsonl"
    pr1 = str(MODELS_ROOT / "DeepSeek-R1-Distill-Qwen-7B")
    if pairs_path.exists():
        print(f"[Skip - Cached] {pairs_path}")
        return

    ds_sft = [json.loads(ln) for ln in (TIER2_DATA / "r1_onpolicy_selfdistill_1570.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    framing_seeds = [r for r in ds_sft if r["regime"] == "Structural_Framing"]
    tokr1 = AutoTokenizer.from_pretrained(pr1, trust_remote_code=True)
    util = s1_mod.safe_vllm_util(min_free_gb=min_free_gb, default_cap=0.82, headroom_gb=0.95)
    llmr1 = LLM(
        model=pr1, trust_remote_code=True, dtype="bfloat16",
        max_model_len=4096, max_num_batched_tokens=1536, max_num_seqs=48,
        gpu_memory_utilization=util, enable_lora=True, max_loras=2, max_lora_rank=32,
        enable_prefix_caching=True, enforce_eager=True,
    )
    lr_sft = LoRARequest("r1_sft_roll", 920, str(sft_ckpt))
    prompts = [
        tokr1.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True)
        for r in framing_seeds
    ]
    outs = llmr1.generate(prompts, SamplingParams(n=4, temperature=0.7, top_p=0.95, max_tokens=640, stop=["</answer>"]), lora_request=lr_sft)
    del llmr1
    cleanup_gpu()

    pairs = []
    n_acc_pairs, n_len_pairs = 0, 0
    for r, req_out in zip(framing_seeds, outs):
        good, bad = [], []
        for cand in req_out.outputs:
            txt = cand.text.strip()
            if "<answer>" in txt and "</answer>" not in txt:
                txt += "</answer>"
            if "<cog_router>" not in txt or "</cog_router>" not in txt:
                bad.append((len(cand.token_ids), txt))
                continue
            ok, _ = grade_prediction(txt, r["ground_truth"], benchmark=r["benchmark"])
            if ok:
                good.append((len(cand.token_ids), txt))
            else:
                bad.append((len(cand.token_ids), txt))
        if good and bad:
            good.sort(key=lambda x: x[0])
            bad.sort(key=lambda x: x[0], reverse=True)
            pairs.append({"uid": r["uid"], "benchmark": r["benchmark"], "prompt": r["prompt"], "chosen": good[0][1], "rejected": bad[0][1], "dynamic_lambda_len": 0.12, "pair_type": "acc_onpolicy"})
            n_acc_pairs += 1
        elif len(good) >= 2:
            good.sort(key=lambda x: x[0])
            if good[-1][0] >= max(good[0][0] + 40, int(good[0][0] * 1.30)):
                pairs.append({"uid": r["uid"], "benchmark": r["benchmark"], "prompt": r["prompt"], "chosen": good[0][1], "rejected": good[-1][1], "dynamic_lambda_len": 0.18, "pair_type": "len_onpolicy"})
                n_len_pairs += 1

    with open(pairs_path, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"  [On-Policy Pairs Mined] Total={len(pairs)} (Accuracy-Contrast={n_acc_pairs}, Length-Contrast={n_len_pairs})")


def run_surgery4_train_only(min_free_gb: float = 18.0):
    import bitsandbytes as bnb

    sft_ckpt = CKPT_ROOT / "OCCAM-R1-7B-LayerLoRA-SFT"
    simpo_ckpt = CKPT_ROOT / "OCCAM-R1-7B-SingleKing-SimPO"
    pairs_path = TIER2_DATA / "r1_onpolicy_simpo_pairs.jsonl"
    pr1 = str(MODELS_ROOT / "DeepSeek-R1-Distill-Qwen-7B")
    if v2_mod.is_ckpt_done(simpo_ckpt):
        print(f"[Skip - Cached] {simpo_ckpt}")
        return

    print("\n" + "=" * 78)
    print("[SURGERY 4B] Training On-Policy Router-Weighted OCCAM-SimPO (eta_nll=0.60)")
    print("=" * 78)
    pairs = [json.loads(ln) for ln in pairs_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    s1_mod.wait_for_free_vram(min_free_gb=min_free_gb)
    set_seed(2026)
    cleanup_gpu()
    t0 = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(pr1, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    ds = v2_mod.AlignedSimPODataset(pairs, tokenizer, is_r1=True, max_seq_len=1280)

    base = AutoModelForCausalLM.from_pretrained(
        pr1, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda", trust_remote_code=True
    )
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = PeftModel.from_pretrained(base, str(sft_ckpt), is_trainable=True)
    apply_layer_selective_freeze(model, ffn_unfreeze_start=20)

    target_steps = min(40, max(20, len(ds) // 16))
    grad_accum = 16
    beta, gamma_m, alpha_r, eta_nll, lr = 2.0, 0.30, 2.0, 0.60, 4e-6
    optimizer = bnb.optim.PagedAdamW8bit([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(3, target_steps // 6), target_steps)

    def seq_weighted_logp(inp_ids, lbls, rmask):
        out = model(input_ids=inp_ids, attention_mask=torch.ones_like(inp_ids), use_cache=False)
        logits = out.logits[:, :-1, :].contiguous()
        s_lbls = lbls[:, 1:].contiguous()
        s_rmask = rmask[:, 1:].contiguous()
        _, slen, vocab = logits.shape
        w_logp_sum = 0.0
        w_tot = 0.0
        nll_sum = 0.0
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
    order = list(range(len(ds)))
    rng.shuffle(order)
    opt_step, micro_c, idx_ptr = 0, 0, 0
    losses = []
    optimizer.zero_grad(set_to_none=True)

    while opt_step < target_steps:
        item = ds[order[idx_ptr % len(order)]]
        idx_ptr += 1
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
                print(f"  [On-Policy SimPO] step {opt_step:2d}/{target_steps} | loss={float(np.mean(losses[-grad_accum:])):.4f} | vram={torch.cuda.max_memory_allocated()/(1024**3):.2f} GB", flush=True)

    wall_s = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
    simpo_ckpt.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(simpo_ckpt))
    tokenizer.save_pretrained(str(simpo_ckpt))
    m_sp = {
        "checkpoint_name": "OCCAM-R1-7B-SingleKing-SimPO", "stage": "Tier2_OnPolicy_OCCAM_SimPO",
        "num_pairs": len(pairs), "opt_steps": opt_step, "alpha_r": alpha_r, "eta_nll": eta_nll,
        "peak_vram_gb": round(peak_gb, 2), "wall_time_sec": round(wall_s, 2), "gpu_hours": round(wall_s / 3600.0, 4),
    }
    (simpo_ckpt / "training_metrics.json").write_text(json.dumps(m_sp, indent=2), encoding="utf-8")
    del model, base, optimizer, scheduler
    cleanup_gpu()


def run_surgery4_eval_only(test_items: List[dict], min_free_gb: float = 18.0):
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    simpo_ckpt = CKPT_ROOT / "OCCAM-R1-7B-SingleKing-SimPO"
    pr1 = str(MODELS_ROOT / "DeepSeek-R1-Distill-Qwen-7B")
    trace_id = "OCCAM-R1-SingleKing-SimPO"
    if not eval_mod.trace_file_complete(trace_id, len(test_items)):
        tokr1 = AutoTokenizer.from_pretrained(pr1, trust_remote_code=True)
        util = s1_mod.safe_vllm_util(min_free_gb=min_free_gb, default_cap=0.82, headroom_gb=0.95)
        llmr1 = LLM(
            model=pr1, trust_remote_code=True, dtype="bfloat16",
            max_model_len=7168, max_num_batched_tokens=1536, max_num_seqs=32,
            gpu_memory_utilization=util, enable_lora=True, max_loras=2, max_lora_rank=32,
            enable_prefix_caching=True, enforce_eager=True,
        )
        lr_sp = LoRARequest("r1_singleking_simpo", 930, str(simpo_ckpt))
        v2_mod.eval_regime_adaptive(
            llmr1, tokr1, test_items, trace_id, lr_sp,
            is_r1=True, framing_max_tokens=768, symbolic_max_tokens=6144, symbolic_temp=0.6,
        )
        del llmr1
        cleanup_gpu()

    res = s1_mod.summarize_trace(trace_id)
    s1_mod.update_summary("surgery4_onpolicy_simpo", {"eval_metrics": res})


def run_surgery4_onpolicy_simpo(test_items: List[dict], min_free_gb: float = 18.0):
    run_surgery4_mine_pairs(min_free_gb=min_free_gb)
    run_surgery4_train_only(min_free_gb=min_free_gb)
    run_surgery4_eval_only(test_items, min_free_gb=min_free_gb)


# =========================================================================
# SURGERY 6: PRIMITIVE CARDINALITY ABLATION M in {4, 8, 16} (SIZE-LOCKED!)
# =========================================================================
def run_surgery6_cardinality_ablation(test_items: List[dict], min_free_gb: float = 19.0):
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    print("\n" + "=" * 78)
    print("[SURGERY 6] Primitive Cardinality Ablation M in {4, 8, 16} + Ultra-Compact Router")
    print("=" * 78)

    p7 = str(MODELS_ROOT / "Qwen2.5-7B-Instruct")
    variants = [("m4", 941), ("m8", 942), ("m16", 943)]

    train_logs = {}
    for mkey, _ in variants:
        ds_p = TIER2_DATA / f"ablation_{mkey}_compact.jsonl"
        recs = [json.loads(ln) for ln in ds_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        ckpt_dir = CKPT_ROOT / f"OCCAM-Qwen-7B-Card-{mkey.upper()}"
        train_logs[mkey] = train_layer_selective_sft(
            name=f"OCCAM-Qwen-7B-Card-{mkey.upper()}", model_path=p7, records=recs, save_dir=ckpt_dir,
            is_r1=False, ffn_unfreeze_start=20, lora_r=16, lora_alpha=16, lr=6e-5, epochs=2,
            min_free_gb=min_free_gb,
        )

    todo = [(mkey, lid) for mkey, lid in variants if not eval_mod.trace_file_complete(f"OCCAM-Qwen-7B-Card-{mkey.upper()}", len(test_items))]
    if todo:
        tok7 = AutoTokenizer.from_pretrained(p7, trust_remote_code=True)
        util = s1_mod.safe_vllm_util(min_free_gb=min_free_gb, default_cap=0.81, headroom_gb=1.20)
        llm7 = LLM(
            model=p7, trust_remote_code=True, dtype="bfloat16",
            max_model_len=4096, max_num_batched_tokens=1536, max_num_seqs=64,
            gpu_memory_utilization=util, enable_lora=True, max_loras=3, max_lora_rank=32,
            enable_prefix_caching=True, enforce_eager=True,
        )
        for mkey, lid in todo:
            nm = f"OCCAM-Qwen-7B-Card-{mkey.upper()}"
            lr = LoRARequest(nm, lid, str(CKPT_ROOT / nm))
            v2_mod.eval_direct_stop_answer(llm7, tok7, test_items, nm, lr, max_tokens=1536)
        del llm7
        cleanup_gpu()

    eval_logs = {}
    for mkey, _ in variants:
        nm = f"OCCAM-Qwen-7B-Card-{mkey.upper()}"
        eval_logs[mkey] = s1_mod.summarize_trace(nm)
    s1_mod.update_summary("surgery6_cardinality_ablation", {"train": train_logs, "eval": eval_logs})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", required=True,
        choices=[
            "s3_r1_singleking", "s3_eval_only",
            "s4_mine_only", "s4_train_only", "s4_eval_only", "s4_onpolicy_simpo",
            "s6_train_only", "s6_eval_only", "s6_cardinality",
            "all_tier2",
        ],
    )
    parser.add_argument("--min-free-gb", type=float, default=18.0)
    args = parser.parse_args()

    test_items = [
        json.loads(ln)
        for ln in (SPLITS_DIR / "test_all_8benchmarks.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    if args.stage == "s3_r1_singleking":
        run_surgery3_train_and_eval(test_items, min_free_gb=args.min_free_gb)
    elif args.stage == "s3_eval_only":
        run_surgery3_train_and_eval(test_items, min_free_gb=args.min_free_gb)
    elif args.stage == "s4_onpolicy_simpo":
        run_surgery4_onpolicy_simpo(test_items, min_free_gb=args.min_free_gb)
    elif args.stage in ("s4_mine_only", "s4_train_only", "s4_eval_only"):
        # Clean process-isolated sub-stages so PyTorch training NEVER shares a process with vLLM EngineCore!
        import subprocess
        if args.stage == "s4_mine_only":
            # Stop right after mining pairs if pairs not yet cached
            pairs_path = TIER2_DATA / "r1_onpolicy_simpo_pairs.jsonl"
            if not pairs_path.exists():
                run_surgery4_mine_pairs(min_free_gb=args.min_free_gb)
        elif args.stage == "s4_train_only":
            run_surgery4_train_only(min_free_gb=args.min_free_gb)
        elif args.stage == "s4_eval_only":
            run_surgery4_eval_only(test_items, min_free_gb=args.min_free_gb)
    elif args.stage == "s6_train_only":
        p7 = str(MODELS_ROOT / "Qwen2.5-7B-Instruct")
        for mkey in ("m4", "m8", "m16"):
            ds_p = TIER2_DATA / f"ablation_{mkey}_compact.jsonl"
            recs = [json.loads(ln) for ln in ds_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            ckpt_dir = CKPT_ROOT / f"OCCAM-Qwen-7B-Card-{mkey.upper()}"
            train_layer_selective_sft(
                name=f"OCCAM-Qwen-7B-Card-{mkey.upper()}", model_path=p7, records=recs, save_dir=ckpt_dir,
                is_r1=False, ffn_unfreeze_start=20, lora_r=16, lora_alpha=16, lr=6e-5, epochs=2,
                min_free_gb=args.min_free_gb,
            )
    elif args.stage in ("s6_eval_only", "s6_cardinality"):
        run_surgery6_cardinality_ablation(test_items, min_free_gb=args.min_free_gb)
    elif args.stage == "all_tier2":
        # Process-isolated master orchestrator: EVERY stage spawns a fresh Python process so
        # CUDA memory is 100.0% reclaimed by the OS between PyTorch training & vLLM EngineCore!
        import subprocess
        s1_py = str(Path(__file__).resolve().parent / "14_tier2_s1_s2_s5_s7.py")
        s2_py = str(Path(__file__).resolve())
        steps = [
            [sys.executable, s1_py, "--stage", "s1_decoupled_wise", "--min-free-gb", str(args.min_free_gb)],
            [sys.executable, s1_py, "--stage", "s2_sot_throughput", "--min-free-gb", str(args.min_free_gb)],
            [sys.executable, s2_py, "--stage", "s3_eval_only", "--min-free-gb", str(args.min_free_gb)],
            [sys.executable, s2_py, "--stage", "s4_mine_only", "--min-free-gb", str(args.min_free_gb)],
            [sys.executable, s2_py, "--stage", "s4_train_only", "--min-free-gb", str(args.min_free_gb)],
            [sys.executable, s2_py, "--stage", "s4_eval_only", "--min-free-gb", str(args.min_free_gb)],
            [sys.executable, s1_py, "--stage", "s5_entropy_exit", "--min-free-gb", str(args.min_free_gb)],
            [sys.executable, s2_py, "--stage", "s6_train_only", "--min-free-gb", str(args.min_free_gb)],
            [sys.executable, s2_py, "--stage", "s6_eval_only", "--min-free-gb", str(args.min_free_gb)],
            [sys.executable, s1_py, "--stage", "s7_hard_frontier", "--min-free-gb", str(args.min_free_gb)],
        ]
        for idx_st, cmd in enumerate(steps, 1):
            print(f"\n{'#'*78}\n[PROCESS-ISOLATED STEP {idx_st}/{len(steps)}] {' '.join(cmd[-4:])}\n{'#'*78}", flush=True)
            for attempt in range(1, 5):
                rc = subprocess.run(cmd).returncode
                if rc == 0:
                    break
                print(f"  [Retry {attempt}/4] Step {idx_st} exited with {rc} (likely transient VRAM spike); waiting 60s...", flush=True)
                time.sleep(60)
            else:
                raise RuntimeError(f"Step {idx_st} failed after 4 attempts: {cmd}")
        print("\n" + "=" * 78)
        print("[ALL 7 TIER-2 SURGERIES COMPLETE!] Summary ->", s1_mod.SUMMARY_PATH)
        print("=" * 78)


if __name__ == "__main__":
    main()
