import os
import gc
import math
import time
import json
import random
import argparse
import datetime
import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    get_cosine_schedule_with_warmup,
)
from malora_lib import inject_adapters, get_target_modules, get_adapter_state_dict


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PackedBlockDataset(Dataset):
    def __init__(self, texts, tokenizer, block_size: int = 256, is_mlm: bool = False):
        eos_id = tokenizer.sep_token_id if is_mlm else tokenizer.eos_token_id
        all_ids = []
        chunk = 4096
        for i in range(0, len(texts), chunk):
            enc = tokenizer(texts[i : i + chunk], add_special_tokens=False, truncation=False)["input_ids"]
            for ids in enc:
                if ids:
                    all_ids.extend(ids)
                    all_ids.append(eos_id)

        n_blocks = len(all_ids) // block_size
        trimmed = all_ids[: n_blocks * block_size]
        self.blocks = torch.tensor(trimmed, dtype=torch.long).view(n_blocks, block_size)

    def __len__(self):
        return self.blocks.shape[0]

    def __getitem__(self, idx):
        return self.blocks[idx]


def make_mlm_collate(tokenizer, mlm_prob: float = 0.15):
    mask_id = tokenizer.mask_token_id
    vocab_size = len(tokenizer)
    special_ids = set(tokenizer.all_special_ids)

    def collate(batch):
        input_ids = torch.stack(batch, dim=0)
        labels = input_ids.clone()
        prob = torch.full(labels.shape, mlm_prob)
        for sid in special_ids:
            prob.masked_fill_(input_ids == sid, 0.0)

        masked = torch.bernoulli(prob).bool()
        labels[~masked] = -100

        replace_mask = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked
        input_ids[replace_mask] = mask_id

        rand_mask = torch.bernoulli(torch.full(labels.shape, 0.5)).bool() & masked & ~replace_mask
        rand_words = torch.randint(vocab_size, labels.shape, dtype=torch.long)
        input_ids[rand_mask] = rand_words[rand_mask]

        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "labels": labels,
        }

    return collate


def clm_collate(batch):
    input_ids = torch.stack(batch, dim=0)
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "labels": input_ids.clone(),
    }


@torch.no_grad()
def evaluate_qwen(model, tokenizer, df: pd.DataFrame, device, max_len: int = 768, batch_size: int = 4):
    model.eval()
    texts = df["text"].tolist()
    syl_counts = df["syllable_count"].tolist()
    n_rows = len(texts)

    sent_nll = np.full(n_rows, np.nan, dtype=np.float64)
    sent_bpb = np.full(n_rows, np.nan, dtype=np.float64)
    sent_records = []

    total_nll = 0.0
    total_tokens = 0
    total_bytes = 0
    total_syls = 0
    truncated_count = 0

    for i in range(0, n_rows, batch_size):
        b_texts = texts[i : i + batch_size]
        b_syls = syl_counts[i : i + batch_size]
        enc = tokenizer(
            b_texts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)
        labels = input_ids.masked_fill(attn_mask == 0, -100)

        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)

        logits = out.logits[:, :-1, :].float()
        targets = labels[:, 1:]
        tok_loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view(targets.shape)

        valid = (targets != -100)
        for j in range(len(b_texts)):
            row_idx = i + j
            n_valid = int(valid[j].sum().item())
            if n_valid == 0:
                continue

            n_toks = int(attn_mask[j].sum().item())
            nll = float(tok_loss[j][valid[j]].sum().item())

            # align bytes/syllables with exact scored tokens if truncated
            if n_toks == max_len:
                truncated_count += 1
                used_ids = input_ids[j, :n_toks].tolist()
                used_text = tokenizer.decode(used_ids, skip_special_tokens=True)
                n_bytes = max(1, len(used_text.encode("utf-8")))
                char_ratio = min(1.0, len(used_text) / max(1, len(b_texts[j])))
                n_syl = max(1.0, float(b_syls[j]) * char_ratio)
            else:
                n_bytes = max(1, len(b_texts[j].encode("utf-8")))
                n_syl = float(b_syls[j])

            total_nll += nll
            total_tokens += n_valid
            total_bytes += n_bytes
            total_syls += n_syl

            sent_nll[row_idx] = nll / n_valid
            sent_bpb[row_idx] = (nll / math.log(2)) / n_bytes

            sent_records.append({
                "fertility": n_toks / max(n_syl, 1.0),
                "nll": nll,
                "n_valid": n_valid,
                "n_bytes": n_bytes,
                "n_syl": n_syl,
            })

    rdf = pd.DataFrame(sent_records)
    rdf["bucket"] = pd.qcut(rdf["fertility"], q=3, labels=["low", "mid", "high"], duplicates="drop")

    bucket_metrics = {}
    for bname, grp in rdf.groupby("bucket", observed=False):
        b_bits = grp["nll"].sum() / math.log(2)
        bucket_metrics[str(bname)] = {
            "mean_fertility": round(float(grp["fertility"].mean()), 3),
            "bpb": round(float(b_bits / grp["n_bytes"].sum()), 4),
            "bps": round(float(b_bits / grp["n_syl"].sum()), 4),
            "ppl": round(float(math.exp(grp["nll"].sum() / grp["n_valid"].sum())), 3),
        }

    bits = total_nll / math.log(2)
    metrics = {
        "overall": {
            "nll": round(total_nll / total_tokens, 4),
            "ppl": round(math.exp(total_nll / total_tokens), 3),
            "bpb": round(bits / total_bytes, 4),
            "bps": round(bits / total_syls, 4),
            "truncated_sentences": truncated_count,
        },
        "fertility_buckets": bucket_metrics,
    }
    return metrics, sent_nll, sent_bpb


@torch.no_grad()
def evaluate_xlmr(model, tokenizer, df: pd.DataFrame, device, max_len: int = 512, batch_size: int = 16, seed: int = 42):
    model.eval()
    texts = df["text"].tolist()
    syl_counts = df["syllable_count"].tolist()
    n_rows = len(texts)

    gen = torch.Generator().manual_seed(seed)
    mask_id = tokenizer.mask_token_id
    special_ids = set(tokenizer.all_special_ids)

    sent_nll = np.full(n_rows, np.nan, dtype=np.float64)
    sent_acc = np.full(n_rows, np.nan, dtype=np.float64)
    sent_records = []

    total_nll = 0.0
    total_correct = 0
    total_masked = 0

    for i in range(0, n_rows, batch_size):
        b_texts = texts[i : i + batch_size]
        b_syls = syl_counts[i : i + batch_size]
        enc = tokenizer(
            b_texts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"]
        attn_mask = enc["attention_mask"]
        labels = torch.full_like(input_ids, -100)

        for j in range(len(b_texts)):
            cand = [
                k for k in range(input_ids.shape[1])
                if attn_mask[j, k] == 1 and int(input_ids[j, k]) not in special_ids
            ]
            if not cand:
                continue
            n_m = max(1, int(round(0.15 * len(cand))))
            perm = torch.randperm(len(cand), generator=gen)[:n_m].tolist()
            for idx in perm:
                pos = cand[idx]
                labels[j, pos] = input_ids[j, pos]
                input_ids[j, pos] = mask_id

        input_ids = input_ids.to(device)
        attn_mask = attn_mask.to(device)
        labels = labels.to(device)

        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(input_ids=input_ids, attention_mask=attn_mask)

        logits = out.logits.float()
        tok_loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view(labels.shape)
        preds = logits.argmax(dim=-1)

        valid = (labels != -100)
        for j in range(len(b_texts)):
            row_idx = i + j
            n_m = int(valid[j].sum().item())
            if n_m == 0:
                continue
            nll = float(tok_loss[j][valid[j]].sum().item())
            corr = int((preds[j][valid[j]] == labels[j][valid[j]]).sum().item())
            n_toks = max(1, int(attn_mask[j].sum().item()) - 2)
            n_syl = float(b_syls[j])

            total_nll += nll
            total_correct += corr
            total_masked += n_m

            sent_nll[row_idx] = nll / n_m
            sent_acc[row_idx] = corr / n_m

            sent_records.append({
                "fertility": n_toks / max(n_syl, 1.0),
                "nll": nll,
                "correct": corr,
                "n_masked": n_m,
            })

    rdf = pd.DataFrame(sent_records)
    rdf["bucket"] = pd.qcut(rdf["fertility"], q=3, labels=["low", "mid", "high"], duplicates="drop")

    bucket_metrics = {}
    for bname, grp in rdf.groupby("bucket", observed=False):
        mean_nll = grp["nll"].sum() / grp["n_masked"].sum()
        bucket_metrics[str(bname)] = {
            "mean_fertility": round(float(grp["fertility"].mean()), 3),
            "masked_nll": round(float(mean_nll), 4),
            "masked_ppl": round(float(math.exp(mean_nll)), 3),
            "masked_acc": round(float(grp["correct"].sum() / grp["n_masked"].sum()), 4),
        }

    mean_nll = total_nll / total_masked
    metrics = {
        "overall": {
            "masked_nll": round(mean_nll, 4),
            "masked_ppl": round(math.exp(mean_nll), 3),
            "masked_acc": round(total_correct / total_masked, 4),
        },
        "fertility_buckets": bucket_metrics,
    }
    return metrics, sent_nll, sent_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", choices=["qwen", "xlmr"], required=True)
    parser.add_argument("--adapter", choices=["none", "lora", "gated_lora", "malora"], required=True)
    parser.add_argument("--r", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.0)
    parser.add_argument("--d_state", type=int, default=8)
    parser.add_argument("--d_conv", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max_steps", type=int, default=1600)
    parser.add_argument("--eval_every", type=int, default=400)
    parser.add_argument("--val_samples", type=int, default=1000)
    parser.add_argument("--train_samples", type=int, default=-1)
    parser.add_argument("--eval_samples", type=int, default=5000)
    parser.add_argument("--block_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_ddp = world_size > 1

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    if is_ddp:
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))
    is_main = (local_rank == 0)
    set_seed(args.seed + local_rank)

    if args.model_type == "qwen":
        model_id = "Qwen/Qwen2.5-1.5B"
        bidirectional = False
        is_mlm = False
        eval_max_len = 768
    else:
        model_id = "FacebookAI/xlm-roberta-base"
        bidirectional = True
        is_mlm = True
        eval_max_len = 512

    target_suffixes = get_target_modules(args.model_type)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if is_mlm:
        model = AutoModelForMaskedLM.from_pretrained(model_id, dtype=torch.float16)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16)
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    model, param_info = inject_adapters(
        model,
        adapter_type=args.adapter,
        target_suffixes=target_suffixes,
        r=args.r,
        alpha=args.alpha,
        d_state=args.d_state,
        d_conv=args.d_conv,
        bidirectional=bidirectional,
    )
    model.to(device)

    if args.adapter != "none":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    if is_main:
        print(f"[{args.model_type} | {args.adapter}] params:", param_info)

    train_time_sec = 0.0
    peak_mem_gb = 0.0
    train_loss_log = []
    val_log = []

    if args.adapter != "none":
        train_df = pd.read_parquet("data/train.parquet")
        if args.train_samples > 0:
            train_df = train_df.iloc[: args.train_samples]
        val_df = pd.read_parquet("data/val.parquet").iloc[: args.val_samples]

        dataset = PackedBlockDataset(train_df["text"].tolist(), tokenizer, block_size=args.block_size, is_mlm=is_mlm)
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=local_rank, shuffle=True, seed=args.seed) if is_ddp else None
        collate_fn = make_mlm_collate(tokenizer) if is_mlm else clm_collate
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            sampler=sampler,
            shuffle=(sampler is None),
            collate_fn=collate_fn,
            num_workers=2,
            pin_memory=True,
            drop_last=True,
        )

        if is_ddp:
            model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
        warmup = max(20, int(0.06 * args.max_steps))
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup, args.max_steps)
        scaler = torch.amp.GradScaler("cuda")

        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)

        step = 0
        micro = 0
        running_loss = 0.0
        epoch = 0

        while step < args.max_steps:
            if sampler is not None:
                sampler.set_epoch(epoch)
            epoch += 1
            for batch in loader:
                if step >= args.max_steps:
                    break
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attn_mask = batch["attention_mask"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
                    loss = out.loss / args.grad_accum

                scaler.scale(loss).backward()
                running_loss += loss.item()
                micro += 1

                if micro % args.grad_accum == 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1

                    if is_main and (step % 100 == 0 or step == 1 or step == args.max_steps):
                        elapsed = time.time() - t0
                        print(f"step {step:4d}/{args.max_steps} | loss {running_loss:.4f} | lr {scheduler.get_last_lr()[0]:.2e} | {elapsed/60:.1f}m")
                        train_loss_log.append({"step": step, "loss": round(running_loss, 4)})
                    running_loss = 0.0

                    if args.eval_every > 0 and step % args.eval_every == 0 and step < args.max_steps:
                        if is_ddp:
                            dist.barrier(device_ids=[local_rank])
                        if is_main:
                            raw_m = model.module if is_ddp else model
                            if is_mlm:
                                vm, _, _ = evaluate_xlmr(raw_m, tokenizer, val_df, device, max_len=eval_max_len)
                                val_score = vm["overall"]["masked_nll"]
                                print(f"  [val step {step}] masked_nll={val_score:.4f} acc={vm['overall']['masked_acc']:.4f}")
                            else:
                                vm, _, _ = evaluate_qwen(raw_m, tokenizer, val_df, device, max_len=eval_max_len)
                                val_score = vm["overall"]["bpb"]
                                print(f"  [val step {step}] bpb={val_score:.4f} bps={vm['overall']['bps']:.4f}")
                            val_log.append({"step": step, "overall": vm["overall"]})
                        if is_ddp:
                            dist.barrier(device_ids=[local_rank])
                        model.train()

        train_time_sec = time.time() - t0
        peak_mem_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

    if is_ddp:
        dist.barrier(device_ids=[local_rank])

    if is_main:
        eval_model = model.module if isinstance(model, DDP) else model
        if hasattr(eval_model, "gradient_checkpointing_disable"):
            eval_model.gradient_checkpointing_disable()

        test_df = pd.read_parquet("data/test.parquet").iloc[: args.eval_samples]
        if is_mlm:
            metrics, sent_nll, sent_aux = evaluate_xlmr(eval_model, tokenizer, test_df, device, max_len=eval_max_len)
        else:
            metrics, sent_nll, sent_aux = evaluate_qwen(eval_model, tokenizer, test_df, device, max_len=eval_max_len)

        np.save(f"results/{args.model_type}_{args.adapter}_sent_nll.npy", sent_nll)
        np.save(f"results/{args.model_type}_{args.adapter}_sent_aux.npy", sent_aux)

        out_path = f"results/{args.model_type}_{args.adapter}.json"
        payload = {
            "model_type": args.model_type,
            "model_id": model_id,
            "adapter": args.adapter,
            "target_suffixes": target_suffixes,
            "r": args.r,
            "d_state": args.d_state if args.adapter == "malora" else 0,
            "d_conv": args.d_conv if args.adapter == "malora" else 0,
            "max_steps": args.max_steps if args.adapter != "none" else 0,
            "param_info": param_info,
            "train_time_min": round(train_time_sec / 60.0, 2),
            "peak_vram_gb": round(peak_mem_gb, 2),
            "metrics": metrics,
            "train_loss_log": train_loss_log,
            "val_log": val_log,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print("saved:", out_path)
        print(json.dumps(metrics, indent=2))

        if args.adapter != "none":
            ckpt_path = f"results/{args.model_type}_{args.adapter}_adapter.pt"
            torch.save(get_adapter_state_dict(eval_model), ckpt_path)

    if is_ddp:
        dist.barrier(device_ids=[local_rank])
        dist.destroy_process_group()
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
