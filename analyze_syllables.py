import gc
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForMaskedLM
from malora_lib import inject_adapters, get_target_modules, MaLoRALinear


def build_char_to_syl(text: str, syl_str: str):
    if "".join(text.split()) != "".join(syl_str.split()):
        return None
    char_to_syl = [-1] * len(text)
    ti = 0
    n = len(text)
    for s_idx, syl in enumerate(syl_str.split()):
        for ch in syl:
            while ti < n and text[ti].isspace():
                ti += 1
            if ti >= n or text[ti] != ch:
                return None
            char_to_syl[ti] = s_idx
            ti += 1
    return char_to_syl


def label_token_roles(offsets, char_to_syl):
    roles, syl_ids = [], []
    prev_syl = -1
    for s, e in offsets:
        if e <= s:
            roles.append(0)
            syl_ids.append(-1)
            continue
        span_syls = [char_to_syl[c] for c in range(s, min(e, len(char_to_syl))) if char_to_syl[c] >= 0]
        if not span_syls:
            roles.append(0)
            syl_ids.append(-1)
            continue
        first_s, last_s = span_syls[0], span_syls[-1]
        roles.append(2 if first_s == prev_syl else 1)
        syl_ids.append(first_s)
        prev_syl = max(prev_syl, last_s)
    return roles, syl_ids


def load_adapted_model(model_type, adapter, device):
    is_mlm = model_type == "xlmr"
    model_id = "FacebookAI/xlm-roberta-base" if is_mlm else "Qwen/Qwen2.5-1.5B"
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    if is_mlm:
        model = AutoModelForMaskedLM.from_pretrained(model_id, dtype=dtype)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    model, _ = inject_adapters(
        model,
        adapter_type=adapter,
        target_suffixes=get_target_modules(model_type),
        r=16,
        alpha=32.0,
        d_state=8,
        d_conv=5,
        bidirectional=is_mlm,
    )
    ckpt = torch.load(f"results/{model_type}_{adapter}_adapter.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt, strict=False)
    model.to(device).eval()
    return model


@torch.no_grad()
def eval_qwen_by_role(adapter, q_tok, q_texts, q_enc_all, q_roles_all, device, record_gates=False):
    model = load_adapted_model("qwen", adapter, device)
    malora_mods = [m for m in model.modules() if isinstance(m, MaLoRALinear)]
    if record_gates:
        for m in malora_mods:
            m.record_gates = True

    start_loss_sum, start_cnt = 0.0, 0
    intra_loss_sum, intra_cnt = 0.0, 0
    gate_start, gate_intra = [], []
    shift_start, shift_intra = [], []

    use_amp = device.type == "cuda"
    bs = 4
    for i in range(0, len(q_texts), bs):
        b_ids = q_enc_all["input_ids"][i : i + bs]
        b_roles = q_roles_all[i : i + bs]
        max_l = max(len(x) for x in b_ids)
        input_ids = torch.full((len(b_ids), max_l), q_tok.pad_token_id, dtype=torch.long)
        attn_mask = torch.zeros((len(b_ids), max_l), dtype=torch.long)
        for j, ids in enumerate(b_ids):
            input_ids[j, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            attn_mask[j, : len(ids)] = 1

        input_ids = input_ids.to(device)
        attn_mask = attn_mask.to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)

        logits = out.logits[:, :-1, :].float()
        targets = input_ids[:, 1:].masked_fill(attn_mask[:, 1:] == 0, -100)
        tok_loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view(targets.shape).cpu().numpy()

        mean_gate = None
        if record_gates and i < 200:
            mean_gate = torch.stack([m.last_gate_mean for m in malora_mods], dim=0).mean(dim=0).numpy()

        for j, roles in enumerate(b_roles):
            L = len(roles)
            for t in range(L - 1):
                if roles[t + 1] == 1:
                    start_loss_sum += tok_loss[j, t]
                    start_cnt += 1
                elif roles[t + 1] == 2:
                    intra_loss_sum += tok_loss[j, t]
                    intra_cnt += 1

            if mean_gate is not None:
                for t in range(1, L):
                    g_val = float(mean_gate[j, t])
                    g_shift = abs(g_val - float(mean_gate[j, t - 1]))
                    if roles[t] == 1:
                        gate_start.append(g_val)
                        shift_start.append(g_shift)
                    elif roles[t] == 2:
                        gate_intra.append(g_val)
                        shift_intra.append(g_shift)

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    res = {
        "model": "Qwen2.5-1.5B",
        "adapter": adapter,
        "syllable_start_nll": round(start_loss_sum / max(1, start_cnt), 4),
        "intra_syllable_nll": round(intra_loss_sum / max(1, intra_cnt), 4),
        "start_tokens": start_cnt,
        "intra_tokens": intra_cnt,
    }
    gate_stats = None
    if record_gates:
        _, p_val = mannwhitneyu(gate_start, gate_intra, alternative="two-sided")
        _, p_shift = mannwhitneyu(shift_start, shift_intra, alternative="two-sided")
        gate_stats = {
            "gate_start_mean": round(float(np.mean(gate_start)), 5),
            "gate_intra_mean": round(float(np.mean(gate_intra)), 5),
            "gate_diff_p": float(f"{p_val:.3e}"),
            "shift_start_mean": round(float(np.mean(shift_start)), 5),
            "shift_intra_mean": round(float(np.mean(shift_intra)), 5),
            "shift_diff_p": float(f"{p_shift:.3e}"),
        }
    return res, gate_stats


@torch.no_grad()
def eval_xlmr_by_role(adapter, x_tok, q_texts, x_enc_all, x_roles_all, device, seed=42):
    model = load_adapted_model("xlmr", adapter, device)
    gen = torch.Generator().manual_seed(seed)
    mask_id = x_tok.mask_token_id
    special_ids = set(x_tok.all_special_ids)

    start_loss_sum, start_cnt = 0.0, 0
    intra_loss_sum, intra_cnt = 0.0, 0

    use_amp = device.type == "cuda"
    bs = 16
    for i in range(0, len(q_texts), bs):
        b_ids = x_enc_all["input_ids"][i : i + bs]
        b_roles = x_roles_all[i : i + bs]
        max_l = max(len(x) for x in b_ids)
        input_ids = torch.full((len(b_ids), max_l), x_tok.pad_token_id, dtype=torch.long)
        attn_mask = torch.zeros((len(b_ids), max_l), dtype=torch.long)
        labels = torch.full((len(b_ids), max_l), -100, dtype=torch.long)

        for j, ids in enumerate(b_ids):
            L = len(ids)
            input_ids[j, :L] = torch.tensor(ids, dtype=torch.long)
            attn_mask[j, :L] = 1
            cand = [k for k in range(L) if ids[k] not in special_ids]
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

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(input_ids=input_ids, attention_mask=attn_mask)

        logits = out.logits.float()
        tok_loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view(labels.shape).cpu().numpy()
        lbl_np = labels.cpu().numpy()

        for j, roles in enumerate(b_roles):
            for pos in range(len(roles)):
                if lbl_np[j, pos] != -100:
                    if roles[pos] == 1:
                        start_loss_sum += tok_loss[j, pos]
                        start_cnt += 1
                    elif roles[pos] == 2:
                        intra_loss_sum += tok_loss[j, pos]
                        intra_cnt += 1

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model": "XLM-R-base",
        "adapter": adapter,
        "syllable_start_nll": round(start_loss_sum / max(1, start_cnt), 4),
        "intra_syllable_nll": round(intra_loss_sum / max(1, intra_cnt), 4),
        "start_tokens": start_cnt,
        "intra_tokens": intra_cnt,
    }


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    test_df = pd.read_parquet("data/test.parquet").iloc[:2000].reset_index(drop=True)

    aligned_rows = []
    for idx, row in test_df.iterrows():
        c2s = build_char_to_syl(row["text"], row["syllable"])
        if c2s is not None:
            aligned_rows.append((idx, row["text"], row["syllable"], c2s))
    print(f"exact syllable alignment: {len(aligned_rows)}/{len(test_df)} ({100*len(aligned_rows)/len(test_df):.2f}%)")

    q_texts = [r[1] for r in aligned_rows]
    q_c2s = [r[3] for r in aligned_rows]

    q_tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")
    if q_tok.pad_token is None:
        q_tok.pad_token = q_tok.eos_token
    q_enc_all = q_tok(q_texts, return_offsets_mapping=True, truncation=True, max_length=768, add_special_tokens=False)
    q_roles_all = [label_token_roles(off, c2s)[0] for off, c2s in zip(q_enc_all["offset_mapping"], q_c2s)]

    x_tok = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base")
    x_enc_all = x_tok(q_texts, return_offsets_mapping=True, truncation=True, max_length=512, add_special_tokens=True)
    x_roles_all = [label_token_roles(off, c2s)[0] for off, c2s in zip(x_enc_all["offset_mapping"], q_c2s)]

    role_rows = []
    q_gate_stats = None
    for a in ["lora", "gated_lora", "malora"]:
        r_q, g_q = eval_qwen_by_role(a, q_tok, q_texts, q_enc_all, q_roles_all, device, record_gates=(a == "malora"))
        role_rows.append(r_q)
        if g_q is not None:
            q_gate_stats = g_q

    for a in ["lora", "gated_lora", "malora"]:
        role_rows.append(eval_xlmr_by_role(a, x_tok, q_texts, x_enc_all, x_roles_all, device))

    role_df = pd.DataFrame(role_rows)
    role_df.to_csv("results/syllable_boundary_analysis.csv", index=False)
    print("\nIntra-Syllable vs Syllable-Start NLL")
    print(role_df.to_string(index=False))
    print("\nQwen2.5 MaLoRA Gate Stats:", q_gate_stats)

    sample_row = next(r for r in aligned_rows if 10 <= len(r[2].split()) <= 15)
    _, sample_text, sample_syl, sample_c2s = sample_row
    sample_enc = q_tok(sample_text, return_offsets_mapping=True, add_special_tokens=False)
    sample_roles, _ = label_token_roles(sample_enc["offset_mapping"], sample_c2s)

    q_malora = load_adapted_model("qwen", "malora", device)
    layer_groups = {}
    for name, mod in q_malora.named_modules():
        if isinstance(mod, MaLoRALinear):
            mod.record_gates = True
            l_idx = int(name.split(".")[2])
            layer_groups.setdefault(l_idx, []).append(mod)

    with torch.no_grad():
        inp = torch.tensor([sample_enc["input_ids"]], dtype=torch.long, device=device)
        msk = torch.ones_like(inp)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            _ = q_malora(input_ids=inp, attention_mask=msk, use_cache=False)

    n_layers = len(layer_groups)
    L = len(sample_enc["input_ids"])
    gate_mat = np.zeros((n_layers, L), dtype=np.float32)
    for l_idx in sorted(layer_groups.keys()):
        gate_mat[l_idx] = torch.stack([m.last_gate_mean[0] for m in layer_groups[l_idx]], dim=0).mean(dim=0).numpy()

    boundary_pos = [t for t, r in enumerate(sample_roles) if r == 1]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 6), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    im = ax1.imshow(gate_mat, aspect="auto", cmap="coolwarm", origin="lower")
    for bp in boundary_pos:
        ax1.axvline(bp - 0.5, color="black", linestyle="--", linewidth=0.7, alpha=0.6)
    ax1.set_ylabel("Qwen2.5 Layer")
    ax1.set_title(f"MaLoRA Gate Activation ({len(sample_syl.split())} syllables -> {L} tokens)")
    plt.colorbar(im, ax=ax1, fraction=0.02, pad=0.01, label="Mean Gate Value")

    mean_trace = gate_mat.mean(axis=0)
    ax2.plot(range(L), mean_trace, color="#1f77b4", linewidth=1.6)
    for idx_b, bp in enumerate(boundary_pos):
        ax2.axvline(bp - 0.5, color="black", linestyle="--", linewidth=0.7, alpha=0.6)
        ax2.text(bp, mean_trace.max(), f"S{idx_b+1}", fontsize=7, va="bottom", ha="left")
    ax2.set_xlabel("Subword Token Index")
    ax2.set_ylabel("Layer-Avg Gate")
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig("results/malora_gate_heatmap.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()