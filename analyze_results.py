import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon


def load_res(model_type, adapter):
    with open(f"results/{model_type}_{adapter}.json", encoding="utf-8") as f:
        return json.load(f)


def paired_stats(base_arr, cand_arr, n_boot=10000, seed=42):
    mask = np.isfinite(base_arr) & np.isfinite(cand_arr)
    diff = base_arr[mask] - cand_arr[mask]
    _, p_val = wilcoxon(diff, alternative="two-sided")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n_pairs": int(mask.sum()),
        "mean_gain": round(float(diff.mean()), 5),
        "ci_95_low": round(float(ci_lo), 5),
        "ci_95_high": round(float(ci_hi), 5),
        "win_rate_pct": round(float(100.0 * (diff > 0).mean()), 2),
        "wilcoxon_p": float(f"{p_val:.3e}"),
    }


def main():
    adapters = ["none", "lora", "gated_lora", "malora"]
    labels = {"none": "Zero-Shot", "lora": "LoRA", "gated_lora": "Gated-LoRA", "malora": "MaLoRA"}

    q_res = {a: load_res("qwen", a) for a in adapters}
    x_res = {a: load_res("xlmr", a) for a in adapters}

    q_rows = []
    for a in adapters:
        d = q_res[a]
        m = d["metrics"]["overall"]
        q_rows.append({
            "Method": labels[a],
            "Params": d["param_info"].get("trainable_params", 0),
            "Train (min)": d["train_time_min"],
            "VRAM (GB)": d["peak_vram_gb"],
            "PPL": m["ppl"],
            "BPB": m["bpb"],
            "BPS": m["bps"],
            "Trunc": m["truncated_sentences"],
        })
    q_df = pd.DataFrame(q_rows)
    q_df.to_csv("results/table_qwen.csv", index=False)
    print("\nQwen2.5-1.5B (Causal LM, N=5000)")
    print(q_df.to_string(index=False))

    x_rows = []
    for a in adapters:
        d = x_res[a]
        m = d["metrics"]["overall"]
        x_rows.append({
            "Method": labels[a],
            "Params": d["param_info"].get("trainable_params", 0),
            "Train (min)": d["train_time_min"],
            "VRAM (GB)": d["peak_vram_gb"],
            "Masked NLL": m["masked_nll"],
            "Masked PPL": m["masked_ppl"],
            "Masked Acc": m["masked_acc"],
        })
    x_df = pd.DataFrame(x_rows)
    x_df.to_csv("results/table_xlmr.csv", index=False)
    print("\nXLM-RoBERTa-base (Masked LM, N=5000)")
    print(x_df.to_string(index=False))

    q_lora_bpb = np.load("results/qwen_lora_sent_aux.npy")
    q_gated_bpb = np.load("results/qwen_gated_lora_sent_aux.npy")
    q_malora_bpb = np.load("results/qwen_malora_sent_aux.npy")

    x_lora_nll = np.load("results/xlmr_lora_sent_nll.npy")
    x_gated_nll = np.load("results/xlmr_gated_lora_sent_nll.npy")
    x_malora_nll = np.load("results/xlmr_malora_sent_nll.npy")

    sig_rows = []
    for name, b, c in [
        ("Qwen BPB: LoRA vs MaLoRA", q_lora_bpb, q_malora_bpb),
        ("Qwen BPB: Gated-LoRA vs MaLoRA", q_gated_bpb, q_malora_bpb),
        ("XLM-R NLL: LoRA vs MaLoRA", x_lora_nll, x_malora_nll),
        ("XLM-R NLL: Gated-LoRA vs MaLoRA", x_gated_nll, x_malora_nll),
    ]:
        row = {"Comparison": name}
        row.update(paired_stats(b, c))
        sig_rows.append(row)

    sig_df = pd.DataFrame(sig_rows)
    sig_df.to_csv("results/paired_significance.csv", index=False)
    print("\nPaired Wilcoxon & 10k Bootstrap Test")
    print(sig_df.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = {"lora": "#7f7f7f", "gated_lora": "#ff7f0e", "malora": "#1f77b4"}
    for a in ["lora", "gated_lora", "malora"]:
        q_steps = [e["step"] for e in q_res[a]["val_log"]] + [q_res[a]["max_steps"]]
        q_vals = [e["overall"]["bpb"] for e in q_res[a]["val_log"]] + [q_res[a]["metrics"]["overall"]["bpb"]]
        axes[0].plot(q_steps, q_vals, marker="o", label=labels[a], color=colors[a])

        x_steps = [e["step"] for e in x_res[a]["val_log"]] + [x_res[a]["max_steps"]]
        x_vals = [e["overall"]["masked_nll"] for e in x_res[a]["val_log"]] + [x_res[a]["metrics"]["overall"]["masked_nll"]]
        axes[1].plot(x_steps, x_vals, marker="o", label=labels[a], color=colors[a])

    axes[0].set_title("Qwen2.5-1.5B Convergence (BPB)")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Bits-Per-Byte")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].set_title("XLM-R-base Convergence (Masked NLL)")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Masked NLL")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/val_curves.png", dpi=200)
    plt.close(fig)

    buckets = ["low", "mid", "high"]
    x_pos = np.arange(len(buckets))
    w = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    q_g_gain = [q_res["lora"]["metrics"]["fertility_buckets"][b]["bpb"] - q_res["gated_lora"]["metrics"]["fertility_buckets"][b]["bpb"] for b in buckets]
    q_m_gain = [q_res["lora"]["metrics"]["fertility_buckets"][b]["bpb"] - q_res["malora"]["metrics"]["fertility_buckets"][b]["bpb"] for b in buckets]
    axes[0].bar(x_pos - w / 2, q_g_gain, w, label="Gated-LoRA vs LoRA", color="#ff7f0e")
    axes[0].bar(x_pos + w / 2, q_m_gain, w, label="MaLoRA vs LoRA", color="#1f77b4")
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(buckets)
    axes[0].set_title("Qwen2.5-1.5B: BPB Gain over LoRA")
    axes[0].set_xlabel("Fertility Bucket")
    axes[0].set_ylabel("Delta BPB")
    axes[0].legend()

    x_g_gain = [x_res["lora"]["metrics"]["fertility_buckets"][b]["masked_nll"] - x_res["gated_lora"]["metrics"]["fertility_buckets"][b]["masked_nll"] for b in buckets]
    x_m_gain = [x_res["lora"]["metrics"]["fertility_buckets"][b]["masked_nll"] - x_res["malora"]["metrics"]["fertility_buckets"][b]["masked_nll"] for b in buckets]
    axes[1].bar(x_pos - w / 2, x_g_gain, w, label="Gated-LoRA vs LoRA", color="#ff7f0e")
    axes[1].bar(x_pos + w / 2, x_m_gain, w, label="MaLoRA vs LoRA", color="#2ca02c")
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(buckets)
    axes[1].set_title("XLM-R-base: Masked NLL Gain over LoRA")
    axes[1].set_xlabel("Fertility Bucket")
    axes[1].set_ylabel("Delta NLL")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("results/fertility_gain.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()