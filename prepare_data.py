import os
import numpy as np
import pandas as pd
from datasets import Dataset, load_dataset
from transformers import AutoTokenizer

SEED = 42
DATASET_ID = "DatarrX/burmese-only-wiki"


def add_syllable_count(example):
    syl_str = example.get("syllable", "")
    count = len(syl_str.strip().split()) if syl_str else 0
    return {"syllable_count": count}


def audit_fertility(model_name, texts, syl_counts):
    tok = AutoTokenizer.from_pretrained(model_name)
    enc = tok(texts, add_special_tokens=False, truncation=False)["input_ids"]
    tok_lens = np.array([len(ids) for ids in enc], dtype=np.float64)
    syls = np.array(syl_counts, dtype=np.float64)
    chars = np.array([len(t) for t in texts], dtype=np.float64)
    fert = tok_lens / syls
    return {
        "model": model_name,
        "vocab_size": len(tok),
        "mean_tokens_per_sent": round(float(tok_lens.mean()), 2),
        "max_tokens_per_sent": int(tok_lens.max()),
        "tokens_per_syllable_mean": round(float(fert.mean()), 3),
        "tokens_per_syllable_p90": round(float(np.percentile(fert, 90)), 3),
        "tokens_per_char": round(float((tok_lens / chars).mean()), 3),
    }


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    ds = load_dataset(DATASET_ID, split="train")
    print("raw rows:", len(ds))

    ds = ds.map(add_syllable_count, num_proc=4)
    ds = ds.filter(
        lambda x: 5 <= x["syllable_count"] <= 128
        and x["text"] is not None
        and len(x["text"].strip()) > 0,
        num_proc=4,
    )
    print("filtered rows:", len(ds))

    ds = ds.shuffle(seed=SEED)
    test_ds = ds.select(range(5000))
    val_ds = ds.select(range(5000, 7000))
    train_ds = ds.select(range(7000, len(ds)))

    train_ds.to_parquet("data/train.parquet")
    val_ds.to_parquet("data/val.parquet")
    test_ds.to_parquet("data/test.parquet")
    print(f"splits -> train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}")

    test_ds = Dataset.from_parquet("data/test.parquet")
    test_texts = list(test_ds["text"])
    test_syls = list(test_ds["syllable_count"])

    audit_rows = [
        audit_fertility("Qwen/Qwen2.5-1.5B", test_texts, test_syls),
        audit_fertility("FacebookAI/xlm-roberta-base", test_texts, test_syls),
    ]
    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv("results/fertility_audit.csv", index=False)
    print(audit_df.to_string(index=False))


if __name__ == "__main__":
    main()