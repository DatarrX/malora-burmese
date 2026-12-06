# malora-burmese

Code and evaluation logs for the paper:

**When Does State-Space Gating Help? A Controlled Study of LoRA, Gated-LoRA, and MaLoRA under Burmese Subword Fragmentation**  
Khant Sint Heinn (DatarrX)

## Overview

This repository compares three low-rank adapter designs under Burmese subword fragmentation:

- **LoRA**: static low-rank update (`r=16, alpha=32`).
- **Gated-LoRA**: parameter-matched stateless token-wise MLP gate (+1,072 params/layer).
- **MaLoRA**: depthwise Conv1D (`d_conv=5`) + selective diagonal SSM (`d_state=8`) computed via an FP32 Hillis-Steele parallel scan (+1,040 params/layer), causal for Qwen2.5 and bidirectional for XLM-RoBERTa.

All adapters are trained on the same 345,260-sentence Burmese Wikipedia split from [`DatarrX/burmese-only-wiki`](https://huggingface.co/datasets/DatarrX/burmese-only-wiki) and evaluated on 5,000 held-out test sentences.

## Main Results (N = 5,000 test sentences)

| Backbone | Method | Trainable Params | Time (min) | NLL | PPL | BPB / Acc |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B | Zero-Shot | 0 | — | 1.0874 | 2.966 | 0.8314 BPB |
| Qwen2.5-1.5B | LoRA | 4,358,144 | 86.7 | 0.8427 | 2.323 | 0.6443 BPB |
| Qwen2.5-1.5B | Gated-LoRA | 4,478,208 | 88.1 | 0.8330 | 2.300 | 0.6369 BPB |
| Qwen2.5-1.5B | MaLoRA | 4,474,624 | 187.0 | 0.8329 | 2.300 | 0.6368 BPB |
| XLM-R-base | Zero-Shot | 0 | — | 2.2747 | 9.725 | 51.28% Acc |
| XLM-R-base | LoRA | 1,179,648 | 17.2 | 2.0079 | 7.447 | 55.61% Acc |
| XLM-R-base | Gated-LoRA | 1,231,104 | 18.3 | 2.0042 | 7.420 | 55.66% Acc |
| XLM-R-base | MaLoRA | 1,229,568 | 58.5 | 1.9978 | 7.373 | 55.73% Acc |

Pre-computed summary tables and JSON logs are stored in `results/`.

## Setup

Tested with Python 3.11+, PyTorch 2.11.0 (CUDA 13.0), Transformers 5.20.2, and SciPy 1.16.3 on 2x NVIDIA Tesla T4 (16 GB) GPUs.

```bash
pip install -r requirements.txt
```

## Reproducing the Experiments

1. Download the corpus, create the train/val/test parquet splits, and run the tokenizer fertility audit:

```bash
python prepare_data.py
```

2. Run Qwen2.5-1.5B (Causal LM) experiments:

```bash
python run_exp.py --model_type qwen --adapter none --eval_samples 5000

torchrun --nproc_per_node=2 run_exp.py --model_type qwen --adapter lora \
    --r 16 --alpha 32 --lr 2e-4 --max_steps 1600 --eval_every 400 --batch_size 4 --grad_accum 4 --eval_samples 5000

torchrun --nproc_per_node=2 run_exp.py --model_type qwen --adapter gated_lora \
    --r 16 --alpha 32 --lr 2e-4 --max_steps 1600 --eval_every 400 --batch_size 4 --grad_accum 4 --eval_samples 5000

torchrun --nproc_per_node=2 run_exp.py --model_type qwen --adapter malora \
    --r 16 --alpha 32 --d_state 8 --d_conv 5 --lr 2e-4 --max_steps 1600 --eval_every 400 --batch_size 4 --grad_accum 4 --eval_samples 5000
```

3. Run XLM-RoBERTa-base (Masked LM) experiments:

```bash
python run_exp.py --model_type xlmr --adapter none --eval_samples 5000

torchrun --nproc_per_node=2 run_exp.py --model_type xlmr --adapter lora \
    --r 16 --alpha 32 --lr 3e-4 --max_steps 1600 --eval_every 400 --batch_size 8 --grad_accum 2 --eval_samples 5000

torchrun --nproc_per_node=2 run_exp.py --model_type xlmr --adapter gated_lora \
    --r 16 --alpha 32 --lr 3e-4 --max_steps 1600 --eval_every 400 --batch_size 8 --grad_accum 2 --eval_samples 5000

torchrun --nproc_per_node=2 run_exp.py --model_type xlmr --adapter malora \
    --r 16 --alpha 32 --d_state 8 --d_conv 5 --lr 3e-4 --max_steps 1600 --eval_every 400 --batch_size 8 --grad_accum 2 --eval_samples 5000
```

4. Generate summary tables, paired significance tests, and syllable-boundary diagnostics:

```bash
python analyze_results.py
python analyze_syllables.py
```

## Citation

```bibtex
@misc{heinn2026maloraburmese,
  author = {Khant Sint Heinn},
  title = {When Does State-Space Gating Help? A Controlled Study of LoRA, Gated-LoRA, and MaLoRA under Burmese Subword Fragmentation},
  year = {2026},
  howpublished = {https://github.com/DatarrX/malora-burmese}
}
