# Human-1M Glove

Download the [dataset and evaluation split](https://huggingface.co/datasets/WalkerCH/Human-1M-Glove) and run from the SHaRe repository root with the [dense model](../../README.md#models).

```bash
hf download WalkerCH/Human-1M-Glove --repo-type dataset --local-dir data/human-1m-glove
python benchmarks/val_glove/eval_val_glove.py \
  --data-dir data/human-1m-glove --ckpt checkpoints/dense
```
