# AG News + Top-2 MoE Transformer for Meta-FL

This is an additive NLP branch for the existing `meta_fl_com` project. It does
not modify or replace the image/CNN training scripts.

## Model

- Dataset: AG News, four-way topic classification.
- Encoder: small Transformer encoder trained from scratch.
- Tokenizer: `bert-base-uncased` tokenizer vocabulary.
- MoE: four FFN experts in each Transformer encoder layer.
- Routing: each non-padding token selects its top two experts.
- Meta aggregation: per-expert client weights from a small MLP; non-expert
  parameters use equal-client FedAvg.
- Padding tokens are excluded from router statistics and load-balancing loss.

This is a **Top-2 MoE Transformer**, not the original Top-1 Switch Transformer.

## Install

Run from the repository root:

```bash
pip install -r requirements-nlp.txt
```

PyTorch must already be installed in the environment. On first run, Hugging
Face downloads the AG News dataset and `bert-base-uncased` tokenizer files.
Use `--cache_dir /path/to/cache` if you want to control the cache location.

## Quick smoke test

```bash
python -m pytest tests/test_switch_transformer_smoke.py -q
```

## Run Meta-FL

IID:

```bash
python Meta_LN_s_z_lb_text.py \
  --dataset ag_news \
  --num_clients 100 \
  --num_rounds 100 \
  --use_dirichlet false
```

Dirichlet Non-IID:

```bash
python Meta_LN_s_z_lb_text.py \
  --dataset ag_news \
  --num_clients 100 \
  --num_rounds 100 \
  --use_dirichlet true \
  --dirichlet_alpha 0.1
```

## Run FedAvg baseline

```bash
python FedAvg_LN_s_cache_lb_text.py \
  --dataset ag_news \
  --num_clients 100 \
  --num_rounds 100 \
  --use_dirichlet true \
  --dirichlet_alpha 0.1
```

## Main defaults

| Parameter | Default |
|---|---:|
| Clients | 100 |
| Metadata examples | 1,000 (balanced across 4 classes) |
| Client batch size | 32 |
| Maximum sequence length | 128 |
| Transformer layers | 2 |
| Hidden dimension | 128 |
| Attention heads | 4 |
| FFN dimension | 256 |
| Experts per layer | 4 |
| Top-k | 2 |
| Local batches per client per round | 1 |
| Load-balancing coefficient | 0.01 |

With the default metadata reservation, the 1,000 metadata examples are kept
separate from client training data. For AG News, the remaining 119,000 training
examples are divided evenly across 100 clients (about 1,190 each).

## Important experimental notes

1. The tokenizer is pretrained, but the Transformer weights are randomly
   initialized. This keeps the model's trainable parameters compatible with
   the repository's `MetaModule` parameter-update mechanism. It is not a
   pretrained BERT classifier.
2. Start with IID and a small number of rounds to verify the pipeline. Then
   run Dirichlet Non-IID experiments at several alpha values, such as 1.0,
   0.5, 0.1, and 0.05.
3. For fair comparisons, keep the client partition seed, number of rounds,
   local batches, batch size, and model dimensions fixed across Meta-FL and
   FedAvg.
4. The current scripts intentionally use one or a small number of local
   batches per client per round. Increase `--local_batches` only after the
   first end-to-end run succeeds.
5. The original CNN scripts and image data loader are unchanged.
