# Switch Transformer Top-2 text experiments

This branch is based directly on `2db7e24748bfcb48c368fa651a09a3d54ecea3d3`.
The original image training files are untouched.

## What is preserved from the source Meta-FL implementation

- all clients participate in every round;
- one client mini-batch per round and pseudo-gradients via `torch.autograd.grad`;
- no local `optimizer.step()`;
- MetaNet input remains exactly two features: per-round Z-scored client CE loss and expert activation frequency;
- the original sigmoid MLP (2 -> 500 -> 1) produces client weights independently for each expert;
- expert parameters use MetaNet-weighted client gradients;
- all non-expert parameters use equal-client FedAvg;
- one clean, class-stratified metadata mini-batch updates MetaNet after the pseudo-model update;
- the original load-balance coefficient remains 0.0.

Only model-interface adaptations are made: text batches, Top-2 token dispatch, valid-token routing statistics, per-sample expert counts for the original expert-gradient normalization, and functional parameter updates for standard Hugging Face parameters.

## Data partition protocol

The text splitter follows the source image splitter's protocol:

1. seed 649 by default;
2. reserve a clean class-stratified metadata subset (1000 total by default);
3. allocate the remaining training rows to 100 clients;
4. use per-class Dirichlet preferences with alpha 0.1 and identical final client capacities;
5. independently draw each client's label-noise rate from U(0, 1), then randomly replace that proportion of its labels with a uniformly sampled class (replacement may equal the original label, as in the source);
6. keep test labels clean and metadata labels clean.

This is label-skew Dirichlet partitioning with equal client sample counts, not client-size imbalance.

## Two initializations

Both use the same code and architecture; only `--initialization` changes.

- `pretrained`: loads pretrained Switch encoder weights.
- `scratch`: initializes the same Switch encoder architecture from scratch.

The example checkpoint `google/switch-small-8` has eight experts, while the original experiment fixes four. The implementation keeps the first four expert parameter sets and initializes the four-way router afresh because its output dimension changes from 8 to 4. This is explicit and logged in the model-loading warnings; it is not a fully pretrained router.

## Install

```bash
pip install -r requirements-switch-text.txt
```

## Smoke test

```bash
PYTHONPATH="$PWD" python -m pytest tests/test_switch_transformer_top2.py -q
```

## Run on Yelp Review Full

Pretrained:

```bash
CUDA_VISIBLE_DEVICES=0 python Meta_LN_s_z_lb_text_switch.py \
  --dataset yelp_review_full --initialization pretrained \
  --model_name google/switch-small-8 --device cuda:0 \
  --num_clients 100 --num_rounds 1000 \
  --batch_size 64 --meta_batch_size 128 --metadata_size 1000 \
  --max_length 128 --num_experts 4 --top_k 2 --local_batches 1 \
  --lr 0.025 --min_lr 0.001 --meta_lr 1e-4 \
  --use_dirichlet true --dirichlet_alpha 0.1 --label_noise true \
  --seed 649 --save_dir ./save_text_switch/yelp_pretrained
```

From scratch:

```bash
CUDA_VISIBLE_DEVICES=0 python Meta_LN_s_z_lb_text_switch.py \
  --dataset yelp_review_full --initialization scratch \
  --model_name google/switch-small-8 --device cuda:0 \
  --num_clients 100 --num_rounds 1000 \
  --batch_size 64 --meta_batch_size 128 --metadata_size 1000 \
  --max_length 128 --num_experts 4 --top_k 2 --local_batches 1 \
  --lr 0.025 --min_lr 0.001 --meta_lr 1e-4 \
  --use_dirichlet true --dirichlet_alpha 0.1 --label_noise true \
  --seed 649 --save_dir ./save_text_switch/yelp_scratch
```

Run the two jobs separately if they share one GPU. The code is not merged to the default branch by this PR.
