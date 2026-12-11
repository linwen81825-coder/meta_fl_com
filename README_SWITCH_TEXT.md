# Scratch Small Switch Transformer for Yelp Meta-FL

This branch implements a compact, from-scratch Switch Transformer for text
classification. It is based on the memory-optimized Top-2 text experiment and
keeps the image experiment files and the default branch unchanged.

## Model architecture

The model does not load pretrained model weights or a pretrained model config.
The Hugging Face checkpoint name is used only to load the tokenizer.

| Component | Setting |
|---|---:|
| Encoder blocks | 2 |
| Hidden size | 256 |
| Attention heads | 4 |
| Dense FFN width | 512 |
| Sparse MoE blocks | 1 (final encoder block) |
| Experts in the sparse block | 4 |
| Expert FFN width | 512 |
| Routing | Top-2 |
| Expert classification heads | 4 independent 5-class heads on Yelp |
| Maximum sequence length | 128 |
| Initialisation | Random / scratch |

Each expert contains both its Switch FFN and its own classification head.
The head is registered below the corresponding expert module, so the
parameter names share the same expert ID. Meta-FL therefore applies the same
client/expert MetaNet aggregation weight to that expert's FFN and classifier.

The final encoder hidden states are classified by the two expert-specific
heads selected for each valid token. Their logits are combined using the
corresponding Top-2 router weights and then mean-pooled over valid tokens.
Padding tokens are excluded from routing statistics and classification
pooling.

The architecture is intentionally small. With the Switch tokenizer vocabulary
(approximately 32k tokens), the embedding matrix is the largest parameter
group. The scripts print the exact total and expert parameter counts at start.

## Preserved Meta-FL algorithm

The Meta-FL training order follows the original Meta_LN_s_z_lb_cnn.py at
commit 2db7e24748bfcb48c368fa651a09a3d54ecea3d3:

- all 100 clients participate in each round;
- one mini-batch per client per round;
- client pseudo-gradients are computed with torch.autograd.grad;
- no local optimizer.step() is added to Meta-FL;
- the MetaNet input remains two features: per-round Z-scored client CE loss
  and expert activation frequency;
- the original sigmoid MLP (2 -> 500 -> 1) produces one client weight per
  expert;
- expert FFN and expert classifier parameters use the corresponding
  MetaNet-weighted client gradients;
- all non-expert parameters use equal-client FedAvg gradients;
- one clean, class-stratified metadata mini-batch updates MetaNet after the
  virtual model update;
- the original load-balancing coefficient remains zero in Meta-FL.

Expert activation frequency is token-level and normalized by the number of
valid tokens. Its sum over experts is Top-K (=2). Expert-gradient
normalization uses the number of client examples with at least one valid token
routed to that expert, matching the sample-level normalization used by the
original image implementation.

## Memory and runtime controls

- Yelp text is tokenized once in batches before federated training. The
  tokenizer is not called from Dataset.__getitem__.
- Token IDs are stored as compact ragged int32 arrays; mini-batches use
  dynamic right-padding rather than padding every sample to 128 tokens.
- BF16 autocast is enabled on CUDA devices that report BF16 support. Model
  parameters and stored gradients remain FP32.
- Meta-FL computes client gradients in chunks (--gradient_chunk_size, default
  4) and moves each completed chunk to CPU.
- Chunking limits GPU gradient residency, but all detached client gradients
  are still retained in host RAM until the differentiable MetaNet aggregation
  and Meta Loss backward complete. The script prints estimated CPU gradient
  storage and available host RAM before training.
- Full test-set evaluation runs every 10 rounds by default, and on the final
  round. This avoids evaluating all 50,000 Yelp test examples after every
  training round.
- DataLoader workers default to zero; no worker pool is created for every
  client.

The first run should use the default batch size 16, metadata batch size 32,
and gradient chunk size 4. Increase them only after measuring peak GPU memory,
host RAM, and round time on the target server.

## Data partition protocol

dataset/dataSplit_text_switch.py preserves the text experiment's split
protocol:

1. seed 649 by default;
2. reserve a clean, class-stratified metadata set (1000 examples total);
3. split the remaining training data across 100 clients;
4. use per-class Dirichlet allocation with alpha 0.1 and equal final client
   capacities;
5. independently draw each client's label-noise rate from U(0, 1), then
   replace the selected labels with uniformly sampled classes;
6. keep metadata and test labels clean.

This is label-skew Dirichlet partitioning with equal client sample counts, not
client-size imbalance. Meta-FL and FedAvg call the same splitter with the same
seed, so their metadata reservation, client indices, noisy labels, and
per-client DataLoader shuffle streams are aligned.

For Yelp, local Parquet files are preferred:

    data/yelp_review_full/train.parquet
    data/yelp_review_full/test.parquet

The loader also accepts --data_dir or the YELP_REVIEW_FULL_DIR environment
variable. If the files are absent, it falls back to the Hugging Face Hub.

## Install

    pip install -r requirements-switch-text.txt

## Tests

    PYTHONPATH="$PWD" python -m pytest \
      tests/test_chunked_meta_aggregation.py \
      tests/test_switch_transformer_top2.py \
      tests/test_fedavg_switch_text.py \
      tests/test_text_dataset_preprocessing.py -q

## 10-round pilot

Run Meta-FL and FedAvg separately on the same GPU. The same seed and
architecture initialise the same starting model in both scripts.

### Meta-FL

    CUDA_VISIBLE_DEVICES=0 python -u Meta_LN_s_z_lb_text_switch.py \
      --dataset yelp_review_full --initialization scratch \
      --tokenizer_name google/switch-base-8 --device cuda:0 \
      --num_clients 100 --num_rounds 10 \
      --batch_size 16 --meta_batch_size 32 --metadata_size 1000 \
      --max_length 128 --num_experts 4 --top_k 2 \
      --num_layers 2 --d_model 256 --d_ff 512 --num_heads 4 \
      --local_batches 1 --gradient_chunk_size 4 \
      --lr 0.025 --min_lr 0.001 --meta_lr 1e-4 \
      --use_dirichlet true --dirichlet_alpha 0.1 --label_noise true \
      --seed 649 --amp true --eval_every 10 \
      --save_dir ./save_text_switch_scratch/meta_pilot

### FedAvg

    CUDA_VISIBLE_DEVICES=0 python -u FedAvg_LN_s_text_switch.py \
      --dataset yelp_review_full --initialization scratch \
      --tokenizer_name google/switch-base-8 --device cuda:0 \
      --num_clients 100 --num_rounds 10 \
      --batch_size 16 --meta_batch_size 32 --metadata_size 1000 \
      --max_length 128 --num_experts 4 --top_k 2 \
      --num_layers 2 --d_model 256 --d_ff 512 --num_heads 4 \
      --local_batches 1 --lr 0.025 --min_lr 0.001 \
      --momentum 0.2 --weight_decay 0.0005 --nesterov false \
      --load_balance_coef 0.0 --persist_client_momentum true \
      --use_dirichlet true --dirichlet_alpha 0.1 --label_noise true \
      --seed 649 --amp true --eval_every 10 \
      --save_dir ./save_text_switch_scratch/fedavg_pilot

## Formal 1000-round experiments

After the 10-round pilot confirms stable memory use and sensible loss values,
change only --num_rounds 10 to --num_rounds 1000 and use separate output
directories. Keep all other model, data, and optimizer settings identical
between Meta-FL and FedAvg.

Meta-FL and FedAvg must be run sequentially on a shared GPU. The FedAvg
implementation retains each client's SGD momentum state on CPU to preserve
the source baseline optimizer protocol. For this compact model, the script
prints the corresponding host-memory estimate before training.
