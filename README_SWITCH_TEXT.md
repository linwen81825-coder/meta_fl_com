# Switch Transformer Top-2 text experiments

This branch is based directly on `4b204083e075ddb187ddbde319e434aefa0504ad`.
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

## Meta-FL gradient memory

The Meta-FL script accepts `--gradient_chunk_size` (default: `10`). It computes client pseudo-gradients in groups of ten, keeps at most one group of full-model gradients on the GPU, and offloads each completed group to CPU RAM. Once all clients have been processed, the original global MetaNet weights and expert/non-expert aggregation rules are applied. The differentiable expert weights are copied to CPU without detaching their autograd history, so the clean metadata Meta Loss still backpropagates to MetaNet. The aggregation helper is covered by a regression test comparing both aggregated parameters and MetaNet gradients against the original all-client formula. The CPU reduction itself is vectorized within each 10-client chunk using a tensor contraction, rather than looping over clients in Python for every parameter. To keep training logs compact, the training script does not print per-client-chunk or per-parameter aggregation progress; it prints the normal one-line round metrics instead.

This reduces GPU gradient storage from `num_clients × model_parameters` to approximately `gradient_chunk_size × model_parameters`. It does **not** eliminate total gradient storage: all client gradients remain in host RAM until Meta Loss backward completes. The script prints estimated GPU chunk storage, estimated total CPU gradient storage, and available host RAM before training. If host RAM is insufficient, reduce the chunk size to lower GPU use (this does not reduce total CPU gradient storage), or use a future recomputation-based implementation; do not assume chunking alone solves a host-RAM shortage.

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

## One shared lightweight architecture, two initializations

Both initialization modes instantiate exactly the same encoder architecture. The architecture is fixed in `model/switch_transformer_top2.py` and applied before either initialization path:

- encoder layers: 4 (reduced from 12);
- sparse encoder / MoE layers: 2 (at encoder block indices 1 and 3);
- hidden size, attention heads, FFN width, vocabulary, and other checkpoint dimensions: unchanged from the selected Switch checkpoint;
- experts: 4; routing: Top-2.

Only the initial weights differ:

- `pretrained`: loads compatible weights from the checkpoint into this 4-layer architecture. Layers beyond the first four are not instantiated. The example `google/switch-base-8` checkpoint has eight experts; the implementation instantiates four and can load the first four expert MLPs, while the four-way router is newly initialized because its output dimension changes from 8 to 4. Thus the encoder is initialized from pretrained weights, but the router is not fully pretrained.
- `scratch`: instantiates the same 4-layer / 2-sparse-layer / 4-expert / Top-2 architecture and initializes all encoder weights randomly. It reads the same checkpoint config for dimensions/tokenizer compatibility but does not load checkpoint weights.

For a fair comparison, keep dataset, tokenizer, sequence length, batch size, client partition, label-noise seed, and all optimizer/Meta-FL settings identical. The only intended difference is pretrained versus random initialization.

## Install

```bash
pip install -r requirements-switch-text.txt
```

## Local Yelp data (no Hub access at run time)

`Yelp/yelp_review_full` is mirrored locally as Parquet and loaded from disk:

```
data/yelp_review_full/train.parquet   # 650,000 rows
data/yelp_review_full/test.parquet    #  50,000 rows
```

`dataset/dataSplit_text_switch.py` resolves these files against (in order) an
explicit `data_dir=` argument, `$YELP_REVIEW_FULL_DIR`, the current working
directory, and the repository root, then calls

```python
load_dataset("parquet", data_files={"train": train_path, "test": test_path})
```

If the files are missing the loader prints a warning and falls back to the
original `load_dataset("Yelp/yelp_review_full")` Hub call. The split protocol
(seed 649, clean stratified metadata, Dirichlet alpha 0.1, equal client
capacities, per-client U(0,1) label noise, clean test set) is unchanged.

## Smoke test

```bash
PYTHONPATH="$PWD" python -m pytest tests/test_chunked_meta_aggregation.py tests/test_switch_transformer_top2.py tests/test_fedavg_switch_text.py -q
```

## Run on Yelp Review Full

Pretrained:

```bash
CUDA_VISIBLE_DEVICES=0 python Meta_LN_s_z_lb_text_switch.py \
  --dataset yelp_review_full --initialization pretrained \
  --model_name google/switch-base-8 --device cuda:0 \
  --num_clients 100 --num_rounds 1000 \
  --batch_size 64 --meta_batch_size 128 --metadata_size 1000 \
  --max_length 128 --num_experts 4 --top_k 2 --local_batches 1 \
  --gradient_chunk_size 10 \
  --lr 0.025 --min_lr 0.001 --meta_lr 1e-4 \
  --use_dirichlet true --dirichlet_alpha 0.1 --label_noise true \
  --seed 649 --save_dir ./save_text_switch/yelp_pretrained
```

From scratch:

```bash
CUDA_VISIBLE_DEVICES=0 python Meta_LN_s_z_lb_text_switch.py \
  --dataset yelp_review_full --initialization scratch \
  --model_name google/switch-base-8 --device cuda:0 \
  --num_clients 100 --num_rounds 1000 \
  --batch_size 64 --meta_batch_size 128 --metadata_size 1000 \
  --max_length 128 --num_experts 4 --top_k 2 --local_batches 1 \
  --gradient_chunk_size 10 \
  --lr 0.025 --min_lr 0.001 --meta_lr 1e-4 \
  --use_dirichlet true --dirichlet_alpha 0.1 --label_noise true \
  --seed 649 --save_dir ./save_text_switch/yelp_scratch
```

Run the two jobs separately if they share one GPU. The code is not merged to the default branch by this PR.

## Independent FedAvg baseline

The independent standard FedAvg implementation is `FedAvg_LN_s_text_switch.py`.
It uses the same `SwitchTop2TextClassifier`, tokenizer, dataset splitter,
metadata reservation, client partitions, label-noise draw, and clean test set
as the Meta-FL script. With the same seed, each client DataLoader also has an
independent persistent shuffle generator, so the per-round local mini-batch
sequence is aligned between the two methods.

FedAvg retains the source CNN FedAvg optimizer protocol:

- all 100 clients participate in every round;
- one local mini-batch per client per round;
- local SGD with `optimizer.step()`;
- momentum state is retained separately for each client on CPU;
- full client model deltas are averaged equally at the server;
- source defaults: momentum 0.2, weight decay 5e-4, Nesterov false,
  cosine learning rate 0.025 to 0.001, load-balance coefficient 0.0.

The Switch-specific adaptation normalizes expert gradients by the number of
client examples that routed at least one valid token to each expert in each
sparse layer. Padding tokens are excluded. This is the text analogue of the
expert-routed-sample normalization in the source FedAvg implementation.

### Run FedAvg on Yelp Review Full

```bash
CUDA_VISIBLE_DEVICES=0 python FedAvg_LN_s_text_switch.py \\
  --dataset yelp_review_full --initialization pretrained \\
  --model_name google/switch-base-8 --device cuda:0 \\
  --num_clients 100 --num_rounds 1000 \\
  --batch_size 64 --meta_batch_size 128 --metadata_size 1000 \\
  --max_length 128 --num_experts 4 --top_k 2 --local_batches 1 \\
  --lr 0.025 --min_lr 0.001 --momentum 0.2 --weight_decay 0.0005 \\
  --load_balance_coef 0.0 \\
  --use_dirichlet true --dirichlet_alpha 0.1 --label_noise true \\
  --seed 649 --save_dir ./save_text_switch/fedavg_yelp_pretrained
```

Use `--initialization scratch` for the from-scratch comparison. Run the
matching Meta-FL command with the same dataset, initialization, model name,
client count, batch size, metadata size, max length, partition/noise flags,
and seed.

**Memory note:** retaining independent SGD momentum for 100 clients follows
the original FedAvg implementation but can require substantial host RAM for a
large Switch model. The script prints an estimate before training. Setting
`--persist_client_momentum false` resets each client's optimizer state every
round and changes that optimizer-state detail from the source baseline; keep
the default `true` for the faithful comparison.
