import torch
import torch.nn as nn

from model.switch_transformer_top2 import (
    TEXT_SWITCH_NUM_LAYERS,
    TEXT_SWITCH_NUM_SPARSE_LAYERS,
    SwitchTop2TextClassifier,
)


def test_small_scratch_switch_has_one_top2_sparse_layer_and_five_class_logits():
    torch.manual_seed(649)
    model = SwitchTop2TextClassifier(
        num_classes=5,
        vocab_size=128,
        pad_token_id=0,
        eos_token_id=1,
        num_experts=4,
        num_layers=TEXT_SWITCH_NUM_LAYERS,
        d_model=32,
        d_ff=64,
        num_heads=4,
        dropout=0.0,
    )

    input_ids = torch.tensor(
        [
            [4, 5, 6, 7, 0, 0],
            [8, 9, 10, 11, 12, 1],
        ],
        dtype=torch.long,
    )
    attention_mask = torch.tensor(
        [
            [1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )

    logits = model(input_ids, attention_mask)
    assert logits.shape == (2, 5)
    assert len(model.sparse_layers) == TEXT_SWITCH_NUM_SPARSE_LAYERS == 1

    layer_id, sparse_mlp = model.sparse_layers[0]
    assert layer_id == 1
    assert sparse_mlp.last_selected_experts.shape == (2, 6, 2)
    assert torch.allclose(
        sparse_mlp.last_activation_frequency.sum(),
        torch.tensor(2.0),
        atol=1e-5,
    )

    # Padding tokens must not contribute to the activation-frequency feature.
    selected = sparse_mlp.last_selected_experts
    valid = attention_mask.bool()
    manual_frequencies = torch.stack(
        [
            (((selected == expert_id).sum(dim=-1)) * valid).sum()
            / valid.sum()
            for expert_id in range(4)
        ]
    )
    torch.testing.assert_close(
        sparse_mlp.last_activation_frequency,
        manual_frequencies.float(),
    )

    loss = nn.CrossEntropyLoss()(logits, torch.tensor([0, 4]))
    loss.backward()

    groups = model.named_expert_parameter_groups()
    assert set(groups) == {(1, 0), (1, 1), (1, 2), (1, 3)}
    selected_experts = set(selected[valid].reshape(-1).tolist())
    for expert_id in range(4):
        group_names = [name for name, _ in groups[(1, expert_id)]]
        assert any(name.endswith("classifier.weight") for name in group_names)
        assert any(".wi.weight" in name for name in group_names)
        classifier = sparse_mlp.experts[f"expert_{expert_id}"].classifier
        assert isinstance(classifier, nn.Linear)
        if expert_id in selected_experts:
            assert classifier.weight.grad is not None
            assert torch.isfinite(classifier.weight.grad).all()

    assert sparse_mlp.router.classifier.weight.grad is not None


def test_expert_classifier_parameters_are_inside_the_expert_groups():
    model = SwitchTop2TextClassifier(
        num_classes=5,
        vocab_size=64,
        pad_token_id=0,
        eos_token_id=1,
        d_model=32,
        d_ff=64,
        num_heads=4,
        dropout=0.0,
    )
    groups = model.named_expert_parameter_groups()
    for expert_id in range(4):
        names = [name for name, _ in groups[(1, expert_id)]]
        assert any(name.endswith("classifier.weight") for name in names)
        assert any(name.endswith("classifier.bias") for name in names)
