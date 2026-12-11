import torch
from torch.utils.data import DataLoader

from dataset.dataSplit_text_switch import (
    EncodedTextDataset,
    make_text_collate_fn,
)


class _CountingTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    unk_token_id = 2

    def __init__(self):
        self.calls = 0

    def __call__(
        self,
        texts,
        truncation=True,
        max_length=128,
        padding=False,
        add_special_tokens=True,
    ):
        self.calls += 1
        input_ids = []
        for text in texts:
            ids = [3 + (ord(char) % 20) for char in text]
            if add_special_tokens:
                ids = [self.eos_token_id] + ids
            if truncation:
                ids = ids[:max_length]
            input_ids.append(ids)
        return {"input_ids": input_ids}


def test_text_dataset_tokenizes_once_and_collates_with_dynamic_padding():
    rows = [
        {"text": "a", "label": 0},
        {"text": "abcd", "label": 1},
        {"text": "xy", "label": 2},
    ]
    tokenizer = _CountingTokenizer()
    dataset = EncodedTextDataset(
        rows,
        tokenizer,
        max_length=8,
        tokenize_batch_size=2,
    )

    # Three rows are tokenized in two batches, not again in __getitem__.
    assert tokenizer.calls == 2
    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        collate_fn=make_text_collate_fn(tokenizer.pad_token_id),
    )
    first, second = list(loader)

    assert first["input_ids"].shape == (2, 5)
    assert first["attention_mask"].tolist() == [
        [1, 1, 0, 0, 0],
        [1, 1, 1, 1, 1],
    ]
    assert second["input_ids"].shape == (1, 3)
    assert second["attention_mask"].tolist() == [[1, 1, 1]]
    assert first["input_ids"].dtype == torch.long
    assert first["label"].tolist() == [0, 1]
    assert second["label"].tolist() == [2]
    assert tokenizer.calls == 2
