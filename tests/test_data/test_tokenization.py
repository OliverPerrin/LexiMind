from pathlib import Path

import torch

from src.data.tokenization import Tokenizer, TokenizerConfig

LOCAL = Path(__file__).resolve().parents[2] / "artifacts" / "hf_tokenizer"


def test_local_tokenizer_pads_truncates_and_restores_text():
    tokenizer = Tokenizer(TokenizerConfig(pretrained_model_name=str(LOCAL), max_length=12))
    assert (tokenizer.pad_token_id, tokenizer.eos_token_id, tokenizer.bos_token_id) == (0, 1, 0)
    assert tokenizer.vocab_size == 32100

    encoded = tokenizer.batch_encode(["A short book.", "word " * 50])
    ids, mask = encoded["input_ids"], encoded["attention_mask"]
    assert ids.shape == (2, 12) and ids.dtype == torch.int64 and mask.dtype == torch.bool
    assert torch.equal(mask, ids != 0) and not mask[0].all() and mask[1].all()
    assert tokenizer.decode(ids[0].tolist()) == "A short book."

    short = tokenizer.batch_encode(
        ["A short book."], max_length=16, padding="longest", pad_to_multiple_of=8
    )
    assert short["input_ids"].shape == (1, 8)


def test_decoder_inputs_start_with_the_start_token_and_shift_right():
    tokenizer = Tokenizer.__new__(Tokenizer)
    tokenizer._bos_token_id, tokenizer._pad_token_id = 1, 0
    labels = torch.tensor([[10, 11, 2], [12, 2, 0]])
    assert tokenizer.prepare_decoder_inputs(labels).tolist() == [[1, 10, 11], [1, 12, 2]]


def test_decoder_shift_replaces_ignored_labels_with_padding():
    tokenizer = Tokenizer.__new__(Tokenizer)
    tokenizer._bos_token_id = 0
    tokenizer._pad_token_id = 0
    labels = torch.tensor([[4, -100, 1, -100]])
    assert tokenizer.prepare_decoder_inputs(labels).tolist() == [[0, 4, 0, 1]]
    assert labels.tolist() == [[4, -100, 1, -100]]
