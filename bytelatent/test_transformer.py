# Copyright (c) Meta Platforms, Inc. and affiliates.

import torch

from bytelatent.base_transformer import compute_tisasrec_time_matrix
from bytelatent.transformer import LMTransformer, LMTransformerArgs


def test_compute_tisasrec_time_matrix():
    timestamps = torch.tensor([[1, 3, 7, 15]])
    time_matrix = compute_tisasrec_time_matrix(timestamps, time_span=4)

    expected = torch.tensor(
        [
            [
                [0, 1, 3, 4],
                [1, 0, 2, 4],
                [3, 2, 0, 4],
                [4, 4, 4, 0],
            ]
        ]
    )
    torch.testing.assert_close(time_matrix, expected)


def test_lm_transformer_forward_with_tisasrec_timestamps():
    args = LMTransformerArgs(
        dim=32,
        n_layers=2,
        n_heads=4,
        vocab_size=32,
        max_seqlen=8,
        attn_impl="sdpa",
        attn_bias_type="causal",
        tisasrec_time_span=4,
    )
    model = LMTransformer(args)

    tokens = torch.tensor([[1, 2, 3, 4]])
    timestamps = torch.tensor([[1, 3, 7, 15]])

    logits = model(tokens, timestamps=timestamps)

    assert logits.shape == (1, 4, args.vocab_size)
    assert torch.isfinite(logits).all()


def test_lm_transformer_ignores_timestamps_without_tisasrec_config():
    args = LMTransformerArgs(
        dim=32,
        n_layers=1,
        n_heads=4,
        vocab_size=32,
        max_seqlen=8,
        attn_impl="sdpa",
        attn_bias_type="causal",
    )
    model = LMTransformer(args)

    tokens = torch.tensor([[1, 2, 3, 4]])
    timestamps = torch.tensor([[1, 3, 7, 15]])

    logits = model(tokens, timestamps=timestamps)

    assert logits.shape == (1, 4, args.vocab_size)
    assert torch.isfinite(logits).all()
