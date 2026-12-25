import torch

from src.models.encoder import TransformerEncoderLayer


def test_output_shape_and_grad():
    """
    The encoder layer should preserve the input shape (batch, seq_len, d_model)
    and gradients should flow to parameters.
    """
    d_model, num_heads, d_ff = 64, 8, 256
    batch_size, seq_len = 2, 10

    layer = TransformerEncoderLayer(d_model=d_model, num_heads=num_heads, d_ff=d_ff, dropout=0.0)
    x = torch.randn(batch_size, seq_len, d_model, requires_grad=True)

    out = layer(x)[0]  # should accept mask=None by default
    assert out.shape == (batch_size, seq_len, d_model)

    out.sum().backward()
    assert all(p.grad is not None for p in layer.parameters())


def test_dropout_behavior_train_vs_eval():
    """
    With dropout > 0, the outputs should differ between two forward calls in train mode
    and be identical in eval mode.
    """
    torch.manual_seed(0)
    d_model, num_heads, d_ff = 64, 8, 256
    batch_size, seq_len = 2, 10

    layer = TransformerEncoderLayer(d_model=d_model, num_heads=num_heads, d_ff=d_ff, dropout=0.5)
    x = torch.randn(batch_size, seq_len, d_model)

    layer.train()
    out1 = layer(x)[0]
    out2 = layer(x)[0]
    # Training mode with dropout: outputs usually differ
    assert not torch.allclose(out1, out2), "Outputs identical in train mode despite dropout"

    layer.eval()
    out3 = layer(x)[0]
    out4 = layer(x)[0]
    # Eval mode deterministic: outputs should be identical
    assert torch.allclose(out3, out4), "Outputs differ in eval mode"
