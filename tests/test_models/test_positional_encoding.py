import math

import torch

from src.models.positional_encoding import PositionalEncoding


class TestPositionalEncoding:
    """Test suite for PositionalEncoding."""

    def test_dropout_changes_output(self):
        """Test that dropout is applied during training."""
        torch.manual_seed(42)
        pos_enc = PositionalEncoding(d_model=128, dropout=0.5)
        pos_enc.train()

        x = torch.randn(2, 10, 128)

        output1 = pos_enc(x)
        output2 = pos_enc(x)

        # Should be different due to dropout
        assert not torch.allclose(output1, output2)

        # In eval mode, should be deterministic
        pos_enc.eval()
        output3 = pos_enc(x)
        output4 = pos_enc(x)
        assert torch.allclose(output3, output4)

    def test_encoding_properties(self):
        """Test mathematical properties of encoding."""
        pos_enc = PositionalEncoding(d_model=128, max_len=100, dropout=0.0)

        # Get the raw encoding (without dropout)
        pe = pos_enc.pe[0]  # Remove batch dimension

        expected = [math.sin(1), math.cos(1), math.sin(10000 ** (-2 / 128))]
        torch.testing.assert_close(pe[1, :3], torch.tensor(expected))


def test_sinusoidal_encoding_supports_odd_hidden_dimensions():
    encoder = PositionalEncoding(d_model=5, max_len=4, dropout=0.0)
    output = encoder(torch.zeros(1, 3, 5))
    assert output.shape == (1, 3, 5)
    torch.testing.assert_close(output[0, 0], torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0]))
