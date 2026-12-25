"""Choice of linear layer for full-precision and bitsandbytes-quantized models."""

from typing import Any, Optional

import torch
from torch import nn


def linear_layer(quantization: Optional[str]) -> tuple[Any, dict[str, Any]]:
    """The layer class and its extra arguments; a missing bitsandbytes is an error."""
    if quantization is None:
        return nn.Linear, {}
    import bitsandbytes as bnb

    if quantization == "4bit":
        return bnb.nn.Linear4bit, {"compute_dtype": torch.bfloat16, "quant_type": "nf4"}
    return bnb.nn.Linear8bitLt, {}
