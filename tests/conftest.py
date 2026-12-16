"""Ensure the repository root is importable under plain `pytest` invocations."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# PyTorch 2.9's internal torch._dynamo/side_effects.py instantiates torch.autograd.Function()
# when first compiling FlexAttention's create_block_mask on CUDA, emitting a DeprecationWarning
# attributed (via stacklevel=2) to torch._dynamo.side_effects. Narrowly ignore only that
# PyTorch-internal warning so `pytest -W error::DeprecationWarning` still treats every
# repository warning as a hard error.
_TORCH_DYNAMO_AUTOGRAD_FILTER = (
    r"ignore:<class 'torch\.autograd\.function\.Function'> should not be instantiated"
    r":DeprecationWarning:torch\._dynamo\.side_effects"
)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Ignore the PyTorch-internal warning in the CUDA FlexAttention test only."""
    marker = pytest.mark.filterwarnings(_TORCH_DYNAMO_AUTOGRAD_FILTER)
    for item in items:
        if "test_cuda_flex_attention_doc_mask_parity" in item.nodeid:
            item.add_marker(marker)
