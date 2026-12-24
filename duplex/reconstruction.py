from collections.abc import Callable, Sequence
from copy import deepcopy
from typing import TypeVar

import torch
from torch import nn

from .submodel import SubmodelCodec, decode_indices

Input = TypeVar("Input")


def reconstruct_proxy(
    base: nn.Module, payload: bytes, *, metadata: dict | None = None
) -> nn.Module:
    """Overlay absolute weights on a copy of the shared base, preserving ties."""
    replacements = SubmodelCodec(base, metadata).decode(payload)
    proxy = deepcopy(base)
    with torch.no_grad():
        for name, param in proxy.named_parameters():
            if name in replacements:
                if param.dtype != torch.float32:
                    raise ValueError("Reconstruction requires an FP32 base.")
                param.copy_(replacements[name])
    return proxy.eval()


@torch.inference_mode()
def build_teacher_set(
    proxy: nn.Module,
    public_inputs: Sequence[Input],
    index_payload: bytes,
    generate: Callable[[nn.Module, Sequence[Input]], Sequence[str]],
) -> tuple[tuple[Input, str], ...]:
    """Generate answers on the cloud, in the order of the retained public IDs."""
    indices = decode_indices(index_payload, len(public_inputs))
    inputs = tuple(public_inputs[i] for i in indices)
    answers = generate(proxy, inputs)
    if isinstance(answers, str):
        raise TypeError("Expected a sequence of answers, not a single string.")
    return tuple(zip(inputs, answers, strict=True))
