from collections.abc import Iterable
from hashlib import sha256
from io import BytesIO
import json
import struct

import numpy as np
import torch
from torch import nn

from .subspaces import Support

_MAGIC = b"DUPLEX02"
_HEADER_SIZE = struct.Struct("<Q")
_MAX_HEADER = 1 << 20
_INDEX = struct.Struct("<I")


def _aliases(model: nn.Module) -> dict[str, str]:
    first, aliases = {}, {}
    for name, tensor in model.named_parameters(remove_duplicate=False):
        canonical = first.setdefault(id(tensor), name)
        if name != canonical:
            aliases[name] = canonical
    return aliases


def _chunks(tensor: torch.Tensor):
    flat = tensor.detach().cpu().float().contiguous().view(-1)
    for chunk in flat.split(1 << 20):
        yield chunk.numpy().astype("<f4", copy=False).tobytes()


class SubmodelCodec:
    """Bind byte accounting and serialization to one shared initialization."""

    def __init__(self, base: nn.Module, metadata: dict | None = None):
        self.shapes = {k: p.shape for k, p in base.named_parameters()}
        self.aliases = _aliases(base)
        self.metadata = dict(metadata or {})
        digest = sha256()
        for name, param in base.named_parameters():
            digest.update(name.encode("utf-8"))
            digest.update(str(tuple(param.shape)).encode("ascii"))
            for chunk in _chunks(param):
                digest.update(chunk)
        self.base_sha256 = digest.hexdigest()

    def _header(self, support: Support) -> bytes:
        selected = set(support)
        if len(selected) != len(support) or not selected <= self.shapes.keys():
            raise ValueError("Invalid submodel support.")
        header = {
            "schema": 2,
            "dtype": "float32-le",
            "base_sha256": self.base_sha256,
            "aliases": self.aliases,
            "metadata": self.metadata,
            "tensors": [
                {"name": k, "shape": list(shape)}
                for k, shape in self.shapes.items() if k in selected
            ],
        }
        raw = json.dumps(header, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        if len(raw) > _MAX_HEADER:
            raise ValueError("Submodel header too large.")
        return raw

    def payload_size(self, support: Support) -> int:
        """Comm(V) in bytes, including the header but excluding public IDs."""
        prefix = len(_MAGIC) + _HEADER_SIZE.size
        return prefix + len(self._header(support)) + 4 * sum(self.shapes[k].numel() for k in support)

    def encode(self, proxy: nn.Module, support: Support, budget_bytes: int) -> bytes:
        """Serialize only final weights in U, in canonical parameter order."""
        expected = self.payload_size(support)
        if type(budget_bytes) is not int or expected > budget_bytes:
            raise ValueError("Submodel exceeds the byte budget.")
        layout = [(k, p.shape) for k, p in proxy.named_parameters()]
        if layout != list(self.shapes.items()) or _aliases(proxy) != self.aliases:
            raise ValueError("Proxy layout or tied parameters differ from the base.")

        header = self._header(support)
        selected = set(support)
        stream = BytesIO()
        stream.write(_MAGIC + _HEADER_SIZE.pack(len(header)) + header)
        for name, param in proxy.named_parameters():
            if name in selected:
                if param.dtype != torch.float32 or not bool(torch.isfinite(param).all()):
                    raise ValueError("Expected finite FP32 submodel weights.")
                for chunk in _chunks(param):
                    stream.write(chunk)
        if stream.tell() != expected:
            raise RuntimeError("Serialized size differs from the budget estimate.")
        return stream.getvalue()

    def decode(self, payload: bytes) -> dict[str, torch.Tensor]:
        """Check the complete message before returning any replacement weights."""
        if not payload.startswith(_MAGIC):
            raise ValueError("Expected a DUPLEX02 submodel.")
        prefix = len(_MAGIC) + _HEADER_SIZE.size
        if len(payload) < prefix:
            raise ValueError("Missing header length.")
        length = _HEADER_SIZE.unpack_from(payload, len(_MAGIC))[0]
        if length > _MAX_HEADER or prefix + length > len(payload):
            raise ValueError("Invalid submodel header length.")
        raw = payload[prefix:prefix + length]
        try:
            support = tuple(item["name"] for item in json.loads(raw)["tensors"])
            if any(not isinstance(k, str) for k in support):
                raise ValueError("Invalid tensor name.")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid submodel header.") from exc
        if raw != self._header(support) or len(payload) != self.payload_size(support):
            raise ValueError("Base, metadata, layout or payload size mismatch.")

        offset = prefix + length
        values = {}
        for name in support:
            shape = self.shapes[name]
            array = np.frombuffer(payload, dtype="<f4", count=shape.numel(), offset=offset)
            if not np.isfinite(array).all():
                raise ValueError("Nonfinite submodel weights.")
            values[name] = torch.from_numpy(array.astype(np.float32, copy=True)).reshape(shape)
            offset += array.nbytes
        return values


def _validate_indices(indices: tuple[int, ...], input_count: int) -> None:
    if type(input_count) is not int or not 0 < input_count <= 2**32:
        raise ValueError("Invalid public input count.")
    if not indices:
        raise ValueError("No public inputs retained.")
    previous = -1
    for index in indices:
        if type(index) is not int or not previous < index < input_count:
            raise ValueError("Expected ordered, distinct, in-range public indices.")
        previous = index


def encode_indices(indices: Iterable[int], input_count: int) -> bytes:
    """Encode strictly increasing public positions as little-endian uint32."""
    positions = tuple(indices)
    _validate_indices(positions, input_count)
    return b"".join(_INDEX.pack(i) for i in positions)


def decode_indices(data: bytes, input_count: int) -> tuple[int, ...]:
    if len(data) % _INDEX.size:
        raise ValueError("Truncated public index.")
    indices = tuple(i for (i,) in _INDEX.iter_unpack(data))
    _validate_indices(indices, input_count)
    return indices
