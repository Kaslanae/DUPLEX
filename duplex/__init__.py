"""DUPLEX core: subspace selection, agreement filtering and proxy reconstruction."""

from .controller import Selection, select_subspace
from .filtering import retain_indices, validity_reason
from .reconstruction import build_teacher_set, reconstruct_proxy
from .submodel import SubmodelCodec, decode_indices, encode_indices
from .subspaces import Option, Subspace, feasible_subspaces, gpt2_candidates

__all__ = [
    "Option",
    "Selection",
    "SubmodelCodec",
    "Subspace",
    "build_teacher_set",
    "decode_indices",
    "encode_indices",
    "feasible_subspaces",
    "gpt2_candidates",
    "reconstruct_proxy",
    "retain_indices",
    "select_subspace",
    "validity_reason",
]
