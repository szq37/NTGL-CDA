








from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import bisgtar_protocol as mother
import nested_cv as protocol

_DECODER_ALIASES = (
    "decoder", "edge_decoder", "relation_decoder", "edge_scorer",
    "predictor", "scorer",
)


def count_parameters(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


def safe_float(value: Any) -> float:
    if torch.is_tensor(value):
        return float(value.detach().cpu().item())
    return float(value)


def flatten_scalar_stats(stats: Mapping[str, Any], prefix: str = "") -> Dict[str, float]:
    flattened: Dict[str, float] = {}

    def visit(name: str, value: Any) -> None:
        if isinstance(value, Mapping):
            for key, child in value.items():
                visit(f"{name}__{key}" if name else str(key), child)
            return
        if torch.is_tensor(value):
            tensor = value.detach().cpu()
            if tensor.numel() == 1:
                flattened[name] = float(tensor.item())
            else:
                for idx, item in enumerate(tensor.reshape(-1).tolist()):
                    flattened[f"{name}__{idx}"] = float(item)
            return
        if isinstance(value, (list, tuple)):
            for idx, item in enumerate(value):
                visit(f"{name}__{idx}", item)
            return
        try:
            flattened[name] = float(value)
        except Exception:
            pass

    visit(prefix, stats)
    return flattened


def assert_scalar_stats(stats: Mapping[str, Any], name: str) -> None:
    for key, value in stats.items():
        try:
            float(value)
        except Exception as exc:
            raise TypeError(f"{name} contains non-scalar field {key!r}: {type(value)}") from exc


def _module_depth(name: str) -> int:
    return 0 if not name else len(name.split("."))


def find_decoder_module(model: nn.Module, requested_path: str = "auto") -> Tuple[str, nn.Module]:
    if requested_path != "auto":
        current: Any = model
        for part in requested_path.split("."):
            if not hasattr(current, part):
                raise AttributeError(f"Decoder path {requested_path!r} is invalid at {part!r}")
            current = getattr(current, part)
        if not isinstance(current, nn.Module):
            raise TypeError(f"Object at {requested_path!r} is not nn.Module")
        return requested_path, current

    exact: List[Tuple[str, nn.Module]] = []
    scored: List[Tuple[int, str, nn.Module]] = []
    for alias in _DECODER_ALIASES:
        if hasattr(model, alias) and isinstance(getattr(model, alias), nn.Module):
            module = getattr(model, alias)
            if "decoder" in module.__class__.__name__.lower():
                return alias, module
    for name, module in model.named_modules():
        if not name or module is model:
            continue
        cls = module.__class__.__name__.lower()
        low = f"{name} {cls}".lower()
        if cls == "edgetokendenoisingdecoder":
            exact.append((name, module))
        else:
            score = 0
            if "decoder" in low:
                score += 30
            if "edge" in low or "relation" in low:
                score += 10
            if "predict" in low or "score" in low:
                score += 5
            score -= _module_depth(name)
            if score > 0:
                scored.append((score, name, module))
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise RuntimeError("multiple edge decoders found; pass --decoder_path")
    if not scored:
        raise RuntimeError("could not locate the base edge decoder")
    scored.sort(key=lambda x: x[0], reverse=True)
    if len(scored) > 1 and scored[0][0] == scored[1][0]:
        raise RuntimeError("decoder discovery is ambiguous; pass --decoder_path")
    _, name, module = scored[0]
    return name, module


def replace_submodule(root: nn.Module, path: str, replacement: nn.Module) -> None:
    parts = path.split(".")
    parent: Any = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], replacement)


def identify_decoder_inputs(
    inputs: Sequence[Any], kwargs: Dict[str, Any], n_circ: int, n_dis: int, dim: int
) -> Dict[str, Tuple[str, Any]]:
    candidates: List[Tuple[str, Any, torch.Tensor]] = []
    for idx, value in enumerate(inputs):
        if torch.is_tensor(value):
            candidates.append(("args", idx, value))
    for key, value in kwargs.items():
        if torch.is_tensor(value):
            candidates.append(("kwargs", key, value))

    role_candidates: Dict[str, List[Tuple[str, Any]]] = {
        "Hc": [], "Hd": [], "Sc": [], "Sd": [], "A": [], "pairs": []
    }
    integer_dtypes = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
    for source, key, value in candidates:
        shape = tuple(value.shape)
        if shape == (n_circ, dim):
            role_candidates["Hc"].append((source, key))
        if shape == (n_dis, dim):
            role_candidates["Hd"].append((source, key))
        if shape == (n_circ, n_circ):
            role_candidates["Sc"].append((source, key))
        if shape == (n_dis, n_dis):
            role_candidates["Sd"].append((source, key))
        if shape == (n_circ, n_dis):
            role_candidates["A"].append((source, key))
        if len(shape) == 2 and shape[1] == 2 and value.dtype in integer_dtypes:
            role_candidates["pairs"].append((source, key))

    mapping: Dict[str, Tuple[str, Any]] = {}
    errors: List[str] = []
    for role, locs in role_candidates.items():
        if len(locs) == 1:
            mapping[role] = locs[0]
        elif not locs:
            errors.append(f"missing {role}")
        else:
            errors.append(f"ambiguous {role}={locs}")
    if errors:
        shapes = [(s, k, tuple(v.shape), str(v.dtype)) for s, k, v in candidates]
        raise RuntimeError(f"Could not map decoder inputs ({'; '.join(errors)}). Tensor inputs: {shapes}")
    return mapping


def read_mapped_tensor(mapping: Dict[str, Tuple[str, Any]], role: str, inputs: Sequence[Any], kwargs: Dict[str, Any]) -> torch.Tensor:
    source, key = mapping[role]
    value = inputs[int(key)] if source == "args" else kwargs[str(key)]
    if not torch.is_tensor(value):
        raise TypeError(f"mapped {role} input is not a tensor")
    return value


def normalize_same_type_relation(relation: torch.Tensor, keep_diagonal: bool, eps: float = 1e-8) -> Tuple[torch.Tensor, torch.Tensor]:
    weights = F.relu(relation)
    if not keep_diagonal:
        diag = torch.eye(weights.size(0), dtype=torch.bool, device=weights.device)
        weights = weights.masked_fill(diag, 0.0)
    degree = weights.sum(dim=1)
    normalized = weights / degree.unsqueeze(1).clamp_min(eps)
    normalized = torch.where(degree.unsqueeze(1) > eps, normalized, torch.zeros_like(normalized))
    return normalized, degree


class FixedDHRFA2Decoder(nn.Module):







    def __init__(
        self, base_decoder: nn.Module, n_circ: int, n_dis: int, dim: int,
        rank: int = 32, fusion_hidden: int = 64, dropout: float = 0.1,
        keep_relation_diagonal: bool = True, base_weight: float = 0.8,
        circ_weight: float = 0.1, disease_weight: float = 0.1,
    ) -> None:
        super().__init__()
        self.base_decoder = base_decoder
        self.n_circ = int(n_circ)
        self.n_dis = int(n_dis)
        self.dim = int(dim)
        self.rank = int(rank)
        self.hierarchical_fusion = nn.Module()
        self._input_mapping = None
        self.last_diagnostics: Dict[str, Any] = {}

    @property
    def configuration(self) -> Dict[str, Any]:
        return {"model": "NTGL-CDA-NTI-base-decoder"}

    @staticmethod
    def _extract_base_logits(output: Any, pair_count: int) -> torch.Tensor:
        if torch.is_tensor(output):
            logits = output
        elif isinstance(output, (tuple, list)):
            tensors = [item for item in output if torch.is_tensor(item)]
            if not tensors:
                raise TypeError("base decoder tuple/list contains no tensor")
            logits = tensors[0]
        elif isinstance(output, dict):
            tensors = [item for item in output.values() if torch.is_tensor(item)]
            if not tensors:
                raise TypeError("base decoder dict contains no tensor")
            logits = tensors[0]
        else:
            raise TypeError("unsupported base decoder output type")
        logits = logits.reshape(-1)
        if logits.numel() != int(pair_count):
            raise RuntimeError("base decoder logit count mismatch")
        return logits

    @staticmethod
    def _two_hop_propagation(relation: torch.Tensor, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hop0 = features
        hop1 = torch.matmul(relation, hop0)
        hop2 = torch.matmul(relation, hop1)
        return hop0, hop1, hop2

    def forward(self, *inputs: Any, **kwargs: Any) -> torch.Tensor:
        return self.base_decoder(*inputs, **kwargs)


class MotherWithCleanA2(nn.Module):

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__()
        raise RuntimeError("The historical A2-only model was removed from the NTGL-CDA package.")


def build_model_and_optimizer(*args: Any, **kwargs: Any):
    raise RuntimeError("The historical A2-only training path was removed from the NTGL-CDA package.")


def select_best_epoch(*args: Any, **kwargs: Any):
    raise RuntimeError("The historical A2-only selection path was removed from the NTGL-CDA package.")


def refit_outer_training_fold(*args: Any, **kwargs: Any):
    raise RuntimeError("The historical A2-only refit path was removed from the NTGL-CDA package.")


def inspect_setup(*args: Any, **kwargs: Any) -> None:
    print("NTGL-CDA package: inspection for the removed historical A2-only path is unavailable.")
