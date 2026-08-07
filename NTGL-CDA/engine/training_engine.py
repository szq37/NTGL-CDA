"""Training engine used by the NTGL-CDA fixed-protocol runner.

The active public framework contains three paper modules: association-profile
representation learning, cross-relation tensor completion, and trainable
low-rank global calibration.  Some internal class and argument names are kept
for compatibility with the verified implementation, but long-range/diffusion
components are disabled by the runner.
"""

from __future__ import print_function

import argparse
import copy
import csv
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import local_structure as a2
except ImportError as exc:
    raise ImportError(
        "Could not import the NTGL-CDA local_structure compatibility layer."
    ) from exc

mother = a2.mother
protocol = a2.protocol

_SCRIPT_REVISION = "2026-07-26-ntgl-cda"
_VARIANTS = (
    "ntgl_cda",
    "lrrc",
    "a2",
    "a2_logit_only",
    "random_init",
    "shuffled_svd",
    "fixed_svd",
    "lambda_mc0",
)


# =============================================================================
# General helpers
# =============================================================================


def inverse_softplus(value: float) -> float:
    value = float(value)
    if value <= 0.0:
        raise ValueError("inverse_softplus requires a positive value")
    if value > 20.0:
        return value
    return math.log(math.expm1(value))


def tensor_rms(value: torch.Tensor) -> float:
    if value.numel() == 0:
        return 0.0
    return float(value.detach().float().pow(2).mean().sqrt().cpu().item())


def weighted_binary_cross_entropy_with_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    positive_weight: float,
    zero_weight: float,
) -> torch.Tensor:
    if logits.shape != labels.shape:
        raise ValueError("factor logits and labels must have equal shapes")
    element = F.binary_cross_entropy_with_logits(
        logits, labels, reduction="none"
    )
    weights = torch.where(
        labels > 0.5,
        logits.new_full((), float(positive_weight)),
        logits.new_full((), float(zero_weight)),
    )
    return torch.sum(element * weights) / weights.sum().clamp_min(1e-8)


def optimizer_group_names(
    optimizer: torch.optim.Optimizer,
) -> List[str]:
    return [
        str(group.get("group_name", "group_%d" % index))
        for index, group in enumerate(optimizer.param_groups)
    ]


def get_optimizer_lrs(
    optimizer: torch.optim.Optimizer,
) -> List[float]:
    return [float(group["lr"]) for group in optimizer.param_groups]


def set_optimizer_lrs(
    optimizer: torch.optim.Optimizer,
    lrs: Sequence[float],
) -> None:
    if len(lrs) != len(optimizer.param_groups):
        raise ValueError("LR history does not match optimizer groups")
    for group, lr in zip(optimizer.param_groups, lrs):
        group["lr"] = float(lr)


def format_optimizer_lrs(
    optimizer: torch.optim.Optimizer,
) -> str:
    return " | ".join(
        "%s_lr=%.3e" % (name, float(group["lr"]))
        for name, group in zip(
            optimizer_group_names(optimizer), optimizer.param_groups
        )
    )


def gradient_norm(
    parameters: Sequence[nn.Parameter],
) -> Tuple[float, bool]:
    squared = 0.0
    any_gradient = False
    all_finite = True
    for parameter in parameters:
        if parameter.grad is None:
            continue
        any_gradient = True
        gradient = parameter.grad.detach()
        all_finite = all_finite and bool(
            torch.isfinite(gradient).all().item()
        )
        squared += float(torch.sum(gradient.float() ** 2).item())
    return math.sqrt(squared), bool(any_gradient and all_finite)


def _strip_nan_borders(array: np.ndarray) -> np.ndarray:
    """Remove all-NaN header/index borders produced by genfromtxt fallback."""
    value = np.asarray(array)
    if value.ndim != 2:
        return value
    keep_rows = ~np.all(~np.isfinite(value), axis=1)
    keep_cols = ~np.all(~np.isfinite(value), axis=0)
    return value[keep_rows][:, keep_cols]


def load_binary_matrix(
    path: str,
    transpose: bool = False,
    matrix_key: str = "",
) -> Tuple[np.ndarray, str]:
    """Load a two-dimensional association matrix without dataset hard-coding."""
    source = Path(path).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError("matrix file does not exist: %s" % source)

    suffix = source.suffix.lower()
    if suffix in (".csv", ".txt", ".tsv"):
        delimiters: List[Optional[str]]
        if suffix == ".csv":
            delimiters = [",", None, "\t"]
        elif suffix == ".tsv":
            delimiters = ["\t", None, ","]
        else:
            delimiters = [",", "\t", None]
        loaded: Optional[np.ndarray] = None
        errors: List[str] = []
        for delimiter in delimiters:
            try:
                loaded = np.loadtxt(str(source), delimiter=delimiter)
                break
            except Exception as exc:  # pragma: no cover - diagnostic fallback
                errors.append(repr(exc))
        if loaded is None:
            for delimiter in delimiters:
                try:
                    candidate = np.genfromtxt(
                        str(source), delimiter=delimiter, dtype=np.float64
                    )
                    candidate = _strip_nan_borders(candidate)
                    if candidate.ndim == 2 and candidate.size > 0:
                        loaded = candidate
                        break
                except Exception as exc:  # pragma: no cover
                    errors.append(repr(exc))
        if loaded is None:
            raise ValueError(
                "could not parse text matrix %s; errors=%s"
                % (source, errors[-3:])
            )
        matrix = loaded
    elif suffix == ".npy":
        matrix = np.load(str(source), allow_pickle=False)
    elif suffix == ".npz":
        archive = np.load(str(source), allow_pickle=False)
        if matrix_key:
            if matrix_key not in archive.files:
                raise KeyError(
                    "matrix key %r not found; available=%s"
                    % (matrix_key, archive.files)
                )
            matrix = archive[matrix_key]
        elif "A" in archive.files:
            matrix = archive["A"]
        elif len(archive.files) == 1:
            matrix = archive[archive.files[0]]
        else:
            raise ValueError(
                "NPZ contains multiple arrays; pass --matrix_key. available=%s"
                % archive.files
            )
    elif suffix in (".h5", ".hdf5"):
        import h5py

        with h5py.File(str(source), "r") as handle:
            if matrix_key:
                if matrix_key not in handle:
                    raise KeyError(
                        "matrix key %r not found in %s" % (matrix_key, source)
                    )
                matrix = np.asarray(handle[matrix_key])
            elif "infor" in handle:
                matrix = np.asarray(handle["infor"])
            else:
                candidates: List[Tuple[str, np.ndarray]] = []

                def visit(name: str, obj: Any) -> None:
                    if isinstance(obj, h5py.Dataset) and obj.ndim == 2:
                        candidates.append((name, np.asarray(obj)))

                handle.visititems(visit)
                if len(candidates) != 1:
                    raise ValueError(
                        "H5 matrix is ambiguous; pass --matrix_key. candidates=%s"
                        % [name for name, _ in candidates]
                    )
                matrix = candidates[0][1]
    else:
        raise ValueError("unsupported matrix format: %s" % source)

    matrix = np.asarray(matrix)
    if matrix.ndim != 2:
        raise ValueError(
            "association matrix must be two-dimensional, got %s"
            % (matrix.shape,)
        )
    if bool(transpose):
        matrix = matrix.T
    if not np.isfinite(matrix).all():
        raise ValueError("association matrix contains NaN or infinite values")
    matrix = (matrix > 0).astype(np.float32)
    if matrix.shape[0] < 2 or matrix.shape[1] < 2:
        raise ValueError("association matrix is too small: %s" % (matrix.shape,))
    if int(matrix.sum()) <= 0:
        raise ValueError("association matrix contains no positive associations")
    return matrix, str(source)


def parse_int_list(text: str) -> List[int]:
    values = [int(token.strip()) for token in str(text).split(",") if token.strip()]
    if not values:
        raise ValueError("empty integer list")
    if len(set(values)) != len(values):
        raise ValueError("integer list contains duplicate values: %s" % text)
    return values


def apply_variant(args: argparse.Namespace) -> argparse.Namespace:
    """Resolve a named attribution variant into explicit model behavior."""
    variant = str(args.variant)
    if variant not in _VARIANTS:
        raise ValueError("unsupported variant: %s" % variant)

    args.use_lrrc = variant != "a2"
    args.use_factor_bank = variant not in ("a2", "a2_logit_only")
    args.residual_feature_mode = (
        "a2_logit_only" if variant == "a2_logit_only" else "full"
    )
    args.factor_initialization = str(args.factor_init)
    args.factor_trainable = True
    args.lambda_mc_effective = float(args.lambda_mc)

    if variant == "random_init":
        args.factor_initialization = "random"
    elif variant == "shuffled_svd":
        args.factor_initialization = "shuffled_svd"
    elif variant == "fixed_svd":
        args.factor_initialization = "svd"
        args.factor_trainable = False
    elif variant == "lambda_mc0":
        args.factor_initialization = "svd"
        args.lambda_mc_effective = 0.0
    elif variant == "a2_logit_only":
        args.lambda_mc_effective = 0.0
    elif variant == "a2":
        args.lambda_mc_effective = 0.0

    return args


# =============================================================================
# Clean low-rank factorization
# =============================================================================


class SingleScaleFactorBank(nn.Module):
    """Original single-rank factor bank retained as an exact module-3 control."""

    def __init__(
        self,
        n_circ: int,
        n_dis: int,
        rank: int,
        logit_scale_init: float,
    ):
        super().__init__()
        self.n_circ = int(n_circ)
        self.n_dis = int(n_dis)
        self.rank = int(rank)
        self.output_dim = int(rank)
        self.module3_mode = "single"
        if self.rank <= 0 or self.rank > min(self.n_circ, self.n_dis):
            raise ValueError(
                "factor rank must be in [1,min(n_circ,n_dis)], got %d"
                % self.rank
            )

        self.circ_factor = nn.Parameter(torch.empty(n_circ, rank))
        self.disease_factor = nn.Parameter(torch.empty(n_dis, rank))
        self.circ_bias = nn.Parameter(torch.zeros(n_circ))
        self.disease_bias = nn.Parameter(torch.zeros(n_dis))
        self.global_bias = nn.Parameter(torch.zeros(()))
        self.logit_scale_raw = nn.Parameter(
            torch.tensor(inverse_softplus(float(logit_scale_init)))
        )
        self.type_embedding = nn.Embedding(2, rank)
        nn.init.zeros_(self.type_embedding.weight)
        self.register_buffer("circ_degree_confidence", torch.ones(n_circ))
        self.register_buffer("disease_degree_confidence", torch.ones(n_dis))
        self.last_pair_aux: Dict[str, torch.Tensor] = {}
        self.reset_random(0.05)

    @property
    def logit_scale(self) -> torch.Tensor:
        return F.softplus(self.logit_scale_raw).clamp(min=1e-4, max=20.0)

    def reset_random(self, std: float) -> None:
        nn.init.normal_(self.circ_factor, mean=0.0, std=float(std))
        nn.init.normal_(self.disease_factor, mean=0.0, std=float(std))
        nn.init.zeros_(self.circ_bias)
        nn.init.zeros_(self.disease_bias)
        nn.init.zeros_(self.global_bias)
        nn.init.zeros_(self.type_embedding.weight)

    @torch.no_grad()
    def initialize_from_matrix(
        self,
        A_train: np.ndarray,
        method: str,
        factor_scale: float,
        smoothing: float,
        random_std: float,
        init_seed: int,
    ) -> Dict[str, Any]:
        A = (np.asarray(A_train) > 0.5).astype(np.float64)
        if A.shape != (self.n_circ, self.n_dis):
            raise ValueError("factor initialization matrix shape mismatch")
        if not np.isfinite(A).all():
            raise ValueError("factor initialization matrix is non-finite")

        density = float(A.mean())
        smooth = float(smoothing)
        probability = (float(A.sum()) + smooth) / (
            float(A.size) + 2.0 * smooth
        )
        probability = min(max(probability, 1e-6), 1.0 - 1e-6)
        self.global_bias.fill_(math.log(probability / (1.0 - probability)))
        self.circ_bias.zero_()
        self.disease_bias.zero_()
        self.type_embedding.weight.zero_()

        circ_degree = A.sum(axis=1)
        disease_degree = A.sum(axis=0)
        circ_denominator = max(float(np.log1p(circ_degree.max())), 1.0)
        disease_denominator = max(float(np.log1p(disease_degree.max())), 1.0)
        self.circ_degree_confidence.copy_(
            torch.tensor(
                np.log1p(circ_degree) / circ_denominator,
                dtype=self.circ_degree_confidence.dtype,
                device=self.circ_degree_confidence.device,
            )
        )
        self.disease_degree_confidence.copy_(
            torch.tensor(
                np.log1p(disease_degree) / disease_denominator,
                dtype=self.disease_degree_confidence.dtype,
                device=self.disease_degree_confidence.device,
            )
        )

        retained_energy = float("nan")
        leading = float("nan")
        rng = np.random.RandomState(int(init_seed))
        if method in ("svd", "shuffled_svd"):
            U, singular, Vt = np.linalg.svd(A, full_matrices=False)
            root = np.sqrt(np.clip(singular[: self.rank], 0.0, None))
            circ = U[:, : self.rank] * root.reshape(1, -1)
            disease = Vt[: self.rank, :].T * root.reshape(1, -1)
            circ = circ * float(factor_scale)
            disease = disease * float(factor_scale)
            if method == "shuffled_svd":
                circ = circ[rng.permutation(self.n_circ)]
                disease = disease[rng.permutation(self.n_dis)]
            retained_energy = float(
                np.sum(singular[: self.rank] ** 2)
                / max(np.sum(singular ** 2), 1e-12)
            )
            leading = float(singular[0]) if singular.size else 0.0
        elif method == "random":
            circ = rng.normal(0.0, float(random_std), (self.n_circ, self.rank))
            disease = rng.normal(0.0, float(random_std), (self.n_dis, self.rank))
        else:
            raise ValueError("unsupported factor initialization: %s" % method)

        self.circ_factor.copy_(torch.as_tensor(circ, dtype=self.circ_factor.dtype, device=self.circ_factor.device))
        self.disease_factor.copy_(torch.as_tensor(disease, dtype=self.disease_factor.dtype, device=self.disease_factor.device))
        return {
            "module3_mode": self.module3_mode,
            "positive_count": int(A.sum()),
            "cold_circRNA": int(np.sum(circ_degree == 0)),
            "cold_disease": int(np.sum(disease_degree == 0)),
            "density": density,
            "global_bias": float(self.global_bias.item()),
            "initialization": str(method),
            "initialization_seed": int(init_seed),
            "retained_svd_energy": retained_energy,
            "leading_singular_value": leading,
            "circ_factor_rms": tensor_rms(self.circ_factor),
            "disease_factor_rms": tensor_rms(self.disease_factor),
            "logit_scale": float(self.logit_scale.item()),
        }

    def transformed_factors(self) -> Tuple[torch.Tensor, torch.Tensor]:
        circ = self.circ_factor + self.type_embedding.weight[0].unsqueeze(0)
        disease = self.disease_factor + self.type_embedding.weight[1].unsqueeze(0)
        return circ, disease

    def pair_outputs(self, pairs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pairs = pairs.long()
        circ_all, disease_all = self.transformed_factors()
        circ_index = pairs[:, 0]
        disease_index = pairs[:, 1]
        left = circ_all[circ_index]
        right = disease_all[disease_index]
        dot = torch.sum(left * right, dim=-1)
        logits = self.global_bias + self.circ_bias[circ_index]
        logits = logits + self.disease_bias[disease_index]
        logits = logits + self.logit_scale * dot
        degree_reliability = torch.sqrt(
            self.circ_degree_confidence[circ_index].clamp_min(0.0)
            * self.disease_degree_confidence[disease_index].clamp_min(0.0)
        )
        self.last_pair_aux = {
            "scale_weights": logits.new_ones((len(pairs), 1)),
            "scale_logits": logits.unsqueeze(1),
            "uncertainty": logits.new_zeros(logits.shape),
            "low_rank_confidence": logits.new_ones(logits.shape),
            "degree_reliability": degree_reliability,
        }
        return logits, left, right

    def auxiliary_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        pairs: torch.Tensor,
        positive_weight: float,
        zero_weight: float,
        loss_type: str,
        correntropy_sigma: float,
        pu_min_reliability: float,
    ) -> torch.Tensor:
        """Single-rank auxiliary objective.

        ``loss_type='bce'`` is exactly the original module-3 objective.  The
        robust PU option is used only by the dedicated ``single_rpu``
        ablation, allowing the robust loss to be isolated from multi-scale
        factorization.
        """
        if logits.shape != labels.shape:
            raise ValueError("factor logits and labels must have equal shapes")
        mode = str(loss_type).lower()
        if mode == "bce":
            return weighted_binary_cross_entropy_with_logits(
                logits=logits,
                labels=labels,
                positive_weight=positive_weight,
                zero_weight=zero_weight,
            )
        if mode != "correntropy":
            raise ValueError("unsupported module-3 auxiliary loss: %s" % loss_type)
        sigma = float(correntropy_sigma)
        if sigma <= 0.0:
            raise ValueError("correntropy sigma must be positive")
        pairs = pairs.long()
        degree_reliability = torch.sqrt(
            self.circ_degree_confidence[pairs[:, 0]].clamp_min(0.0)
            * self.disease_degree_confidence[pairs[:, 1]].clamp_min(0.0)
        )
        zero_reliability = float(pu_min_reliability) + (
            1.0 - float(pu_min_reliability)
        ) * degree_reliability
        weights = torch.where(
            labels > 0.5,
            logits.new_full((), float(positive_weight)),
            float(zero_weight) * zero_reliability,
        )
        probability = torch.sigmoid(logits)
        error = labels - probability
        element = 1.0 - torch.exp(
            -(error * error) / (2.0 * sigma * sigma)
        )
        return torch.sum(element * weights) / weights.sum().clamp_min(1e-8)

    def regularization(self) -> torch.Tensor:
        values = [
            self.circ_factor.pow(2).mean(),
            self.disease_factor.pow(2).mean(),
            self.circ_bias.pow(2).mean(),
            self.disease_bias.pow(2).mean(),
            self.type_embedding.weight.pow(2).mean(),
        ]
        return torch.stack(values).mean()

    def mean_logit_scale(self) -> float:
        return float(self.logit_scale.detach().item())


class _ScaleFactorBlock(nn.Module):
    """One native-rank factorization scale with projection to a fixed output width."""

    def __init__(self, n_circ: int, n_dis: int, rank: int, output_dim: int, logit_scale_init: float):
        super().__init__()
        self.rank = int(rank)
        self.output_dim = int(output_dim)
        self.circ_factor = nn.Parameter(torch.empty(n_circ, rank))
        self.disease_factor = nn.Parameter(torch.empty(n_dis, rank))
        self.logit_scale_raw = nn.Parameter(torch.tensor(inverse_softplus(float(logit_scale_init))))
        self.left_projection = nn.Linear(rank, output_dim, bias=False)
        self.right_projection = nn.Linear(rank, output_dim, bias=False)
        self.reset_parameters(0.05)

    @property
    def logit_scale(self) -> torch.Tensor:
        return F.softplus(self.logit_scale_raw).clamp(min=1e-4, max=20.0)

    def reset_projection_identity(self) -> None:
        with torch.no_grad():
            self.left_projection.weight.zero_()
            self.right_projection.weight.zero_()
            width = min(self.rank, self.output_dim)
            eye = torch.eye(width, dtype=self.left_projection.weight.dtype, device=self.left_projection.weight.device)
            self.left_projection.weight[:width, :width].copy_(eye)
            self.right_projection.weight[:width, :width].copy_(eye)

    def reset_parameters(self, std: float) -> None:
        nn.init.normal_(self.circ_factor, 0.0, float(std))
        nn.init.normal_(self.disease_factor, 0.0, float(std))
        self.reset_projection_identity()


class MultiScaleRobustFactorBank(nn.Module):
    """Multi-scale robust low-rank collaborative prior (module-3 upgrade).

    The bank learns several native ranks in parallel, uses a degree-aware
    pair-level softmax gate to combine them, and shrinks low-rank evidence when
    the scale predictions disagree. It exposes the same ``(logit,left,right)``
    interface and the same output width as the original factor bank, so the
    structural modules and bounded residual fusion module remain unchanged.
    """

    def __init__(
        self,
        n_circ: int,
        n_dis: int,
        ranks: Sequence[int],
        output_dim: int,
        logit_scale_init: float,
        gate_hidden: int,
        gate_temperature: float,
        uncertainty_temperature: float,
        min_low_rank_confidence: float,
    ):
        super().__init__()
        cleaned = sorted(set(int(rank) for rank in ranks))
        if not cleaned:
            raise ValueError("at least one multi-scale rank is required")
        if any(rank <= 0 or rank > min(n_circ, n_dis) for rank in cleaned):
            raise ValueError("all multi-scale ranks must be in [1,min(n_circ,n_dis)]")
        if output_dim <= 0:
            raise ValueError("factor output dimension must be positive")
        if gate_hidden <= 0:
            raise ValueError("gate hidden dimension must be positive")
        if gate_temperature <= 0 or uncertainty_temperature <= 0:
            raise ValueError("gate and uncertainty temperatures must be positive")
        if not 0.0 <= min_low_rank_confidence <= 1.0:
            raise ValueError("minimum low-rank confidence must be in [0,1]")

        self.n_circ = int(n_circ)
        self.n_dis = int(n_dis)
        self.ranks = tuple(cleaned)
        self.rank = int(output_dim)
        self.output_dim = int(output_dim)
        self.module3_mode = "msr"
        self.gate_temperature = float(gate_temperature)
        self.uncertainty_temperature = float(uncertainty_temperature)
        self.min_low_rank_confidence = float(min_low_rank_confidence)
        self.scales = nn.ModuleList([
            _ScaleFactorBlock(n_circ, n_dis, rank, output_dim, logit_scale_init)
            for rank in self.ranks
        ])
        self.circ_bias = nn.Parameter(torch.zeros(n_circ))
        self.disease_bias = nn.Parameter(torch.zeros(n_dis))
        self.global_bias = nn.Parameter(torch.zeros(()))
        self.type_embedding = nn.Embedding(2, output_dim)
        nn.init.zeros_(self.type_embedding.weight)

        # Shared gate applied independently to each scale. A zero-initialized
        # last layer makes the initial scale weights exactly uniform.
        self.scale_gate = nn.Sequential(
            nn.LayerNorm(6),
            nn.Linear(6, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, 1),
        )
        nn.init.zeros_(self.scale_gate[-1].weight)
        nn.init.zeros_(self.scale_gate[-1].bias)
        self.rank_prior = nn.Parameter(torch.zeros(len(self.ranks)))

        self.register_buffer("circ_degree_confidence", torch.zeros(n_circ))
        self.register_buffer("disease_degree_confidence", torch.zeros(n_dis))
        self.register_buffer("circ_cold", torch.ones(n_circ))
        self.register_buffer("disease_cold", torch.ones(n_dis))
        self.last_pair_aux: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def initialize_from_matrix(
        self,
        A_train: np.ndarray,
        method: str,
        factor_scale: float,
        smoothing: float,
        random_std: float,
        init_seed: int,
    ) -> Dict[str, Any]:
        A = (np.asarray(A_train) > 0.5).astype(np.float64)
        if A.shape != (self.n_circ, self.n_dis):
            raise ValueError("factor initialization matrix shape mismatch")
        if not np.isfinite(A).all():
            raise ValueError("factor initialization matrix is non-finite")

        density = float(A.mean())
        smooth = float(smoothing)
        probability = (float(A.sum()) + smooth) / (float(A.size) + 2.0 * smooth)
        probability = min(max(probability, 1e-6), 1.0 - 1e-6)
        self.global_bias.fill_(math.log(probability / (1.0 - probability)))
        self.circ_bias.zero_()
        self.disease_bias.zero_()
        self.type_embedding.weight.zero_()
        self.rank_prior.zero_()
        nn.init.zeros_(self.scale_gate[-1].weight)
        nn.init.zeros_(self.scale_gate[-1].bias)

        circ_degree = A.sum(axis=1)
        disease_degree = A.sum(axis=0)
        circ_denominator = max(float(np.log1p(circ_degree.max())), 1.0)
        disease_denominator = max(float(np.log1p(disease_degree.max())), 1.0)
        circ_conf = np.log1p(circ_degree) / circ_denominator
        disease_conf = np.log1p(disease_degree) / disease_denominator
        self.circ_degree_confidence.copy_(torch.as_tensor(circ_conf, dtype=self.circ_degree_confidence.dtype, device=self.circ_degree_confidence.device))
        self.disease_degree_confidence.copy_(torch.as_tensor(disease_conf, dtype=self.disease_degree_confidence.dtype, device=self.disease_degree_confidence.device))
        self.circ_cold.copy_(torch.as_tensor(circ_degree == 0, dtype=self.circ_cold.dtype, device=self.circ_cold.device))
        self.disease_cold.copy_(torch.as_tensor(disease_degree == 0, dtype=self.disease_cold.dtype, device=self.disease_cold.device))

        rng = np.random.RandomState(int(init_seed))
        max_rank = max(self.ranks)
        singular = None
        U = None
        Vt = None
        if method in ("svd", "shuffled_svd"):
            U, singular, Vt = np.linalg.svd(A, full_matrices=False)
            circ_perm = rng.permutation(self.n_circ)
            disease_perm = rng.permutation(self.n_dis)
        elif method != "random":
            raise ValueError("unsupported factor initialization: %s" % method)

        scale_diagnostics: List[Dict[str, Any]] = []
        for block, rank in zip(self.scales, self.ranks):
            block.reset_projection_identity()
            if method in ("svd", "shuffled_svd"):
                assert U is not None and singular is not None and Vt is not None
                root = np.sqrt(np.clip(singular[:rank], 0.0, None))
                circ = U[:, :rank] * root.reshape(1, -1)
                disease = Vt[:rank, :].T * root.reshape(1, -1)
                circ *= float(factor_scale)
                disease *= float(factor_scale)
                if method == "shuffled_svd":
                    circ = circ[circ_perm]
                    disease = disease[disease_perm]
                retained = float(np.sum(singular[:rank] ** 2) / max(np.sum(singular ** 2), 1e-12))
            else:
                circ = rng.normal(0.0, float(random_std), (self.n_circ, rank))
                disease = rng.normal(0.0, float(random_std), (self.n_dis, rank))
                retained = float("nan")
            block.circ_factor.copy_(torch.as_tensor(circ, dtype=block.circ_factor.dtype, device=block.circ_factor.device))
            block.disease_factor.copy_(torch.as_tensor(disease, dtype=block.disease_factor.dtype, device=block.disease_factor.device))
            scale_diagnostics.append({
                "rank": int(rank),
                "retained_svd_energy": retained,
                "circ_factor_rms": tensor_rms(block.circ_factor),
                "disease_factor_rms": tensor_rms(block.disease_factor),
                "logit_scale": float(block.logit_scale.item()),
            })

        return {
            "module3_mode": self.module3_mode,
            "ranks": list(self.ranks),
            "output_dim": int(self.output_dim),
            "positive_count": int(A.sum()),
            "cold_circRNA": int(np.sum(circ_degree == 0)),
            "cold_disease": int(np.sum(disease_degree == 0)),
            "density": density,
            "global_bias": float(self.global_bias.item()),
            "initialization": str(method),
            "initialization_seed": int(init_seed),
            "leading_singular_value": float(singular[0]) if singular is not None and singular.size else float("nan"),
            "max_rank": int(max_rank),
            "scales": scale_diagnostics,
            "gate_initialization": "uniform",
            "degree_confidence": "log1p-normalized train-fold degree",
        }

    def _scale_pair_outputs(self, pairs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        circ_index = pairs[:, 0]
        disease_index = pairs[:, 1]
        interactions: List[torch.Tensor] = []
        left_projected: List[torch.Tensor] = []
        right_projected: List[torch.Tensor] = []
        for block in self.scales:
            left_native = block.circ_factor[circ_index]
            right_native = block.disease_factor[disease_index]
            interaction = block.logit_scale * torch.sum(left_native * right_native, dim=-1)
            interactions.append(interaction)
            left_projected.append(block.left_projection(left_native))
            right_projected.append(block.right_projection(right_native))
        return torch.stack(interactions, dim=1), torch.stack(left_projected, dim=1), torch.stack(right_projected, dim=1)

    def pair_outputs(self, pairs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pairs = pairs.long()
        circ_index = pairs[:, 0]
        disease_index = pairs[:, 1]
        interactions, left_stack, right_stack = self._scale_pair_outputs(pairs)
        degree_c = self.circ_degree_confidence[circ_index]
        degree_d = self.disease_degree_confidence[disease_index]
        cold_c = self.circ_cold[circ_index]
        cold_d = self.disease_cold[disease_index]
        rank_norm = interactions.new_tensor(self.ranks, dtype=interactions.dtype) / float(max(self.ranks))
        rank_feature = rank_norm.unsqueeze(0).expand(len(pairs), -1)
        gate_features = torch.stack([
            torch.tanh(interactions),
            degree_c.unsqueeze(1).expand_as(interactions),
            degree_d.unsqueeze(1).expand_as(interactions),
            cold_c.unsqueeze(1).expand_as(interactions),
            cold_d.unsqueeze(1).expand_as(interactions),
            rank_feature,
        ], dim=-1)
        gate_logits = self.scale_gate(gate_features).squeeze(-1)
        gate_logits = gate_logits + self.rank_prior.unsqueeze(0)
        weights = torch.softmax(gate_logits / self.gate_temperature, dim=1)

        weighted_interaction = torch.sum(weights * interactions, dim=1)
        if len(self.ranks) > 1:
            uncertainty = torch.std(interactions, dim=1, unbiased=False)
        else:
            uncertainty = torch.zeros_like(weighted_interaction)
        raw_confidence = torch.exp(-uncertainty / self.uncertainty_temperature)
        confidence = self.min_low_rank_confidence + (1.0 - self.min_low_rank_confidence) * raw_confidence
        shared_bias = self.global_bias + self.circ_bias[circ_index] + self.disease_bias[disease_index]
        logits = shared_bias + confidence * weighted_interaction

        root_confidence = torch.sqrt(confidence.clamp_min(1e-8)).unsqueeze(1)
        left = torch.sum(weights.unsqueeze(-1) * left_stack, dim=1) * root_confidence
        right = torch.sum(weights.unsqueeze(-1) * right_stack, dim=1) * root_confidence
        left = left + self.type_embedding.weight[0].unsqueeze(0)
        right = right + self.type_embedding.weight[1].unsqueeze(0)
        degree_reliability = torch.sqrt(degree_c.clamp_min(0.0) * degree_d.clamp_min(0.0))
        self.last_pair_aux = {
            "scale_weights": weights,
            "scale_logits": interactions,
            "uncertainty": uncertainty,
            "low_rank_confidence": confidence,
            "degree_reliability": degree_reliability,
        }
        return logits, left, right

    def auxiliary_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        pairs: torch.Tensor,
        positive_weight: float,
        zero_weight: float,
        loss_type: str,
        correntropy_sigma: float,
        pu_min_reliability: float,
    ) -> torch.Tensor:
        if logits.shape != labels.shape:
            raise ValueError("factor logits and labels must have equal shapes")
        pairs = pairs.long()
        degree_reliability = torch.sqrt(
            self.circ_degree_confidence[pairs[:, 0]].clamp_min(0.0)
            * self.disease_degree_confidence[pairs[:, 1]].clamp_min(0.0)
        )
        zero_reliability = float(pu_min_reliability) + (1.0 - float(pu_min_reliability)) * degree_reliability
        weights = torch.where(
            labels > 0.5,
            logits.new_full((), float(positive_weight)),
            float(zero_weight) * zero_reliability,
        )
        mode = str(loss_type).lower()
        if mode == "bce":
            element = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        elif mode == "correntropy":
            sigma = float(correntropy_sigma)
            if sigma <= 0:
                raise ValueError("correntropy sigma must be positive")
            probability = torch.sigmoid(logits)
            error = labels - probability
            element = 1.0 - torch.exp(-(error * error) / (2.0 * sigma * sigma))
        else:
            raise ValueError("unsupported module-3 auxiliary loss: %s" % loss_type)
        return torch.sum(element * weights) / weights.sum().clamp_min(1e-8)

    def regularization(self) -> torch.Tensor:
        values: List[torch.Tensor] = [
            self.circ_bias.pow(2).mean(),
            self.disease_bias.pow(2).mean(),
            self.type_embedding.weight.pow(2).mean(),
            self.rank_prior.pow(2).mean(),
        ]
        for block in self.scales:
            values.extend([
                block.circ_factor.pow(2).mean(),
                block.disease_factor.pow(2).mean(),
                block.left_projection.weight.pow(2).mean(),
                block.right_projection.weight.pow(2).mean(),
            ])
        return torch.stack(values).mean()

    def mean_logit_scale(self) -> float:
        return float(np.mean([float(block.logit_scale.detach().item()) for block in self.scales]))


class AblationMultiScaleFactorBank(MultiScaleRobustFactorBank):
    """Configurable direct multi-scale bank for component ablations.

    This class keeps the old direct replacement formulation but allows the
    scale gate, disagreement confidence, and robust PU loss to be enabled one
    at a time.  It is used only to identify which component caused gains or
    regressions; the proposed final module is ``AnchoredMultiScaleFactorBank``.
    """

    def __init__(
        self,
        n_circ: int,
        n_dis: int,
        ranks: Sequence[int],
        output_dim: int,
        logit_scale_init: float,
        gate_hidden: int,
        gate_temperature: float,
        uncertainty_temperature: float,
        min_low_rank_confidence: float,
        module3_mode: str,
        use_gate: bool,
        use_uncertainty: bool,
        use_robust_aux: bool,
    ):
        super().__init__(
            n_circ=n_circ,
            n_dis=n_dis,
            ranks=ranks,
            output_dim=output_dim,
            logit_scale_init=logit_scale_init,
            gate_hidden=gate_hidden,
            gate_temperature=gate_temperature,
            uncertainty_temperature=uncertainty_temperature,
            min_low_rank_confidence=min_low_rank_confidence,
        )
        self.module3_mode = str(module3_mode)
        self.use_gate = bool(use_gate)
        self.use_uncertainty = bool(use_uncertainty)
        self.use_robust_aux = bool(use_robust_aux)
        if not self.use_gate:
            for parameter in self.scale_gate.parameters():
                parameter.requires_grad_(False)
            self.rank_prior.requires_grad_(False)

    def pair_outputs(
        self, pairs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pairs = pairs.long()
        circ_index = pairs[:, 0]
        disease_index = pairs[:, 1]
        interactions, left_stack, right_stack = self._scale_pair_outputs(pairs)
        degree_c = self.circ_degree_confidence[circ_index]
        degree_d = self.disease_degree_confidence[disease_index]
        cold_c = self.circ_cold[circ_index]
        cold_d = self.disease_cold[disease_index]

        if self.use_gate:
            rank_norm = interactions.new_tensor(
                self.ranks, dtype=interactions.dtype
            ) / float(max(self.ranks))
            rank_feature = rank_norm.unsqueeze(0).expand(len(pairs), -1)
            gate_features = torch.stack(
                [
                    torch.tanh(interactions),
                    degree_c.unsqueeze(1).expand_as(interactions),
                    degree_d.unsqueeze(1).expand_as(interactions),
                    cold_c.unsqueeze(1).expand_as(interactions),
                    cold_d.unsqueeze(1).expand_as(interactions),
                    rank_feature,
                ],
                dim=-1,
            )
            gate_logits = self.scale_gate(gate_features).squeeze(-1)
            gate_logits = gate_logits + self.rank_prior.unsqueeze(0)
            weights = torch.softmax(
                gate_logits / self.gate_temperature, dim=1
            )
        else:
            weights = interactions.new_full(
                interactions.shape, 1.0 / float(len(self.ranks))
            )

        weighted_interaction = torch.sum(weights * interactions, dim=1)
        if len(self.ranks) > 1:
            uncertainty = torch.std(interactions, dim=1, unbiased=False)
        else:
            uncertainty = torch.zeros_like(weighted_interaction)

        if self.use_uncertainty:
            raw_confidence = torch.exp(
                -uncertainty / self.uncertainty_temperature
            )
            confidence = self.min_low_rank_confidence + (
                1.0 - self.min_low_rank_confidence
            ) * raw_confidence
        else:
            confidence = torch.ones_like(weighted_interaction)

        shared_bias = (
            self.global_bias
            + self.circ_bias[circ_index]
            + self.disease_bias[disease_index]
        )
        logits = shared_bias + confidence * weighted_interaction

        root_confidence = torch.sqrt(
            confidence.clamp_min(1e-8)
        ).unsqueeze(1)
        left = torch.sum(weights.unsqueeze(-1) * left_stack, dim=1)
        right = torch.sum(weights.unsqueeze(-1) * right_stack, dim=1)
        left = left * root_confidence
        right = right * root_confidence
        left = left + self.type_embedding.weight[0].unsqueeze(0)
        right = right + self.type_embedding.weight[1].unsqueeze(0)
        degree_reliability = torch.sqrt(
            degree_c.clamp_min(0.0) * degree_d.clamp_min(0.0)
        )
        self.last_pair_aux = {
            "scale_weights": weights,
            "scale_logits": interactions,
            "uncertainty": uncertainty,
            "low_rank_confidence": confidence,
            "degree_reliability": degree_reliability,
            "factor_increment": torch.zeros_like(logits),
            "representation_mix": torch.zeros_like(logits),
        }
        return logits, left, right


class AnchoredMultiScaleFactorBank(nn.Module):
    """Rank-8 anchored, zero-initialized bounded multi-scale increment.

    The anchor branch is an exact single-rank factorization.  Auxiliary ranks
    never replace it directly.  Instead, their evidence is summarized by a
    degree-aware gate and passed through two zero-initialized bounded heads:

    * a logit increment applied to the anchor low-rank score;
    * a representation increment applied to the anchor factors supplied to
      the unchanged edge-level bounded residual module.

    Consequently, immediately after initialization the complete module output
    (logit, left factor, right factor) is exactly equal to the original
    rank-8 module.  The model can depart from that anchor only after training
    provides evidence that the auxiliary scales are useful.
    """

    def __init__(
        self,
        n_circ: int,
        n_dis: int,
        ranks: Sequence[int],
        anchor_rank: int,
        output_dim: int,
        logit_scale_init: float,
        gate_hidden: int,
        gate_temperature: float,
        uncertainty_temperature: float,
        min_low_rank_confidence: float,
        increment_hidden: int,
        increment_max_abs: float,
        representation_increment_max_abs: float,
        module3_mode: str,
        use_robust_aux: bool,
    ):
        super().__init__()
        cleaned = sorted(set(int(rank) for rank in ranks))
        anchor_rank = int(anchor_rank)
        output_dim = int(output_dim)
        if anchor_rank not in cleaned:
            raise ValueError("anchor rank must be included in factor_ranks")
        if anchor_rank != output_dim:
            raise ValueError(
                "exact single-rank anchoring requires anchor_rank == factor_rank"
            )
        if any(rank <= 0 or rank > min(n_circ, n_dis) for rank in cleaned):
            raise ValueError(
                "all multi-scale ranks must be in [1,min(n_circ,n_dis)]"
            )
        if gate_hidden <= 0 or increment_hidden <= 0:
            raise ValueError("gate and increment hidden dimensions must be positive")
        if gate_temperature <= 0.0 or uncertainty_temperature <= 0.0:
            raise ValueError("gate and uncertainty temperatures must be positive")
        if not 0.0 <= min_low_rank_confidence <= 1.0:
            raise ValueError("minimum low-rank confidence must be in [0,1]")
        if increment_max_abs <= 0.0:
            raise ValueError("factor increment bound must be positive")
        if representation_increment_max_abs < 0.0:
            raise ValueError("representation increment bound must be non-negative")

        self.n_circ = int(n_circ)
        self.n_dis = int(n_dis)
        self.ranks = tuple(cleaned)
        self.anchor_rank = anchor_rank
        self.anchor_index = self.ranks.index(anchor_rank)
        self.auxiliary_indices = tuple(
            index for index in range(len(self.ranks))
            if index != self.anchor_index
        )
        self.rank = output_dim
        self.output_dim = output_dim
        self.module3_mode = str(module3_mode)
        self.use_robust_aux = bool(use_robust_aux)
        self.gate_temperature = float(gate_temperature)
        self.uncertainty_temperature = float(uncertainty_temperature)
        self.min_low_rank_confidence = float(min_low_rank_confidence)
        self.increment_max_abs = float(increment_max_abs)
        self.representation_increment_max_abs = float(
            representation_increment_max_abs
        )

        self.scales = nn.ModuleList(
            [
                _ScaleFactorBlock(
                    n_circ, n_dis, rank, output_dim, logit_scale_init
                )
                for rank in self.ranks
            ]
        )
        self.circ_bias = nn.Parameter(torch.zeros(n_circ))
        self.disease_bias = nn.Parameter(torch.zeros(n_dis))
        self.global_bias = nn.Parameter(torch.zeros(()))
        self.type_embedding = nn.Embedding(2, output_dim)
        nn.init.zeros_(self.type_embedding.weight)

        # One score for every auxiliary rank.  The last layer is zero, so the
        # initial auxiliary scale distribution is uniform and deterministic.
        self.aux_scale_gate = nn.Sequential(
            nn.LayerNorm(8),
            nn.Linear(8, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, 1),
        )
        nn.init.zeros_(self.aux_scale_gate[-1].weight)
        nn.init.zeros_(self.aux_scale_gate[-1].bias)
        self.aux_rank_prior = nn.Parameter(
            torch.zeros(len(self.auxiliary_indices))
        )

        # The two final layers are zero initialized.  Thus both increments are
        # exactly zero before optimization, independent of auxiliary factors.
        increment_features = 10
        self.logit_increment_head = nn.Sequential(
            nn.LayerNorm(increment_features),
            nn.Linear(increment_features, increment_hidden),
            nn.GELU(),
            nn.Linear(increment_hidden, 1),
        )
        self.representation_increment_head = nn.Sequential(
            nn.LayerNorm(increment_features),
            nn.Linear(increment_features, increment_hidden),
            nn.GELU(),
            nn.Linear(increment_hidden, 1),
        )
        nn.init.zeros_(self.logit_increment_head[-1].weight)
        nn.init.zeros_(self.logit_increment_head[-1].bias)
        nn.init.zeros_(self.representation_increment_head[-1].weight)
        nn.init.zeros_(self.representation_increment_head[-1].bias)

        self.register_buffer("circ_degree_confidence", torch.zeros(n_circ))
        self.register_buffer("disease_degree_confidence", torch.zeros(n_dis))
        self.register_buffer("circ_cold", torch.ones(n_circ))
        self.register_buffer("disease_cold", torch.ones(n_dis))
        self.last_pair_aux: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def initialize_from_matrix(
        self,
        A_train: np.ndarray,
        method: str,
        factor_scale: float,
        smoothing: float,
        random_std: float,
        init_seed: int,
    ) -> Dict[str, Any]:
        A = (np.asarray(A_train) > 0.5).astype(np.float64)
        if A.shape != (self.n_circ, self.n_dis):
            raise ValueError("factor initialization matrix shape mismatch")
        if not np.isfinite(A).all():
            raise ValueError("factor initialization matrix is non-finite")

        density = float(A.mean())
        smooth = float(smoothing)
        probability = (float(A.sum()) + smooth) / (
            float(A.size) + 2.0 * smooth
        )
        probability = min(max(probability, 1e-6), 1.0 - 1e-6)
        self.global_bias.fill_(math.log(probability / (1.0 - probability)))
        self.circ_bias.zero_()
        self.disease_bias.zero_()
        self.type_embedding.weight.zero_()
        self.aux_rank_prior.zero_()
        nn.init.zeros_(self.aux_scale_gate[-1].weight)
        nn.init.zeros_(self.aux_scale_gate[-1].bias)
        nn.init.zeros_(self.logit_increment_head[-1].weight)
        nn.init.zeros_(self.logit_increment_head[-1].bias)
        nn.init.zeros_(self.representation_increment_head[-1].weight)
        nn.init.zeros_(self.representation_increment_head[-1].bias)

        circ_degree = A.sum(axis=1)
        disease_degree = A.sum(axis=0)
        circ_denominator = max(float(np.log1p(circ_degree.max())), 1.0)
        disease_denominator = max(float(np.log1p(disease_degree.max())), 1.0)
        circ_conf = np.log1p(circ_degree) / circ_denominator
        disease_conf = np.log1p(disease_degree) / disease_denominator
        self.circ_degree_confidence.copy_(
            torch.as_tensor(
                circ_conf,
                dtype=self.circ_degree_confidence.dtype,
                device=self.circ_degree_confidence.device,
            )
        )
        self.disease_degree_confidence.copy_(
            torch.as_tensor(
                disease_conf,
                dtype=self.disease_degree_confidence.dtype,
                device=self.disease_degree_confidence.device,
            )
        )
        self.circ_cold.copy_(
            torch.as_tensor(
                circ_degree == 0,
                dtype=self.circ_cold.dtype,
                device=self.circ_cold.device,
            )
        )
        self.disease_cold.copy_(
            torch.as_tensor(
                disease_degree == 0,
                dtype=self.disease_cold.dtype,
                device=self.disease_cold.device,
            )
        )

        rng = np.random.RandomState(int(init_seed))
        singular = None
        U = None
        Vt = None
        if method in ("svd", "shuffled_svd"):
            U, singular, Vt = np.linalg.svd(A, full_matrices=False)
            circ_perm = rng.permutation(self.n_circ)
            disease_perm = rng.permutation(self.n_dis)
        elif method != "random":
            raise ValueError("unsupported factor initialization: %s" % method)

        scale_diagnostics: List[Dict[str, Any]] = []
        for block, rank in zip(self.scales, self.ranks):
            block.reset_projection_identity()
            if method in ("svd", "shuffled_svd"):
                assert U is not None and singular is not None and Vt is not None
                root = np.sqrt(np.clip(singular[:rank], 0.0, None))
                circ = U[:, :rank] * root.reshape(1, -1)
                disease = Vt[:rank, :].T * root.reshape(1, -1)
                circ *= float(factor_scale)
                disease *= float(factor_scale)
                if method == "shuffled_svd":
                    circ = circ[circ_perm]
                    disease = disease[disease_perm]
                retained = float(
                    np.sum(singular[:rank] ** 2)
                    / max(np.sum(singular ** 2), 1e-12)
                )
            else:
                # Preserve exact random-initialization equivalence for the
                # anchor branch.  Auxiliary ranks use independent deterministic
                # streams and therefore cannot perturb the anchor RNG stream.
                rank_seed = (
                    int(init_seed)
                    if rank == self.anchor_rank
                    else int(init_seed) + int(rank) * 1009 + 17
                )
                rank_rng = np.random.RandomState(rank_seed)
                circ = rank_rng.normal(
                    0.0, float(random_std), (self.n_circ, rank)
                )
                disease = rank_rng.normal(
                    0.0, float(random_std), (self.n_dis, rank)
                )
                retained = float("nan")
            block.circ_factor.copy_(
                torch.as_tensor(
                    circ,
                    dtype=block.circ_factor.dtype,
                    device=block.circ_factor.device,
                )
            )
            block.disease_factor.copy_(
                torch.as_tensor(
                    disease,
                    dtype=block.disease_factor.dtype,
                    device=block.disease_factor.device,
                )
            )
            scale_diagnostics.append(
                {
                    "rank": int(rank),
                    "anchor": bool(rank == self.anchor_rank),
                    "retained_svd_energy": retained,
                    "circ_factor_rms": tensor_rms(block.circ_factor),
                    "disease_factor_rms": tensor_rms(block.disease_factor),
                    "logit_scale": float(block.logit_scale.item()),
                }
            )

        return {
            "module3_mode": self.module3_mode,
            "ranks": list(self.ranks),
            "anchor_rank": int(self.anchor_rank),
            "output_dim": int(self.output_dim),
            "positive_count": int(A.sum()),
            "cold_circRNA": int(np.sum(circ_degree == 0)),
            "cold_disease": int(np.sum(disease_degree == 0)),
            "density": density,
            "global_bias": float(self.global_bias.item()),
            "initialization": str(method),
            "initialization_seed": int(init_seed),
            "leading_singular_value": (
                float(singular[0])
                if singular is not None and singular.size
                else float("nan")
            ),
            "scales": scale_diagnostics,
            "anchor_equivalence_at_initialization": True,
            "logit_increment_initialization": "exact_zero",
            "representation_increment_initialization": "exact_zero",
            "factor_increment_max_abs": float(self.increment_max_abs),
            "representation_increment_max_abs": float(
                self.representation_increment_max_abs
            ),
        }

    def _scale_pair_outputs(
        self, pairs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        circ_index = pairs[:, 0]
        disease_index = pairs[:, 1]
        interactions: List[torch.Tensor] = []
        left_projected: List[torch.Tensor] = []
        right_projected: List[torch.Tensor] = []
        for block in self.scales:
            left_native = block.circ_factor[circ_index]
            right_native = block.disease_factor[disease_index]
            interactions.append(
                block.logit_scale
                * torch.sum(left_native * right_native, dim=-1)
            )
            left_projected.append(block.left_projection(left_native))
            right_projected.append(block.right_projection(right_native))
        return (
            torch.stack(interactions, dim=1),
            torch.stack(left_projected, dim=1),
            torch.stack(right_projected, dim=1),
        )

    def pair_outputs(
        self, pairs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pairs = pairs.long()
        circ_index = pairs[:, 0]
        disease_index = pairs[:, 1]
        interactions, left_stack, right_stack = self._scale_pair_outputs(pairs)
        anchor_interaction = interactions[:, self.anchor_index]
        anchor_left = left_stack[:, self.anchor_index]
        anchor_right = right_stack[:, self.anchor_index]
        degree_c = self.circ_degree_confidence[circ_index]
        degree_d = self.disease_degree_confidence[disease_index]
        cold_c = self.circ_cold[circ_index]
        cold_d = self.disease_cold[disease_index]

        if self.auxiliary_indices:
            aux_index = torch.as_tensor(
                self.auxiliary_indices,
                dtype=torch.long,
                device=interactions.device,
            )
            aux_interactions = interactions.index_select(1, aux_index)
            aux_left_stack = left_stack.index_select(1, aux_index)
            aux_right_stack = right_stack.index_select(1, aux_index)
            anchor_expanded = anchor_interaction.unsqueeze(1).expand_as(
                aux_interactions
            )
            rank_values = [self.ranks[index] for index in self.auxiliary_indices]
            rank_norm = interactions.new_tensor(rank_values) / float(
                max(self.ranks)
            )
            rank_feature = rank_norm.unsqueeze(0).expand_as(aux_interactions)
            gate_features = torch.stack(
                [
                    torch.tanh(aux_interactions),
                    torch.tanh(anchor_expanded),
                    torch.tanh(aux_interactions - anchor_expanded),
                    degree_c.unsqueeze(1).expand_as(aux_interactions),
                    degree_d.unsqueeze(1).expand_as(aux_interactions),
                    cold_c.unsqueeze(1).expand_as(aux_interactions),
                    cold_d.unsqueeze(1).expand_as(aux_interactions),
                    rank_feature,
                ],
                dim=-1,
            )
            gate_logits = self.aux_scale_gate(gate_features).squeeze(-1)
            gate_logits = gate_logits + self.aux_rank_prior.unsqueeze(0)
            aux_weights = torch.softmax(
                gate_logits / self.gate_temperature, dim=1
            )
            weighted_aux_interaction = torch.sum(
                aux_weights * aux_interactions, dim=1
            )
            weighted_aux_left = torch.sum(
                aux_weights.unsqueeze(-1) * aux_left_stack, dim=1
            )
            weighted_aux_right = torch.sum(
                aux_weights.unsqueeze(-1) * aux_right_stack, dim=1
            )
        else:
            aux_weights = interactions.new_zeros((len(pairs), 0))
            weighted_aux_interaction = anchor_interaction
            weighted_aux_left = anchor_left
            weighted_aux_right = anchor_right

        if len(self.ranks) > 1:
            uncertainty = torch.std(interactions, dim=1, unbiased=False)
        else:
            uncertainty = torch.zeros_like(anchor_interaction)
        raw_confidence = torch.exp(
            -uncertainty / self.uncertainty_temperature
        )
        confidence = self.min_low_rank_confidence + (
            1.0 - self.min_low_rank_confidence
        ) * raw_confidence
        difference = weighted_aux_interaction - anchor_interaction
        increment_features = torch.stack(
            [
                torch.tanh(anchor_interaction),
                torch.tanh(weighted_aux_interaction),
                torch.tanh(difference),
                torch.tanh(torch.abs(difference)),
                degree_c,
                degree_d,
                cold_c,
                cold_d,
                torch.tanh(uncertainty),
                confidence,
            ],
            dim=1,
        )
        raw_logit_increment = self.logit_increment_head(
            increment_features
        ).squeeze(1)
        factor_increment = (
            self.increment_max_abs
            * confidence
            * torch.tanh(raw_logit_increment)
        )
        raw_representation_mix = self.representation_increment_head(
            increment_features
        ).squeeze(1)
        representation_mix = (
            self.representation_increment_max_abs
            * confidence
            * torch.tanh(raw_representation_mix)
        )

        shared_bias = (
            self.global_bias
            + self.circ_bias[circ_index]
            + self.disease_bias[disease_index]
        )
        logits = shared_bias + anchor_interaction + factor_increment
        left = anchor_left + representation_mix.unsqueeze(1) * (
            weighted_aux_left - anchor_left
        )
        right = anchor_right + representation_mix.unsqueeze(1) * (
            weighted_aux_right - anchor_right
        )
        left = left + self.type_embedding.weight[0].unsqueeze(0)
        right = right + self.type_embedding.weight[1].unsqueeze(0)
        degree_reliability = torch.sqrt(
            degree_c.clamp_min(0.0) * degree_d.clamp_min(0.0)
        )
        self.last_pair_aux = {
            "scale_weights": aux_weights,
            "scale_logits": interactions,
            "uncertainty": uncertainty,
            "low_rank_confidence": confidence,
            "degree_reliability": degree_reliability,
            "factor_increment": factor_increment,
            "representation_mix": representation_mix,
            "anchor_interaction": anchor_interaction,
            "weighted_aux_interaction": weighted_aux_interaction,
        }
        return logits, left, right

    def auxiliary_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        pairs: torch.Tensor,
        positive_weight: float,
        zero_weight: float,
        loss_type: str,
        correntropy_sigma: float,
        pu_min_reliability: float,
    ) -> torch.Tensor:
        if logits.shape != labels.shape:
            raise ValueError("factor logits and labels must have equal shapes")
        mode = str(loss_type).lower()
        if mode == "bce":
            return weighted_binary_cross_entropy_with_logits(
                logits=logits,
                labels=labels,
                positive_weight=positive_weight,
                zero_weight=zero_weight,
            )
        if mode != "correntropy":
            raise ValueError("unsupported module-3 auxiliary loss: %s" % loss_type)
        sigma = float(correntropy_sigma)
        if sigma <= 0.0:
            raise ValueError("correntropy sigma must be positive")
        pairs = pairs.long()
        degree_reliability = torch.sqrt(
            self.circ_degree_confidence[pairs[:, 0]].clamp_min(0.0)
            * self.disease_degree_confidence[pairs[:, 1]].clamp_min(0.0)
        )
        zero_reliability = float(pu_min_reliability) + (
            1.0 - float(pu_min_reliability)
        ) * degree_reliability
        weights = torch.where(
            labels > 0.5,
            logits.new_full((), float(positive_weight)),
            float(zero_weight) * zero_reliability,
        )
        probability = torch.sigmoid(logits)
        error = labels - probability
        element = 1.0 - torch.exp(
            -(error * error) / (2.0 * sigma * sigma)
        )
        return torch.sum(element * weights) / weights.sum().clamp_min(1e-8)

    def regularization(self) -> torch.Tensor:
        values: List[torch.Tensor] = [
            self.circ_bias.pow(2).mean(),
            self.disease_bias.pow(2).mean(),
            self.type_embedding.weight.pow(2).mean(),
        ]
        if self.aux_rank_prior.numel() > 0:
            values.append(self.aux_rank_prior.pow(2).mean())
        for block in self.scales:
            values.extend(
                [
                    block.circ_factor.pow(2).mean(),
                    block.disease_factor.pow(2).mean(),
                    block.left_projection.weight.pow(2).mean(),
                    block.right_projection.weight.pow(2).mean(),
                ]
            )
        return torch.stack(values).mean()

    def mean_logit_scale(self) -> float:
        return float(
            np.mean(
                [
                    float(block.logit_scale.detach().item())
                    for block in self.scales
                ]
            )
        )


class BoundedResidualHead(nn.Module):
    """Candidate-specific bounded correction with zero initial output."""

    def __init__(
        self,
        rank: int,
        hidden: int,
        dropout: float,
        max_abs_delta: float,
        feature_mode: str,
    ):
        super().__init__()
        self.rank = int(rank)
        self.max_abs_delta = float(max_abs_delta)
        self.feature_mode = str(feature_mode)
        if self.feature_mode == "full":
            input_dim = self.rank * 4 + 2
        elif self.feature_mode == "a2_logit_only":
            input_dim = 1
        else:
            raise ValueError("unsupported residual feature mode")

        self.input_dim = int(input_dim)
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(
        self,
        a2_logit: torch.Tensor,
        factor_logit: Optional[torch.Tensor] = None,
        left: Optional[torch.Tensor] = None,
        right: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.feature_mode == "a2_logit_only":
            features = a2_logit.unsqueeze(1)
        else:
            if factor_logit is None or left is None or right is None:
                raise ValueError("full residual mode requires factor features")
            features = torch.cat(
                [
                    left,
                    right,
                    left * right,
                    torch.abs(left - right),
                    factor_logit.unsqueeze(1),
                    a2_logit.unsqueeze(1),
                ],
                dim=1,
            )
        raw = self.network(features).squeeze(1)
        return self.max_abs_delta * torch.tanh(raw)


# =============================================================================
# low_rank_calibration decoder and wrapper
# =============================================================================



class ReliabilityGatedSparseLongRangeExperts(nn.Module):
    """Reliability-gated sparse long-range experts for candidate edges.

    Only genuinely long-range hop states are exposed as experts.  A learnable
    null expert competes with the hop experts, top-k routing sparsifies the
    selected evidence, and a separate reliability gate determines how strongly
    the selected long-range evidence may alter the verified short-range score.

    The final increment head is exactly zero initialized.  Therefore enabling
    this module leaves the complete model output exactly equal to the baseline
    at initialization.  All graph operators use the currently visible training
    matrix only.
    """

    def __init__(
        self,
        dim: int,
        scales: Sequence[int],
        restart: float,
        route_dim: int,
        hidden: int,
        dropout: float,
        route_temperature: float,
        max_abs_delta: float,
        top_k: int,
        null_prior: float,
        reliability_hidden: int,
        reliability_init: float,
        use_null_expert: bool = True,
        use_reliability_gate: bool = True,
    ):
        super().__init__()
        parsed = sorted(set(int(value) for value in scales))
        if not parsed:
            raise ValueError("long-range expert scales cannot be empty")
        if any(value < 3 for value in parsed):
            raise ValueError(
                "long-range experts must use hops >= 3; short hops are already "
                "handled by the verified structural module"
            )
        if not 0.0 <= float(restart) <= 1.0:
            raise ValueError("diffusion restart must be in [0,1]")
        if int(route_dim) <= 0 or int(hidden) <= 0:
            raise ValueError("long-range dimensions must be positive")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("long-range dropout must be in [0,1)")
        if float(route_temperature) <= 0.0:
            raise ValueError("route temperature must be positive")
        if float(max_abs_delta) < 0.0:
            raise ValueError("long-range bound must be non-negative")
        if int(reliability_hidden) <= 0:
            raise ValueError("reliability hidden width must be positive")
        if not 0.0 < float(reliability_init) < 1.0:
            raise ValueError("reliability_init must be strictly between 0 and 1")

        self.dim = int(dim)
        self.scales = tuple(parsed)
        self.max_hop = int(max(parsed))
        self.restart = float(restart)
        self.route_dim = int(route_dim)
        self.hidden = int(hidden)
        self.route_temperature = float(route_temperature)
        self.max_abs_delta = float(max_abs_delta)
        self.use_null_expert = bool(use_null_expert)
        self.use_reliability_gate = bool(use_reliability_gate)
        self.null_prior = float(null_prior)
        self.reliability_init = float(reliability_init)

        self.expert_names = (
            (("null",) if self.use_null_expert else tuple())
            + tuple("hop%d" % hop for hop in self.scales)
        )
        self.n_experts = len(self.expert_names)
        if self.n_experts <= 0:
            raise ValueError("at least one long-range expert is required")
        self.top_k = int(top_k)
        if self.top_k <= 0 or self.top_k > self.n_experts:
            raise ValueError(
                "top_k must be in [1,%d], got %d"
                % (self.n_experts, self.top_k)
            )

        # Type-specific projections are shared over hop experts.  Sharing keeps
        # parameter growth modest and makes the experts differ only through the
        # propagated evidence rather than through separate arbitrary networks.
        self.circ_projection = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Linear(self.dim, self.route_dim),
            nn.GELU(),
        )
        self.disease_projection = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Linear(self.dim, self.route_dim),
            nn.GELU(),
        )
        pair_dim = self.route_dim * 4
        self.pair_encoder = nn.Sequential(
            nn.LayerNorm(pair_dim),
            nn.Linear(pair_dim, self.hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )

        # Router input: short-range anchor context, expert context, their
        # difference, degree/cold features, structural confidence, normalized
        # hop id, and a null-expert indicator.
        route_input_dim = self.hidden * 3 + 4 + 2 + 2
        self.route_network = nn.Sequential(
            nn.LayerNorm(route_input_dim),
            nn.Linear(route_input_dim, self.hidden),
            nn.GELU(),
            nn.Linear(self.hidden, 1),
        )
        self.hop_score_head = nn.Linear(self.hidden, 1)

        # Explicit learnable expert priors.  The null expert starts favoured so
        # that the new branch must earn the right to change a candidate score.
        prior = torch.zeros(self.n_experts, dtype=torch.float32)
        if self.use_null_expert:
            prior[0] = float(self.null_prior)
        self.expert_prior = nn.Parameter(prior)

        # Reliability is intentionally separate from expert selection.  The
        # router answers "which long-range evidence?"; this gate answers
        # "should that evidence be trusted for this edge?".
        reliability_input_dim = 10
        self.reliability_network = nn.Sequential(
            nn.LayerNorm(reliability_input_dim),
            nn.Linear(reliability_input_dim, int(reliability_hidden)),
            nn.GELU(),
            nn.Linear(int(reliability_hidden), 1),
        )
        nn.init.zeros_(self.reliability_network[-1].weight)
        initial_logit = math.log(
            self.reliability_init / (1.0 - self.reliability_init)
        )
        nn.init.constant_(self.reliability_network[-1].bias, initial_logit)

        # The bounded increment receives the selected evidence and its quality
        # diagnostics.  Its last layer is exactly zero initialized, preserving
        # the baseline output and random training trajectory at step zero.
        increment_input_dim = self.hidden + 13
        self.increment_network = nn.Sequential(
            nn.LayerNorm(increment_input_dim),
            nn.Linear(increment_input_dim, self.hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden, 1),
        )
        nn.init.zeros_(self.increment_network[-1].weight)
        nn.init.zeros_(self.increment_network[-1].bias)
        self.last_aux: Dict[str, torch.Tensor] = {}

    @staticmethod
    def _normalized_bipartite(
        A: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        A_nonnegative = A.clamp_min(0.0)
        circ_degree = A_nonnegative.sum(dim=1)
        disease_degree = A_nonnegative.sum(dim=0)
        circ_inv_sqrt = torch.where(
            circ_degree > 0,
            torch.rsqrt(circ_degree.clamp_min(1e-12)),
            torch.zeros_like(circ_degree),
        )
        disease_inv_sqrt = torch.where(
            disease_degree > 0,
            torch.rsqrt(disease_degree.clamp_min(1e-12)),
            torch.zeros_like(disease_degree),
        )
        normalized = (
            circ_inv_sqrt.unsqueeze(1)
            * A_nonnegative
            * disease_inv_sqrt.unsqueeze(0)
        )
        return normalized, circ_degree, disease_degree

    @staticmethod
    def _degree_features(
        circ_degree: torch.Tensor,
        disease_degree: torch.Tensor,
        circ_index: torch.Tensor,
        disease_index: torch.Tensor,
    ) -> torch.Tensor:
        circ_log = torch.log1p(circ_degree)
        disease_log = torch.log1p(disease_degree)
        circ_scale = torch.log1p(circ_degree.max()).clamp_min(1.0)
        disease_scale = torch.log1p(disease_degree.max()).clamp_min(1.0)
        circ_norm = circ_log[circ_index] / circ_scale
        disease_norm = disease_log[disease_index] / disease_scale
        circ_cold = (circ_degree[circ_index] <= 0).to(circ_norm.dtype)
        disease_cold = (disease_degree[disease_index] <= 0).to(disease_norm.dtype)
        return torch.stack(
            [circ_norm, disease_norm, circ_cold, disease_cold], dim=1
        )

    @staticmethod
    def _pair_features(
        circ: torch.Tensor,
        disease: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cat(
            [circ, disease, circ * disease, torch.abs(circ - disease)],
            dim=1,
        )

    def _diffusion_states(
        self,
        Hc: torch.Tensor,
        Hd: torch.Tensor,
        A_normalized: torch.Tensor,
    ) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        circ_states: Dict[int, torch.Tensor] = {}
        disease_states: Dict[int, torch.Tensor] = {}
        circ_current = Hc
        disease_current = Hd
        retain = float(self.restart)
        diffuse = 1.0 - retain
        wanted = set(self.scales)
        for hop in range(1, self.max_hop + 1):
            # Both directions use the previous state, preventing within-step
            # leakage and keeping the hop interpretation exact.
            circ_next = retain * Hc + diffuse * torch.matmul(
                A_normalized, disease_current
            )
            disease_next = retain * Hd + diffuse * torch.matmul(
                A_normalized.transpose(0, 1), circ_current
            )
            circ_current, disease_current = circ_next, disease_next
            if hop in wanted:
                circ_states[hop] = circ_current
                disease_states[hop] = disease_current
        return circ_states, disease_states

    def _sparse_topk_weights(
        self,
        logits: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        top_values, top_indices = torch.topk(
            logits, k=self.top_k, dim=1, largest=True, sorted=True
        )
        sparse_logits = logits.new_full(logits.shape, float("-inf"))
        sparse_logits.scatter_(1, top_indices, top_values)
        weights = torch.softmax(
            sparse_logits / float(self.route_temperature), dim=1
        )
        selected_mask = torch.zeros_like(logits, dtype=torch.bool)
        selected_mask.scatter_(1, top_indices, True)
        return weights, top_indices, selected_mask

    def forward(
        self,
        Hc: torch.Tensor,
        Hd: torch.Tensor,
        A: torch.Tensor,
        pairs: torch.Tensor,
        structural_anchor: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if Hc.dim() != 2 or Hd.dim() != 2:
            raise ValueError("long-range node features must be matrices")
        if Hc.size(1) != self.dim or Hd.size(1) != self.dim:
            raise ValueError("long-range feature dimension mismatch")
        if A.shape != (Hc.size(0), Hd.size(0)):
            raise ValueError("long-range association matrix shape mismatch")
        if pairs.dim() != 2 or pairs.size(1) != 2:
            raise ValueError("long-range pairs must have shape [batch,2]")
        if structural_anchor.dim() != 1 or structural_anchor.size(0) != pairs.size(0):
            raise ValueError("structural anchor must have shape [batch]")

        pairs = pairs.long()
        circ_index = pairs[:, 0]
        disease_index = pairs[:, 1]
        A_normalized, circ_degree, disease_degree = self._normalized_bipartite(A)
        circ_states, disease_states = self._diffusion_states(
            Hc=Hc, Hd=Hd, A_normalized=A_normalized
        )
        degree_features = self._degree_features(
            circ_degree, disease_degree, circ_index, disease_index
        )

        # The original node representations are used only as routing context;
        # they are not an additional correction expert.
        anchor_circ = self.circ_projection(Hc)[circ_index]
        anchor_disease = self.disease_projection(Hd)[disease_index]
        anchor_hidden = self.pair_encoder(
            self._pair_features(anchor_circ, anchor_disease)
        )
        structural_probability = torch.sigmoid(structural_anchor)
        structural_uncertainty = 1.0 - torch.abs(
            2.0 * structural_probability - 1.0
        )
        structural_context = torch.stack(
            [torch.tanh(structural_anchor), structural_uncertainty], dim=1
        )

        expert_hidden: List[torch.Tensor] = []
        expert_scores: List[torch.Tensor] = []
        route_logits: List[torch.Tensor] = []
        denom = float(max(1, self.max_hop))

        if self.use_null_expert:
            null_hidden = torch.zeros_like(anchor_hidden)
            null_score = torch.zeros_like(structural_anchor)
            null_meta = structural_anchor.new_zeros((pairs.size(0), 1))
            null_flag = structural_anchor.new_ones((pairs.size(0), 1))
            null_route_input = torch.cat(
                [
                    anchor_hidden,
                    null_hidden,
                    torch.abs(null_hidden - anchor_hidden),
                    degree_features,
                    structural_context,
                    null_meta,
                    null_flag,
                ],
                dim=1,
            )
            expert_hidden.append(null_hidden)
            expert_scores.append(null_score)
            route_logits.append(
                self.route_network(null_route_input).squeeze(1)
            )

        long_score_list: List[torch.Tensor] = []
        for hop in self.scales:
            circ = self.circ_projection(circ_states[hop])[circ_index]
            disease = self.disease_projection(disease_states[hop])[disease_index]
            hidden = self.pair_encoder(self._pair_features(circ, disease))
            score = self.hop_score_head(hidden).squeeze(1)
            hop_meta = hidden.new_full((hidden.size(0), 1), float(hop) / denom)
            null_flag = hidden.new_zeros((hidden.size(0), 1))
            route_input = torch.cat(
                [
                    anchor_hidden,
                    hidden,
                    torch.abs(hidden - anchor_hidden),
                    degree_features,
                    structural_context,
                    hop_meta,
                    null_flag,
                ],
                dim=1,
            )
            expert_hidden.append(hidden)
            expert_scores.append(score)
            long_score_list.append(score)
            route_logits.append(self.route_network(route_input).squeeze(1))

        hidden_stack = torch.stack(expert_hidden, dim=1)
        score_stack = torch.stack(expert_scores, dim=1)
        route_stack = torch.stack(route_logits, dim=1)
        route_stack = route_stack + self.expert_prior.unsqueeze(0)
        route_weights, top_indices, selected_mask = self._sparse_topk_weights(
            route_stack
        )

        weighted_hidden = torch.sum(
            hidden_stack * route_weights.unsqueeze(2), dim=1
        )
        weighted_score = torch.sum(score_stack * route_weights, dim=1)
        if self.use_null_expert:
            null_weight = route_weights[:, 0]
        else:
            null_weight = torch.zeros_like(structural_anchor)
        selected_long_mass = (1.0 - null_weight).clamp(0.0, 1.0)

        if self.top_k > 1:
            route_entropy = -torch.sum(
                route_weights
                * torch.log(route_weights.clamp_min(1e-12)),
                dim=1,
            ) / math.log(float(self.top_k))
        else:
            route_entropy = torch.zeros_like(structural_anchor)
        long_scores = torch.stack(long_score_list, dim=1)
        expert_disagreement = torch.std(
            long_scores, dim=1, unbiased=False
        )
        score_discrepancy = torch.abs(
            torch.tanh(weighted_score) - torch.tanh(structural_anchor)
        )
        route_max_weight = route_weights.max(dim=1).values

        reliability_features = torch.cat(
            [
                degree_features,
                structural_uncertainty.unsqueeze(1),
                route_entropy.unsqueeze(1),
                torch.tanh(expert_disagreement).unsqueeze(1),
                selected_long_mass.unsqueeze(1),
                route_max_weight.unsqueeze(1),
                score_discrepancy.unsqueeze(1),
            ],
            dim=1,
        )
        if self.use_reliability_gate:
            reliability_gate = torch.sigmoid(
                self.reliability_network(reliability_features).squeeze(1)
            )
        else:
            reliability_gate = torch.ones_like(structural_anchor)

        increment_input = torch.cat(
            [
                weighted_hidden,
                weighted_score.unsqueeze(1),
                route_entropy.unsqueeze(1),
                degree_features,
                torch.tanh(structural_anchor).unsqueeze(1),
                structural_uncertainty.unsqueeze(1),
                torch.tanh(expert_disagreement).unsqueeze(1),
                selected_long_mass.unsqueeze(1),
                route_max_weight.unsqueeze(1),
                score_discrepancy.unsqueeze(1),
                reliability_gate.unsqueeze(1),
            ],
            dim=1,
        )
        raw_increment = self.increment_network(increment_input).squeeze(1)
        correction = (
            self.max_abs_delta
            * selected_long_mass
            * reliability_gate
            * torch.tanh(raw_increment)
        )
        if not torch.isfinite(correction).all():
            raise FloatingPointError(
                "sparse long-range experts produced non-finite correction"
            )

        selected_frequency = selected_mask.to(route_weights.dtype).mean(dim=0)
        aux = {
            "route_weights": route_weights,
            "route_logits": route_stack,
            "topk_indices": top_indices,
            "selected_mask": selected_mask,
            "selected_frequency": selected_frequency,
            "route_entropy": route_entropy,
            "weighted_hop_score": weighted_score,
            "degree_features": degree_features,
            "circ_degree": circ_degree,
            "disease_degree": disease_degree,
            "null_weight": null_weight,
            "selected_long_mass": selected_long_mass,
            "reliability_gate": reliability_gate,
            "expert_disagreement": expert_disagreement,
            "structural_uncertainty": structural_uncertainty,
            "score_discrepancy": score_discrepancy,
            "correction": correction,
        }
        self.last_aux = aux
        return correction, aux

class RSLELRRCDecoder(a2.FixedDHRFA2Decoder):
    """Structural predictor followed by the unchanged candidate-level bounded residual."""

    def __init__(
        self,
        base_decoder: nn.Module,
        n_circ: int,
        n_dis: int,
        dim: int,
        dhrf_rank: int,
        fusion_hidden: int,
        dhrf_dropout: float,
        keep_relation_diagonal: bool,
        base_weight: float,
        circ_weight: float,
        disease_weight: float,
        use_factor_bank: bool,
        factor_rank: int,
        factor_ranks: Sequence[int],
        module3_mode: str,
        factor_gate_hidden: int,
        factor_gate_temperature: float,
        factor_uncertainty_temperature: float,
        factor_min_confidence: float,
        factor_anchor_rank: int,
        factor_increment_hidden: int,
        factor_increment_max_abs: float,
        factor_representation_increment_max_abs: float,
        factor_logit_scale_init: float,
        residual_hidden: int,
        residual_dropout: float,
        residual_max_abs: float,
        residual_feature_mode: str,
        factor_trainable: bool,
        diffusion_mode: str,
        diffusion_scales: Sequence[int],
        diffusion_restart: float,
        diffusion_route_dim: int,
        diffusion_hidden: int,
        diffusion_dropout: float,
        diffusion_route_temperature: float,
        diffusion_max_abs: float,
        diffusion_topk: int,
        diffusion_null_prior: float,
        diffusion_reliability_hidden: int,
        diffusion_reliability_init: float,
        diffusion_use_null_expert: bool,
        diffusion_use_reliability_gate: bool,
    ):
        super().__init__(
            base_decoder=base_decoder,
            n_circ=n_circ,
            n_dis=n_dis,
            dim=dim,
            rank=dhrf_rank,
            fusion_hidden=fusion_hidden,
            dropout=dhrf_dropout,
            keep_relation_diagonal=keep_relation_diagonal,
            base_weight=base_weight,
            circ_weight=circ_weight,
            disease_weight=disease_weight,
        )
        self.use_factor_bank = bool(use_factor_bank)
        self.factor_rank = int(factor_rank)
        self.factor_ranks = tuple(int(rank) for rank in factor_ranks)
        self.module3_mode = str(module3_mode)
        self.factor_trainable = bool(factor_trainable)
        self.residual_feature_mode = str(residual_feature_mode)
        self.initialization_diagnostics: Dict[str, Any] = {}

        if self.use_factor_bank:
            if self.module3_mode in ("single", "single_rpu"):
                self.factor_bank: Optional[nn.Module] = SingleScaleFactorBank(
                    n_circ=n_circ,
                    n_dis=n_dis,
                    rank=factor_rank,
                    logit_scale_init=factor_logit_scale_init,
                )
                self.factor_bank.module3_mode = self.module3_mode
                self.factor_bank.use_robust_aux = (
                    self.module3_mode == "single_rpu"
                )
            elif self.module3_mode in (
                "ms_mean",
                "ms_gate",
                "ms_gate_uq",
                "msr_direct",
            ):
                mode_flags = {
                    "ms_mean": (False, False, False),
                    "ms_gate": (True, False, False),
                    "ms_gate_uq": (True, True, False),
                    "msr_direct": (True, True, True),
                }
                use_gate, use_uq, use_robust = mode_flags[self.module3_mode]
                self.factor_bank = AblationMultiScaleFactorBank(
                    n_circ=n_circ,
                    n_dis=n_dis,
                    ranks=self.factor_ranks,
                    output_dim=factor_rank,
                    logit_scale_init=factor_logit_scale_init,
                    gate_hidden=factor_gate_hidden,
                    gate_temperature=factor_gate_temperature,
                    uncertainty_temperature=factor_uncertainty_temperature,
                    min_low_rank_confidence=factor_min_confidence,
                    module3_mode=self.module3_mode,
                    use_gate=use_gate,
                    use_uncertainty=use_uq,
                    use_robust_aux=use_robust,
                )
            elif self.module3_mode in ("anchor_bce", "anchored_msr"):
                self.factor_bank = AnchoredMultiScaleFactorBank(
                    n_circ=n_circ,
                    n_dis=n_dis,
                    ranks=self.factor_ranks,
                    anchor_rank=factor_anchor_rank,
                    output_dim=factor_rank,
                    logit_scale_init=factor_logit_scale_init,
                    gate_hidden=factor_gate_hidden,
                    gate_temperature=factor_gate_temperature,
                    uncertainty_temperature=factor_uncertainty_temperature,
                    min_low_rank_confidence=factor_min_confidence,
                    increment_hidden=factor_increment_hidden,
                    increment_max_abs=factor_increment_max_abs,
                    representation_increment_max_abs=(
                        factor_representation_increment_max_abs
                    ),
                    module3_mode=self.module3_mode,
                    use_robust_aux=(self.module3_mode == "anchored_msr"),
                )
            else:
                raise ValueError(
                    "unsupported module3_mode: %s" % self.module3_mode
                )
        else:
            self.factor_bank = None

        self.residual_head = BoundedResidualHead(
            rank=factor_rank,
            hidden=residual_hidden,
            dropout=residual_dropout,
            max_abs_delta=residual_max_abs,
            feature_mode=residual_feature_mode,
        )
        self.diffusion_mode = str(diffusion_mode)
        if self.diffusion_mode == "none":
            self.diffusion_pyramid: Optional[ReliabilityGatedSparseLongRangeExperts] = None
        elif self.diffusion_mode == "rsle":
            # Preserve the exact random-number stream of every pre-existing
            # module.  The inactive long-range parameters are initialized from a temporary RNG
            # branch and the global CPU/CUDA states are restored immediately,
            # so paired baseline/long-range runs use identical dropout masks and all
            # other stochastic operations outside the new component.
            cpu_rng_state = torch.get_rng_state()
            cuda_rng_states = (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            )
            self.diffusion_pyramid = ReliabilityGatedSparseLongRangeExperts(
                dim=dim,
                scales=diffusion_scales,
                restart=diffusion_restart,
                route_dim=diffusion_route_dim,
                hidden=diffusion_hidden,
                dropout=diffusion_dropout,
                route_temperature=diffusion_route_temperature,
                max_abs_delta=diffusion_max_abs,
                top_k=diffusion_topk,
                null_prior=diffusion_null_prior,
                reliability_hidden=diffusion_reliability_hidden,
                reliability_init=diffusion_reliability_init,
                use_null_expert=diffusion_use_null_expert,
                use_reliability_gate=diffusion_use_reliability_gate,
            )
            torch.set_rng_state(cpu_rng_state)
            if cuda_rng_states is not None:
                torch.cuda.set_rng_state_all(cuda_rng_states)
        else:
            raise ValueError("unsupported diffusion mode: %s" % self.diffusion_mode)
        self.last_aux_tensors: Dict[str, torch.Tensor] = {}

    @property
    def configuration(self) -> Dict[str, Any]:
        config = dict(super().configuration)
        config.update(
            {
                "model": "NTGL-CDA-internal",
                "module3_mode": str(self.module3_mode),
                "factor_ranks": list(self.factor_ranks),
                "factor_bank": bool(self.use_factor_bank),
                "factor_rank": int(self.factor_rank),
                "factor_trainable": bool(self.factor_trainable),
                "factor_initialization": dict(
                    self.initialization_diagnostics
                ),
                "residual_feature_mode": str(self.residual_feature_mode),
                "residual_input_dim": int(self.residual_head.input_dim),
                "residual_max_abs": float(
                    self.residual_head.max_abs_delta
                ),
                "node_factor_interaction": False,
                "factor_hidden_blocks": 0,
                "clean_a2_exact_at_initialization": True,
                "diffusion_mode": str(self.diffusion_mode),
                "diffusion_scales": (
                    list(self.diffusion_pyramid.scales)
                    if self.diffusion_pyramid is not None else []
                ),
                "diffusion_restart": (
                    float(self.diffusion_pyramid.restart)
                    if self.diffusion_pyramid is not None else 0.0
                ),
                "diffusion_max_abs": (
                    float(self.diffusion_pyramid.max_abs_delta)
                    if self.diffusion_pyramid is not None else 0.0
                ),
                "diffusion_topk": (
                    int(self.diffusion_pyramid.top_k)
                    if self.diffusion_pyramid is not None else 0
                ),
                "diffusion_experts": (
                    list(self.diffusion_pyramid.expert_names)
                    if self.diffusion_pyramid is not None else []
                ),
                "diffusion_null_prior": (
                    float(self.diffusion_pyramid.null_prior)
                    if self.diffusion_pyramid is not None else 0.0
                ),
                "diffusion_reliability_init": (
                    float(self.diffusion_pyramid.reliability_init)
                    if self.diffusion_pyramid is not None else 0.0
                ),
                "diffusion_use_null_expert": (
                    bool(self.diffusion_pyramid.use_null_expert)
                    if self.diffusion_pyramid is not None else False
                ),
                "diffusion_use_reliability_gate": (
                    bool(self.diffusion_pyramid.use_reliability_gate)
                    if self.diffusion_pyramid is not None else False
                ),
                "diffusion_zero_initialized": True,
            }
        )
        return config

    def factor_parameters(self) -> List[nn.Parameter]:
        if self.factor_bank is None:
            return []
        return [
            parameter
            for parameter in self.factor_bank.parameters()
            if parameter.requires_grad
        ]

    def residual_parameters(self) -> List[nn.Parameter]:
        return [
            parameter
            for parameter in self.residual_head.parameters()
            if parameter.requires_grad
        ]

    def diffusion_parameters(self) -> List[nn.Parameter]:
        if self.diffusion_pyramid is None:
            return []
        return [
            parameter
            for parameter in self.diffusion_pyramid.parameters()
            if parameter.requires_grad
        ]

    def dhrf_only_parameters(self) -> List[nn.Parameter]:
        reserved = {
            id(parameter)
            for parameter in (
                self.factor_parameters()
                + self.residual_parameters()
                + self.diffusion_parameters()
            )
        }
        base_ids = {id(parameter) for parameter in self.base_decoder.parameters()}
        return [
            parameter
            for parameter in self.parameters()
            if parameter.requires_grad
            and id(parameter) not in reserved
            and id(parameter) not in base_ids
        ]

    def refinement_parameters(self) -> List[nn.Parameter]:
        return (
            self.dhrf_only_parameters()
            + self.diffusion_parameters()
            + self.factor_parameters()
            + self.residual_parameters()
        )

    @torch.no_grad()
    def initialize_factorization(
        self,
        A_train: np.ndarray,
        method: str,
        factor_scale: float,
        smoothing: float,
        random_std: float,
        init_seed: int,
    ) -> Dict[str, Any]:
        if self.factor_bank is None:
            diagnostics: Dict[str, Any] = {
                "enabled": False,
                "positive_count": int(np.asarray(A_train).sum()),
                "density": float(np.asarray(A_train).mean()),
            }
        else:
            diagnostics = self.factor_bank.initialize_from_matrix(
                A_train=A_train,
                method=method,
                factor_scale=factor_scale,
                smoothing=smoothing,
                random_std=random_std,
                init_seed=init_seed,
            )
            diagnostics["trainable"] = bool(self.factor_trainable)
        self.initialization_diagnostics = dict(diagnostics)
        return diagnostics

    def forward(self, *inputs: Any, **kwargs: Any) -> torch.Tensor:
        # Obtain the verified short-range structural score exactly as before.
        structural_anchor = a2.FixedDHRFA2Decoder.forward(
            self, *inputs, **kwargs
        )
        mapping = self._input_mapping
        if mapping is None:
            raise RuntimeError("structural predictor did not establish its input mapping")
        pairs = a2.read_mapped_tensor(mapping, "pairs", inputs, kwargs).long()

        if self.diffusion_pyramid is not None:
            Hc = a2.read_mapped_tensor(mapping, "Hc", inputs, kwargs)
            Hd = a2.read_mapped_tensor(mapping, "Hd", inputs, kwargs)
            A_visible = a2.read_mapped_tensor(mapping, "A", inputs, kwargs)
            diffusion_correction, diffusion_aux = self.diffusion_pyramid(
                Hc=Hc,
                Hd=Hd,
                A=A_visible,
                pairs=pairs,
                structural_anchor=structural_anchor,
            )
        else:
            diffusion_correction = torch.zeros_like(structural_anchor)
            diffusion_aux = {
                "route_weights": structural_anchor.new_zeros(
                    (structural_anchor.numel(), 0)
                ),
                "route_entropy": torch.zeros_like(structural_anchor),
                "weighted_hop_score": torch.zeros_like(structural_anchor),
                "degree_features": structural_anchor.new_zeros(
                    (structural_anchor.numel(), 4)
                ),
                "selected_frequency": structural_anchor.new_zeros((0,)),
                "null_weight": torch.zeros_like(structural_anchor),
                "selected_long_mass": torch.zeros_like(structural_anchor),
                "reliability_gate": torch.zeros_like(structural_anchor),
                "expert_disagreement": torch.zeros_like(structural_anchor),
                "structural_uncertainty": torch.zeros_like(structural_anchor),
                "score_discrepancy": torch.zeros_like(structural_anchor),
                "correction": diffusion_correction,
            }
        structural_logit = structural_anchor + diffusion_correction

        if self.factor_bank is not None:
            factor_logit, left, right = self.factor_bank.pair_outputs(pairs)
            factor_regularization = self.factor_bank.regularization()
        else:
            factor_logit = torch.zeros_like(structural_logit)
            left = None
            right = None
            factor_regularization = structural_logit.new_zeros(())

        # The verified module-4 implementation is unchanged; only its structural
        # input now contains the bounded long-range increment.
        correction = self.residual_head(
            a2_logit=structural_logit,
            factor_logit=factor_logit if self.factor_bank is not None else None,
            left=left,
            right=right,
        )
        logits = structural_logit + correction
        if not torch.isfinite(logits).all():
            raise FloatingPointError("NTGL-CDA produced non-finite logits")

        self.last_aux_tensors = {
            "a2_core_logits": structural_anchor,
            "structural_anchor_logits": structural_anchor,
            "diffusion_correction": diffusion_correction,
            "diffusion_null_weight": diffusion_aux["null_weight"],
            "diffusion_long_mass": diffusion_aux["selected_long_mass"],
            "diffusion_reliability_gate": diffusion_aux["reliability_gate"],
            "diffusion_expert_disagreement": diffusion_aux["expert_disagreement"],
            "structural_logits": structural_logit,
            "factor_logits": factor_logit,
            "factor_regularization": factor_regularization,
            "correction": correction,
            "final_logits": logits,
        }

        with torch.no_grad():
            diagnostics = dict(self.last_diagnostics)
            factor_scale = 0.0
            if self.factor_bank is not None:
                factor_scale = float(self.factor_bank.mean_logit_scale())
            route_weights = diffusion_aux["route_weights"]
            diagnostics.update(
                {
                    "configuration": self.configuration,
                    "long_range_diffusion": {
                        "mode": str(self.diffusion_mode),
                        "structural_anchor_mean": float(
                            structural_anchor.mean().item()
                        ),
                        "structural_anchor_std": float(
                            structural_anchor.std(unbiased=False).item()
                        ),
                        "diffusion_correction_mean": float(
                            diffusion_correction.mean().item()
                        ),
                        "diffusion_correction_rms": tensor_rms(
                            diffusion_correction
                        ),
                        "diffusion_correction_max_abs": float(
                            diffusion_correction.abs().max().item()
                        ) if diffusion_correction.numel() else 0.0,
                        "expert_names": (
                            list(self.diffusion_pyramid.expert_names)
                            if self.diffusion_pyramid is not None else []
                        ),
                        "route_weight_mean": (
                            route_weights.mean(dim=0).detach().cpu().tolist()
                            if route_weights.numel() else []
                        ),
                        "selected_frequency": (
                            diffusion_aux["selected_frequency"].detach().cpu().tolist()
                            if diffusion_aux["selected_frequency"].numel() else []
                        ),
                        "route_entropy_mean": float(
                            diffusion_aux["route_entropy"].mean().item()
                        ),
                        "weighted_hop_score_mean": float(
                            diffusion_aux["weighted_hop_score"].mean().item()
                        ),
                        "null_weight_mean": float(
                            diffusion_aux["null_weight"].mean().item()
                        ),
                        "selected_long_mass_mean": float(
                            diffusion_aux["selected_long_mass"].mean().item()
                        ),
                        "reliability_gate_mean": float(
                            diffusion_aux["reliability_gate"].mean().item()
                        ),
                        "reliability_gate_std": float(
                            diffusion_aux["reliability_gate"].std(unbiased=False).item()
                        ),
                        "expert_disagreement_mean": float(
                            diffusion_aux["expert_disagreement"].mean().item()
                        ),
                        "structural_uncertainty_mean": float(
                            diffusion_aux["structural_uncertainty"].mean().item()
                        ),
                        "score_discrepancy_mean": float(
                            diffusion_aux["score_discrepancy"].mean().item()
                        ),
                    },
                    "low_rank_residual": {
                        "a2_logit_mean": float(structural_logit.mean().item()),
                        "a2_logit_std": float(
                            structural_logit.std(unbiased=False).item()
                        ),
                        "factor_logit_mean": float(factor_logit.mean().item()),
                        "factor_logit_std": float(
                            factor_logit.std(unbiased=False).item()
                        ),
                        "factor_scale": factor_scale,
                        "factor_regularization": float(
                            factor_regularization.item()
                        ),
                        "module3_mode": str(self.module3_mode),
                        "scale_weight_mean": (
                            self.factor_bank.last_pair_aux["scale_weights"]
                            .mean(dim=0).detach().cpu().tolist()
                            if self.factor_bank is not None
                            and self.factor_bank.last_pair_aux else []
                        ),
                        "low_rank_uncertainty_mean": (
                            float(self.factor_bank.last_pair_aux["uncertainty"].mean().item())
                            if self.factor_bank is not None
                            and self.factor_bank.last_pair_aux else 0.0
                        ),
                        "low_rank_confidence_mean": (
                            float(self.factor_bank.last_pair_aux["low_rank_confidence"].mean().item())
                            if self.factor_bank is not None
                            and self.factor_bank.last_pair_aux else 1.0
                        ),
                        "factor_increment_mean": (
                            float(self.factor_bank.last_pair_aux.get(
                                "factor_increment", factor_logit.new_zeros(())
                            ).mean().item())
                            if self.factor_bank is not None
                            and self.factor_bank.last_pair_aux else 0.0
                        ),
                        "factor_increment_rms": (
                            tensor_rms(self.factor_bank.last_pair_aux.get(
                                "factor_increment", factor_logit.new_zeros(())
                            ))
                            if self.factor_bank is not None
                            and self.factor_bank.last_pair_aux else 0.0
                        ),
                        "representation_mix_mean": (
                            float(self.factor_bank.last_pair_aux.get(
                                "representation_mix", factor_logit.new_zeros(())
                            ).mean().item())
                            if self.factor_bank is not None
                            and self.factor_bank.last_pair_aux else 0.0
                        ),
                        "correction_mean": float(correction.mean().item()),
                        "correction_rms": tensor_rms(correction),
                        "correction_max_abs": float(
                            correction.abs().max().item()
                        ) if correction.numel() else 0.0,
                    },
                    "final_logit_mean": float(logits.mean().item()),
                    "final_logit_std": float(
                        logits.std(unbiased=False).item()
                    ),
                }
            )
            self.last_diagnostics = diagnostics
        return logits


class MotherWithRSLELRRC(nn.Module):
    """Model wrapper with the upgraded module 3 and unchanged surrounding modules."""

    def __init__(
        self,
        args: argparse.Namespace,
        n_circ: int,
        n_dis: int,
        device: torch.device,
    ):
        super().__init__()
        base_model = mother.build_v1_model(args, n_circ, n_dis, device)
        decoder_path, old_decoder = a2.find_decoder_module(
            base_model, requested_path=str(args.decoder_path)
        )
        self.decoder_path = decoder_path
        self.old_decoder_class = old_decoder.__class__.__name__
        self.old_decoder_parameters = a2.count_parameters(old_decoder)

        new_decoder = RSLELRRCDecoder(
            base_decoder=old_decoder,
            n_circ=n_circ,
            n_dis=n_dis,
            dim=int(args.dim),
            dhrf_rank=int(args.dhrf_rank),
            fusion_hidden=int(args.dhrf_fusion_hidden),
            dhrf_dropout=float(args.dhrf_dropout),
            keep_relation_diagonal=bool(args.dhrf_keep_relation_diagonal),
            base_weight=float(args.dhrf_base_weight),
            circ_weight=float(args.dhrf_circ_weight),
            disease_weight=float(args.dhrf_disease_weight),
            use_factor_bank=bool(args.use_factor_bank),
            factor_rank=int(args.factor_rank),
            factor_ranks=parse_int_list(args.factor_ranks),
            module3_mode=str(args.module3_mode),
            factor_gate_hidden=int(args.factor_gate_hidden),
            factor_gate_temperature=float(args.factor_gate_temperature),
            factor_uncertainty_temperature=float(args.factor_uncertainty_temperature),
            factor_min_confidence=float(args.factor_min_confidence),
            factor_anchor_rank=int(args.factor_anchor_rank),
            factor_increment_hidden=int(args.factor_increment_hidden),
            factor_increment_max_abs=float(args.factor_increment_max_abs),
            factor_representation_increment_max_abs=float(
                args.factor_representation_increment_max_abs
            ),
            factor_logit_scale_init=float(args.factor_logit_scale_init),
            residual_hidden=int(args.residual_hidden),
            residual_dropout=float(args.residual_dropout),
            residual_max_abs=float(args.residual_max_abs),
            residual_feature_mode=str(args.residual_feature_mode),
            factor_trainable=bool(args.factor_trainable),
            diffusion_mode=str(args.diffusion_mode),
            diffusion_scales=parse_int_list(args.diffusion_scales),
            diffusion_restart=float(args.diffusion_restart),
            diffusion_route_dim=int(args.diffusion_route_dim),
            diffusion_hidden=int(args.diffusion_hidden),
            diffusion_dropout=float(args.diffusion_dropout),
            diffusion_route_temperature=float(args.diffusion_route_temperature),
            diffusion_max_abs=float(args.diffusion_max_abs),
            diffusion_topk=int(args.diffusion_topk),
            diffusion_null_prior=float(args.diffusion_null_prior),
            diffusion_reliability_hidden=int(args.diffusion_reliability_hidden),
            diffusion_reliability_init=float(args.diffusion_reliability_init),
            diffusion_use_null_expert=not bool(args.disable_diffusion_null_expert),
            diffusion_use_reliability_gate=not bool(args.disable_diffusion_reliability_gate),
        ).to(device)
        a2.replace_submodule(base_model, decoder_path, new_decoder)

        occurrences = sum(
            1 for module in base_model.modules() if module is old_decoder
        )
        if occurrences != 1:
            raise RuntimeError(
                "base decoder must remain registered exactly once; found %d"
                % occurrences
            )
        self.mother_model = base_model
        self.__dict__["_lrrc_decoder_ref"] = new_decoder

        if new_decoder.factor_bank is not None and not args.factor_trainable:
            for parameter in new_decoder.factor_bank.parameters():
                parameter.requires_grad_(False)

    @property
    def lrrc_decoder(self) -> RSLELRRCDecoder:
        return self.__dict__["_lrrc_decoder_ref"]

    @property
    def dhrf(self) -> RSLELRRCDecoder:
        return self.lrrc_decoder

    def initialize_factorization(
        self,
        A_train: np.ndarray,
        args: argparse.Namespace,
        init_seed: int,
    ) -> Dict[str, Any]:
        return self.lrrc_decoder.initialize_factorization(
            A_train=A_train,
            method=str(args.factor_initialization),
            factor_scale=float(args.factor_svd_scale),
            smoothing=float(args.factor_bias_smoothing),
            random_std=float(args.factor_random_std),
            init_seed=int(init_seed),
        )

    def forward(self, A: torch.Tensor, pairs: torch.Tensor) -> Any:
        return self.mother_model(A, pairs)


# =============================================================================
# Optimizer construction
# =============================================================================


def split_model_parameters(
    model: MotherWithRSLELRRC,
) -> Dict[str, List[nn.Parameter]]:
    decoder = model.lrrc_decoder
    factor = decoder.factor_parameters()
    residual = decoder.residual_parameters()
    diffusion = decoder.diffusion_parameters()
    dhrf = decoder.dhrf_only_parameters()

    named = {
        "factor": factor,
        "residual": residual,
        "diffusion": diffusion,
        "dhrf": dhrf,
    }
    seen: Dict[int, str] = {}
    for name, parameters in named.items():
        for parameter in parameters:
            pid = id(parameter)
            if pid in seen:
                raise RuntimeError(
                    "low_rank_calibration optimizer overlap between %s and %s"
                    % (seen[pid], name)
                )
            seen[pid] = name
    reserved = set(seen)
    mother_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in reserved
    ]
    groups = {
        "mother": mother_parameters,
        "dhrf": dhrf,
        "diffusion": diffusion,
        "factor": factor,
        "residual": residual,
    }

    all_ids = set()
    for name, parameters in groups.items():
        ids = {id(parameter) for parameter in parameters}
        if all_ids & ids:
            raise RuntimeError("parameter overlap at group %s" % name)
        all_ids |= ids
    expected = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    if all_ids != expected:
        raise RuntimeError(
            "optimizer groups do not exactly cover trainable parameters; "
            "missing=%d extra=%d"
            % (len(expected - all_ids), len(all_ids - expected))
        )
    return groups


def build_model_and_optimizer(
    args: argparse.Namespace,
    n_circ: int,
    n_dis: int,
    device: torch.device,
    A_init: Optional[np.ndarray] = None,
    init_seed: int = 0,
) -> Tuple[nn.Module, torch.optim.Optimizer]:
    if str(args.variant) == "a2":
        return a2.build_model_and_optimizer(
            args=args,
            n_circ=n_circ,
            n_dis=n_dis,
            device=device,
        )
    if A_init is None:
        raise ValueError("low_rank_calibration model construction requires A_init")

    model = MotherWithRSLELRRC(args, n_circ, n_dis, device).to(device)
    initialization = model.initialize_factorization(
        A_train=A_init,
        args=args,
        init_seed=init_seed,
    )
    groups = split_model_parameters(model)
    lr_map = {
        "mother": float(args.lr),
        "dhrf": float(args.dhrf_lr),
        "diffusion": float(args.diffusion_lr),
        "factor": float(args.factor_lr),
        "residual": float(args.residual_lr),
    }
    optimizer_groups: List[Dict[str, Any]] = []
    for name in ("mother", "dhrf", "diffusion", "factor", "residual"):
        if groups[name]:
            optimizer_groups.append(
                {
                    "params": groups[name],
                    "lr": lr_map[name],
                    "weight_decay": (
                        float(args.factor_weight_decay)
                        if name == "factor"
                        else float(args.weight_decay)
                    ),
                    "group_name": name,
                }
            )
    if not optimizer_groups:
        raise RuntimeError("no trainable parameter groups")
    optimizer = torch.optim.AdamW(optimizer_groups)

    counts = {
        name: int(sum(parameter.numel() for parameter in parameters))
        for name, parameters in groups.items()
    }
    trainable_total = int(
        sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    )
    all_total = a2.count_parameters(model)
    print(
        "NTGL-CDA NTI decoder | path:%s | base:%s (%d params)"
        % (
            model.decoder_path,
            model.old_decoder_class,
            model.old_decoder_parameters,
        )
    )
    active_tensor_params = counts["mother"]
    active_lowrank_params = counts["factor"]
    print(
        "Model parameters | RRIM_ACBA_NTI:%d | GLM:%d "
        "| trainable:%d | registered:%d"
        % (
            active_tensor_params,
            active_lowrank_params,
            trainable_total,
            all_total,
        )
    )
    print("Factor initialization |", initialization)
    print(
        "Optimizer groups | "
        + " | ".join(
            "%s_lr=%.3e" % (
                str(group.get("group_name")),
                float(group["lr"]),
            )
            for group in optimizer.param_groups
        )
    )
    return model, optimizer


# =============================================================================
# Training objective
# =============================================================================


def train_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    A_base: np.ndarray,
    train_pos: np.ndarray,
    train_zero: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
    rng: np.random.RandomState,
) -> Dict[str, float]:
    if str(args.variant) == "a2":
        return dict(
            protocol.train_epoch(
                model=model,
                optimizer=optimizer,
                A_base=A_base,
                train_pos=train_pos,
                train_zero=train_zero,
                args=args,
                device=device,
                rng=rng,
            )
        )

    model.train()
    A_epoch, mask_pos = protocol.build_masked_epoch_matrix(
        A_base=A_base,
        train_pos=train_pos,
        args=args,
        rng=rng,
    )
    n_neg = int(max(1, round(len(train_pos) * float(args.neg_ratio))))
    neg_pairs = protocol.sample_coords(
        train_zero, n_neg, rng, replace=False
    )
    train_pairs = np.concatenate([train_pos, neg_pairs], axis=0).astype(np.int64)
    labels = np.concatenate(
        [
            np.ones(len(train_pos), dtype=np.float32),
            np.zeros(len(neg_pairs), dtype=np.float32),
        ],
        axis=0,
    )

    A_t = torch.tensor(A_epoch, dtype=torch.float32, device=device)
    pairs_t = torch.tensor(train_pairs, dtype=torch.long, device=device)
    labels_t = torch.tensor(labels, dtype=torch.float32, device=device)
    logits, mother_aux = mother.forward_logits(model, A_t, pairs_t)
    final_bce = F.binary_cross_entropy_with_logits(logits, labels_t)

    if float(args.lambda_graph) > 0:
        graph_loss = mother.compute_v1_graph_loss(mother_aux, device)
    else:
        graph_loss = logits.new_zeros(())

    decoder = model.lrrc_decoder
    aux = decoder.last_aux_tensors
    factor_logits = aux.get("factor_logits")
    factor_regularization = aux.get("factor_regularization")
    correction = aux.get("correction")
    diffusion_correction = aux.get("diffusion_correction")
    if (factor_logits is None or factor_regularization is None
            or correction is None or diffusion_correction is None):
        raise RuntimeError("low_rank_calibration decoder did not expose all auxiliary tensors")

    if decoder.factor_bank is not None:
        mc_loss = decoder.factor_bank.auxiliary_loss(
            logits=factor_logits,
            labels=labels_t,
            pairs=pairs_t,
            positive_weight=float(args.factor_positive_confidence),
            zero_weight=float(args.factor_zero_confidence),
            loss_type=(
                str(args.factor_robust_loss)
                if bool(getattr(decoder.factor_bank, "use_robust_aux", False))
                else "bce"
            ),
            correntropy_sigma=float(args.factor_correntropy_sigma),
            pu_min_reliability=float(args.factor_pu_min_reliability),
        )
        factor_reg_raw = factor_regularization
    else:
        mc_loss = logits.new_zeros(())
        factor_reg_raw = logits.new_zeros(())

    factor_reg_loss = (
        factor_reg_raw
        if decoder.factor_bank is not None and bool(args.factor_trainable)
        else logits.new_zeros(())
    )
    loss = final_bce
    loss = loss + float(args.lambda_graph) * graph_loss
    loss = loss + float(args.lambda_mc_effective) * mc_loss
    loss = loss + float(args.lambda_factor_reg) * factor_reg_loss

    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite NTGL-CDA training loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if float(args.grad_clip) > 0:
        grad_norm_value = a2.safe_float(
            nn.utils.clip_grad_norm_(
                model.parameters(), float(args.grad_clip)
            )
        )
    else:
        grad_norm_value = float("nan")
    optimizer.step()

    factor_scale = 0.0
    if decoder.factor_bank is not None:
        factor_scale = float(decoder.factor_bank.mean_logit_scale())
    return {
        "loss": a2.safe_float(loss),
        "bce": a2.safe_float(final_bce),
        "graph": a2.safe_float(graph_loss),
        "mc_loss": a2.safe_float(mc_loss),
        "factor_reg": a2.safe_float(factor_reg_raw),
        "diffusion_correction_mean": float(
            diffusion_correction.detach().mean().item()
        ),
        "diffusion_correction_rms": tensor_rms(diffusion_correction),
        "diffusion_correction_max_abs": float(
            diffusion_correction.detach().abs().max().item()
        ) if diffusion_correction.numel() else 0.0,
        "diffusion_null_weight": float(
            aux["diffusion_null_weight"].detach().mean().item()
        ) if aux["diffusion_null_weight"].numel() else 0.0,
        "diffusion_long_mass": float(
            aux["diffusion_long_mass"].detach().mean().item()
        ) if aux["diffusion_long_mass"].numel() else 0.0,
        "diffusion_reliability_gate": float(
            aux["diffusion_reliability_gate"].detach().mean().item()
        ) if aux["diffusion_reliability_gate"].numel() else 0.0,
        "diffusion_expert_disagreement": float(
            aux["diffusion_expert_disagreement"].detach().mean().item()
        ) if aux["diffusion_expert_disagreement"].numel() else 0.0,
        "correction_mean": float(correction.detach().mean().item()),
        "correction_rms": tensor_rms(correction),
        "correction_max_abs": float(correction.detach().abs().max().item())
        if correction.numel()
        else 0.0,
        "factor_logit_mean": float(factor_logits.detach().mean().item()),
        "factor_logit_std": float(
            factor_logits.detach().std(unbiased=False).item()
        ),
        "factor_scale": factor_scale,
        "low_rank_uncertainty": (
            float(decoder.factor_bank.last_pair_aux["uncertainty"].detach().mean().item())
            if decoder.factor_bank is not None and decoder.factor_bank.last_pair_aux else 0.0
        ),
        "low_rank_confidence": (
            float(decoder.factor_bank.last_pair_aux["low_rank_confidence"].detach().mean().item())
            if decoder.factor_bank is not None and decoder.factor_bank.last_pair_aux else 1.0
        ),
        "degree_reliability": (
            float(decoder.factor_bank.last_pair_aux["degree_reliability"].detach().mean().item())
            if decoder.factor_bank is not None and decoder.factor_bank.last_pair_aux else 1.0
        ),
        "factor_increment_rms": (
            tensor_rms(decoder.factor_bank.last_pair_aux.get(
                "factor_increment", factor_logits.new_zeros(())
            ))
            if decoder.factor_bank is not None and decoder.factor_bank.last_pair_aux else 0.0
        ),
        "representation_mix_rms": (
            tensor_rms(decoder.factor_bank.last_pair_aux.get(
                "representation_mix", factor_logits.new_zeros(())
            ))
            if decoder.factor_bank is not None and decoder.factor_bank.last_pair_aux else 0.0
        ),
        "negative_count": float(len(neg_pairs)),
        "masked_positive_count": float(len(mask_pos)),
        "cold_circ": float(np.sum(A_epoch.sum(axis=1) == 0)),
        "cold_disease": float(np.sum(A_epoch.sum(axis=0) == 0)),
        "grad_norm": float(grad_norm_value),
    }


# =============================================================================
# Nested model selection and fresh outer refit
# =============================================================================


def validation_is_better_for_metric(
    auc: float,
    aupr: float,
    best_auc: float,
    best_aupr: float,
    min_delta_auc: float,
    min_delta_aupr: float,
    selection_metric: str,
) -> bool:
    """Deterministic checkpoint comparison with an explicit primary metric.

    For the tuning protocol used in this project, AUPR is primary and AUROC is
    only a tie-breaker. The legacy AUROC-primary behavior remains available for
    exact reproduction of previous runs.
    """
    metric = str(selection_metric).lower()
    if metric == "aupr":
        if aupr > best_aupr + float(min_delta_aupr):
            return True
        if abs(aupr - best_aupr) <= float(min_delta_aupr):
            return auc > best_auc + float(min_delta_auc)
        return False
    if metric == "auc":
        if auc > best_auc + float(min_delta_auc):
            return True
        if abs(auc - best_auc) <= float(min_delta_auc):
            return aupr > best_aupr + float(min_delta_aupr)
        return False
    raise ValueError("selection_metric must be 'aupr' or 'auc'")


def select_best_epoch(
    fold_id: int,
    A_inner_train: np.ndarray,
    inner_train_pos: np.ndarray,
    inner_val_pos: np.ndarray,
    original_zero: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
    out_dir: Path,
) -> Dict[str, Any]:
    if str(args.variant) == "a2":
        return a2.select_best_epoch(
            fold_id=fold_id,
            A_inner_train=A_inner_train,
            inner_train_pos=inner_train_pos,
            inner_val_pos=inner_val_pos,
            original_zero=original_zero,
            args=args,
            device=device,
            out_dir=out_dir,
        )

    fold_seed = int(args.seed) + int(fold_id) * 1009
    init_seed = fold_seed + int(args.factor_init_seed_offset)
    protocol.set_seed(fold_seed)
    rng = np.random.RandomState(fold_seed)
    if int(np.asarray(A_inner_train).sum()) != int(len(inner_train_pos)):
        raise AssertionError(
            "inner factor matrix must contain exactly inner-training positives"
        )
    model, optimizer = build_model_and_optimizer(
        args=args,
        n_circ=A_inner_train.shape[0],
        n_dis=A_inner_train.shape[1],
        device=device,
        A_init=A_inner_train,
        init_seed=init_seed,
    )
    group_names = optimizer_group_names(optimizer)

    if args.scheduler == "plateau":
        scheduler: Optional[torch.optim.lr_scheduler.ReduceLROnPlateau]
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=float(args.scheduler_factor),
            patience=int(args.scheduler_patience),
            min_lr=float(args.min_lr),
            threshold=float(
                args.min_delta_aupr
                if str(args.selection_metric).lower() == "aupr"
                else args.min_delta_auc
            ),
            threshold_mode="abs",
        )
    elif args.scheduler == "none":
        scheduler = None
    else:
        raise ValueError("unsupported scheduler")

    best_auc = -float("inf")
    best_aupr = -float("inf")
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    bad_checks = 0
    epoch_history: List[Dict[str, Any]] = []
    validation_history: List[Dict[str, Any]] = []
    lr_history: List[List[float]] = []

    for epoch in range(1, int(args.max_epochs) + 1):
        current_lrs = get_optimizer_lrs(optimizer)
        lr_history.append(list(current_lrs))
        train_stats = train_epoch(
            model=model,
            optimizer=optimizer,
            A_base=A_inner_train,
            train_pos=inner_train_pos,
            train_zero=original_zero,
            args=args,
            device=device,
            rng=rng,
        )
        train_record: Dict[str, Any] = dict(train_stats)
        train_record["epoch"] = float(epoch)
        train_record["group_lrs"] = {
            name: float(value)
            for name, value in zip(group_names, current_lrs)
        }
        epoch_history.append(train_record)

        should_validate = (
            epoch % int(args.eval_every) == 0
            or epoch == int(args.max_epochs)
        )
        if should_validate:
            val_auc, val_aupr, _ = protocol.evaluate_inner_validation(
                model=model,
                A_inner_train=A_inner_train,
                original_zero=original_zero,
                inner_val_pos=inner_val_pos,
                args=args,
                device=device,
            )
            eligible = epoch >= int(args.min_epochs)
            improved = False
            if eligible:
                improved = validation_is_better_for_metric(
                    auc=val_auc,
                    aupr=val_aupr,
                    best_auc=best_auc,
                    best_aupr=best_aupr,
                    min_delta_auc=args.min_delta_auc,
                    min_delta_aupr=args.min_delta_aupr,
                    selection_metric=args.selection_metric,
                )
                if improved:
                    best_auc = float(val_auc)
                    best_aupr = float(val_aupr)
                    best_epoch = int(epoch)
                    best_state = copy.deepcopy(model.state_dict())
                    bad_checks = 0
                else:
                    bad_checks += 1
            validation_history.append(
                {
                    "epoch": float(epoch),
                    "train_loss": float(train_stats["loss"]),
                    "train_bce": float(train_stats["bce"]),
                    "train_mc_loss": float(train_stats["mc_loss"]),
                    "train_correction_rms": float(
                        train_stats["correction_rms"]
                    ),
                    "val_AUC": float(val_auc),
                    "val_AUPR": float(val_aupr),
                    "group_lrs_before_scheduler": {
                        name: float(value)
                        for name, value in zip(group_names, current_lrs)
                    },
                    "eligible_checkpoint": bool(eligible),
                    "improved": bool(improved),
                    "bad_checks": int(bad_checks),
                }
            )
            print(
                "    select epoch %04d | train=%.6f | bce=%.6f | mc=%.6f "
                "| delta=%.6f | val_AUC=%.6f | val_AUPR=%.6f | %s "
                "| best_epoch=%d | bad_checks=%d%s"
                % (
                    epoch,
                    train_stats["loss"],
                    train_stats["bce"],
                    train_stats["mc_loss"],
                    train_stats["correction_rms"],
                    val_auc,
                    val_aupr,
                    format_optimizer_lrs(optimizer),
                    best_epoch,
                    bad_checks,
                    " | improved"
                    if improved
                    else (" | warm-up" if not eligible else ""),
                )
            )
            if scheduler is not None and eligible:
                scheduler.step(
                    val_aupr
                    if str(args.selection_metric).lower() == "aupr"
                    else val_auc
                )
            if (
                eligible
                and int(args.patience_evals) > 0
                and bad_checks >= int(args.patience_evals)
            ):
                print(
                    "    inner early stop at epoch %d; selected epoch %d "
                    "with val_AUC=%.6f, val_AUPR=%.6f"
                    % (epoch, best_epoch, best_auc, best_aupr)
                )
                break
        elif int(args.print_every) > 0 and (
            epoch == 1 or epoch % int(args.print_every) == 0
        ):
            print(
                "    select epoch %04d | train=%.6f | bce=%.6f | mc=%.6f "
                "| reg=%.6f | delta=%.6f | %s | neg=%d | mask=%d"
                % (
                    epoch,
                    train_stats["loss"],
                    train_stats["bce"],
                    train_stats["mc_loss"],
                    train_stats["factor_reg"],
                    train_stats["correction_rms"],
                    format_optimizer_lrs(optimizer),
                    int(train_stats["negative_count"]),
                    int(train_stats["masked_positive_count"]),
                )
            )

    if best_epoch <= 0 or best_state is None:
        raise RuntimeError("no inner-validation checkpoint was selected")
    if args.save_inner_checkpoint:
        torch.save(
            best_state, out_dir / ("fold_%d_inner_best_model.pt" % fold_id)
        )
    payload = {
        "fold": int(fold_id),
        "fold_seed": int(fold_seed),
        "factor_init_seed": int(init_seed),
        "best_epoch": int(best_epoch),
        "best_val_AUC": float(best_auc),
        "best_val_AUPR": float(best_aupr),
        "epochs_ran": int(len(epoch_history)),
        "lr_history": lr_history,
        "lr_group_names": group_names,
        "epoch_history": epoch_history,
        "validation_history": validation_history,
    }
    with open(
        out_dir / ("fold_%d_inner_history.json" % fold_id),
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return payload


def refit_outer_training_fold(
    fold_id: int,
    A_outer_train: np.ndarray,
    outer_train_pos: np.ndarray,
    original_zero: np.ndarray,
    best_epoch: int,
    lr_history: Sequence[Sequence[float]],
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[nn.Module, Dict[str, float]]:
    if str(args.variant) == "a2":
        return a2.refit_outer_training_fold(
            fold_id=fold_id,
            A_outer_train=A_outer_train,
            outer_train_pos=outer_train_pos,
            original_zero=original_zero,
            best_epoch=best_epoch,
            lr_history=lr_history,
            args=args,
            device=device,
        )

    fold_seed = int(args.seed) + int(fold_id) * 1009
    init_seed = fold_seed + int(args.factor_init_seed_offset)
    protocol.set_seed(fold_seed)
    rng = np.random.RandomState(fold_seed)
    if int(np.asarray(A_outer_train).sum()) != int(len(outer_train_pos)):
        raise AssertionError(
            "outer-refit factor matrix must contain exactly outer-training positives"
        )
    model, optimizer = build_model_and_optimizer(
        args=args,
        n_circ=A_outer_train.shape[0],
        n_dis=A_outer_train.shape[1],
        device=device,
        A_init=A_outer_train,
        init_seed=init_seed,
    )
    if best_epoch > len(lr_history):
        raise ValueError("selected epoch exceeds LR history")

    final_stats: Dict[str, float] = {}
    for epoch in range(1, int(best_epoch) + 1):
        replay_lrs = [float(value) for value in lr_history[epoch - 1]]
        set_optimizer_lrs(optimizer, replay_lrs)
        raw_stats = train_epoch(
            model=model,
            optimizer=optimizer,
            A_base=A_outer_train,
            train_pos=outer_train_pos,
            train_zero=original_zero,
            args=args,
            device=device,
            rng=rng,
        )
        final_stats = a2.flatten_scalar_stats(raw_stats)
        a2.assert_scalar_stats(final_stats, "NTGL-CDA refit epoch statistics")
        if int(args.print_every) > 0 and (
            epoch == 1
            or epoch == int(best_epoch)
            or epoch % int(args.print_every) == 0
        ):
            print(
                "    refit epoch %04d/%04d | loss=%.6f | bce=%.6f "
                "| mc=%.6f | reg=%.6f | delta=%.6f | %s | neg=%d | mask=%d"
                % (
                    epoch,
                    int(best_epoch),
                    final_stats["loss"],
                    final_stats["bce"],
                    final_stats["mc_loss"],
                    final_stats["factor_reg"],
                    final_stats["correction_rms"],
                    format_optimizer_lrs(optimizer),
                    int(final_stats["negative_count"]),
                    int(final_stats["masked_positive_count"]),
                )
            )

    final_stats["refit_epochs"] = float(best_epoch)
    final_names = optimizer_group_names(optimizer)
    final_lrs = [float(value) for value in lr_history[best_epoch - 1]]
    for name, lr in zip(final_names, final_lrs):
        final_stats["final_lr_%s" % name.replace(" ", "_")] = float(lr)
    final_stats["final_lr"] = float(final_lrs[0])
    final_stats = a2.flatten_scalar_stats(final_stats)
    a2.assert_scalar_stats(final_stats, "final NTGL-CDA refit statistics")
    print(
        "    refit scalar-stat check passed | keys=%s"
        % ",".join(sorted(final_stats.keys()))
    )
    return model, final_stats


# Install the three hooks used by protocol.run_outer_fold().
protocol.build_model_and_optimizer = build_model_and_optimizer
protocol.select_best_epoch = select_best_epoch
protocol.refit_outer_training_fold = refit_outer_training_fold


# =============================================================================
# Optional component-level diagnostics
# =============================================================================


def _distribution_stats(values: np.ndarray) -> Dict[str, float]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {"count": 0}
    quantiles = np.quantile(array, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std(ddof=0)),
        "rms": float(np.sqrt(np.mean(array ** 2))),
        "min": float(quantiles[0]),
        "q05": float(quantiles[1]),
        "q25": float(quantiles[2]),
        "median": float(quantiles[3]),
        "q75": float(quantiles[4]),
        "q95": float(quantiles[5]),
        "max": float(quantiles[6]),
        "positive_fraction": float(np.mean(array > 0)),
        "negative_fraction": float(np.mean(array < 0)),
    }


@torch.no_grad()
def predict_full_components(
    model: MotherWithRSLELRRC,
    A_train: np.ndarray,
    device: torch.device,
    chunk_size: int,
) -> Dict[str, np.ndarray]:
    model.eval()
    n_circ, n_dis = A_train.shape
    all_pairs = np.asarray(
        [(circ, disease) for disease in range(n_dis) for circ in range(n_circ)],
        dtype=np.int64,
    )
    A_t = torch.tensor(A_train, dtype=torch.float32, device=device)
    collectors: Dict[str, List[np.ndarray]] = {
        "a2": [],
        "factor": [],
        "correction": [],
        "final": [],
    }
    for start in range(0, len(all_pairs), int(chunk_size)):
        pairs_t = torch.tensor(
            all_pairs[start : start + int(chunk_size)],
            dtype=torch.long,
            device=device,
        )
        logits, _ = mother.forward_logits(model, A_t, pairs_t)
        aux = model.lrrc_decoder.last_aux_tensors
        collectors["a2"].append(aux["a2_core_logits"].detach().cpu().numpy())
        collectors["factor"].append(aux["factor_logits"].detach().cpu().numpy())
        collectors["correction"].append(aux["correction"].detach().cpu().numpy())
        collectors["final"].append(logits.detach().cpu().numpy())

    output: Dict[str, np.ndarray] = {}
    for key, chunks in collectors.items():
        flat = np.concatenate(chunks, axis=0)
        output[key] = flat.reshape(n_dis, n_circ).T
    return output


def save_component_analysis(
    model: nn.Module,
    A_train: np.ndarray,
    A_full: np.ndarray,
    fold_id: int,
    args: argparse.Namespace,
    device: torch.device,
    out_dir: Path,
) -> None:
    if not isinstance(model, MotherWithRSLELRRC):
        return
    components = predict_full_components(
        model=model,
        A_train=A_train,
        device=device,
        chunk_size=int(args.eval_chunk_size),
    )
    label_state = A_train + A_full
    masks = {
        "train_positive": label_state == 2,
        "test_positive": label_state == 1,
        "original_zero": label_state == 0,
    }
    analysis: Dict[str, Any] = {
        "fold": int(fold_id),
        "variant": str(args.variant),
        "matrix_shape": [int(A_train.shape[0]), int(A_train.shape[1])],
        "groups": {},
    }
    for group_name, mask in masks.items():
        group: Dict[str, Any] = {}
        for component_name, matrix in components.items():
            group[component_name] = _distribution_stats(matrix[mask])
        analysis["groups"][group_name] = group

    max_abs = float(args.residual_max_abs)
    correction = components["correction"]
    analysis["correction_saturation"] = {
        "threshold_90pct": float(0.9 * max_abs),
        "all_fraction": float(np.mean(np.abs(correction) >= 0.9 * max_abs)),
        "test_positive_fraction": float(
            np.mean(np.abs(correction[masks["test_positive"]]) >= 0.9 * max_abs)
        )
        if np.any(masks["test_positive"])
        else 0.0,
        "zero_fraction": float(
            np.mean(np.abs(correction[masks["original_zero"]]) >= 0.9 * max_abs)
        )
        if np.any(masks["original_zero"])
        else 0.0,
    }
    with open(
        out_dir / ("fold_%d_component_analysis.json" % fold_id),
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(analysis, handle, indent=2, ensure_ascii=False)

    if bool(args.save_full_components):
        np.savez_compressed(
            out_dir / ("fold_%d_score_components.npz" % fold_id),
            A_train=A_train.astype(np.float32),
            A_full=A_full.astype(np.float32),
            a2_logits=components["a2"].astype(np.float32),
            factor_logits=components["factor"].astype(np.float32),
            correction=components["correction"].astype(np.float32),
            final_logits=components["final"].astype(np.float32),
        )


# =============================================================================
# Inspection
# =============================================================================


def inspect_setup(
    A: np.ndarray,
    folds: List[Dict[str, np.ndarray]],
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    if str(args.variant) == "a2":
        a2.inspect_setup(A, folds, args, device)
        return

    fold = folds[0]
    A_inner, inner_train, inner_val, metadata = protocol.make_inner_split(
        A_outer_train=fold["A_train"],
        outer_train_pos=fold["train_pos"],
        val_ratio=args.inner_val_ratio,
        seed=int(args.inner_seed),
        strategy=args.inner_split_strategy,
        minimum_remaining_degree=args.inner_min_remaining_degree,
    )

    # Initial low_rank_calibration prediction must exactly equal a clean-A2 prediction.
    protocol.set_seed(int(args.seed))
    clean_model = a2.MotherWithCleanA2(
        args, A.shape[0], A.shape[1], device
    ).to(device)
    protocol.set_seed(int(args.seed))
    lrrc_model = MotherWithRSLELRRC(
        args, A.shape[0], A.shape[1], device
    ).to(device)
    lrrc_model.initialize_factorization(
        A_inner,
        args,
        int(args.seed) + int(args.factor_init_seed_offset),
    )

    pair_count = min(5, A.shape[0], A.shape[1])
    pairs = torch.tensor(
        [[index, index] for index in range(pair_count)],
        dtype=torch.long,
        device=device,
    )
    A_t = torch.tensor(A_inner, dtype=torch.float32, device=device)
    anchor_equivalence_difference = 0.0
    if str(args.module3_mode) in ("anchor_bce", "anchored_msr"):
        control_bank = SingleScaleFactorBank(
            n_circ=A.shape[0],
            n_dis=A.shape[1],
            rank=int(args.factor_anchor_rank),
            logit_scale_init=float(args.factor_logit_scale_init),
        ).to(device)
        control_bank.initialize_from_matrix(
            A_train=A_inner,
            method=str(args.factor_initialization),
            factor_scale=float(args.factor_svd_scale),
            smoothing=float(args.factor_bias_smoothing),
            random_std=float(args.factor_random_std),
            init_seed=int(args.seed) + int(args.factor_init_seed_offset),
        )
        anchored_bank = lrrc_model.lrrc_decoder.factor_bank
        if anchored_bank is None:
            raise RuntimeError("anchored mode did not create a factor bank")
        with torch.no_grad():
            control_outputs = control_bank.pair_outputs(pairs)
            anchored_outputs = anchored_bank.pair_outputs(pairs)
        anchor_equivalence_difference = max(
            float(torch.max(torch.abs(a - b)).item())
            for a, b in zip(control_outputs, anchored_outputs)
        )

    clean_model.eval()
    lrrc_model.eval()
    with torch.no_grad():
        clean_logits, _ = mother.forward_logits(clean_model, A_t, pairs)
        lrrc_logits, _ = mother.forward_logits(lrrc_model, A_t, pairs)
    maximum_difference = float(
        torch.max(torch.abs(clean_logits - lrrc_logits)).item()
    )

    protocol.set_seed(int(args.seed))
    train_model, optimizer = build_model_and_optimizer(
        args=args,
        n_circ=A.shape[0],
        n_dis=A.shape[1],
        device=device,
        A_init=A_inner,
        init_seed=int(args.seed) + int(args.factor_init_seed_offset),
    )
    rng = np.random.RandomState(int(args.seed))
    first_stats = train_epoch(
        train_model,
        optimizer,
        A_inner,
        inner_train,
        fold["train_zero"],
        args,
        device,
        rng,
    )
    second_stats = train_epoch(
        train_model,
        optimizer,
        A_inner,
        inner_train,
        fold["train_zero"],
        args,
        device,
        rng,
    )
    groups = split_model_parameters(train_model)
    group_status = {
        name: gradient_norm(parameters)
        for name, parameters in groups.items()
        if parameters
    }

    train_model.eval()
    with torch.no_grad():
        eval_logits, _ = mother.forward_logits(train_model, A_t, pairs)

    print("Inspection")
    print("script revision:", _SCRIPT_REVISION)
    print("variant:", args.variant)
    print("configuration:", train_model.lrrc_decoder.configuration)
    print("input mapping:", train_model.lrrc_decoder.input_mapping)
    print("registered parameters:", a2.count_parameters(train_model))
    print(
        "trainable parameters:",
        sum(
            parameter.numel()
            for parameter in train_model.parameters()
            if parameter.requires_grad
        ),
    )
    print("optimizer groups:", optimizer_group_names(optimizer))
    print("optimizer LRs:", get_optimizer_lrs(optimizer))
    print("initial clean-A2 equivalence max difference:", maximum_difference)
    print(
        "initial anchored-module versus exact single-rank max difference:",
        anchor_equivalence_difference,
    )
    print("first optimization stats:", first_stats)
    print("second optimization stats:", second_stats)
    print("gradient group status:", group_status)
    print("diagnostics:", train_model.lrrc_decoder.last_diagnostics)
    print("inner train positives:", len(inner_train))
    print("inner validation positives:", len(inner_val))
    print("inner metadata:", metadata)

    assert maximum_difference <= 1e-7
    assert anchor_equivalence_difference <= 1e-7
    assert bool(torch.isfinite(eval_logits).all().item())
    assert all(valid for _, valid in group_status.values())
    assert second_stats["correction_rms"] >= 0.0
    print(
        "Inspection passed: exact A2 initialization, fold-local factor "
        "initialization, complete optimizer coverage, finite gradients, and "
        "stable optimization were verified."
    )


# =============================================================================
# CLI
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "NTGL-CDA internal long-range compatibility path "
            "with exact baseline anchoring and generic association-matrix validation"
        )
    )
    parser.add_argument("--dataset_name", type=str, default="Dataset2")
    parser.add_argument("--matrix", type=str, required=True)
    parser.add_argument("--matrix_key", type=str, default="")
    parser.add_argument("--transpose", action="store_true")
    parser.add_argument("--expected_rows", type=int, default=0)
    parser.add_argument("--expected_cols", type=int, default=0)
    parser.add_argument("--expected_positives", type=int, default=0)
    parser.add_argument("--out_dir", type=str, default="results/NTGL-CDA")

    parser.add_argument("--variant", type=str, default="lrrc", choices=_VARIANTS)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--split_seed", type=int, default=100)
    parser.add_argument("--inner_seed", type=int, default=2026)
    parser.add_argument("--factor_init_seed_offset", type=int, default=7919)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max_folds", type=int, default=0)

    parser.add_argument("--inner_val_ratio", type=float, default=0.10)
    parser.add_argument(
        "--inner_split_strategy",
        type=str,
        default="random",
        choices=("random", "degree_preserving"),
    )
    parser.add_argument("--inner_min_remaining_degree", type=int, default=1)
    parser.add_argument(
        "--inner_eval_columns",
        type=str,
        default="val_only",
        choices=("val_only", "all"),
    )
    parser.add_argument(
        "--max_epochs", "--epochs", dest="max_epochs", type=int, default=400
    )
    parser.add_argument("--min_epochs", type=int, default=60)
    parser.add_argument("--eval_every", type=int, default=5)
    parser.add_argument("--patience_evals", type=int, default=15)
    parser.add_argument("--min_delta_auc", type=float, default=5e-4)
    parser.add_argument("--min_delta_aupr", type=float, default=1e-5)
    parser.add_argument(
        "--selection_metric",
        type=str,
        default="aupr",
        choices=("aupr", "auc"),
        help="Primary inner-validation metric; the other metric is tie-breaker",
    )
    parser.add_argument(
        "--scheduler", type=str, default="plateau", choices=("plateau", "none")
    )
    parser.add_argument("--scheduler_factor", type=float, default=0.5)
    parser.add_argument("--scheduler_patience", type=int, default=5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--save_inner_checkpoint", action="store_true")

    # Verified clean-A2 backbone.
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--dhrf_lr", type=float, default=8e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--topk_c", type=int, default=20)
    parser.add_argument("--topk_d", type=int, default=10)
    parser.add_argument("--tensor_rank", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--edge_dropout", type=float, default=0.1)
    parser.add_argument("--mask_ratio", type=float, default=0.15)
    parser.add_argument(
        "--mask_strategy",
        type=str,
        default="random",
        choices=("random", "degree_preserving"),
    )
    parser.add_argument("--mask_min_remaining_degree", type=int, default=1)
    parser.add_argument("--neg_ratio", type=float, default=5.0)
    parser.add_argument("--hard_ratio", type=float, default=0.0)
    parser.add_argument("--hard_start", type=int, default=180)
    parser.add_argument("--hard_pool", type=int, default=6000)
    parser.add_argument("--lambda_graph", type=float, default=0.0)
    parser.add_argument("--decoder_path", type=str, default="auto")
    parser.add_argument("--dhrf_rank", type=int, default=32)
    parser.add_argument("--dhrf_fusion_hidden", type=int, default=64)
    parser.add_argument("--dhrf_dropout", type=float, default=0.10)
    parser.add_argument("--dhrf_base_weight", type=float, default=0.80)
    parser.add_argument("--dhrf_circ_weight", type=float, default=0.10)
    parser.add_argument("--dhrf_disease_weight", type=float, default=0.10)
    parser.add_argument("--dhrf_keep_relation_diagonal", action="store_true")

    # Reliability-gated sparse long-range experts.
    parser.add_argument(
        "--diffusion_mode",
        type=str,
        default="rsle",
        choices=("none", "rsle"),
    )
    parser.add_argument(
        "--diffusion_scales", type=str, default="3,4,6,8",
        help="Long-range hop experts only; short hops remain in the verified structural module",
    )
    parser.add_argument("--diffusion_restart", type=float, default=0.15)
    parser.add_argument("--diffusion_route_dim", type=int, default=32)
    parser.add_argument("--diffusion_hidden", type=int, default=64)
    # Default zero avoids perturbing the verified residual-head RNG stream.
    parser.add_argument("--diffusion_dropout", type=float, default=0.0)
    parser.add_argument(
        "--diffusion_route_temperature", type=float, default=1.0
    )
    parser.add_argument("--diffusion_max_abs", type=float, default=0.10)
    parser.add_argument(
        "--diffusion_topk", type=int, default=2,
        help="Number of experts retained by sparse routing, including the null expert",
    )
    parser.add_argument(
        "--diffusion_null_prior", type=float, default=1.0,
        help="Initial learnable prior logit favouring the no-correction expert",
    )
    parser.add_argument(
        "--diffusion_reliability_hidden", type=int, default=32
    )
    parser.add_argument(
        "--diffusion_reliability_init", type=float, default=0.10,
        help="Initial reliability gate value; must be in (0,1)",
    )
    parser.add_argument(
        "--disable_diffusion_null_expert", action="store_true",
        help="Ablation only: remove the explicit no-correction expert",
    )
    parser.add_argument(
        "--disable_diffusion_reliability_gate", action="store_true",
        help="Ablation only: force reliability to one",
    )
    parser.add_argument("--diffusion_lr", type=float, default=4e-4)

    # Final low-rank residual correction.
    parser.add_argument(
        "--module3_mode",
        type=str,
        default="anchor_bce",
        choices=(
            "single",
            "single_rpu",
            "ms_mean",
            "ms_gate",
            "ms_gate_uq",
            "msr_direct",
            "anchor_bce",
            "anchored_msr",
        ),
        help=(
            "Internal module-3 ablations and the proposed rank-8 anchored "
            "zero-initialized bounded multi-scale increment"
        ),
    )
    parser.add_argument("--factor_rank", type=int, default=8, help="fixed factor feature width passed to the unchanged residual module")
    parser.add_argument("--factor_ranks", type=str, default="4,8,12", help="native ranks used by the multi-scale robust module")
    parser.add_argument("--factor_gate_hidden", type=int, default=16)
    parser.add_argument("--factor_gate_temperature", type=float, default=1.0)
    parser.add_argument("--factor_uncertainty_temperature", type=float, default=1.0)
    parser.add_argument("--factor_min_confidence", type=float, default=0.25)
    parser.add_argument("--factor_anchor_rank", type=int, default=8)
    parser.add_argument("--factor_increment_hidden", type=int, default=16)
    parser.add_argument("--factor_increment_max_abs", type=float, default=0.25)
    parser.add_argument(
        "--factor_representation_increment_max_abs",
        type=float,
        default=0.25,
    )
    parser.add_argument(
        "--factor_init",
        type=str,
        default="svd",
        choices=("svd", "random", "shuffled_svd"),
    )
    parser.add_argument("--factor_svd_scale", type=float, default=1.0)
    parser.add_argument("--factor_random_std", type=float, default=0.05)
    parser.add_argument("--factor_bias_smoothing", type=float, default=1.0)
    parser.add_argument("--factor_logit_scale_init", type=float, default=1.0)
    parser.add_argument("--factor_lr", type=float, default=5e-5)
    parser.add_argument("--factor_weight_decay", type=float, default=1e-5)
    parser.add_argument("--residual_hidden", type=int, default=64)
    parser.add_argument("--residual_dropout", type=float, default=0.10)
    parser.add_argument("--residual_max_abs", type=float, default=0.20)
    parser.add_argument("--residual_lr", type=float, default=4e-4)

    parser.add_argument("--lambda_mc", type=float, default=0.02)
    parser.add_argument("--lambda_factor_reg", type=float, default=1e-4)
    parser.add_argument("--factor_positive_confidence", type=float, default=1.0)
    parser.add_argument("--factor_zero_confidence", type=float, default=0.20)
    parser.add_argument(
        "--factor_robust_loss", type=str, default="correntropy", choices=("correntropy", "bce")
    )
    parser.add_argument("--factor_correntropy_sigma", type=float, default=0.50)
    parser.add_argument("--factor_pu_min_reliability", type=float, default=0.05)

    parser.add_argument("--grad_clip", type=float, default=5.0)
    parser.add_argument("--eval_chunk_size", type=int, default=4096)
    parser.add_argument("--print_every", type=int, default=20)
    parser.add_argument("--rank_topk", type=str, default="10,20,50,100,200")
    parser.add_argument("--save_components", action="store_true")
    parser.add_argument("--save_full_components", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--inspect_only", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace, matrix_shape: Tuple[int, int]) -> None:
    protocol.validate_args(args)
    if str(args.selection_metric).lower() not in ("aupr", "auc"):
        raise ValueError("--selection_metric must be aupr or auc")
    if int(args.max_folds) < 0:
        raise ValueError("--max_folds must be non-negative")
    if float(args.dhrf_lr) <= 0:
        raise ValueError("--dhrf_lr must be positive")
    if int(args.dhrf_rank) <= 0:
        raise ValueError("--dhrf_rank must be positive")
    if int(args.dhrf_fusion_hidden) <= 0:
        raise ValueError("--dhrf_fusion_hidden must be positive")
    if not 0.0 <= float(args.dhrf_dropout) < 1.0:
        raise ValueError("--dhrf_dropout must be in [0,1)")
    weights = [
        float(args.dhrf_base_weight),
        float(args.dhrf_circ_weight),
        float(args.dhrf_disease_weight),
    ]
    if any(weight <= 0 for weight in weights):
        raise ValueError("all A2 fusion weights must be positive")
    if abs(sum(weights) - 1.0) > 1e-8:
        raise ValueError("A2 fusion weights must sum to 1")

    if str(args.diffusion_mode) not in ("none", "rsle"):
        raise ValueError("unsupported --diffusion_mode")
    diffusion_scales = parse_int_list(args.diffusion_scales)
    if not diffusion_scales:
        raise ValueError("--diffusion_scales cannot be empty")
    if any(value < 3 for value in diffusion_scales):
        raise ValueError(
            "--diffusion_scales must contain long-range hops >= 3 only"
        )
    if len(set(diffusion_scales)) != len(diffusion_scales):
        raise ValueError("--diffusion_scales must not contain duplicates")
    if not 0.0 <= float(args.diffusion_restart) <= 1.0:
        raise ValueError("--diffusion_restart must be in [0,1]")
    if int(args.diffusion_route_dim) <= 0 or int(args.diffusion_hidden) <= 0:
        raise ValueError("diffusion dimensions must be positive")
    if not 0.0 <= float(args.diffusion_dropout) < 1.0:
        raise ValueError("--diffusion_dropout must be in [0,1)")
    if float(args.diffusion_route_temperature) <= 0.0:
        raise ValueError("--diffusion_route_temperature must be positive")
    if float(args.diffusion_max_abs) < 0.0:
        raise ValueError("--diffusion_max_abs must be non-negative")
    n_experts = len(diffusion_scales) + (
        0 if bool(args.disable_diffusion_null_expert) else 1
    )
    if int(args.diffusion_topk) <= 0 or int(args.diffusion_topk) > n_experts:
        raise ValueError(
            "--diffusion_topk must be in [1,%d]" % n_experts
        )
    if int(args.diffusion_reliability_hidden) <= 0:
        raise ValueError("--diffusion_reliability_hidden must be positive")
    if not 0.0 < float(args.diffusion_reliability_init) < 1.0:
        raise ValueError("--diffusion_reliability_init must be in (0,1)")
    if float(args.diffusion_lr) <= 0.0:
        raise ValueError("--diffusion_lr must be positive")

    if int(args.factor_rank) <= 0 or int(args.factor_rank) > min(matrix_shape):
        raise ValueError(
            "--factor_rank must be in [1,min(matrix_shape)] for this dataset"
        )
    factor_ranks = parse_int_list(args.factor_ranks)
    if any(rank <= 0 or rank > min(matrix_shape) for rank in factor_ranks):
        raise ValueError("all --factor_ranks must be in [1,min(matrix_shape)]")
    if int(args.factor_anchor_rank) <= 0:
        raise ValueError("--factor_anchor_rank must be positive")
    if str(args.module3_mode) in ("anchor_bce", "anchored_msr"):
        if int(args.factor_anchor_rank) not in factor_ranks:
            raise ValueError(
                "anchored modes require --factor_anchor_rank in --factor_ranks"
            )
        if int(args.factor_anchor_rank) != int(args.factor_rank):
            raise ValueError(
                "exact anchoring requires --factor_anchor_rank == --factor_rank"
            )
    if int(args.factor_increment_hidden) <= 0:
        raise ValueError("--factor_increment_hidden must be positive")
    if float(args.factor_increment_max_abs) <= 0:
        raise ValueError("--factor_increment_max_abs must be positive")
    if float(args.factor_representation_increment_max_abs) < 0:
        raise ValueError(
            "--factor_representation_increment_max_abs must be non-negative"
        )
    if int(args.factor_gate_hidden) <= 0:
        raise ValueError("--factor_gate_hidden must be positive")
    if float(args.factor_gate_temperature) <= 0:
        raise ValueError("--factor_gate_temperature must be positive")
    if float(args.factor_uncertainty_temperature) <= 0:
        raise ValueError("--factor_uncertainty_temperature must be positive")
    if not 0.0 <= float(args.factor_min_confidence) <= 1.0:
        raise ValueError("--factor_min_confidence must be in [0,1]")
    if float(args.factor_correntropy_sigma) <= 0:
        raise ValueError("--factor_correntropy_sigma must be positive")
    if not 0.0 <= float(args.factor_pu_min_reliability) <= 1.0:
        raise ValueError("--factor_pu_min_reliability must be in [0,1]")
    if float(args.factor_svd_scale) <= 0:
        raise ValueError("--factor_svd_scale must be positive")
    if float(args.factor_random_std) <= 0:
        raise ValueError("--factor_random_std must be positive")
    if float(args.factor_bias_smoothing) <= 0:
        raise ValueError("--factor_bias_smoothing must be positive")
    if float(args.factor_logit_scale_init) <= 0:
        raise ValueError("--factor_logit_scale_init must be positive")
    if float(args.factor_lr) <= 0 or float(args.residual_lr) <= 0:
        raise ValueError("factor and residual learning rates must be positive")
    if int(args.residual_hidden) <= 0:
        raise ValueError("--residual_hidden must be positive")
    if not 0.0 <= float(args.residual_dropout) < 1.0:
        raise ValueError("--residual_dropout must be in [0,1)")
    if float(args.residual_max_abs) <= 0:
        raise ValueError("--residual_max_abs must be positive")
    if float(args.lambda_mc) < 0 or float(args.lambda_factor_reg) < 0:
        raise ValueError("loss weights must be non-negative")
    if float(args.factor_positive_confidence) <= 0:
        raise ValueError("positive confidence must be positive")
    if float(args.factor_zero_confidence) < 0:
        raise ValueError("zero confidence must be non-negative")
    if str(args.mask_strategy) != "random":
        print(
            "[warning] the verified Dataset2 final result used random dynamic masking"
        )
    if float(args.lambda_graph) != 0.0:
        print("[warning] the verified final model used --lambda_graph 0")


# =============================================================================
# Generic experiment main
# =============================================================================


def main() -> None:
    args = protocol.inherit_mother_defaults(parse_args())
    args = apply_variant(args)
    args.topk_values = protocol.parse_topk(args.rank_topk)
    protocol.set_seed(int(args.seed))

    A, matrix_path = load_binary_matrix(
        path=args.matrix,
        transpose=bool(args.transpose),
        matrix_key=str(args.matrix_key),
    )
    validate_args(args, A.shape)
    n_circ, n_dis = A.shape
    positives = int(A.sum())
    zeros = int(np.sum(A == 0))
    sparsity = 1.0 - positives / float(A.size)

    if int(args.expected_rows) > 0 and n_circ != int(args.expected_rows):
        raise ValueError(
            "row count mismatch: expected %d, observed %d"
            % (args.expected_rows, n_circ)
        )
    if int(args.expected_cols) > 0 and n_dis != int(args.expected_cols):
        raise ValueError(
            "column count mismatch: expected %d, observed %d"
            % (args.expected_cols, n_dis)
        )
    if int(args.expected_positives) > 0 and positives != int(args.expected_positives):
        raise ValueError(
            "positive count mismatch: expected %d, observed %d"
            % (args.expected_positives, positives)
        )
    if positives < int(args.folds):
        raise ValueError("fewer positive associations than outer folds")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path("logs").mkdir(exist_ok=True)

    use_cuda = torch.cuda.is_available() and not args.cpu
    device = torch.device("cuda" if use_cuda else "cpu")
    print("=" * 120)
    print("NTGL-CDA complete framework")
    print("script revision:", _SCRIPT_REVISION)
    print("working directory:", os.getcwd())
    print("torch:", torch.__version__)
    print("use cuda:", use_cuda)
    if use_cuda:
        print("GPU:", torch.cuda.get_device_name(0))
    print("=" * 120)
    print(
        "%s | path:%s | shape:%s | positives:%d | zeros:%d | sparsity:%.8f"
        % (
            args.dataset_name,
            matrix_path,
            str(A.shape),
            positives,
            zeros,
            sparsity,
        )
    )
    print(
        "Protocol | Bi-SGTAR Option-1 | split_seed:%d | folds:%d | "
        "inner_seed:%d | selection:%s-primary | fresh outer refit"
        % (args.split_seed, args.folds, args.inner_seed, args.selection_metric)
    )
    print("Model | NTGL-CDA")
    print("NTGL-CDA paper modules")
    print("  1) RRIM: association-profile encoders + ACBA + NTI")
    print("  2) GLM: trainable global low-rank modeling")
    print("  3) Bounded Score Fusion")
    if args.variant != "a2":
        print("Global Low-Rank Modeling (GLM)")
        print("  rank candidates:", parse_int_list(args.factor_ranks))
        print(
            "  GLM factors:%s | rank:%d | initialization:%s | trainable:%s"
            % (
                args.use_factor_bank,
                args.factor_rank,
                args.factor_initialization,
                args.factor_trainable,
            )
        )
        print(
            "  Bounded Score Fusion | alpha=%.3f"
            % float(getattr(args, "fixed_factor_alpha", 0.20))
        )
        auxiliary_name = (
            str(args.factor_robust_loss)
            if str(args.module3_mode) in (
                "single_rpu", "msr_direct", "anchored_msr"
            )
            else "lowrank_aux_bce"
        )
        print(
            "  objective: final_BCE + %.4f*%s + %.2e*factor_reg"
            % (
                args.lambda_mc_effective,
                auxiliary_name,
                args.lambda_factor_reg,
            )
        )
    print("=" * 120)

    folds = mother.make_bisgtar_folds(
        A=A,
        n_folds=int(args.folds),
        split_seed=int(args.split_seed),
    )
    if int(args.max_folds) > 0:
        folds = folds[: int(args.max_folds)]
    print(
        "Bi-SGTAR split check | positive:",
        [len(fold["test_pos"]) for fold in folds],
    )
    print(
        "Bi-SGTAR split check | zero:",
        [len(fold["test_zero"]) for fold in folds],
    )
    print("=" * 120)

    if args.inspect_only:
        inspect_setup(A, folds, args, device)
        return

    fold_metrics: List[Dict[str, float]] = []
    fold_curves: List[Dict[str, np.ndarray]] = []
    nested_metadata: List[Dict[str, Any]] = []
    start_time = time.time()

    for local_index, fold_data in enumerate(folds):
        fold_id = int(np.asarray(fold_data["fold"]).item())
        print("\n" + "=" * 120)
        print("Outer fold %d/%d" % (local_index + 1, len(folds)))
        print(
            "  outer train positives:%d | outer test positives:%d"
            % (len(fold_data["train_pos"]), len(fold_data["test_pos"]))
        )
        model, metrics, curves, fold_nested = protocol.run_outer_fold(
            fold_id=fold_id,
            fold_data=fold_data,
            A_full=A,
            args=args,
            device=device,
            out_dir=out_dir,
        )
        fold_metrics.append(metrics)
        fold_curves.append(curves)
        nested_metadata.append(fold_nested)
        torch.save(model.state_dict(), out_dir / ("fold_%d_model.pt" % fold_id))

        print(
            "  Outer test | AUC:%.6f | AUPR:%.6f | ACC:%.6f | "
            "Recall:%.6f | Precision:%.6f | F1:%.6f"
            % (
                metrics["AUC"],
                metrics["AUPR"],
                metrics["accuracy"],
                metrics["recall"],
                metrics["precision"],
                metrics["F1"],
            )
        )
        print(
            "  Selection | epoch:%d | inner_AUC:%.6f | inner_AUPR:%.6f"
            % (
                int(metrics["selected_epoch"]),
                metrics["inner_val_AUC"],
                metrics["inner_val_AUPR"],
            )
        )
        decoder = getattr(model, "lrrc_decoder", getattr(model, "dhrf", None))
        if decoder is not None and hasattr(decoder, "last_diagnostics"):
            print("  Diagnostics |", decoder.last_diagnostics)

        rank_parts: List[str] = []
        for k in args.topk_values:
            rank_parts.extend(
                [
                    "Top@%d:%.1f" % (k, metrics["Top@%d" % k]),
                    "NDCG@%d:%.4f" % (k, metrics["NDCG@%d" % k]),
                ]
            )
        print("  Ranking | " + ", ".join(rank_parts))

        if bool(args.save_components):
            save_component_analysis(
                model=model,
                A_train=np.asarray(fold_data["A_train"], dtype=np.float32),
                A_full=A,
                fold_id=fold_id,
                args=args,
                device=device,
                out_dir=out_dir,
            )

    scalar_summary = protocol.summarize_fold_scalars(fold_metrics)
    mean_curves, official_auc, official_aupr = mother.aggregate_option1_curves(
        fold_curves
    )
    scalar_summary["AUC"]["mean"] = float(official_auc)
    scalar_summary["AUPR"]["mean"] = float(official_aupr)
    elapsed = time.time() - start_time

    print("\n[Bi-SGTAR-compatible outer aggregation]")
    print("curve-averaged AUC : %.6f" % official_auc)
    print("curve-averaged AUPR: %.6f" % official_aupr)
    print(
        "ACC:%.6f±%.6f | Recall:%.6f±%.6f | "
        "Precision:%.6f±%.6f | F1:%.6f±%.6f"
        % (
            scalar_summary["accuracy"]["mean"],
            scalar_summary["accuracy"]["std"],
            scalar_summary["recall"]["mean"],
            scalar_summary["recall"]["std"],
            scalar_summary["precision"]["mean"],
            scalar_summary["precision"]["std"],
            scalar_summary["F1"]["mean"],
            scalar_summary["F1"]["std"],
        )
    )
    print(
        "selected epoch: %.2f±%.2f"
        % (
            scalar_summary["selected_epoch"]["mean"],
            scalar_summary["selected_epoch"]["std"],
        )
    )
    for k in args.topk_values:
        print(
            "Top@%d:%.2f±%.2f | NDCG@%d:%.4f±%.4f"
            % (
                k,
                scalar_summary["Top@%d" % k]["mean"],
                scalar_summary["Top@%d" % k]["std"],
                k,
                scalar_summary["NDCG@%d" % k]["mean"],
                scalar_summary["NDCG@%d" % k]["std"],
            )
        )
    print("Total time: %.2f seconds" % elapsed)

    protocol.save_aggregate_curves(out_dir, mean_curves, fold_curves)
    model_manifest = {
        "name": "NTGL-CDA",
        "revision": _SCRIPT_REVISION,
        "variant": str(getattr(args, "ablation_mode", "final")),
        "ablation_mode": str(
            getattr(args, "ablation_mode", "final")
        ),
        "only_known_association_information": True,
        "rrim_backbone": True,
        "paper_modules": [
            "RRIM",
            "ACBA",
            "NTI",
            "GLM",
            "Bounded Score Fusion",
        ],
        "diffusion_mode": str(args.diffusion_mode),
        "diffusion_scales": parse_int_list(args.diffusion_scales),
        "diffusion_restart": float(args.diffusion_restart),
        "diffusion_route_dim": int(args.diffusion_route_dim),
        "diffusion_hidden": int(args.diffusion_hidden),
        "diffusion_max_abs": float(args.diffusion_max_abs),
        "diffusion_topk": int(args.diffusion_topk),
        "diffusion_null_prior": float(args.diffusion_null_prior),
        "diffusion_reliability_hidden": int(args.diffusion_reliability_hidden),
        "diffusion_reliability_init": float(args.diffusion_reliability_init),
        "diffusion_use_null_expert": not bool(args.disable_diffusion_null_expert),
        "diffusion_use_reliability_gate": not bool(args.disable_diffusion_reliability_gate),
        "diffusion_zero_initialized": True,
        "factor_bank": bool(args.use_factor_bank),
        "glm_enabled": bool(args.use_factor_bank),
        "module3_mode": str(args.module3_mode),
        "glm_objective": str(args.module3_mode),
        "factor_rank": int(args.factor_rank),
        "factor_ranks": parse_int_list(args.factor_ranks),
        "factor_initialization": str(args.factor_initialization),
        "factor_trainable": bool(args.factor_trainable),
        "factor_hidden_blocks": 0,
        "node_factor_interaction": False,
        "residual_feature_mode": str(args.residual_feature_mode),
        "residual_max_abs": float(args.residual_max_abs),
        "bounded_score_fusion_alpha": float(
            getattr(args, "fixed_factor_alpha", 0.20)
        ),
        "lambda_mc": float(args.lambda_mc_effective),
        "lambda_factor_reg": float(args.lambda_factor_reg),
        "leakage_policy": (
            "every factor initialization uses only the visible training matrix "
            "of the current inner/outer stage"
        ),
    }
    protocol_manifest = {
        "matrix_path": str(matrix_path),
        "matrix_shape": [int(n_circ), int(n_dis)],
        "positives": int(positives),
        "zeros": int(zeros),
        "outer_split_seed": int(args.split_seed),
        "outer_fold_positive_sizes": [
            int(len(fold["test_pos"])) for fold in folds
        ],
        "outer_evaluator": "Bi-SGTAR active Option-1",
        "inner_seed": int(args.inner_seed),
        "inner_val_ratio": float(args.inner_val_ratio),
        "inner_split_strategy": str(args.inner_split_strategy),
        "inner_eval_columns": str(args.inner_eval_columns),
        "selection_metric": (
            "inner Option-1 AUPR; AUROC tie-break"
            if str(args.selection_metric).lower() == "aupr"
            else "inner Option-1 AUROC; AUPR tie-break"
        ),
        "refit_policy": (
            "reinitialize and train on all outer-training positives for the "
            "selected epoch count while replaying the selected LR schedule"
        ),
        "outer_test_usage": "evaluated once after refit; never used for selection",
        "partial_outer_run": bool(len(folds) < int(args.folds)),
    }
    payload = {
        "args": vars(args),
        "dataset_name": str(args.dataset_name),
        "matrix_path": str(matrix_path),
        "matrix_shape": [int(n_circ), int(n_dis)],
        "positives": int(positives),
        "zeros": int(zeros),
        "sparsity": float(sparsity),
        "model_manifest": model_manifest,
        "fold_metrics": fold_metrics,
        "nested_metadata": nested_metadata,
        "summary": scalar_summary,
        "bisgtar_option1": {
            "curve_averaged_AUC": float(official_auc),
            "curve_averaged_AUPR": float(official_aupr),
        },
        "protocol_manifest": protocol_manifest,
        "total_time_seconds": float(elapsed),
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    print("Saved summary to:", out_dir / "summary.json")


if __name__ == "__main__":
    main()
