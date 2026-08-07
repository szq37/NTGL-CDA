#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NTGL-CDA Bi-SGTAR-compatible column-wise ranking protocol.

Purpose
-------
This script keeps the NTGL-CDA RRIM backbone defined in
`rrim_backbone.py` and changes only the training objective and the
experimental protocol:

1. The verified RRIM model class and optimizer construction are reused directly
   from `rrim_backbone.train_one_fold` by source-level introspection.
2. The ordinary sampled BCE objective is retained.
3. A disease-wise masked listwise ranking loss is added. For each disease
   containing one or more dynamically masked training positives, the masked
   positives compete against all candidate circRNAs in that disease column.
4. Fold generation and evaluation reproduce the active Bi-SGTAR Option-1:
   random.Random(100), ceil slicing, all original zeros as candidates,
   disease-column-wise ranking, fold-curve averaging, then numerical
   integration of the mean ROC/PR curves.

No test positive is used to build A_train, graph structure, negative sampling,
or the column-wise ranking loss. All model inputs for a fold are constructed
from that fold's A_train only.

Compatibility
-------------
The file must be placed in the same directory as:
    rrim_backbone.py

Python 3.8 and PyTorch 1.11 compatible.
"""

from __future__ import print_function

import argparse
import ast
import copy
import inspect
import json
import math
import os
import random
import sys
import textwrap
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import rrim_backbone as base


# =============================================================================
# Reproducibility and data loading
# =============================================================================


def set_seed(seed: int) -> None:
    """Use the same model-side random seed for Python, NumPy and PyTorch."""
    if hasattr(base, "set_seed"):
        base.set_seed(seed)
        return

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def load_matrix_from_path(path: str) -> np.ndarray:
    """Load a binary association matrix from CSV/TXT/H5.

    The original v1 loader expects a pathlib.Path object because it accesses
    ``path.suffix`` directly.  argparse returns ``--matrix`` as a string, so
    normalize the input here before delegating to v1.
    """
    path_obj = Path(path).expanduser()

    if hasattr(base, "load_matrix_from_path"):
        A = base.load_matrix_from_path(path_obj)
        return (np.asarray(A) > 0.5).astype(np.float32)

    suffix = path_obj.suffix.lower()
    if suffix in (".csv", ".txt"):
        A = np.loadtxt(path_obj, delimiter=",")
    elif suffix in (".h5", ".hdf5"):
        import h5py
        with h5py.File(path_obj, "r") as f:
            if "infor" in f:
                A = np.asarray(f["infor"])
            elif len(f.keys()) == 1:
                A = np.asarray(f[list(f.keys())[0]])
            else:
                raise ValueError("Cannot infer H5 matrix key from: %s" % path_obj)
    else:
        raise ValueError("Unsupported matrix format: %s" % path_obj)

    return (np.asarray(A) > 0.5).astype(np.float32)


def auto_load_dataset2(data_dir: str) -> Tuple[np.ndarray, str]:
    """Prefer the corrected 514x62 matrix used by the paper definition."""
    candidates = [
        Path(data_dir) / "Dataset2" / "514_62_circrna_disease_association_clean.csv",
        Path(data_dir) / "Dataset2" / "circRNA_cancer.h5",
        Path(data_dir) / "514_62_circrna_disease_association_clean.csv",
        Path(data_dir) / "circRNA_cancer.h5",
    ]

    for p in candidates:
        if p.exists():
            return load_matrix_from_path(str(p)), str(p)

    # Fall back to the existing v1 loader only after checking the corrected files.
    if hasattr(base, "auto_load_dataset2"):
        A, path = base.auto_load_dataset2(data_dir)
        return (np.asarray(A) > 0.5).astype(np.float32), str(path)

    raise FileNotFoundError(
        "Cannot find corrected Dataset2 matrix under %s" % data_dir
    )


# =============================================================================
# Exact Bi-SGTAR fold protocol
# =============================================================================


def make_bisgtar_folds(
    A: np.ndarray,
    n_folds: int = 5,
    split_seed: int = 100,
) -> List[Dict[str, np.ndarray]]:
    """Reproduce Bi-SGTAR main.py fold construction.

    Active Option-1 generates a zero fold but does not use it for evaluation.
    Consequently every fold uses all original zero entries as the training
    unknown/negative sampling pool.
    """
    A = (np.asarray(A) > 0.5).astype(np.float32)

    pos_rows, pos_cols = np.where(A == 1)
    zero_rows, zero_cols = np.where(A == 0)

    pos_list = list(zip(pos_rows.tolist(), pos_cols.tolist()))
    zero_list = list(zip(zero_rows.tolist(), zero_cols.tolist()))

    rng = random.Random(int(split_seed))
    rng.shuffle(pos_list)
    rng.shuffle(zero_list)

    pos_step = int(math.ceil(len(pos_list) / float(n_folds)))
    zero_step = int(math.ceil(len(zero_list) / float(n_folds)))

    all_zero = np.asarray(zero_list, dtype=np.int64).reshape(-1, 2)
    folds: List[Dict[str, np.ndarray]] = []

    for fold_id in range(n_folds):
        p0 = fold_id * pos_step
        p1 = (fold_id + 1) * pos_step
        z0 = fold_id * zero_step
        z1 = (fold_id + 1) * zero_step

        test_pos = np.asarray(pos_list[p0:p1], dtype=np.int64).reshape(-1, 2)
        test_zero = np.asarray(zero_list[z0:z1], dtype=np.int64).reshape(-1, 2)

        A_train = A.copy()
        if len(test_pos) > 0:
            A_train[test_pos[:, 0], test_pos[:, 1]] = 0.0

        train_pos = np.argwhere(A_train == 1).astype(np.int64)
        train_zero = all_zero.copy()

        # Leakage and consistency checks.
        assert len(train_pos) + len(test_pos) == int(A.sum())
        if len(test_pos) > 0:
            assert int(A_train[test_pos[:, 0], test_pos[:, 1]].sum()) == 0
            assert int(A[test_pos[:, 0], test_pos[:, 1]].sum()) == len(test_pos)
        if len(train_pos) > 0:
            assert int(A_train[train_pos[:, 0], train_pos[:, 1]].sum()) == len(train_pos)
        if len(test_zero) > 0:
            assert int(A[test_zero[:, 0], test_zero[:, 1]].sum()) == 0
        assert len(train_zero) == int(np.sum(A == 0))

        folds.append(
            {
                "fold": np.asarray(fold_id, dtype=np.int64),
                "A_train": A_train,
                "train_pos": train_pos,
                "train_zero": train_zero,
                "test_pos": test_pos,
                "test_zero": test_zero,
            }
        )

    return folds


# =============================================================================
# Reuse the exact v1 model and optimizer construction
# =============================================================================


def _find_assignment_expression(function: Any, target_name: str) -> ast.AST:
    """Extract the RHS expression assigned to `target_name` in a function."""
    source = textwrap.dedent(inspect.getsource(function))
    tree = ast.parse(source)

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == target_name:
                    return node.value
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == target_name:
                return node.value

    raise RuntimeError(
        "Could not find assignment to `%s` in %s" %
        (target_name, function.__name__)
    )


def _evaluate_expression(expr: ast.AST, local_env: Dict[str, Any]) -> Any:
    """Evaluate an extracted source expression using the v1 module globals."""
    global_env = dict(base.__dict__)
    global_env.update({"torch": torch, "nn": nn, "F": F, "np": np})
    code = compile(ast.Expression(body=expr), "<v1-introspection>", "eval")
    return eval(code, global_env, local_env)


def inherit_v1_argument_defaults(args: argparse.Namespace) -> argparse.Namespace:
    """Fill v4 Namespace fields required by the original v1 model constructor.

    The v4 CLI intentionally exposes only parameters relevant to this experiment,
    while the model-construction expression inside rrim_backbone.py may
    reference additional v1 arguments (for example ``tensor_rank``).  We obtain
    their exact defaults from the local v1 parser instead of duplicating or
    guessing them.  Existing v4 values are never overwritten, except when an
    exposed compatibility option is explicitly left as ``None``.
    """
    inherited = {}

    if hasattr(base, "parse_args") and callable(base.parse_args):
        old_argv = list(sys.argv)
        try:
            # Parse only v1 defaults; do not feed the v4 command line to v1.
            sys.argv = [old_argv[0]]
            v1_defaults = base.parse_args()
        except SystemExit as exc:
            raise RuntimeError(
                "Could not obtain default arguments from "
                "rrim_backbone.parse_args()."
            ) from exc
        finally:
            sys.argv = old_argv

        for name, value in vars(v1_defaults).items():
            if (not hasattr(args, name)) or getattr(args, name) is None:
                setattr(args, name, value)
                inherited[name] = value

    # Safety fallback for older v1 files without parse_args().  The fallback is
    # used only if the attribute is still unavailable after the step above.
    fallback_defaults = {
        "tensor_rank": 32,
    }
    for name, value in fallback_defaults.items():
        if (not hasattr(args, name)) or getattr(args, name) is None:
            setattr(args, name, value)
            inherited[name] = value

    if inherited:
        print("Inherited v1-only arguments:")
        for name in sorted(inherited):
            print("  %s: %r" % (name, inherited[name]))

    return args


def _missing_args_in_expression(expr: ast.AST, args: argparse.Namespace) -> List[str]:
    """Return args.<name> fields referenced by an AST expression but absent."""
    required = set()
    for node in ast.walk(expr):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "args"
        ):
            required.add(node.attr)
    return sorted(name for name in required if not hasattr(args, name))


def build_v1_model(
    args: argparse.Namespace,
    n_circ: int,
    n_dis: int,
    device: torch.device,
) -> nn.Module:
    """Instantiate the exact model expression used by v1 train_one_fold."""
    expr = _find_assignment_expression(base.train_one_fold, "model")
    missing = _missing_args_in_expression(expr, args)
    if missing:
        raise AttributeError(
            "The v4 Namespace is missing v1 model arguments: %s. "
            "These fields are referenced by the exact model constructor in "
            "rrim_backbone.py." % ", ".join(missing)
        )

    model = _evaluate_expression(
        expr,
        {
            "args": args,
            "n_circ": n_circ,
            "n_dis": n_dis,
            "device": device,
        },
    )

    if not isinstance(model, nn.Module):
        raise TypeError(
            "The extracted v1 model expression did not return nn.Module: %r" %
            type(model)
        )

    return model.to(device)


def build_v1_optimizer(
    model: nn.Module,
    args: argparse.Namespace,
) -> torch.optim.Optimizer:
    """Reuse the optimizer expression used by v1, with a safe fallback."""
    try:
        expr = _find_assignment_expression(base.train_one_fold, "optimizer")
        optimizer = _evaluate_expression(expr, {"model": model, "args": args})
        if isinstance(optimizer, torch.optim.Optimizer):
            return optimizer
    except Exception as exc:
        print("[warning] Could not reuse v1 optimizer expression:", repr(exc))

    return torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )


def _extract_logits_aux(output: Any) -> Tuple[torch.Tensor, Any]:
    """Normalize common model forward return formats."""
    if torch.is_tensor(output):
        return output.reshape(-1), None

    if isinstance(output, (tuple, list)):
        if len(output) == 0:
            raise RuntimeError("Model forward returned an empty tuple/list")
        logits = output[0]
        aux = output[1] if len(output) > 1 else None
        if not torch.is_tensor(logits):
            raise TypeError("First model output is not a tensor")
        return logits.reshape(-1), aux

    if isinstance(output, dict):
        for key in ("logits", "score", "scores", "pred", "prediction"):
            if key in output and torch.is_tensor(output[key]):
                return output[key].reshape(-1), output

    raise TypeError("Unsupported model forward output type: %r" % type(output))


def forward_logits(
    model: nn.Module,
    A_t: torch.Tensor,
    pairs_t: torch.Tensor,
) -> Tuple[torch.Tensor, Any]:
    """Call the v1 model without altering its architecture."""
    output = model(A_t, pairs_t)
    return _extract_logits_aux(output)


def compute_v1_graph_loss(aux: Any, device: torch.device) -> torch.Tensor:
    """Evaluate the graph-loss expression used by v1 when available.

    The graph loss is kept as an optional, very small regularizer. If the v1
    source cannot be inspected safely, this function returns zero and prints a
    warning once in the training log.
    """
    if aux is None:
        return torch.zeros((), dtype=torch.float32, device=device)

    try:
        expr = _find_assignment_expression(base.train_one_fold, "graph_loss")
        value = _evaluate_expression(expr, {"aux": aux})
        if torch.is_tensor(value):
            return value
    except Exception:
        pass

    # Common fallback used by v1/v2-style implementations.
    if hasattr(base, "graph_consistency_loss"):
        try:
            value = base.graph_consistency_loss(aux)
            if torch.is_tensor(value):
                return value
        except Exception:
            pass

    return torch.zeros((), dtype=torch.float32, device=device)


# =============================================================================
# Sampling and column-wise listwise objective
# =============================================================================


def sample_coords(
    coords: np.ndarray,
    n: int,
    rng: np.random.RandomState,
    replace: bool = False,
) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.int64).reshape(-1, 2)
    if n <= 0 or len(coords) == 0:
        return coords[:0].copy()

    use_replace = bool(replace or n > len(coords))
    idx = rng.choice(len(coords), size=int(n), replace=use_replace)
    return coords[idx].astype(np.int64)


def build_masked_epoch_matrix(
    A_base: np.ndarray,
    train_pos: np.ndarray,
    mask_ratio: float,
    rng: np.random.RandomState,
) -> Tuple[np.ndarray, np.ndarray]:
    """Remove a random subset of training positives from the model input."""
    n_mask = int(round(len(train_pos) * float(mask_ratio)))
    n_mask = max(1, min(n_mask, len(train_pos))) if len(train_pos) > 0 else 0
    mask_pos = sample_coords(train_pos, n_mask, rng, replace=False)

    A_epoch = np.asarray(A_base, dtype=np.float32).copy()
    if len(mask_pos) > 0:
        A_epoch[mask_pos[:, 0], mask_pos[:, 1]] = 0.0

    assert int(A_epoch[mask_pos[:, 0], mask_pos[:, 1]].sum()) == 0
    return A_epoch, mask_pos


def build_column_pair_block(
    mask_pos: np.ndarray,
    n_circ: int,
    device: torch.device,
) -> Tuple[torch.Tensor, np.ndarray]:
    """Build all-circRNA candidate pairs for diseases containing masked edges."""
    if len(mask_pos) == 0:
        empty = torch.empty((0, 2), dtype=torch.long, device=device)
        return empty, np.asarray([], dtype=np.int64)

    diseases = np.unique(mask_pos[:, 1]).astype(np.int64)
    circ_ids = np.arange(n_circ, dtype=np.int64)

    blocks = []
    for disease in diseases:
        block = np.column_stack(
            [circ_ids, np.full(n_circ, disease, dtype=np.int64)]
        )
        blocks.append(block)

    pairs = np.concatenate(blocks, axis=0).astype(np.int64)
    return torch.tensor(pairs, dtype=torch.long, device=device), diseases


def column_listwise_loss(
    column_logits: torch.Tensor,
    diseases: np.ndarray,
    mask_pos: np.ndarray,
    A_epoch: np.ndarray,
    n_circ: int,
    temperature: float,
) -> torch.Tensor:
    """Disease-wise multi-positive listwise softmax loss.

    For a disease j, candidates are all circRNAs whose A_epoch[:, j] is zero.
    Observed training positives are excluded. Dynamically masked positives form
    the positive set. The loss is:

        logsumexp(candidate scores / tau)
        - logsumexp(masked-positive scores / tau)

    averaged across diseases. This supports multiple masked positives in the
    same disease without labelling one masked positive as a negative of another.
    """
    if len(diseases) == 0 or column_logits.numel() == 0:
        return column_logits.new_zeros(())

    if temperature <= 0:
        raise ValueError("temperature must be > 0")

    logits_matrix = column_logits.reshape(len(diseases), n_circ)
    losses: List[torch.Tensor] = []

    for row_id, disease in enumerate(diseases.tolist()):
        scores = logits_matrix[row_id] / float(temperature)

        candidate_np = (A_epoch[:, disease] < 0.5)
        positive_circ = np.unique(mask_pos[mask_pos[:, 1] == disease, 0])

        if len(positive_circ) == 0:
            continue

        # Every dynamically masked positive must be in the candidate set.
        if not np.all(candidate_np[positive_circ]):
            raise AssertionError("A masked positive was not removed from A_epoch")

        candidate_idx = torch.tensor(
            np.where(candidate_np)[0], dtype=torch.long, device=scores.device
        )
        positive_idx = torch.tensor(
            positive_circ, dtype=torch.long, device=scores.device
        )

        candidate_scores = scores[candidate_idx]
        positive_scores = scores[positive_idx]

        if candidate_scores.numel() == 0 or positive_scores.numel() == 0:
            continue

        # Stable multi-positive listwise objective.
        loss_j = torch.logsumexp(candidate_scores, dim=0) - torch.logsumexp(
            positive_scores, dim=0
        )
        losses.append(loss_j)

    if not losses:
        return column_logits.new_zeros(())

    return torch.stack(losses).mean()


def effective_lambda_col(
    epoch: int,
    lambda_col: float,
    start_epoch: int,
    ramp_epochs: int,
) -> float:
    """Optional linear warm-up for the listwise objective."""
    if epoch < start_epoch or lambda_col <= 0:
        return 0.0
    if ramp_epochs <= 0:
        return float(lambda_col)

    progress = (epoch - start_epoch + 1) / float(ramp_epochs)
    return float(lambda_col) * min(1.0, max(0.0, progress))


# =============================================================================
# Bi-SGTAR Option-1 evaluation
# =============================================================================


def option1_curves(
    score_matrix: np.ndarray,
    roc_matrix: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Reproduce official Bi-SGTAR metrics.py Option-1 arrays."""
    sort_index = np.argsort(-score_matrix, axis=0)
    sorted_labels = np.take_along_axis(roc_matrix, sort_index, axis=0)

    n_circ = sorted_labels.shape[0]
    tpr_list: List[float] = []
    fpr_list: List[float] = []
    recall_list: List[float] = []
    precision_list: List[float] = []
    accuracy_list: List[float] = []
    f1_list: List[float] = []

    for cutoff in range(n_circ):
        positive_block = sorted_labels[: cutoff + 1, :]
        negative_block = sorted_labels[cutoff + 1 :, :]

        tp = float(np.sum(positive_block == 1))
        fp = float(np.sum(positive_block == 0))
        tn = float(np.sum(negative_block == 0))
        fn = float(np.sum(negative_block == 1))

        tpr = tp / (tp + fn)
        fpr = fp / (fp + tn)
        precision = tp / (tp + fp)
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        f1_denom = 2.0 * tp + fp + fn
        f1 = 0.0 if f1_denom == 0 else 2.0 * tp / f1_denom

        tpr_list.append(tpr)
        fpr_list.append(fpr)
        recall_list.append(tpr)
        precision_list.append(precision)
        accuracy_list.append(accuracy)
        f1_list.append(f1)

    return {
        "tpr": np.asarray(tpr_list, dtype=np.float64),
        "fpr": np.asarray(fpr_list, dtype=np.float64),
        "recall": np.asarray(recall_list, dtype=np.float64),
        "precision": np.asarray(precision_list, dtype=np.float64),
        "accuracy": np.asarray(accuracy_list, dtype=np.float64),
        "F1": np.asarray(f1_list, dtype=np.float64),
        "sorted_labels": sorted_labels,
    }


def column_topk_metrics(
    sorted_labels: np.ndarray,
    topk_values: Sequence[int],
) -> Dict[str, float]:
    total_pos = int(np.sum(sorted_labels == 1))
    n_circ = sorted_labels.shape[0]
    metrics: Dict[str, float] = {}

    for k in topk_values:
        kk = min(int(k), n_circ)
        top = sorted_labels[:kk, :]
        tp = int(np.sum(top == 1))
        fp = int(np.sum(top == 0))

        precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / float(total_pos) if total_pos > 0 else 0.0

        discounts = 1.0 / np.log2(np.arange(2, kk + 2, dtype=np.float64))
        dcg = float(np.sum((top == 1).astype(np.float64) * discounts[:, None]))

        idcg = 0.0
        for col in range(sorted_labels.shape[1]):
            n_pos_col = int(np.sum(sorted_labels[:, col] == 1))
            ideal_hits = min(n_pos_col, kk)
            if ideal_hits > 0:
                idcg += float(np.sum(discounts[:ideal_hits]))

        ndcg = dcg / idcg if idcg > 0 else 0.0

        metrics["Top@%d" % k] = float(tp)
        metrics["Precision@%d" % k] = float(precision)
        metrics["Recall@%d" % k] = float(recall)
        metrics["NDCG@%d" % k] = float(ndcg)

    return metrics


@torch.no_grad()
def predict_full_matrix(
    model: nn.Module,
    A_train: np.ndarray,
    device: torch.device,
    chunk_size: int,
) -> np.ndarray:
    model.eval()
    n_circ, n_dis = A_train.shape

    all_pairs = np.asarray(
        [(i, j) for j in range(n_dis) for i in range(n_circ)],
        dtype=np.int64,
    )
    A_t = torch.tensor(A_train, dtype=torch.float32, device=device)

    outputs: List[np.ndarray] = []
    for start in range(0, len(all_pairs), int(chunk_size)):
        pairs_t = torch.tensor(
            all_pairs[start : start + int(chunk_size)],
            dtype=torch.long,
            device=device,
        )
        logits, _ = forward_logits(model, A_t, pairs_t)
        outputs.append(logits.detach().cpu().numpy())

    flat_scores = np.concatenate(outputs, axis=0)

    # all_pairs is ordered disease-major, then circRNA.
    return flat_scores.reshape(n_dis, n_circ).T


def evaluate_fold_option1(
    model: nn.Module,
    A_train: np.ndarray,
    A_full: np.ndarray,
    device: torch.device,
    topk_values: Sequence[int],
    chunk_size: int,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    score_matrix = predict_full_matrix(
        model=model,
        A_train=A_train,
        device=device,
        chunk_size=chunk_size,
    )

    roc_matrix = A_train + A_full
    train_mask = roc_matrix == 2

    finite_min = float(np.min(score_matrix[np.isfinite(score_matrix)]))
    score_matrix = score_matrix.copy()
    score_matrix[train_mask] = finite_min - 100.0

    curves = option1_curves(score_matrix, roc_matrix)

    fold_auc = float(np.trapz(curves["tpr"], curves["fpr"]))
    fold_aupr = float(np.trapz(curves["precision"], curves["recall"]))

    metrics: Dict[str, float] = {
        "accuracy": float(np.mean(curves["accuracy"])),
        "recall": float(np.mean(curves["recall"])),
        "precision": float(np.mean(curves["precision"])),
        "F1": float(np.mean(curves["F1"])),
        "AUC": fold_auc,
        "AUPR": fold_aupr,
    }
    metrics.update(column_topk_metrics(curves["sorted_labels"], topk_values))
    return metrics, curves


# =============================================================================
# Training
# =============================================================================


def train_one_fold(
    fold_id: int,
    fold_data: Dict[str, np.ndarray],
    A_full: np.ndarray,
    n_circ: int,
    n_dis: int,
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[nn.Module, Dict[str, float], Dict[str, np.ndarray]]:
    """Train one fold using v1 + disease-wise listwise ranking."""
    fold_seed = int(args.seed) + int(fold_id) * 1009
    set_seed(fold_seed)
    rng = np.random.RandomState(fold_seed)

    A_base = np.asarray(fold_data["A_train"], dtype=np.float32)
    train_pos = np.asarray(fold_data["train_pos"], dtype=np.int64)
    train_zero = np.asarray(fold_data["train_zero"], dtype=np.int64)

    model = build_v1_model(args, n_circ, n_dis, device)
    optimizer = build_v1_optimizer(model, args)

    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_loss = float("inf")
    bad_epochs = 0
    epochs_ran = 0

    for epoch in range(1, int(args.epochs) + 1):
        epochs_ran = epoch
        model.train()

        A_epoch, mask_pos = build_masked_epoch_matrix(
            A_base=A_base,
            train_pos=train_pos,
            mask_ratio=args.mask_ratio,
            rng=rng,
        )

        n_neg = int(max(1, round(len(train_pos) * float(args.neg_ratio))))
        neg_pairs = sample_coords(train_zero, n_neg, rng, replace=False)

        # v1 BCE uses every fold-training positive, including masked positives.
        main_pairs = np.concatenate([train_pos, neg_pairs], axis=0).astype(np.int64)
        main_labels = np.concatenate(
            [
                np.ones(len(train_pos), dtype=np.float32),
                np.zeros(len(neg_pairs), dtype=np.float32),
            ],
            axis=0,
        )

        A_t = torch.tensor(A_epoch, dtype=torch.float32, device=device)
        main_pairs_t = torch.tensor(main_pairs, dtype=torch.long, device=device)
        labels_t = torch.tensor(main_labels, dtype=torch.float32, device=device)

        lambda_col_now = effective_lambda_col(
            epoch=epoch,
            lambda_col=args.lambda_col,
            start_epoch=args.col_start_epoch,
            ramp_epochs=args.col_ramp_epochs,
        )

        if lambda_col_now > 0 and len(mask_pos) > 0:
            col_pairs_t, col_diseases = build_column_pair_block(
                mask_pos=mask_pos,
                n_circ=n_circ,
                device=device,
            )
            combined_pairs_t = torch.cat([main_pairs_t, col_pairs_t], dim=0)
            combined_logits, aux = forward_logits(model, A_t, combined_pairs_t)

            main_logits = combined_logits[: len(main_pairs)]
            col_logits = combined_logits[len(main_pairs) :]

            col_loss = column_listwise_loss(
                column_logits=col_logits,
                diseases=col_diseases,
                mask_pos=mask_pos,
                A_epoch=A_epoch,
                n_circ=n_circ,
                temperature=args.col_temperature,
            )
        else:
            main_logits, aux = forward_logits(model, A_t, main_pairs_t)
            col_loss = main_logits.new_zeros(())
            col_diseases = np.asarray([], dtype=np.int64)

        bce_loss = F.binary_cross_entropy_with_logits(main_logits, labels_t)

        if float(args.lambda_graph) > 0:
            graph_loss = compute_v1_graph_loss(aux, device)
        else:
            graph_loss = main_logits.new_zeros(())

        loss = (
            bce_loss
            + float(args.lambda_graph) * graph_loss
            + float(lambda_col_now) * col_loss
        )

        if not torch.isfinite(loss):
            raise FloatingPointError(
                "Non-finite loss at fold %d epoch %d: %s" %
                (fold_id + 1, epoch, str(loss.detach().cpu().item()))
            )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        if float(args.grad_clip) > 0:
            nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))

        optimizer.step()

        loss_value = float(loss.detach().cpu().item())
        if loss_value < best_loss - 1e-8:
            best_loss = loss_value
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1

        if int(args.print_every) > 0 and (
            epoch == 1 or epoch % int(args.print_every) == 0
        ):
            print(
                "    epoch %04d | loss=%.6f | bce=%.6f | col=%.6f "
                "| lambda_col=%.6f | graph=%.6f | neg=%d | mask=%d "
                "| col_diseases=%d"
                % (
                    epoch,
                    loss_value,
                    float(bce_loss.detach().cpu().item()),
                    float(col_loss.detach().cpu().item()),
                    float(lambda_col_now),
                    float(graph_loss.detach().cpu().item()),
                    len(neg_pairs),
                    len(mask_pos),
                    len(col_diseases),
                )
            )

        if int(args.patience) > 0 and bad_epochs >= int(args.patience):
            print(
                "    early stop at epoch %d, best train objective=%.6f" %
                (epoch, best_loss)
            )
            break

    if args.select_model == "best_train_loss" and best_state is not None:
        model.load_state_dict(best_state)

    metrics, curves = evaluate_fold_option1(
        model=model,
        A_train=A_base,
        A_full=A_full,
        device=device,
        topk_values=args.topk_values,
        chunk_size=args.eval_chunk_size,
    )

    metrics["best_train_loss"] = float(best_loss)
    metrics["epochs_ran"] = float(epochs_ran)
    return model, metrics, curves


# =============================================================================
# Summaries and CLI
# =============================================================================


def summarize_fold_scalars(
    fold_metrics: List[Dict[str, float]],
) -> Dict[str, Dict[str, float]]:
    keys = []
    for key, value in fold_metrics[0].items():
        if isinstance(value, (int, float, np.integer, np.floating)):
            if key not in ("best_train_loss", "epochs_ran"):
                keys.append(key)

    summary: Dict[str, Dict[str, float]] = {}
    for key in keys:
        values = np.asarray([m[key] for m in fold_metrics], dtype=np.float64)
        summary[key] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
        }
    return summary


def aggregate_option1_curves(
    fold_curves: List[Dict[str, np.ndarray]],
) -> Tuple[Dict[str, np.ndarray], float, float]:
    mean_curves = {
        key: np.mean(np.stack([c[key] for c in fold_curves], axis=0), axis=0)
        for key in ("tpr", "fpr", "recall", "precision", "accuracy", "F1")
    }

    auc = float(np.trapz(mean_curves["tpr"], mean_curves["fpr"]))
    aupr = float(np.trapz(mean_curves["precision"], mean_curves["recall"]))
    return mean_curves, auc, aupr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NTGL-CDA Bi-SGTAR-compatible disease-wise ranking protocol"
    )

    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--matrix", type=str, default="auto")
    parser.add_argument(
        "--out_dir",
        type=str,
        default="results/NTGL-CDA_bisgtar_seed1",
    )

    parser.add_argument("--seed", type=int, default=1,
                        help="Model/training seed, not fold seed")
    parser.add_argument("--split_seed", type=int, default=100,
                        help="Bi-SGTAR main.py fold seed")
    parser.add_argument("--folds", type=int, default=5)

    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument(
        "--select_model",
        type=str,
        default="final",
        choices=("final", "best_train_loss"),
    )

    # Keep the v1 argument names so its original model constructor expression
    # can be evaluated unchanged.
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--topk_c", type=int, default=20)
    parser.add_argument("--topk_d", type=int, default=10)
    parser.add_argument(
        "--tensor_rank",
        type=int,
        default=None,
        help=(
            "Tensor-interaction rank used by the original v1 model. "
            "When omitted, inherit the exact default from v1 parse_args()."
        ),
    )
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--edge_dropout", type=float, default=0.1)

    parser.add_argument("--mask_ratio", type=float, default=0.15)
    parser.add_argument("--neg_ratio", type=float, default=5.0)
    parser.add_argument("--hard_ratio", type=float, default=0.0,
                        help="Reserved for CLI compatibility; v4 first-stage uses no hard negatives")
    parser.add_argument("--hard_start", type=int, default=180)
    parser.add_argument("--hard_pool", type=int, default=6000)

    parser.add_argument("--lambda_graph", type=float, default=1e-4)

    # New protocol-aligned objective.
    parser.add_argument("--lambda_col", type=float, default=0.05)
    parser.add_argument("--col_temperature", type=float, default=0.2)
    parser.add_argument("--col_start_epoch", type=int, default=1)
    parser.add_argument("--col_ramp_epochs", type=int, default=50)

    parser.add_argument("--grad_clip", type=float, default=5.0)
    parser.add_argument("--eval_chunk_size", type=int, default=4096)
    parser.add_argument("--print_every", type=int, default=20)
    parser.add_argument("--rank_topk", type=str, default="10,20,50,100,200")
    parser.add_argument("--cpu", action="store_true")

    return parser.parse_args()


def main() -> None:
    args = inherit_v1_argument_defaults(parse_args())
    args.topk_values = sorted(
        set(int(x.strip()) for x in args.rank_topk.split(",") if x.strip())
    )
    if not args.topk_values:
        raise ValueError("--rank_topk cannot be empty")

    set_seed(int(args.seed))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path("logs").mkdir(exist_ok=True)

    if args.matrix == "auto":
        A, matrix_path = auto_load_dataset2(args.data_dir)
    else:
        A = load_matrix_from_path(args.matrix)
        matrix_path = args.matrix

    A = (np.asarray(A) > 0.5).astype(np.float32)
    n_circ, n_dis = A.shape
    positives = int(A.sum())
    zeros = int(np.sum(A == 0))
    sparsity = 1.0 - positives / float(A.size)

    use_cuda = torch.cuda.is_available() and not args.cpu
    device = torch.device("cuda" if use_cuda else "cpu")

    print("=" * 100)
    print("NTGL-CDA Bi-SGTAR-compatible column-wise ranking")
    print("Working directory:", os.getcwd())
    print("torch:", torch.__version__)
    print("cuda available:", torch.cuda.is_available())
    print("use cuda:", use_cuda)
    if use_cuda:
        print("GPU:", torch.cuda.get_device_name(0))
    print("=" * 100)
    print("Dataset2 matrix check")
    print("path:", matrix_path)
    print("shape:", A.shape)
    print("positives:", positives)
    print("zeros:", zeros)
    print("sparsity:", sparsity)
    print("=" * 100)

    # The formal Dataset2 benchmark is 514x62 with 647 associations. Do not
    # silently accept the repository-literal erroneous 514x63 CSV.
    if A.shape != (514, 62) or positives != 647:
        raise ValueError(
            "Formal Dataset2 requires shape (514, 62) and 647 positives; "
            "received shape %s and %d positives. Use the corrected clean CSV "
            "or circRNA_cancer.h5." % (str(A.shape), positives)
        )

    print("Configuration")
    print("model source: rrim_backbone.py")
    print("split_seed:", args.split_seed)
    print("model_seed:", args.seed)
    print("mask_ratio:", args.mask_ratio)
    print("neg_ratio:", args.neg_ratio)
    print("tensor_rank:", args.tensor_rank)
    print("lambda_graph:", args.lambda_graph)
    print("lambda_col:", args.lambda_col)
    print("col_temperature:", args.col_temperature)
    print("col_start_epoch:", args.col_start_epoch)
    print("col_ramp_epochs:", args.col_ramp_epochs)
    print("=" * 100)

    folds = make_bisgtar_folds(
        A=A,
        n_folds=int(args.folds),
        split_seed=int(args.split_seed),
    )

    print("Bi-SGTAR exact split check")
    print("positive fold sizes:", [len(f["test_pos"]) for f in folds])
    print("zero fold sizes:", [len(f["test_zero"]) for f in folds])
    print("all-zero candidate pool sizes:", [len(f["train_zero"]) for f in folds])
    print("=" * 100)

    fold_metrics: List[Dict[str, float]] = []
    fold_curves: List[Dict[str, np.ndarray]] = []
    start_time = time.time()

    for fold_id, fold_data in enumerate(folds):
        print("\nFold %d/%d" % (fold_id + 1, len(folds)))
        print(
            "  train positives: %d test positives: %d" %
            (len(fold_data["train_pos"]), len(fold_data["test_pos"]))
        )
        print(
            "  train zeros: %d test-zero slice: %d" %
            (len(fold_data["train_zero"]), len(fold_data["test_zero"]))
        )

        model, metrics, curves = train_one_fold(
            fold_id=fold_id,
            fold_data=fold_data,
            A_full=A,
            n_circ=n_circ,
            n_dis=n_dis,
            args=args,
            device=device,
        )

        fold_metrics.append(metrics)
        fold_curves.append(curves)

        torch.save(model.state_dict(), out_dir / ("fold_%d_model.pt" % fold_id))

        print(
            "  Fold result | accuracy:%.4f, recall:%.4f, precision:%.4f, "
            "F1:%.4f, AUC:%.4f, AUPR:%.4f"
            % (
                metrics["accuracy"],
                metrics["recall"],
                metrics["precision"],
                metrics["F1"],
                metrics["AUC"],
                metrics["AUPR"],
            )
        )

        rank_parts = []
        for k in args.topk_values:
            rank_parts.extend(
                [
                    "Top@%d:%.1f" % (k, metrics["Top@%d" % k]),
                    "Precision@%d:%.4f" % (k, metrics["Precision@%d" % k]),
                    "Recall@%d:%.4f" % (k, metrics["Recall@%d" % k]),
                    "NDCG@%d:%.4f" % (k, metrics["NDCG@%d" % k]),
                ]
            )
        print("  Ranking | " + ", ".join(rank_parts))

    scalar_summary = summarize_fold_scalars(fold_metrics)
    mean_curves, official_auc, official_aupr = aggregate_option1_curves(fold_curves)

    # Official Option-1 values replace the fold-mean values in the primary
    # summary, while fold variability is retained as an informative SD.
    scalar_summary["AUC"]["mean"] = official_auc
    scalar_summary["AUPR"]["mean"] = official_aupr

    print("\n[Bi-SGTAR-compatible aggregation]")
    print("curve-averaged AUC : %.6f" % official_auc)
    print("curve-averaged AUPR: %.6f" % official_aupr)
    print(
        "fold sizes were generated by random.Random(%d) + ceil slicing; "
        "all original zeros were used in Option-1 evaluation." % args.split_seed
    )

    print("\n" + "=" * 100)
    print("The average values")
    print(
        "accuracy:%.4f±%.4f,recall:%.4f±%.4f,precision:%.4f±%.4f,F1:%.4f±%.4f"
        % (
            scalar_summary["accuracy"]["mean"], scalar_summary["accuracy"]["std"],
            scalar_summary["recall"]["mean"], scalar_summary["recall"]["std"],
            scalar_summary["precision"]["mean"], scalar_summary["precision"]["std"],
            scalar_summary["F1"]["mean"], scalar_summary["F1"]["std"],
        )
    )
    print(
        "AUC:%.4f±%.4f,AUPR:%.4f±%.4f"
        % (
            scalar_summary["AUC"]["mean"], scalar_summary["AUC"]["std"],
            scalar_summary["AUPR"]["mean"], scalar_summary["AUPR"]["std"],
        )
    )

    print("\nRanking metrics")
    for k in args.topk_values:
        print(
            "Top@%d:%.2f±%.2f,Precision@%d:%.4f±%.4f,"
            "Recall@%d:%.4f±%.4f,NDCG@%d:%.4f±%.4f"
            % (
                k, scalar_summary["Top@%d" % k]["mean"], scalar_summary["Top@%d" % k]["std"],
                k, scalar_summary["Precision@%d" % k]["mean"], scalar_summary["Precision@%d" % k]["std"],
                k, scalar_summary["Recall@%d" % k]["mean"], scalar_summary["Recall@%d" % k]["std"],
                k, scalar_summary["NDCG@%d" % k]["mean"], scalar_summary["NDCG@%d" % k]["std"],
            )
        )

    elapsed = time.time() - start_time
    print("Total time: %.2f seconds" % elapsed)
    print("=" * 100)

    np.savez_compressed(
        out_dir / "bisgtar_option1_curves.npz",
        mean_tpr=mean_curves["tpr"],
        mean_fpr=mean_curves["fpr"],
        mean_recall=mean_curves["recall"],
        mean_precision=mean_curves["precision"],
        mean_accuracy=mean_curves["accuracy"],
        mean_f1=mean_curves["F1"],
        fold_tpr=np.stack([c["tpr"] for c in fold_curves], axis=0),
        fold_fpr=np.stack([c["fpr"] for c in fold_curves], axis=0),
        fold_recall=np.stack([c["recall"] for c in fold_curves], axis=0),
        fold_precision=np.stack([c["precision"] for c in fold_curves], axis=0),
    )

    protocol_manifest = {
        "matrix_path": str(matrix_path),
        "matrix_shape": [int(n_circ), int(n_dis)],
        "positives": positives,
        "zeros": zeros,
        "split_seed": int(args.split_seed),
        "model_seed": int(args.seed),
        "fold_positive_sizes": [int(len(f["test_pos"])) for f in folds],
        "fold_zero_slice_sizes": [int(len(f["test_zero"])) for f in folds],
        "all_zero_candidate_pool": zeros,
        "evaluator": "Bi-SGTAR main.py active Evaluation Option-1",
        "training_objective": "v1 sampled BCE + masked disease-wise multi-positive listwise ranking",
    }

    with open(out_dir / "bisgtar_protocol_manifest.json", "w", encoding="utf-8") as f:
        json.dump(protocol_manifest, f, indent=2, ensure_ascii=False)

    payload = {
        "args": vars(args),
        "matrix_path": str(matrix_path),
        "matrix_shape": [int(n_circ), int(n_dis)],
        "positives": positives,
        "zeros": zeros,
        "sparsity": sparsity,
        "fold_metrics": fold_metrics,
        "summary": scalar_summary,
        "bisgtar_option1": {
            "curve_averaged_AUC": official_auc,
            "curve_averaged_AUPR": official_aupr,
        },
        "protocol_manifest": protocol_manifest,
        "total_time_seconds": elapsed,
    }

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print("Saved summary to:", out_dir / "summary.json")


if __name__ == "__main__":
    main()
