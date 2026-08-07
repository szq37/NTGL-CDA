#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NTGL-CDA nested validation, early stopping, and fresh outer refit.

This script changes the *model-selection protocol*, not the mother architecture.
It keeps the exact frozen mother model, dynamic positive masking, sampled BCE,
and Bi-SGTAR outer five-fold Option-1 evaluation.  Within every outer training
fold it creates an inner validation split, selects the best epoch using only
that inner validation set, then reinitializes and refits the mother model on all
outer-training positives for the selected number of epochs.  The outer test
fold is evaluated exactly once after refitting.

Required files in the same directory
------------------------------------
    bisgtar_protocol.py
    rrim_backbone.py

Formal benchmark
----------------
    Dataset2 clean matrix: 514 x 62, 647 positive associations.
    Outer split: Bi-SGTAR random.Random(100) + ceil slicing.
    Outer evaluation: Bi-SGTAR active Option-1, curve averaging then integration.

Leakage policy
--------------
1. Outer-test positive edges are never used in model input, loss, inner split,
   checkpoint selection, scheduler decisions, or refit epoch selection.
2. Inner validation uses only positives drawn from the outer-training fold.
3. The fixed benchmark zero pool is used as the unknown/negative candidate
   pool, matching the Bi-SGTAR protocol.
4. After best-epoch selection, the model is reinitialized and trained on the
   complete outer-training fold for exactly the selected epoch count.

Python 3.8 and PyTorch 1.11 compatible.
"""

from __future__ import print_function

import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import bisgtar_protocol as mother
except ImportError as exc:
    raise ImportError(
        "Could not import bisgtar_protocol.py. The nested-ES runner "
        "deliberately reuses the frozen NTGL-CDA model and its exact "
        "Bi-SGTAR evaluator."
    ) from exc


# =============================================================================
# Small compatibility helpers
# =============================================================================


def set_seed(seed: int) -> None:
    if hasattr(mother, "set_seed"):
        mother.set_seed(int(seed))
        return

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def inherit_mother_defaults(args: argparse.Namespace) -> argparse.Namespace:
    if hasattr(mother, "inherit_v1_argument_defaults"):
        return mother.inherit_v1_argument_defaults(args)
    return args


def load_matrix(path: str, data_dir: str) -> Tuple[np.ndarray, str]:
    if path == "auto":
        if not hasattr(mother, "auto_load_dataset2"):
            raise AttributeError(
                "The frozen mother module has no auto_load_dataset2(). "
                "Pass --matrix explicitly."
            )
        A, matrix_path = mother.auto_load_dataset2(data_dir)
    else:
        if not hasattr(mother, "load_matrix_from_path"):
            raise AttributeError(
                "The frozen mother module has no load_matrix_from_path()."
            )
        A = mother.load_matrix_from_path(path)
        matrix_path = path

    A = (np.asarray(A) > 0.5).astype(np.float32)
    return A, str(matrix_path)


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
    indices = rng.choice(len(coords), size=int(n), replace=use_replace)
    return coords[indices].astype(np.int64)


def set_optimizer_lr(
    optimizer: torch.optim.Optimizer,
    lr: float,
) -> None:
    for group in optimizer.param_groups:
        group["lr"] = float(lr)


def get_optimizer_lr(optimizer: torch.optim.Optimizer) -> float:
    if not optimizer.param_groups:
        raise RuntimeError("Optimizer contains no parameter groups")
    return float(optimizer.param_groups[0]["lr"])


def safe_float(value: Any) -> float:
    if torch.is_tensor(value):
        return float(value.detach().cpu().item())
    return float(value)


# =============================================================================
# Inner split construction
# =============================================================================


def _target_inner_val_size(n_positive: int, ratio: float) -> int:
    if not 0.0 < float(ratio) < 1.0:
        raise ValueError("--inner_val_ratio must be strictly between 0 and 1")
    if n_positive < 2:
        raise ValueError("At least two outer-training positives are required")

    n_val = int(round(n_positive * float(ratio)))
    n_val = max(1, min(n_val, n_positive - 1))
    return n_val


def random_inner_split(
    outer_train_pos: np.ndarray,
    val_ratio: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    positives = np.asarray(outer_train_pos, dtype=np.int64).reshape(-1, 2)
    n_val = _target_inner_val_size(len(positives), val_ratio)

    rng = np.random.RandomState(int(seed))
    order = rng.permutation(len(positives))
    val_idx = order[:n_val]
    train_idx = order[n_val:]

    metadata = {
        "strategy": "random",
        "requested_validation_edges": int(n_val),
        "selected_validation_edges": int(n_val),
        "fallback_edges": 0,
    }
    return positives[train_idx].copy(), positives[val_idx].copy(), metadata


def degree_preserving_inner_split(
    A_outer_train: np.ndarray,
    outer_train_pos: np.ndarray,
    val_ratio: float,
    seed: int,
    minimum_remaining_degree: int = 1,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Greedily select validation edges while preserving endpoint support.

    The routine first selects only edges whose removal leaves at least
    ``minimum_remaining_degree`` positive edges at both endpoints.  If the
    requested validation size cannot be reached, remaining edges are sampled
    deterministically as a documented fallback.  The fallback guarantees a
    fixed validation size but may create cold nodes; its count is recorded.
    """
    A_outer_train = (np.asarray(A_outer_train) > 0.5).astype(np.float32)
    positives = np.asarray(outer_train_pos, dtype=np.int64).reshape(-1, 2)
    n_val = _target_inner_val_size(len(positives), val_ratio)

    row_degree = A_outer_train.sum(axis=1).astype(np.int64)
    col_degree = A_outer_train.sum(axis=0).astype(np.int64)

    rng = np.random.RandomState(int(seed))
    order = rng.permutation(len(positives))

    selected: List[int] = []
    selected_set = set()

    for idx in order.tolist():
        if len(selected) >= n_val:
            break
        circ, disease = positives[idx]
        if (
            row_degree[circ] - 1 >= int(minimum_remaining_degree)
            and col_degree[disease] - 1 >= int(minimum_remaining_degree)
        ):
            selected.append(idx)
            selected_set.add(idx)
            row_degree[circ] -= 1
            col_degree[disease] -= 1

    fallback_edges = 0
    if len(selected) < n_val:
        for idx in order.tolist():
            if idx in selected_set:
                continue
            selected.append(idx)
            selected_set.add(idx)
            fallback_edges += 1
            if len(selected) >= n_val:
                break

    val_idx = np.asarray(selected, dtype=np.int64)
    train_idx = np.asarray(
        [idx for idx in range(len(positives)) if idx not in selected_set],
        dtype=np.int64,
    )

    metadata = {
        "strategy": "degree_preserving",
        "requested_validation_edges": int(n_val),
        "selected_validation_edges": int(len(val_idx)),
        "fallback_edges": int(fallback_edges),
        "minimum_remaining_degree": int(minimum_remaining_degree),
    }
    return positives[train_idx].copy(), positives[val_idx].copy(), metadata


def make_inner_split(
    A_outer_train: np.ndarray,
    outer_train_pos: np.ndarray,
    val_ratio: float,
    seed: int,
    strategy: str,
    minimum_remaining_degree: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    if strategy == "random":
        inner_train_pos, inner_val_pos, metadata = random_inner_split(
            outer_train_pos=outer_train_pos,
            val_ratio=val_ratio,
            seed=seed,
        )
    elif strategy == "degree_preserving":
        inner_train_pos, inner_val_pos, metadata = degree_preserving_inner_split(
            A_outer_train=A_outer_train,
            outer_train_pos=outer_train_pos,
            val_ratio=val_ratio,
            seed=seed,
            minimum_remaining_degree=minimum_remaining_degree,
        )
    else:
        raise ValueError("Unsupported inner split strategy: %s" % strategy)

    A_inner_train = np.asarray(A_outer_train, dtype=np.float32).copy()
    A_inner_train[inner_val_pos[:, 0], inner_val_pos[:, 1]] = 0.0

    # Strict split checks.
    outer_set = set(map(tuple, np.asarray(outer_train_pos, dtype=np.int64)))
    inner_train_set = set(map(tuple, inner_train_pos))
    inner_val_set = set(map(tuple, inner_val_pos))

    assert inner_train_set.isdisjoint(inner_val_set)
    assert inner_train_set | inner_val_set == outer_set
    assert len(inner_train_set) + len(inner_val_set) == len(outer_set)
    assert int(A_inner_train[inner_val_pos[:, 0], inner_val_pos[:, 1]].sum()) == 0
    assert int(A_inner_train[inner_train_pos[:, 0], inner_train_pos[:, 1]].sum()) == len(inner_train_pos)

    metadata = dict(metadata)
    metadata.update(
        {
            "inner_seed": int(seed),
            "outer_train_positive_count": int(len(outer_train_pos)),
            "inner_train_positive_count": int(len(inner_train_pos)),
            "inner_validation_positive_count": int(len(inner_val_pos)),
            "cold_circ_after_inner_split": int(np.sum(A_inner_train.sum(axis=1) == 0)),
            "cold_disease_after_inner_split": int(np.sum(A_inner_train.sum(axis=0) == 0)),
        }
    )
    return A_inner_train, inner_train_pos, inner_val_pos, metadata


# =============================================================================
# Dynamic masking and one-epoch optimization
# =============================================================================


def build_random_masked_epoch_matrix(
    A_base: np.ndarray,
    train_pos: np.ndarray,
    mask_ratio: float,
    rng: np.random.RandomState,
) -> Tuple[np.ndarray, np.ndarray]:
    train_pos = np.asarray(train_pos, dtype=np.int64).reshape(-1, 2)
    if float(mask_ratio) <= 0 or len(train_pos) == 0:
        return np.asarray(A_base, dtype=np.float32).copy(), train_pos[:0].copy()

    n_mask = int(round(len(train_pos) * float(mask_ratio)))
    n_mask = max(1, min(n_mask, len(train_pos)))
    mask_pos = sample_coords(train_pos, n_mask, rng, replace=False)

    A_epoch = np.asarray(A_base, dtype=np.float32).copy()
    A_epoch[mask_pos[:, 0], mask_pos[:, 1]] = 0.0
    assert int(A_epoch[mask_pos[:, 0], mask_pos[:, 1]].sum()) == 0
    return A_epoch, mask_pos


def build_degree_preserving_masked_epoch_matrix(
    A_base: np.ndarray,
    train_pos: np.ndarray,
    mask_ratio: float,
    rng: np.random.RandomState,
    minimum_remaining_degree: int,
) -> Tuple[np.ndarray, np.ndarray]:
    train_pos = np.asarray(train_pos, dtype=np.int64).reshape(-1, 2)
    A_epoch = np.asarray(A_base, dtype=np.float32).copy()

    if float(mask_ratio) <= 0 or len(train_pos) == 0:
        return A_epoch, train_pos[:0].copy()

    n_mask = int(round(len(train_pos) * float(mask_ratio)))
    n_mask = max(1, min(n_mask, len(train_pos)))

    row_degree = A_epoch.sum(axis=1).astype(np.int64)
    col_degree = A_epoch.sum(axis=0).astype(np.int64)
    order = rng.permutation(len(train_pos))

    selected: List[Tuple[int, int]] = []
    for idx in order.tolist():
        if len(selected) >= n_mask:
            break
        circ, disease = train_pos[idx]
        if (
            row_degree[circ] - 1 >= int(minimum_remaining_degree)
            and col_degree[disease] - 1 >= int(minimum_remaining_degree)
        ):
            selected.append((int(circ), int(disease)))
            row_degree[circ] -= 1
            col_degree[disease] -= 1

    mask_pos = np.asarray(selected, dtype=np.int64).reshape(-1, 2)
    if len(mask_pos) > 0:
        A_epoch[mask_pos[:, 0], mask_pos[:, 1]] = 0.0
        assert int(A_epoch[mask_pos[:, 0], mask_pos[:, 1]].sum()) == 0

    return A_epoch, mask_pos


def build_masked_epoch_matrix(
    A_base: np.ndarray,
    train_pos: np.ndarray,
    args: argparse.Namespace,
    rng: np.random.RandomState,
) -> Tuple[np.ndarray, np.ndarray]:
    if args.mask_strategy == "random":
        return build_random_masked_epoch_matrix(
            A_base=A_base,
            train_pos=train_pos,
            mask_ratio=args.mask_ratio,
            rng=rng,
        )

    if args.mask_strategy == "degree_preserving":
        return build_degree_preserving_masked_epoch_matrix(
            A_base=A_base,
            train_pos=train_pos,
            mask_ratio=args.mask_ratio,
            rng=rng,
            minimum_remaining_degree=args.mask_min_remaining_degree,
        )

    raise ValueError("Unsupported mask strategy: %s" % args.mask_strategy)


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
    model.train()

    A_epoch, mask_pos = build_masked_epoch_matrix(
        A_base=A_base,
        train_pos=train_pos,
        args=args,
        rng=rng,
    )

    n_neg = int(max(1, round(len(train_pos) * float(args.neg_ratio))))
    neg_pairs = sample_coords(train_zero, n_neg, rng, replace=False)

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

    logits, aux = mother.forward_logits(model, A_t, pairs_t)
    bce_loss = F.binary_cross_entropy_with_logits(logits, labels_t)

    if float(args.lambda_graph) > 0:
        graph_loss = mother.compute_v1_graph_loss(aux, device)
    else:
        graph_loss = logits.new_zeros(())

    loss = bce_loss + float(args.lambda_graph) * graph_loss

    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite training loss: %r" % safe_float(loss))

    optimizer.zero_grad(set_to_none=True)
    loss.backward()

    if float(args.grad_clip) > 0:
        grad_norm = nn.utils.clip_grad_norm_(
            model.parameters(), float(args.grad_clip)
        )
        grad_norm_value = safe_float(grad_norm)
    else:
        grad_norm_value = float("nan")

    optimizer.step()

    return {
        "loss": safe_float(loss),
        "bce": safe_float(bce_loss),
        "graph": safe_float(graph_loss),
        "negative_count": float(len(neg_pairs)),
        "masked_positive_count": float(len(mask_pos)),
        "cold_circ": float(np.sum(A_epoch.sum(axis=1) == 0)),
        "cold_disease": float(np.sum(A_epoch.sum(axis=0) == 0)),
        "grad_norm": float(grad_norm_value),
    }


# =============================================================================
# Candidate-aware inner validation
# =============================================================================


def build_inner_validation_label_matrix(
    shape: Tuple[int, int],
    original_zero: np.ndarray,
    inner_val_pos: np.ndarray,
    validation_columns: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a candidate matrix without using outer-test labels.

    label_matrix values:
        1  inner-validation positives
        0  fixed benchmark zero candidates
       -1  ignored entries (inner-train positives and outer-test positives)

    The original zero pool is fixed before any positive fold split, exactly as
    in Bi-SGTAR.  Outer-test positives are absent from that pool and therefore
    remain ignored automatically.
    """
    n_circ, n_dis = shape
    labels = np.full((n_circ, n_dis), -1, dtype=np.int8)

    original_zero = np.asarray(original_zero, dtype=np.int64).reshape(-1, 2)
    inner_val_pos = np.asarray(inner_val_pos, dtype=np.int64).reshape(-1, 2)

    if validation_columns == "val_only":
        active_columns = np.unique(inner_val_pos[:, 1]).astype(np.int64)
        active_mask = np.isin(original_zero[:, 1], active_columns)
        zero_candidates = original_zero[active_mask]
    elif validation_columns == "all":
        active_columns = np.arange(n_dis, dtype=np.int64)
        zero_candidates = original_zero
    else:
        raise ValueError(
            "Unsupported --inner_eval_columns: %s" % validation_columns
        )

    if len(zero_candidates) > 0:
        labels[zero_candidates[:, 0], zero_candidates[:, 1]] = 0
    labels[inner_val_pos[:, 0], inner_val_pos[:, 1]] = 1

    candidate_mask = labels >= 0

    if int(np.sum(labels == 1)) != len(inner_val_pos):
        raise AssertionError("Inner validation positives were not labelled exactly once")
    if int(np.sum(labels == 0)) == 0:
        raise AssertionError("Inner validation contains no zero candidates")

    return labels, candidate_mask


def candidate_aware_option1_curves(
    score_matrix: np.ndarray,
    label_matrix: np.ndarray,
    candidate_mask: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Bi-SGTAR Option-1 curves with ignored non-candidate entries.

    Non-candidate entries receive a score below all finite candidates and a
    label of -1.  The official counting rule (labels equal to 0 or 1) then
    ignores them.  Because they are sorted after every candidate, they only add
    a terminal plateau and do not alter the ROC/PR integral.
    """
    scores = np.asarray(score_matrix, dtype=np.float64).copy()
    labels = np.asarray(label_matrix, dtype=np.int8)
    candidate_mask = np.asarray(candidate_mask, dtype=bool)

    finite_candidates = scores[candidate_mask & np.isfinite(scores)]
    if finite_candidates.size == 0:
        raise ValueError("No finite inner-validation candidate scores")

    low_score = float(np.min(finite_candidates) - 100.0)
    scores[~candidate_mask] = low_score

    sort_index = np.argsort(-scores, axis=0)
    sorted_labels = np.take_along_axis(labels, sort_index, axis=0)

    n_circ = sorted_labels.shape[0]
    tpr_list: List[float] = []
    fpr_list: List[float] = []
    recall_list: List[float] = []
    precision_list: List[float] = []
    accuracy_list: List[float] = []
    f1_list: List[float] = []

    total_positive = float(np.sum(sorted_labels == 1))
    total_negative = float(np.sum(sorted_labels == 0))
    if total_positive <= 0 or total_negative <= 0:
        raise ValueError(
            "Inner validation requires both positive and zero candidates"
        )

    for cutoff in range(n_circ):
        positive_block = sorted_labels[: cutoff + 1, :]
        negative_block = sorted_labels[cutoff + 1 :, :]

        tp = float(np.sum(positive_block == 1))
        fp = float(np.sum(positive_block == 0))
        tn = float(np.sum(negative_block == 0))
        fn = float(np.sum(negative_block == 1))

        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        accuracy = (
            (tp + tn) / (tp + tn + fp + fn)
            if (tp + tn + fp + fn) > 0
            else 0.0
        )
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


@torch.no_grad()
def evaluate_inner_validation(
    model: nn.Module,
    A_inner_train: np.ndarray,
    original_zero: np.ndarray,
    inner_val_pos: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[float, float, Dict[str, np.ndarray]]:
    model.eval()

    score_matrix = mother.predict_full_matrix(
        model=model,
        A_train=A_inner_train,
        device=device,
        chunk_size=int(args.eval_chunk_size),
    )

    labels, candidate_mask = build_inner_validation_label_matrix(
        shape=A_inner_train.shape,
        original_zero=original_zero,
        inner_val_pos=inner_val_pos,
        validation_columns=args.inner_eval_columns,
    )

    curves = candidate_aware_option1_curves(
        score_matrix=score_matrix,
        label_matrix=labels,
        candidate_mask=candidate_mask,
    )

    val_auc = float(np.trapz(curves["tpr"], curves["fpr"]))
    val_aupr = float(np.trapz(curves["precision"], curves["recall"]))

    if not np.isfinite(val_auc) or not np.isfinite(val_aupr):
        raise FloatingPointError(
            "Non-finite inner-validation metric: AUC=%r AUPR=%r"
            % (val_auc, val_aupr)
        )

    return val_auc, val_aupr, curves


def validation_is_better(
    auc: float,
    aupr: float,
    best_auc: float,
    best_aupr: float,
    min_delta_auc: float,
    min_delta_aupr: float,
) -> bool:
    if auc > best_auc + float(min_delta_auc):
        return True

    if abs(auc - best_auc) <= float(min_delta_auc):
        return aupr > best_aupr + float(min_delta_aupr)

    return False


# =============================================================================
# Inner selection and outer refit
# =============================================================================


def build_model_and_optimizer(
    args: argparse.Namespace,
    n_circ: int,
    n_dis: int,
    device: torch.device,
) -> Tuple[nn.Module, torch.optim.Optimizer]:
    model = mother.build_v1_model(args, n_circ, n_dis, device)
    optimizer = mother.build_v1_optimizer(model, args)
    return model, optimizer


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
    fold_seed = int(args.seed) + int(fold_id) * 1009
    set_seed(fold_seed)
    rng = np.random.RandomState(fold_seed)

    n_circ, n_dis = A_inner_train.shape
    model, optimizer = build_model_and_optimizer(args, n_circ, n_dis, device)

    scheduler: Optional[torch.optim.lr_scheduler.ReduceLROnPlateau]
    if args.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=float(args.scheduler_factor),
            patience=int(args.scheduler_patience),
            min_lr=float(args.min_lr),
            threshold=float(args.min_delta_auc),
            threshold_mode="abs",
        )
    elif args.scheduler == "none":
        scheduler = None
    else:
        raise ValueError("Unsupported scheduler: %s" % args.scheduler)

    best_auc = -float("inf")
    best_aupr = -float("inf")
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    bad_checks = 0

    epoch_history: List[Dict[str, float]] = []
    validation_history: List[Dict[str, float]] = []
    lr_history: List[float] = []

    max_epochs = int(args.max_epochs)
    for epoch in range(1, max_epochs + 1):
        current_lr = get_optimizer_lr(optimizer)
        lr_history.append(current_lr)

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
        train_stats = dict(train_stats)
        train_stats.update({"epoch": float(epoch), "lr": float(current_lr)})
        epoch_history.append(train_stats)

        should_validate = (
            epoch % int(args.eval_every) == 0 or epoch == max_epochs
        )

        if should_validate:
            val_auc, val_aupr, _ = evaluate_inner_validation(
                model=model,
                A_inner_train=A_inner_train,
                original_zero=original_zero,
                inner_val_pos=inner_val_pos,
                args=args,
                device=device,
            )

            eligible_checkpoint = epoch >= int(args.min_epochs)
            improved = False
            if eligible_checkpoint:
                improved = validation_is_better(
                    auc=val_auc,
                    aupr=val_aupr,
                    best_auc=best_auc,
                    best_aupr=best_aupr,
                    min_delta_auc=args.min_delta_auc,
                    min_delta_aupr=args.min_delta_aupr,
                )

                if improved:
                    best_auc = float(val_auc)
                    best_aupr = float(val_aupr)
                    best_epoch = int(epoch)
                    best_state = copy.deepcopy(model.state_dict())
                    bad_checks = 0
                else:
                    bad_checks += 1

            validation_record = {
                "epoch": float(epoch),
                "train_loss": float(train_stats["loss"]),
                "val_AUC": float(val_auc),
                "val_AUPR": float(val_aupr),
                "lr_before_scheduler": float(current_lr),
                "eligible_checkpoint": float(1 if eligible_checkpoint else 0),
                "improved": float(1 if improved else 0),
                "bad_checks": float(bad_checks),
            }
            validation_history.append(validation_record)

            print(
                "    select epoch %04d | train=%.6f | val_AUC=%.6f "
                "| val_AUPR=%.6f | lr=%.3e | best_epoch=%d "
                "| bad_checks=%d%s"
                % (
                    epoch,
                    train_stats["loss"],
                    val_auc,
                    val_aupr,
                    current_lr,
                    best_epoch,
                    bad_checks,
                    (
                        " | improved"
                        if improved
                        else (" | warm-up" if not eligible_checkpoint else "")
                    ),
                )
            )

            if scheduler is not None:
                scheduler.step(val_auc)

            if (
                epoch >= int(args.min_epochs)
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
                "    select epoch %04d | train=%.6f | bce=%.6f "
                "| graph=%.6f | lr=%.3e | neg=%d | mask=%d "
                "| cold_c=%d | cold_d=%d"
                % (
                    epoch,
                    train_stats["loss"],
                    train_stats["bce"],
                    train_stats["graph"],
                    current_lr,
                    int(train_stats["negative_count"]),
                    int(train_stats["masked_positive_count"]),
                    int(train_stats["cold_circ"]),
                    int(train_stats["cold_disease"]),
                )
            )

    if best_epoch <= 0 or best_state is None:
        # This should occur only when an invalid evaluation schedule is used.
        raise RuntimeError(
            "No inner-validation checkpoint was selected. Check --eval_every "
            "and --max_epochs."
        )

    if args.save_inner_checkpoint:
        torch.save(
            best_state,
            out_dir / ("fold_%d_inner_best_model.pt" % fold_id),
        )

    history_payload = {
        "fold": int(fold_id),
        "fold_seed": int(fold_seed),
        "best_epoch": int(best_epoch),
        "best_val_AUC": float(best_auc),
        "best_val_AUPR": float(best_aupr),
        "epochs_ran": int(len(epoch_history)),
        "lr_history": [float(x) for x in lr_history],
        "epoch_history": epoch_history,
        "validation_history": validation_history,
    }
    with open(
        out_dir / ("fold_%d_inner_history.json" % fold_id),
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(history_payload, handle, indent=2, ensure_ascii=False)

    return history_payload


def refit_outer_training_fold(
    fold_id: int,
    A_outer_train: np.ndarray,
    outer_train_pos: np.ndarray,
    original_zero: np.ndarray,
    best_epoch: int,
    lr_history: Sequence[float],
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[nn.Module, Dict[str, float]]:
    """Reinitialize and refit on all outer-training positives.

    The learning-rate sequence observed during inner selection is replayed up
    to the selected epoch.  This keeps the refit optimization schedule aligned
    with the selection stage while using every outer-training positive edge.
    """
    fold_seed = int(args.seed) + int(fold_id) * 1009
    set_seed(fold_seed)
    rng = np.random.RandomState(fold_seed)

    n_circ, n_dis = A_outer_train.shape
    model, optimizer = build_model_and_optimizer(args, n_circ, n_dis, device)

    if best_epoch > len(lr_history):
        raise ValueError(
            "Selected epoch %d exceeds LR history length %d"
            % (best_epoch, len(lr_history))
        )

    final_stats: Dict[str, float] = {}
    for epoch in range(1, int(best_epoch) + 1):
        replay_lr = float(lr_history[epoch - 1])
        set_optimizer_lr(optimizer, replay_lr)

        final_stats = train_epoch(
            model=model,
            optimizer=optimizer,
            A_base=A_outer_train,
            train_pos=outer_train_pos,
            train_zero=original_zero,
            args=args,
            device=device,
            rng=rng,
        )

        if int(args.print_every) > 0 and (
            epoch == 1
            or epoch == int(best_epoch)
            or epoch % int(args.print_every) == 0
        ):
            print(
                "    refit epoch %04d/%04d | loss=%.6f | bce=%.6f "
                "| graph=%.6f | lr=%.3e | neg=%d | mask=%d "
                "| cold_c=%d | cold_d=%d"
                % (
                    epoch,
                    int(best_epoch),
                    final_stats["loss"],
                    final_stats["bce"],
                    final_stats["graph"],
                    replay_lr,
                    int(final_stats["negative_count"]),
                    int(final_stats["masked_positive_count"]),
                    int(final_stats["cold_circ"]),
                    int(final_stats["cold_disease"]),
                )
            )

    final_stats = dict(final_stats)
    final_stats["refit_epochs"] = float(best_epoch)
    final_stats["final_lr"] = float(lr_history[best_epoch - 1])
    return model, final_stats


# =============================================================================
# One complete outer fold
# =============================================================================


def run_outer_fold(
    fold_id: int,
    fold_data: Dict[str, np.ndarray],
    A_full: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
    out_dir: Path,
) -> Tuple[nn.Module, Dict[str, float], Dict[str, np.ndarray], Dict[str, Any]]:
    A_outer_train = np.asarray(fold_data["A_train"], dtype=np.float32)
    outer_train_pos = np.asarray(fold_data["train_pos"], dtype=np.int64)
    original_zero = np.asarray(fold_data["train_zero"], dtype=np.int64)
    outer_test_pos = np.asarray(fold_data["test_pos"], dtype=np.int64)

    inner_seed = int(args.inner_seed) + int(fold_id) * 4099
    (
        A_inner_train,
        inner_train_pos,
        inner_val_pos,
        inner_metadata,
    ) = make_inner_split(
        A_outer_train=A_outer_train,
        outer_train_pos=outer_train_pos,
        val_ratio=args.inner_val_ratio,
        seed=inner_seed,
        strategy=args.inner_split_strategy,
        minimum_remaining_degree=args.inner_min_remaining_degree,
    )

    # The outer test edges are not present in A_outer_train or either inner set.
    outer_test_set = set(map(tuple, outer_test_pos))
    assert outer_test_set.isdisjoint(set(map(tuple, inner_train_pos)))
    assert outer_test_set.isdisjoint(set(map(tuple, inner_val_pos)))

    np.savez_compressed(
        out_dir / ("fold_%d_inner_split.npz" % fold_id),
        A_inner_train=A_inner_train,
        inner_train_pos=inner_train_pos,
        inner_val_pos=inner_val_pos,
        outer_train_pos=outer_train_pos,
        outer_test_pos=outer_test_pos,
        original_zero=original_zero,
    )

    print(
        "  inner split | train positives: %d | validation positives: %d "
        "| strategy: %s | fallback edges: %d"
        % (
            len(inner_train_pos),
            len(inner_val_pos),
            inner_metadata["strategy"],
            inner_metadata.get("fallback_edges", 0),
        )
    )
    print(
        "  inner graph | cold circRNA: %d | cold disease: %d"
        % (
            inner_metadata["cold_circ_after_inner_split"],
            inner_metadata["cold_disease_after_inner_split"],
        )
    )

    selection = select_best_epoch(
        fold_id=fold_id,
        A_inner_train=A_inner_train,
        inner_train_pos=inner_train_pos,
        inner_val_pos=inner_val_pos,
        original_zero=original_zero,
        args=args,
        device=device,
        out_dir=out_dir,
    )

    print(
        "  selected epoch: %d | inner val AUC: %.6f | inner val AUPR: %.6f"
        % (
            selection["best_epoch"],
            selection["best_val_AUC"],
            selection["best_val_AUPR"],
        )
    )

    model, refit_stats = refit_outer_training_fold(
        fold_id=fold_id,
        A_outer_train=A_outer_train,
        outer_train_pos=outer_train_pos,
        original_zero=original_zero,
        best_epoch=int(selection["best_epoch"]),
        lr_history=selection["lr_history"],
        args=args,
        device=device,
    )

    # Outer test is evaluated only here, after epoch selection and refitting.
    metrics, curves = mother.evaluate_fold_option1(
        model=model,
        A_train=A_outer_train,
        A_full=A_full,
        device=device,
        topk_values=args.topk_values,
        chunk_size=int(args.eval_chunk_size),
    )

    metrics = dict(metrics)
    metrics.update(
        {
            "selected_epoch": float(selection["best_epoch"]),
            "inner_val_AUC": float(selection["best_val_AUC"]),
            "inner_val_AUPR": float(selection["best_val_AUPR"]),
            "selection_epochs_ran": float(selection["epochs_ran"]),
            "refit_final_loss": float(refit_stats["loss"]),
            "refit_final_bce": float(refit_stats["bce"]),
            "refit_final_lr": float(refit_stats["final_lr"]),
        }
    )

    nested_metadata = {
        "fold": int(fold_id),
        "inner_split": inner_metadata,
        "selection": {
            "best_epoch": int(selection["best_epoch"]),
            "best_val_AUC": float(selection["best_val_AUC"]),
            "best_val_AUPR": float(selection["best_val_AUPR"]),
            "epochs_ran": int(selection["epochs_ran"]),
        },
        "refit": {
            key: float(value) for key, value in refit_stats.items()
        },
    }

    return model, metrics, curves, nested_metadata


# =============================================================================
# Reporting
# =============================================================================


def summarize_fold_scalars(
    fold_metrics: List[Dict[str, float]],
) -> Dict[str, Dict[str, float]]:
    excluded = {
        "selected_epoch",
        "inner_val_AUC",
        "inner_val_AUPR",
        "selection_epochs_ran",
        "refit_final_loss",
        "refit_final_bce",
        "refit_final_lr",
    }

    keys: List[str] = []
    for key, value in fold_metrics[0].items():
        if key not in excluded and isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            keys.append(key)

    summary: Dict[str, Dict[str, float]] = {}
    for key in keys:
        values = np.asarray([m[key] for m in fold_metrics], dtype=np.float64)
        summary[key] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
        }

    selected_epochs = np.asarray(
        [m["selected_epoch"] for m in fold_metrics], dtype=np.float64
    )
    summary["selected_epoch"] = {
        "mean": float(selected_epochs.mean()),
        "std": float(selected_epochs.std(ddof=0)),
        "min": float(selected_epochs.min()),
        "max": float(selected_epochs.max()),
    }
    return summary


def parse_topk(text: str) -> List[int]:
    values = sorted(set(int(item.strip()) for item in text.split(",") if item.strip()))
    if not values or any(value <= 0 for value in values):
        raise ValueError("--rank_topk must contain positive integers")
    return values


def save_aggregate_curves(
    out_dir: Path,
    mean_curves: Dict[str, np.ndarray],
    fold_curves: List[Dict[str, np.ndarray]],
) -> None:
    np.savez_compressed(
        out_dir / "bisgtar_option1_curves.npz",
        mean_tpr=mean_curves["tpr"],
        mean_fpr=mean_curves["fpr"],
        mean_recall=mean_curves["recall"],
        mean_precision=mean_curves["precision"],
        mean_accuracy=mean_curves["accuracy"],
        mean_f1=mean_curves["F1"],
        fold_tpr=np.stack([curve["tpr"] for curve in fold_curves], axis=0),
        fold_fpr=np.stack([curve["fpr"] for curve in fold_curves], axis=0),
        fold_recall=np.stack(
            [curve["recall"] for curve in fold_curves], axis=0
        ),
        fold_precision=np.stack(
            [curve["precision"] for curve in fold_curves], axis=0
        ),
    )


# =============================================================================
# CLI and main
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "NTGL-CDA with nested inner validation, "
            "early stopping, LR scheduling, and full outer-fold refitting"
        )
    )

    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--matrix", type=str, default="auto")
    parser.add_argument(
        "--out_dir",
        type=str,
        default="results/NTGL-CDA_nested_cv_seed1",
    )

    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--split_seed", type=int, default=100)
    parser.add_argument("--inner_seed", type=int, default=2026)
    parser.add_argument("--folds", type=int, default=5)

    # Nested model selection.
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
        help=(
            "val_only ranks candidates only in diseases containing an inner "
            "validation positive; all also includes zero-only disease columns"
        ),
    )
    parser.add_argument(
        "--max_epochs",
        "--epochs",
        dest="max_epochs",
        type=int,
        default=500,
    )
    parser.add_argument("--min_epochs", type=int, default=50)
    parser.add_argument("--eval_every", type=int, default=5)
    parser.add_argument(
        "--patience_evals",
        type=int,
        default=20,
        help="Number of non-improving validation checks before stopping",
    )
    parser.add_argument("--min_delta_auc", type=float, default=1e-4)
    parser.add_argument("--min_delta_aupr", type=float, default=1e-6)
    parser.add_argument(
        "--scheduler",
        type=str,
        default="plateau",
        choices=("plateau", "none"),
    )
    parser.add_argument("--scheduler_factor", type=float, default=0.5)
    parser.add_argument("--scheduler_patience", type=int, default=5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--save_inner_checkpoint", action="store_true")

    # Exact frozen mother architecture and optimizer names.
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--topk_c", type=int, default=20)
    parser.add_argument("--topk_d", type=int, default=10)
    parser.add_argument("--tensor_rank", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--edge_dropout", type=float, default=0.1)

    # Mother training objective. Defaults reproduce Candidate B.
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

    parser.add_argument("--grad_clip", type=float, default=5.0)
    parser.add_argument("--eval_chunk_size", type=int, default=4096)
    parser.add_argument("--print_every", type=int, default=20)
    parser.add_argument("--rank_topk", type=str, default="10,20,50,100,200")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--inspect_only", action="store_true")

    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if int(args.folds) <= 1:
        raise ValueError("--folds must be greater than one")
    if int(args.max_epochs) <= 0:
        raise ValueError("--max_epochs must be positive")
    if int(args.min_epochs) <= 0:
        raise ValueError("--min_epochs must be positive")
    if int(args.min_epochs) > int(args.max_epochs):
        raise ValueError("--min_epochs cannot exceed --max_epochs")
    if int(args.eval_every) <= 0:
        raise ValueError("--eval_every must be positive")
    if int(args.patience_evals) < 0:
        raise ValueError("--patience_evals cannot be negative")
    if float(args.scheduler_factor) <= 0 or float(args.scheduler_factor) >= 1:
        raise ValueError("--scheduler_factor must be in (0, 1)")
    if float(args.min_lr) <= 0:
        raise ValueError("--min_lr must be positive")
    if float(args.lr) <= 0:
        raise ValueError("--lr must be positive")
    if float(args.neg_ratio) <= 0:
        raise ValueError("--neg_ratio must be positive")
    if not 0 <= float(args.mask_ratio) < 1:
        raise ValueError("--mask_ratio must be in [0, 1)")


def inspect_setup(
    A: np.ndarray,
    folds: List[Dict[str, np.ndarray]],
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    fold = folds[0]
    inner_seed = int(args.inner_seed)
    A_inner, inner_train, inner_val, metadata = make_inner_split(
        A_outer_train=fold["A_train"],
        outer_train_pos=fold["train_pos"],
        val_ratio=args.inner_val_ratio,
        seed=inner_seed,
        strategy=args.inner_split_strategy,
        minimum_remaining_degree=args.inner_min_remaining_degree,
    )

    set_seed(int(args.seed))
    model = mother.build_v1_model(args, A.shape[0], A.shape[1], device)
    model.eval()

    pairs = torch.tensor([[0, 0], [1, 1], [2, 2]], dtype=torch.long, device=device)
    A_t = torch.tensor(A_inner, dtype=torch.float32, device=device)
    with torch.no_grad():
        logits, _ = mother.forward_logits(model, A_t, pairs)

    labels, candidate_mask = build_inner_validation_label_matrix(
        shape=A.shape,
        original_zero=fold["train_zero"],
        inner_val_pos=inner_val,
        validation_columns=args.inner_eval_columns,
    )

    print("Inspection")
    print("model class:", model.__class__.__name__)
    print("parameters:", sum(p.numel() for p in model.parameters()))
    print("logits shape:", tuple(logits.shape))
    print("logits finite:", bool(torch.isfinite(logits).all().item()))
    print("inner train positives:", len(inner_train))
    print("inner validation positives:", len(inner_val))
    print("inner candidate positives:", int(np.sum(labels == 1)))
    print("inner candidate zeros:", int(np.sum(labels == 0)))
    print("inner candidate entries:", int(candidate_mask.sum()))
    print("inner metadata:", metadata)

    assert tuple(logits.shape) == (3,)
    assert bool(torch.isfinite(logits).all().item())
    print("Inspection passed.")


def main() -> None:
    args = inherit_mother_defaults(parse_args())
    validate_args(args)
    args.topk_values = parse_topk(args.rank_topk)

    set_seed(int(args.seed))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path("logs").mkdir(exist_ok=True)

    A, matrix_path = load_matrix(args.matrix, args.data_dir)
    n_circ, n_dis = A.shape
    positives = int(A.sum())
    zeros = int(np.sum(A == 0))
    sparsity = 1.0 - positives / float(A.size)

    if A.shape != (514, 62) or positives != 647:
        raise ValueError(
            "Formal Dataset2 requires shape (514, 62) and 647 positives; "
            "received shape %s and %d positives."
            % (str(A.shape), positives)
        )

    use_cuda = torch.cuda.is_available() and not args.cpu
    device = torch.device("cuda" if use_cuda else "cpu")

    print("=" * 110)
    print("NTGL-CDA: nested validation + early stopping + fresh outer refit")
    print("Working directory:", os.getcwd())
    print("torch:", torch.__version__)
    print("cuda available:", torch.cuda.is_available())
    print("use cuda:", use_cuda)
    if use_cuda:
        print("GPU:", torch.cuda.get_device_name(0))
    print("=" * 110)
    print("Dataset2 matrix check")
    print("path:", matrix_path)
    print("shape:", A.shape)
    print("positives:", positives)
    print("zeros:", zeros)
    print("sparsity:", sparsity)
    print("=" * 110)
    print("Outer protocol")
    print("split_seed:", args.split_seed)
    print("folds:", args.folds)
    print("evaluator: Bi-SGTAR active Option-1")
    print("=" * 110)
    print("Inner model selection")
    print("inner_seed:", args.inner_seed)
    print("inner_val_ratio:", args.inner_val_ratio)
    print("inner_split_strategy:", args.inner_split_strategy)
    print("inner_eval_columns:", args.inner_eval_columns)
    print("max_epochs:", args.max_epochs)
    print("min_epochs:", args.min_epochs)
    print("eval_every:", args.eval_every)
    print("patience_evals:", args.patience_evals)
    print("scheduler:", args.scheduler)
    print("refit: reinitialize + all outer-training positives + selected epoch")
    print("=" * 110)
    print("Frozen NTGL-CDA backbone training")
    print("model_seed:", args.seed)
    print("dim:", args.dim)
    print("tensor_rank:", args.tensor_rank)
    print("mask_ratio:", args.mask_ratio)
    print("mask_strategy:", args.mask_strategy)
    print("neg_ratio:", args.neg_ratio)
    print("lambda_graph:", args.lambda_graph)
    print("=" * 110)

    if not hasattr(mother, "make_bisgtar_folds"):
        raise AttributeError(
            "The frozen mother module has no make_bisgtar_folds()."
        )
    folds = mother.make_bisgtar_folds(
        A=A,
        n_folds=int(args.folds),
        split_seed=int(args.split_seed),
    )

    print("Bi-SGTAR exact split check")
    print("positive fold sizes:", [len(fold["test_pos"]) for fold in folds])
    print("zero fold sizes:", [len(fold["test_zero"]) for fold in folds])
    print("all-zero candidate pool sizes:", [len(fold["train_zero"]) for fold in folds])
    print("=" * 110)

    if args.inspect_only:
        inspect_setup(A, folds, args, device)
        return

    fold_metrics: List[Dict[str, float]] = []
    fold_curves: List[Dict[str, np.ndarray]] = []
    nested_metadata: List[Dict[str, Any]] = []
    start_time = time.time()

    for fold_id, fold_data in enumerate(folds):
        print("\n" + "=" * 110)
        print("Outer fold %d/%d" % (fold_id + 1, len(folds)))
        print(
            "  outer train positives: %d | outer test positives: %d"
            % (len(fold_data["train_pos"]), len(fold_data["test_pos"]))
        )
        print(
            "  fixed zero pool: %d | test-zero slice: %d"
            % (len(fold_data["train_zero"]), len(fold_data["test_zero"]))
        )

        model, metrics, curves, fold_nested = run_outer_fold(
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
            "  Outer test result | accuracy:%.4f, recall:%.4f, "
            "precision:%.4f, F1:%.4f, AUC:%.4f, AUPR:%.4f"
            % (
                metrics["accuracy"],
                metrics["recall"],
                metrics["precision"],
                metrics["F1"],
                metrics["AUC"],
                metrics["AUPR"],
            )
        )
        print(
            "  Selection | best_epoch:%d, inner_AUC:%.6f, inner_AUPR:%.6f"
            % (
                int(metrics["selected_epoch"]),
                metrics["inner_val_AUC"],
                metrics["inner_val_AUPR"],
            )
        )

        rank_parts: List[str] = []
        for k in args.topk_values:
            rank_parts.extend(
                [
                    "Top@%d:%.1f" % (k, metrics["Top@%d" % k]),
                    "Precision@%d:%.4f"
                    % (k, metrics["Precision@%d" % k]),
                    "Recall@%d:%.4f" % (k, metrics["Recall@%d" % k]),
                    "NDCG@%d:%.4f" % (k, metrics["NDCG@%d" % k]),
                ]
            )
        print("  Ranking | " + ", ".join(rank_parts))

    scalar_summary = summarize_fold_scalars(fold_metrics)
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
        "outer test folds were never evaluated during checkpoint selection; "
        "each selected epoch was refit on the complete outer-training fold."
    )

    print("\n" + "=" * 110)
    print("The average values")
    print(
        "accuracy:%.4f±%.4f,recall:%.4f±%.4f,precision:%.4f±%.4f,F1:%.4f±%.4f"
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
        "AUC:%.4f±%.4f,AUPR:%.4f±%.4f"
        % (
            scalar_summary["AUC"]["mean"],
            scalar_summary["AUC"]["std"],
            scalar_summary["AUPR"]["mean"],
            scalar_summary["AUPR"]["std"],
        )
    )
    print(
        "selected epoch: %.2f±%.2f (min=%d, max=%d)"
        % (
            scalar_summary["selected_epoch"]["mean"],
            scalar_summary["selected_epoch"]["std"],
            int(scalar_summary["selected_epoch"]["min"]),
            int(scalar_summary["selected_epoch"]["max"]),
        )
    )

    print("\nRanking metrics")
    for k in args.topk_values:
        print(
            "Top@%d:%.2f±%.2f,Precision@%d:%.4f±%.4f,"
            "Recall@%d:%.4f±%.4f,NDCG@%d:%.4f±%.4f"
            % (
                k,
                scalar_summary["Top@%d" % k]["mean"],
                scalar_summary["Top@%d" % k]["std"],
                k,
                scalar_summary["Precision@%d" % k]["mean"],
                scalar_summary["Precision@%d" % k]["std"],
                k,
                scalar_summary["Recall@%d" % k]["mean"],
                scalar_summary["Recall@%d" % k]["std"],
                k,
                scalar_summary["NDCG@%d" % k]["mean"],
                scalar_summary["NDCG@%d" % k]["std"],
            )
        )

    print("Total time: %.2f seconds" % elapsed)
    print("=" * 110)

    save_aggregate_curves(out_dir, mean_curves, fold_curves)

    protocol_manifest = {
        "matrix_path": str(matrix_path),
        "matrix_shape": [int(n_circ), int(n_dis)],
        "positives": int(positives),
        "zeros": int(zeros),
        "outer_split_seed": int(args.split_seed),
        "outer_fold_positive_sizes": [
            int(len(fold["test_pos"])) for fold in folds
        ],
        "outer_evaluator": "Bi-SGTAR main.py active Evaluation Option-1",
        "inner_seed": int(args.inner_seed),
        "inner_val_ratio": float(args.inner_val_ratio),
        "inner_split_strategy": str(args.inner_split_strategy),
        "inner_eval_columns": str(args.inner_eval_columns),
        "selection_metric": "inner candidate-aware Option-1 AUC; AUPR tie-break",
        "max_epochs": int(args.max_epochs),
        "min_epochs": int(args.min_epochs),
        "eval_every": int(args.eval_every),
        "patience_evals": int(args.patience_evals),
        "scheduler": str(args.scheduler),
        "refit_policy": (
            "reinitialize the NTGL-CDA model and train on all outer-training positives "
            "for selected epoch count while replaying the selected LR schedule"
        ),
        "training_objective": "NTGL-CDA sampled BCE with dynamic positive masking",
        "outer_test_usage": "evaluated once after refit; never used for model selection",
    }

    with open(
        out_dir / "bisgtar_nested_protocol_manifest.json",
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(protocol_manifest, handle, indent=2, ensure_ascii=False)

    payload = {
        "args": vars(args),
        "matrix_path": str(matrix_path),
        "matrix_shape": [int(n_circ), int(n_dis)],
        "positives": int(positives),
        "zeros": int(zeros),
        "sparsity": float(sparsity),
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
