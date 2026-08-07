from __future__ import print_function

import argparse
import copy
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ENGINE = HERE / "engine"
sys.path.insert(0, str(ENGINE))

import training_engine as engine
import final_runtime
import ntgl_cda_architecture

_ORIGINAL_PARSE_ARGS = engine.parse_args
_ORIGINAL_APPLY_VARIANT = engine.apply_variant
_ORIGINAL_VALIDATE_ARGS = engine.validate_args


def _load_candidate(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(str(path), allow_pickle=False)
    delimiters = [","] if suffix == ".csv" else [None, "\t", ","]
    for delimiter in delimiters:
        try:
            value = np.loadtxt(str(path), delimiter=delimiter)
            if value.ndim == 2:
                return value
        except Exception:
            pass
    return None


def _binary_shape_positive(path: Path) -> Tuple[Tuple[int, int], int]:
    value = _load_candidate(path)
    if value is None:
        raise ValueError("could not parse matrix: %s" % path)
    value = np.asarray(value)
    if value.ndim != 2:
        raise ValueError("matrix is not 2D: %s shape=%s" % (path, value.shape))
    value = (value > 0).astype(np.float32)
    positives = int(value.sum())
    if positives <= 0:
        raise ValueError("matrix contains no positives: %s" % path)
    return (int(value.shape[0]), int(value.shape[1])), positives


def _candidate_score(path: Path) -> int:
    name = path.name.lower()
    score = 0
    good_terms = ["association", "assoication", "circrna_disease", "circ", "disease"]
    bad_terms = ["similarity", "sim", "fold", "train", "test", "pos", "neg", "readme"]
    for term in good_terms:
        if term in name:
            score += 10
    for term in bad_terms:
        if term in name:
            score -= 20
    return score


def resolve_matrix(explicit: str, dataset_name: str = "") -> Path:
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError("matrix does not exist: %s" % path)
        return path
    if not dataset_name:
        dataset_name = "Dataset2"
    dataset_dir = ROOT / "data" / dataset_name
    if not dataset_dir.exists():
        raise FileNotFoundError(
            "dataset directory not found: %s; pass --matrix explicitly" % dataset_dir
        )
    preferred = [
        "514_62_circrna_disease_association_clean.csv",
        "514_62_circrna_disease_association.csv",
        "514_62_circrna_disease_assoication.csv",
    ]
    for name in preferred:
        path = dataset_dir / name
        if path.exists():
            return path.resolve()
    candidates: List[Path] = []
    for pattern in ("*.csv", "*.txt", "*.tsv", "*.npy"):
        candidates.extend(sorted(dataset_dir.glob(pattern)))
    valid = []
    for path in candidates:
        try:
            shape, positives = _binary_shape_positive(path)
        except Exception:
            continue
        if min(shape) < 2 or positives <= 0:
            continue
        valid.append((_candidate_score(path), positives, shape, path))
    if not valid:
        raise FileNotFoundError(
            "no parseable binary association matrix found under %s" % dataset_dir
        )
    valid.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return valid[0][3].resolve()


def infer_dataset_name(matrix: Path, provided: str = "") -> str:
    if provided:
        return str(provided)
    parent = matrix.parent.name
    if parent:
        return parent
    return matrix.stem


def parse_runtime_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NTGL-CDA fixed five-fold runner"
    )
    parser.add_argument("--matrix", type=str, default="")
    parser.add_argument("--dataset_name", type=str, default="")
    parser.add_argument("--output", type=str, default="")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def build_fixed_args(runtime: argparse.Namespace) -> argparse.Namespace:
    model_mode = final_runtime.model_name()
    matrix = resolve_matrix(runtime.matrix, runtime.dataset_name)
    dataset_name = infer_dataset_name(matrix, runtime.dataset_name)
    shape, positives = _binary_shape_positive(matrix)
    n_rows, n_cols = shape
    output = (
        Path(runtime.output).expanduser().resolve()
        if runtime.output
        else ROOT
        / "results"
        / ("NTGL-CDA_%s_%s_seed%d" % (model_mode, dataset_name, int(runtime.seed)))
    )
    argv = [
        "train_ntgl_cda.py",
        "--dataset_name", str(dataset_name),
        "--matrix", str(matrix),
        "--out_dir", str(output),
        "--variant", "ntgl_cda",
        "--seed", str(int(runtime.seed)),
        "--split_seed", "100",
        "--inner_seed", "2026",
        "--folds", "5",
        "--inner_val_ratio", "0.10",
        "--inner_split_strategy", "random",
        "--inner_eval_columns", "val_only",
        "--selection_metric", "aupr",
        "--max_epochs", "400",
        "--min_epochs", "60",
        "--eval_every", "5",
        "--patience_evals", "15",
        "--min_delta_auc", "0.0005",
        "--min_delta_aupr", "0.00001",
        "--scheduler", "plateau",
        "--scheduler_factor", "0.5",
        "--scheduler_patience", "5",
        "--min_lr", "0.000001",
        "--lr", "0.0005",
        "--dhrf_lr", "0.0008",
        "--weight_decay", "0.0001",
        "--dim", "128",
        "--layers", "1",
        "--heads", "4",
        "--tensor_rank", "64",
        "--topk_c", "20",
        "--topk_d", "10",
        "--dropout", "0.2",
        "--edge_dropout", "0.1",
        "--mask_ratio", "0.05",
        "--mask_strategy", "random",
        "--neg_ratio", "5",
        "--hard_ratio", "0",
        "--lambda_graph", "0",
        "--decoder_path", "decoder",
        "--dhrf_rank", "32",
        "--dhrf_fusion_hidden", "64",
        "--dhrf_dropout", "0.10",
        "--dhrf_base_weight", "0.80",
        "--dhrf_circ_weight", "0.10",
        "--dhrf_disease_weight", "0.10",
        "--diffusion_mode", "none",
        "--diffusion_scales", "6,8",
        "--diffusion_restart", "0.15",
        "--diffusion_route_dim", "32",
        "--diffusion_hidden", "64",
        "--diffusion_dropout", "0.0",
        "--diffusion_route_temperature", "1.0",
        "--diffusion_max_abs", "0.10",
        "--diffusion_topk", "2",
        "--diffusion_null_prior", "1.0",
        "--diffusion_reliability_hidden", "32",
        "--diffusion_reliability_init", "0.10",
        "--diffusion_lr", "0.0004",
        "--module3_mode", "anchor_bce",
        "--factor_rank", "35",
        "--factor_ranks", "35",
        "--factor_anchor_rank", "35",
        "--factor_gate_hidden", "16",
        "--factor_gate_temperature", "1.0",
        "--factor_uncertainty_temperature", "1.0",
        "--factor_min_confidence", "0.25",
        "--factor_increment_hidden", "16",
        "--factor_increment_max_abs", "0.25",
        "--factor_representation_increment_max_abs", "0.25",
        "--factor_init", "svd",
        "--factor_svd_scale", "1.0",
        "--factor_logit_scale_init", "1.0",
        "--factor_lr", "0.00005",
        "--factor_weight_decay", "0.00001",
        "--residual_hidden", "64",
        "--residual_dropout", "0.10",
        "--residual_max_abs", "0.20",
        "--residual_lr", "0.0004",
        "--lambda_mc", "0.02",
        "--lambda_factor_reg", "0.0001",
        "--factor_positive_confidence", "1.0",
        "--factor_zero_confidence", "0.20",
        "--grad_clip", "5",
        "--eval_chunk_size", "4096",
        "--print_every", "20",
        "--rank_topk", "10,20,50,100,200",
        "--expected_rows", str(int(n_rows)),
        "--expected_cols", str(int(n_cols)),
        "--expected_positives", str(int(positives)),
    ]
    if runtime.cpu:
        argv.append("--cpu")
    old_argv = list(sys.argv)
    try:
        sys.argv = argv
        args = _ORIGINAL_PARSE_ARGS()
    finally:
        sys.argv = old_argv
    args.ablation_mode = model_mode
    args.paper_model = "NTGL-CDA"
    args.paper_modules = "RRIM,ACBA,NTI,GLM,Bounded Score Fusion"
    return apply_fixed_configuration(args)


def apply_fixed_configuration(args: argparse.Namespace) -> argparse.Namespace:
    args = _ORIGINAL_APPLY_VARIANT(args)
    args.short_hop_mode = "uniform_012"
    args.short_view_mode = "all"
    args.final_fusion_mode = "fixed_factor"
    args.ablation_mode = final_runtime.model_name()
    args.fixed_factor_alpha = final_runtime.fusion_alpha()
    args.use_factor_bank = final_runtime.glm_enabled()
    args.factor_trainable = final_runtime.factor_trainable()
    args.factor_initialization = "svd"
    args.module3_mode = "anchor_bce"
    ranks, anchor_rank = final_runtime.factor_ranks()
    args.factor_ranks = ",".join(str(int(rank)) for rank in ranks)
    args.factor_rank = int(anchor_rank)
    args.factor_anchor_rank = int(anchor_rank)
    args.diffusion_mode = "none"
    args.diffusion_scales = "6,8"
    args.diffusion_topk = 2
    args.disable_diffusion_null_expert = False
    args.disable_diffusion_reliability_gate = False
    args.lambda_mc_effective = (
        float(args.lambda_mc) if final_runtime.use_factor_loss() else 0.0
    )
    args.lambda_factor_reg = (
        float(args.lambda_factor_reg) if final_runtime.factor_trainable() else 0.0
    )
    args.residual_feature_mode = "full"
    return args


def validate_fixed_args(args: argparse.Namespace, matrix_shape) -> None:
    _ORIGINAL_VALIDATE_ARGS(args, matrix_shape)
    required = {
        "short_hop_mode": "uniform_012",
        "short_view_mode": "all",
        "final_fusion_mode": "fixed_factor",
        "module3_mode": "anchor_bce",
        "diffusion_mode": "none",
    }
    for key, expected in required.items():
        observed = getattr(args, key)
        if observed != expected:
            raise ValueError("%s must be %r, observed %r" % (key, expected, observed))


def main() -> None:
    runtime = parse_runtime_args()
    fixed_args = build_fixed_args(runtime)

    def fixed_parse_args():
        return copy.deepcopy(fixed_args)

    engine.parse_args = fixed_parse_args
    engine.apply_variant = apply_fixed_configuration
    engine.validate_args = validate_fixed_args
    engine._SCRIPT_REVISION = "2026-07-26-ntgl-cda-final-%s" % fixed_args.ablation_mode
    print("=" * 100)
    print("NTGL-CDA fixed-protocol experiment")
    print("dataset:", fixed_args.dataset_name)
    print("matrix:", fixed_args.matrix)
    print("model:", fixed_args.paper_model)
    print("=" * 100)
    engine.main()


if __name__ == "__main__":
    main()
