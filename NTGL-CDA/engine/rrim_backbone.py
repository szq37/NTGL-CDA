

















import os
import json
import math
import time
import argparse
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def load_matrix_from_path(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()

    if suffix in [".csv", ".txt"]:
        mat = np.loadtxt(path, delimiter=",")
    elif suffix == ".npy":
        mat = np.load(path)
    elif suffix == ".npz":
        z = np.load(path)
        key = "A" if "A" in z.files else z.files[0]
        mat = z[key]
    elif suffix in [".h5", ".hdf5"]:
        import h5py

        with h5py.File(path, "r") as f:
            if "infor" in f:
                mat = np.array(f["infor"])
            else:
                key = list(f.keys())[0]
                mat = np.array(f[key])
    else:
        raise ValueError(f"Unsupported matrix format: {path}")

    mat = np.asarray(mat, dtype=np.float32)
    mat = (mat > 0).astype(np.float32)
    return mat


def auto_load_dataset2(data_dir: str, matrix_arg: str = "auto") -> Tuple[np.ndarray, str]:
    data_dir_p = Path(data_dir)

    if matrix_arg != "auto":
        p = Path(matrix_arg)
        if not p.is_absolute():
            p = Path.cwd() / p
        return load_matrix_from_path(p), str(p)

    candidates = [
        data_dir_p / "514_62_circrna_disease_association_clean.csv",
        data_dir_p / "circRNA_cancer.h5",
        data_dir_p / "514_62_circrna_disease_assoication.csv",
    ]

    for p in candidates:
        if p.exists():
            return load_matrix_from_path(p), str(p)

    raise FileNotFoundError(
        "Cannot find Dataset2 matrix. Tried: "
        + ", ".join(str(x) for x in candidates)
    )


def make_bisgtar_style_folds(
    A: np.ndarray,
    n_folds: int,
    seed: int,
) -> List[Dict[str, np.ndarray]]:






    rng = np.random.RandomState(seed)

    pos = np.argwhere(A > 0.5)
    zero = np.argwhere(A < 0.5)

    rng.shuffle(pos)
    rng.shuffle(zero)

    pos_folds = np.array_split(pos, n_folds)
    zero_folds = np.array_split(zero, n_folds)

    folds = []

    for k in range(n_folds):
        test_pos = pos_folds[k]
        test_zero = zero_folds[k]

        train_pos = np.concatenate(
            [pos_folds[i] for i in range(n_folds) if i != k],
            axis=0,
        )
        train_zero = np.concatenate(
            [zero_folds[i] for i in range(n_folds) if i != k],
            axis=0,
        )

        A_train = np.zeros_like(A, dtype=np.float32)
        A_train[train_pos[:, 0], train_pos[:, 1]] = 1.0

        folds.append(
            {
                "fold": k,
                "train_pos": train_pos.astype(np.int64),
                "train_zero": train_zero.astype(np.int64),
                "test_pos": test_pos.astype(np.int64),
                "test_zero": test_zero.astype(np.int64),
                "A_train": A_train,
            }
        )

    return folds


def sample_coords(coords: np.ndarray, n: int, rng: np.random.RandomState) -> np.ndarray:
    if n <= 0:
        return np.empty((0, 2), dtype=np.int64)

    replace = n > len(coords)
    idx = rng.choice(len(coords), size=n, replace=replace)
    return coords[idx].astype(np.int64)


def coords_to_tensor(coords: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(coords, dtype=torch.long, device=device)


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LatentRelationGraphGenerator(nn.Module):







    def __init__(
        self,
        dim: int,
        topk_c: int,
        topk_d: int,
        edge_dropout: float = 0.0,
    ):
        super().__init__()

        self.q_c = nn.Linear(dim, dim, bias=False)
        self.k_c = nn.Linear(dim, dim, bias=False)

        self.q_d = nn.Linear(dim, dim, bias=False)
        self.k_d = nn.Linear(dim, dim, bias=False)

        self.topk_c = topk_c
        self.topk_d = topk_d
        self.edge_dropout = edge_dropout

    @staticmethod
    def _topk_sparse_attention(
        scores: torch.Tensor,
        topk: int,
        training: bool,
        edge_dropout: float,
    ) -> torch.Tensor:
        n = scores.size(0)
        device = scores.device

        if n <= 1:
            return torch.zeros_like(scores)

        eye = torch.eye(n, device=device, dtype=torch.bool)
        scores = scores.masked_fill(eye, -1e9)

        k = min(max(int(topk), 1), n - 1)

        vals, idx = torch.topk(scores, k=k, dim=-1)

        sparse_scores = torch.full_like(scores, -1e9)
        sparse_scores.scatter_(dim=-1, index=idx, src=vals)

        attn = torch.softmax(sparse_scores, dim=-1)
        attn = attn.masked_fill(eye, 0.0)

        if training and edge_dropout > 0:
            keep = (torch.rand_like(attn) > edge_dropout).float()
            attn = attn * keep
            attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        return attn

    def forward(
        self,
        Hc: torch.Tensor,
        Hd: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        Sc_scores = self.q_c(Hc) @ self.k_c(Hc).t() / math.sqrt(Hc.size(1))
        Sd_scores = self.q_d(Hd) @ self.k_d(Hd).t() / math.sqrt(Hd.size(1))

        Sc = self._topk_sparse_attention(
            Sc_scores,
            self.topk_c,
            self.training,
            self.edge_dropout,
        )

        Sd = self._topk_sparse_attention(
            Sd_scores,
            self.topk_d,
            self.training,
            self.edge_dropout,
        )

        return Sc, Sd


class MaskedCrossAttention(nn.Module):







    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()

        assert dim % heads == 0, "dim must be divisible by heads"

        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads

        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.out = nn.Linear(dim, dim)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        Qnodes: torch.Tensor,
        KVnodes: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        Nq = Qnodes.size(0)
        Nk = KVnodes.size(0)

        q = self.q(Qnodes).view(Nq, self.heads, self.head_dim).transpose(0, 1)
        k = self.k(KVnodes).view(Nk, self.heads, self.head_dim).transpose(0, 1)
        v = self.v(KVnodes).view(Nk, self.heads, self.head_dim).transpose(0, 1)

        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)

        mask_bool = mask.bool().unsqueeze(0)
        scores = scores.masked_fill(~mask_bool, -1e9)

        attn = torch.softmax(scores, dim=-1)
        attn = attn * mask_bool.float()
        attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(0, 1).contiguous().view(Nq, self.dim)

        return self.out(out)


class DualRelationGraphTransformerBlock(nn.Module):









    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()

        self.same_c = nn.Linear(dim, dim)
        self.same_d = nn.Linear(dim, dim)

        self.cross_c_from_d = MaskedCrossAttention(dim, heads, dropout)
        self.cross_d_from_c = MaskedCrossAttention(dim, heads, dropout)

        self.ln_c1 = nn.LayerNorm(dim)
        self.ln_d1 = nn.LayerNorm(dim)
        self.ln_c2 = nn.LayerNorm(dim)
        self.ln_d2 = nn.LayerNorm(dim)
        self.ln_c3 = nn.LayerNorm(dim)
        self.ln_d3 = nn.LayerNorm(dim)

        self.ffn_c = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

        self.ffn_d = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        Hc: torch.Tensor,
        Hd: torch.Tensor,
        Sc: torch.Tensor,
        Sd: torch.Tensor,
        A: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        Hc1 = self.ln_c1(Hc + self.dropout(self.same_c(Sc @ Hc)))
        Hd1 = self.ln_d1(Hd + self.dropout(self.same_d(Sd @ Hd)))

        cross_c = self.cross_c_from_d(Hc1, Hd1, A > 0.5)
        cross_d = self.cross_d_from_c(Hd1, Hc1, A.t() > 0.5)

        Hc2 = self.ln_c2(Hc1 + self.dropout(cross_c))
        Hd2 = self.ln_d2(Hd1 + self.dropout(cross_d))

        Hc3 = self.ln_c3(Hc2 + self.dropout(self.ffn_c(Hc2)))
        Hd3 = self.ln_d3(Hd2 + self.dropout(self.ffn_d(Hd2)))

        return Hc3, Hd3


class EdgeTokenDenoisingDecoder(nn.Module):










    def __init__(self, dim: int, tensor_rank: int, dropout: float):
        super().__init__()

        self.dim = dim
        self.tensor_rank = tensor_rank

        self.tensor = nn.Parameter(torch.empty(tensor_rank, dim, dim))
        nn.init.xavier_uniform_(self.tensor)

        self.tensor_proj = nn.Linear(tensor_rank, dim)
        self.edge_linear = nn.Linear(dim * 2, dim)

        self.q_edge = nn.Linear(dim, dim, bias=False)

        self.k_c = nn.Linear(dim, dim, bias=False)
        self.v_c = nn.Linear(dim, dim, bias=False)

        self.k_d = nn.Linear(dim, dim, bias=False)
        self.v_d = nn.Linear(dim, dim, bias=False)

        self.obs_bias = nn.Parameter(torch.tensor(1.0))

        self.ctx_gate = nn.Sequential(
            nn.Linear(dim * 3, dim),
            nn.Sigmoid(),
        )

        self.ln1 = nn.LayerNorm(dim)

        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

        self.ln2 = nn.LayerNorm(dim)

        self.out = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        Hc: torch.Tensor,
        Hd: torch.Tensor,
        Sc: torch.Tensor,
        Sd: torch.Tensor,
        A: torch.Tensor,
        pairs: torch.Tensor,
    ) -> torch.Tensor:
        ci = pairs[:, 0]
        dj = pairs[:, 1]

        hc = Hc[ci]
        hd = Hd[dj]

        tensor_interaction = torch.einsum(
            "bd,rdk,bk->br",
            hc,
            self.tensor,
            hd,
        )

        edge = torch.tanh(
            self.tensor_proj(tensor_interaction)
            + self.edge_linear(torch.cat([hc, hd], dim=-1))
        )

        q = self.q_edge(edge)

        Kc = self.k_c(Hc)
        Vc = self.v_c(Hc)

        Kd = self.k_d(Hd)
        Vd = self.v_d(Hd)

        score_c = q @ Kc.t() / math.sqrt(self.dim)
        latent_bias_c = torch.log(Sc[ci] + 1e-12)
        observed_c = A[:, dj].t()
        score_c = score_c + latent_bias_c + self.obs_bias * observed_c
        attn_c = torch.softmax(score_c, dim=-1)
        ctx_c = attn_c @ Vc

        score_d = q @ Kd.t() / math.sqrt(self.dim)
        latent_bias_d = torch.log(Sd[dj] + 1e-12)
        observed_d = A[ci, :]
        score_d = score_d + latent_bias_d + self.obs_bias * observed_d
        attn_d = torch.softmax(score_d, dim=-1)
        ctx_d = attn_d @ Vd

        gate = self.ctx_gate(torch.cat([edge, ctx_c, ctx_d], dim=-1))

        edge = self.ln1(edge + self.dropout(gate * (ctx_c + ctx_d)))
        edge = self.ln2(edge + self.dropout(self.ffn(edge)))

        logits = self.out(edge).squeeze(-1)

        return logits


class RRIMBackbone(nn.Module):
    def __init__(
        self,
        n_circ: int,
        n_dis: int,
        dim: int = 128,
        layers: int = 2,
        heads: int = 4,
        topk_c: int = 20,
        topk_d: int = 10,
        dropout: float = 0.2,
        edge_dropout: float = 0.1,
        tensor_rank: int = 64,
    ):
        super().__init__()

        self.n_circ = n_circ
        self.n_dis = n_dis
        self.dim = dim

        self.circ_proj = MLP(n_dis, dim, dim, dropout)
        self.dis_proj = MLP(n_circ, dim, dim, dropout)

        self.init_ln_c = nn.LayerNorm(dim)
        self.init_ln_d = nn.LayerNorm(dim)

        self.graph_gen = LatentRelationGraphGenerator(
            dim=dim,
            topk_c=topk_c,
            topk_d=topk_d,
            edge_dropout=edge_dropout,
        )

        self.blocks = nn.ModuleList(
            [
                DualRelationGraphTransformerBlock(
                    dim=dim,
                    heads=heads,
                    dropout=dropout,
                )
                for _ in range(layers)
            ]
        )

        self.decoder = EdgeTokenDenoisingDecoder(
            dim=dim,
            tensor_rank=tensor_rank,
            dropout=dropout,
        )

    @staticmethod
    def latent_graph_regularization(S: torch.Tensor) -> torch.Tensor:
        entropy = -(S * torch.log(S + 1e-12)).sum(dim=-1).mean()
        symmetry = ((S - S.t()) ** 2).mean()
        return entropy + 0.1 * symmetry

    def encode(
        self,
        A: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        Hc = self.init_ln_c(self.circ_proj(A))
        Hd = self.init_ln_d(self.dis_proj(A.t()))

        graph_reg = torch.tensor(0.0, device=A.device)

        Sc = None
        Sd = None

        for block in self.blocks:
            Sc, Sd = self.graph_gen(Hc, Hd)

            graph_reg = (
                graph_reg
                + self.latent_graph_regularization(Sc)
                + self.latent_graph_regularization(Sd)
            )

            Hc, Hd = block(Hc, Hd, Sc, Sd, A)

        Sc, Sd = self.graph_gen(Hc, Hd)

        graph_reg = (
            graph_reg
            + self.latent_graph_regularization(Sc)
            + self.latent_graph_regularization(Sd)
        )

        return Hc, Hd, Sc, Sd, graph_reg

    def score_pairs(
        self,
        Hc: torch.Tensor,
        Hd: torch.Tensor,
        Sc: torch.Tensor,
        Sd: torch.Tensor,
        A: torch.Tensor,
        pairs: torch.Tensor,
    ) -> torch.Tensor:
        return self.decoder(Hc, Hd, Sc, Sd, A, pairs)

    def forward(
        self,
        A: torch.Tensor,
        pairs: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        Hc, Hd, Sc, Sd, graph_reg = self.encode(A)
        logits = self.score_pairs(Hc, Hd, Sc, Sd, A, pairs)
        return logits, graph_reg


@torch.no_grad()
def predict_pairs(
    model: RRIMBackbone,
    A_np: np.ndarray,
    pairs_np: np.ndarray,
    device: torch.device,
    chunk_size: int = 4096,
) -> np.ndarray:
    model.eval()

    A = torch.as_tensor(A_np, dtype=torch.float32, device=device)

    Hc, Hd, Sc, Sd, _ = model.encode(A)

    scores = []

    for st in range(0, len(pairs_np), chunk_size):
        batch = coords_to_tensor(pairs_np[st : st + chunk_size], device)
        logits = model.score_pairs(Hc, Hd, Sc, Sd, A, batch)
        scores.append(torch.sigmoid(logits).detach().cpu().numpy())

    if len(scores) == 0:
        return np.array([], dtype=np.float32)

    return np.concatenate(scores, axis=0)



def ranking_metrics_at_k(
    y_true: np.ndarray,
    y_score: np.ndarray,
    topk_values: List[int],
) -> Dict[str, float]:












    y_true = np.asarray(y_true).astype(np.int64)
    y_score = np.asarray(y_score).astype(np.float64)

    order = np.argsort(-y_score)
    total_pos = int(y_true.sum())
    n = len(y_true)

    metrics = {}

    for k in topk_values:
        k = int(k)
        kk = min(k, n)

        top_idx = order[:kk]
        top_labels = y_true[top_idx]

        hits = int(top_labels.sum())
        precision_k = hits / kk if kk > 0 else 0.0
        recall_k = hits / total_pos if total_pos > 0 else 0.0

        discounts = 1.0 / np.log2(np.arange(2, kk + 2))
        dcg = float((top_labels.astype(np.float64) * discounts).sum())

        ideal_hits = min(total_pos, kk)
        if ideal_hits > 0:
            idcg = float(discounts[:ideal_hits].sum())
            ndcg_k = dcg / idcg if idcg > 0 else 0.0
        else:
            ndcg_k = 0.0

        metrics[f"Top@{k}"] = float(hits)
        metrics[f"Precision@{k}"] = float(precision_k)
        metrics[f"Recall@{k}"] = float(recall_k)
        metrics[f"NDCG@{k}"] = float(ndcg_k)

    return metrics


def evaluate_fold(
    model: RRIMBackbone,
    A_train: np.ndarray,
    test_pos: np.ndarray,
    test_zero: np.ndarray,
    device: torch.device,
    topk_values: List[int] = None,
) -> Dict[str, float]:
    if topk_values is None:
        topk_values = [10, 20, 50, 100, 200]

    test_pairs = np.concatenate([test_pos, test_zero], axis=0).astype(np.int64)

    y_true = np.concatenate(
        [
            np.ones(len(test_pos)),
            np.zeros(len(test_zero)),
        ],
        axis=0,
    ).astype(np.int64)

    y_score = predict_pairs(model, A_train, test_pairs, device)

    y_pred = (y_score >= 0.5).astype(np.int64)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "AUC": float(roc_auc_score(y_true, y_score)),
        "AUPR": float(average_precision_score(y_true, y_score)),
    }

    metrics.update(ranking_metrics_at_k(y_true, y_score, topk_values))

    return metrics


def train_one_fold(
    args,
    fold_data: Dict[str, np.ndarray],
    fold_seed: int,
    device: torch.device,
) -> Tuple[Dict[str, float], RRIMBackbone]:
    rng = np.random.RandomState(fold_seed)

    A_base = fold_data["A_train"].astype(np.float32)

    train_pos = fold_data["train_pos"]
    train_zero = fold_data["train_zero"]

    n_circ, n_dis = A_base.shape

    model = RRIMBackbone(
        n_circ=n_circ,
        n_dis=n_dis,
        dim=args.dim,
        layers=args.layers,
        heads=args.heads,
        topk_c=args.topk_c,
        topk_d=args.topk_d,
        dropout=args.dropout,
        edge_dropout=args.edge_dropout,
        tensor_rank=args.tensor_rank,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    best_loss = float("inf")
    best_state = None
    bad = 0

    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()

        n_mask = int(round(len(train_pos) * args.mask_ratio))

        if args.mask_ratio > 0:
            n_mask = min(max(n_mask, 1), max(len(train_pos) - 1, 1))
        else:
            n_mask = 0

        if n_mask > 0:
            mask_idx = rng.choice(len(train_pos), size=n_mask, replace=False)

            mask_flag = np.zeros(len(train_pos), dtype=bool)
            mask_flag[mask_idx] = True

            mask_pos = train_pos[mask_flag]
            obs_pos = train_pos[~mask_flag]
        else:
            mask_pos = np.empty((0, 2), dtype=np.int64)
            obs_pos = train_pos

        A_epoch = A_base.copy()

        if len(mask_pos) > 0:
            A_epoch[mask_pos[:, 0], mask_pos[:, 1]] = 0.0

        n_pos_for_loss = len(obs_pos) + len(mask_pos)
        n_total_neg = max(1, int(args.neg_ratio * n_pos_for_loss))

        hard_neg = np.empty((0, 2), dtype=np.int64)

        if args.hard_ratio > 0 and epoch >= args.hard_start:
            pool_n = min(len(train_zero), args.hard_pool)
            pool = sample_coords(train_zero, pool_n, rng)

            pool_scores = predict_pairs(
                model,
                A_epoch,
                pool,
                device,
                chunk_size=args.eval_chunk_size,
            )

            n_hard = min(int(args.hard_ratio * n_pos_for_loss), len(pool))

            if n_hard > 0:
                hard_idx = np.argsort(-pool_scores)[:n_hard]
                hard_neg = pool[hard_idx]

        n_rand = max(1, n_total_neg - len(hard_neg))
        rand_neg = sample_coords(train_zero, n_rand, rng)

        neg_pairs = np.concatenate([rand_neg, hard_neg], axis=0).astype(np.int64)

        pairs_np = np.concatenate([obs_pos, mask_pos, neg_pairs], axis=0).astype(np.int64)

        labels_np = np.concatenate(
            [
                np.ones(len(obs_pos), dtype=np.float32),
                np.ones(len(mask_pos), dtype=np.float32),
                np.zeros(len(neg_pairs), dtype=np.float32),
            ],
            axis=0,
        )

        weights_np = np.concatenate(
            [
                np.ones(len(obs_pos), dtype=np.float32),
                np.ones(len(mask_pos), dtype=np.float32) * args.lambda_mask,
                np.ones(len(neg_pairs), dtype=np.float32),
            ],
            axis=0,
        )

        A_tensor = torch.as_tensor(A_epoch, dtype=torch.float32, device=device)
        pairs = coords_to_tensor(pairs_np, device)
        labels = torch.as_tensor(labels_np, dtype=torch.float32, device=device)
        weights = torch.as_tensor(weights_np, dtype=torch.float32, device=device)

        optimizer.zero_grad()

        logits, graph_reg = model(A_tensor, pairs)

        bce = F.binary_cross_entropy_with_logits(
            logits,
            labels,
            weight=weights,
        )

        loss = bce + args.lambda_graph * graph_reg

        loss.backward()

        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        optimizer.step()

        loss_val = float(loss.detach().cpu())
        history.append(loss_val)

        if loss_val < best_loss - 1e-6:
            best_loss = loss_val
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            bad = 0
        else:
            bad += 1

        if epoch == 1 or epoch % args.print_every == 0 or epoch == args.epochs:
            print(
                f"    epoch {epoch:04d} | "
                f"loss={loss_val:.6f} | "
                f"bce={float(bce.detach().cpu()):.6f} | "
                f"graph={float(graph_reg.detach().cpu()):.6f} | "
                f"neg={len(neg_pairs)} | "
                f"mask={len(mask_pos)}"
            )

        if args.patience > 0 and bad >= args.patience:
            print(
                f"    early stop at epoch {epoch}, "
                f"best train loss={best_loss:.6f}"
            )
            break




    metrics = evaluate_fold(
        model,
        A_base,
        fold_data["test_pos"],
        fold_data["test_zero"],
        device,
        topk_values=args.topk_values,
    )

    metrics["best_train_loss"] = float(best_loss)
    metrics["epochs_ran"] = int(len(history))

    return metrics, model



def summarize_metrics(fold_metrics: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    base_keys = ["accuracy", "recall", "precision", "F1", "AUC", "AUPR"]

    metric_keys = []
    for k, v in fold_metrics[0].items():
        if isinstance(v, (int, float, np.integer, np.floating)):
            if k not in ["best_train_loss", "epochs_ran"]:
                metric_keys.append(k)

    def metric_sort_key(x: str):
        if x in base_keys:
            return (0, base_keys.index(x), 0)
        if "@" in x:
            name, kk = x.split("@", 1)
            order = {"Top": 1, "Precision": 2, "Recall": 3, "NDCG": 4}.get(name, 9)
            try:
                kk = int(kk)
            except Exception:
                kk = 999999
            return (1, kk, order)
        return (2, 0, x)

    metric_keys = sorted(set(metric_keys), key=metric_sort_key)

    summary = {}

    for k in metric_keys:
        vals = np.array([m[k] for m in fold_metrics], dtype=np.float64)
        summary[k] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=0)),
        }

    return summary


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the NTGL-CDA RRIM backbone with the Bi-SGTAR protocol."
    )

    parser.add_argument("--data_dir", type=str, default="data/Dataset2")
    parser.add_argument(
        "--matrix",
        type=str,
        default="auto",
        help="auto or path to csv/npy/npz/h5 matrix",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="results/NTGL-CDA_RRIM_dataset2",
    )

    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--folds", type=int, default=5)

    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument(
        "--patience",
        type=int,
        default=80,
        help="early stopping by train loss only; set 0 to disable",
    )

    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)

    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)

    parser.add_argument("--topk_c", type=int, default=20)
    parser.add_argument("--topk_d", type=int, default=10)

    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--edge_dropout", type=float, default=0.1)
    parser.add_argument("--tensor_rank", type=int, default=64)

    parser.add_argument("--mask_ratio", type=float, default=0.15)

    parser.add_argument("--neg_ratio", type=int, default=5)
    parser.add_argument("--hard_ratio", type=float, default=1.0)
    parser.add_argument("--hard_start", type=int, default=50)
    parser.add_argument("--hard_pool", type=int, default=12000)

    parser.add_argument("--lambda_mask", type=float, default=1.0)
    parser.add_argument("--lambda_graph", type=float, default=1e-4)

    parser.add_argument("--grad_clip", type=float, default=5.0)

    parser.add_argument("--eval_chunk_size", type=int, default=4096)
    parser.add_argument("--print_every", type=int, default=20)

    parser.add_argument(
        "--rank_topk",
        type=str,
        default="10,20,50,100,200",
        help="comma-separated K values for Top@K, Precision@K, Recall@K and NDCG@K",
    )


    parser.add_argument("--cpu", action="store_true")

    return parser.parse_args()


def main():
    args = parse_args()

    args.topk_values = sorted(
        set(int(x.strip()) for x in args.rank_topk.split(",") if x.strip())
    )
    if len(args.topk_values) == 0:
        raise ValueError("--rank_topk cannot be empty")

    set_seed(args.seed)

    ensure_dir(args.out_dir)

    use_cuda = torch.cuda.is_available() and not args.cpu
    device = torch.device("cuda" if use_cuda else "cpu")

    print("=" * 100)
    print("NTGL-CDA RRIM backbone")
    print("Working directory:", os.getcwd())
    print("torch:", torch.__version__)
    print("cuda available:", torch.cuda.is_available())
    print("use cuda:", use_cuda)

    if use_cuda:
        print("GPU:", torch.cuda.get_device_name(0))

    print("=" * 100)

    A, matrix_path = auto_load_dataset2(args.data_dir, args.matrix)

    print("Dataset2 matrix check")
    print("path:", matrix_path)
    print("shape:", A.shape)
    print("positives:", int(A.sum()))
    print("sparsity:", float(1.0 - A.sum() / A.size))
    print("=" * 100)

    folds = make_bisgtar_style_folds(A, args.folds, args.seed)

    print("Bi-SGTAR-style split check")
    print("positive fold sizes:", [len(f["test_pos"]) for f in folds])
    print("zero fold sizes:", [len(f["test_zero"]) for f in folds])
    print("=" * 100)

    all_metrics = []

    start = time.time()

    for f in folds:
        k = f["fold"]

        print(f"\nFold {k + 1}/{args.folds}")
        print(
            "  train positives:",
            len(f["train_pos"]),
            "test positives:",
            len(f["test_pos"]),
        )
        print(
            "  train zeros:",
            len(f["train_zero"]),
            "test zeros:",
            len(f["test_zero"]),
        )

        metrics, model = train_one_fold(
            args,
            f,
            fold_seed=args.seed * 1000 + k,
            device=device,
        )

        all_metrics.append(metrics)

        print(
            "  Fold result | "
            f"accuracy:{metrics['accuracy']:.4f}, "
            f"recall:{metrics['recall']:.4f}, "
            f"precision:{metrics['precision']:.4f}, "
            f"F1:{metrics['F1']:.4f}, "
            f"AUC:{metrics['AUC']:.4f}, "
            f"AUPR:{metrics['AUPR']:.4f}"
        )

        rank_items = []
        for kk in args.topk_values:
            rank_items.append(f"Top@{kk}:{metrics[f'Top@{kk}']:.1f}")
            rank_items.append(f"Precision@{kk}:{metrics[f'Precision@{kk}']:.4f}")
            rank_items.append(f"Recall@{kk}:{metrics[f'Recall@{kk}']:.4f}")
            rank_items.append(f"NDCG@{kk}:{metrics[f'NDCG@{kk}']:.4f}")
        print("  Ranking | " + ", ".join(rank_items))

        torch.save(
            model.state_dict(),
            Path(args.out_dir) / f"fold_{k}_model.pt",
        )

    summary = summarize_metrics(all_metrics)

    print("\n" + "=" * 100)
    print("The average values")
    print(
        f"accuracy:{summary['accuracy']['mean']:.4f}±{summary['accuracy']['std']:.4f},"
        f"recall:{summary['recall']['mean']:.4f}±{summary['recall']['std']:.4f},"
        f"precision:{summary['precision']['mean']:.4f}±{summary['precision']['std']:.4f},"
        f"F1:{summary['F1']['mean']:.4f}±{summary['F1']['std']:.4f}"
    )
    print(
        f"AUC:{summary['AUC']['mean']:.4f}±{summary['AUC']['std']:.4f},"
        f"AUPR:{summary['AUPR']['mean']:.4f}±{summary['AUPR']['std']:.4f}"
    )
    print("\nRanking metrics")
    for kk in args.topk_values:
        print(
            f"Top@{kk}:{summary[f'Top@{kk}']['mean']:.2f}±{summary[f'Top@{kk}']['std']:.2f},"
            f"Precision@{kk}:{summary[f'Precision@{kk}']['mean']:.4f}±{summary[f'Precision@{kk}']['std']:.4f},"
            f"Recall@{kk}:{summary[f'Recall@{kk}']['mean']:.4f}±{summary[f'Recall@{kk}']['std']:.4f},"
            f"NDCG@{kk}:{summary[f'NDCG@{kk}']['mean']:.4f}±{summary[f'NDCG@{kk}']['std']:.4f}"
        )

    print("Total time: %.2f seconds" % (time.time() - start))
    print("=" * 100)

    result = {
        "args": vars(args),
        "matrix_path": matrix_path,
        "matrix_shape": list(A.shape),
        "positives": int(A.sum()),
        "fold_metrics": all_metrics,
        "summary": summary,
    }

    with open(Path(args.out_dir) / "summary.json", "w", encoding="utf-8") as fw:
        json.dump(result, fw, indent=2, ensure_ascii=False)

    print("Saved summary to:", Path(args.out_dir) / "summary.json")


if __name__ == "__main__":
    main()
