











from __future__ import print_function

import argparse
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

import training_engine as base
import final_runtime

_ORIGINAL_SHORT_FORWARD = base.a2.FixedDHRFA2Decoder.forward


class BoundedScoreFusionHead(nn.Module):


    def __init__(self, alpha: float) -> None:
        super().__init__()
        if alpha <= 0:
            raise ValueError("fixed fusion alpha must be positive")
        self.input_dim = 1
        self.max_abs_delta = float(alpha)
        self.feature_mode = "fixed_factor"
        self.register_buffer("factor_center", torch.zeros(()))

    @torch.no_grad()
    def set_center(self, value: torch.Tensor) -> None:
        self.factor_center.copy_(value.detach().to(self.factor_center))

    def forward(
        self,
        struct_logit: torch.Tensor,
        factor_logit: Optional[torch.Tensor] = None,
        left: Optional[torch.Tensor] = None,
        right: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del struct_logit, left, right
        if factor_logit is None:
            raise ValueError("fixed factor fusion requires factor logits")
        centered = factor_logit - self.factor_center.to(
            device=factor_logit.device, dtype=factor_logit.dtype
        )
        return self.max_abs_delta * torch.tanh(centered)


def _mean_list(tensor: torch.Tensor) -> List[float]:
    if tensor.numel() == 0:
        return []
    return [float(value.item()) for value in tensor.mean(dim=0)]


def _uniform_available_fusion(
    hop0: torch.Tensor,
    hop1: torch.Tensor,
    hop2: torch.Tensor,
    one_available: torch.Tensor,
    two_available: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    candidates = torch.stack([hop0, hop1, hop2], dim=1)
    availability = torch.stack(
        [
            torch.ones_like(one_available, dtype=torch.bool),
            one_available.bool(),
            two_available.bool(),
        ],
        dim=1,
    )
    weights = availability.to(dtype=hop0.dtype)
    weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1.0)
    fused = torch.sum(candidates * weights.unsqueeze(2), dim=1)

    local_available = availability[:, :2].to(dtype=hop0.dtype)
    local_weights = local_available / local_available.sum(
        dim=1, keepdim=True
    ).clamp_min(1.0)
    global_weights = torch.stack(
        [weights[:, 0] + weights[:, 1], weights[:, 2]], dim=1
    )
    return fused, weights, {
        "local_weights": local_weights,
        "global_weights": global_weights,
    }


def uniform_short_forward(
    self: nn.Module,
    *inputs: Any,
    **kwargs: Any,
) -> torch.Tensor:

    if not hasattr(self, "short_hop_mode"):
        return _ORIGINAL_SHORT_FORWARD(self, *inputs, **kwargs)

    if self._input_mapping is None:
        self._input_mapping = base.a2.identify_decoder_inputs(
            inputs=inputs,
            kwargs=kwargs,
            n_circ=self.n_circ,
            n_dis=self.n_dis,
            dim=self.dim,
        )
    mapping = self._input_mapping
    Hc = base.a2.read_mapped_tensor(mapping, "Hc", inputs, kwargs)
    Hd = base.a2.read_mapped_tensor(mapping, "Hd", inputs, kwargs)
    Sc = base.a2.read_mapped_tensor(mapping, "Sc", inputs, kwargs)
    Sd = base.a2.read_mapped_tensor(mapping, "Sd", inputs, kwargs)
    A = base.a2.read_mapped_tensor(mapping, "A", inputs, kwargs)
    pairs = base.a2.read_mapped_tensor(mapping, "pairs", inputs, kwargs)

    if pairs.dim() != 2 or pairs.size(1) != 2:
        raise ValueError("pairs must have shape [batch, 2]")
    if A.shape != (self.n_circ, self.n_dis):
        raise ValueError("association matrix shape mismatch")

    pairs = pairs.long()
    pair_count = int(pairs.size(0))
    circ_index = pairs[:, 0]
    disease_index = pairs[:, 1]
    base_logit = self._extract_base_logits(
        self.base_decoder(*inputs, **kwargs), pair_count
    )

    Sc_norm, circ_same_degree = base.a2.normalize_same_type_relation(
        relation=Sc,
        keep_diagonal=self.keep_relation_diagonal,
    )
    Sd_norm, disease_same_degree = base.a2.normalize_same_type_relation(
        relation=Sd,
        keep_diagonal=self.keep_relation_diagonal,
    )

    A_nonnegative = A.clamp_min(0.0)
    circ_bip_degree = A_nonnegative.sum(dim=1)
    disease_bip_degree = A_nonnegative.sum(dim=0)

    circ_one_available = circ_same_degree > 1e-8
    disease_one_available = disease_same_degree > 1e-8
    circ_two_available = (
        torch.matmul(
            Sc_norm,
            circ_one_available.to(dtype=Sc_norm.dtype).unsqueeze(1),
        ).squeeze(1)
        > 1e-8
    )
    disease_two_available = (
        torch.matmul(
            Sd_norm,
            disease_one_available.to(dtype=Sd_norm.dtype).unsqueeze(1),
        ).squeeze(1)
        > 1e-8
    )

    Hc0, Hc1, Hc2 = self._two_hop_propagation(Sc_norm, Hc)
    Hd0, Hd1, Hd2 = self._two_hop_propagation(Sd_norm, Hd)

    Zc, circ_weights, circ_diag = _uniform_available_fusion(
        Hc0, Hc1, Hc2, circ_one_available, circ_two_available
    )
    Zd, disease_weights, disease_diag = _uniform_available_fusion(
        Hd0, Hd1, Hd2, disease_one_available, disease_two_available
    )

    circ_logit = self.circ_view_scorer(
        Zc[circ_index], Hd[disease_index]
    )
    disease_logit = self.disease_view_scorer(
        Hc[circ_index], Zd[disease_index]
    )
    score_stack = torch.stack(
        [base_logit, circ_logit, disease_logit], dim=1
    )
    weights = self.fixed_view_weights.to(
        device=score_stack.device, dtype=score_stack.dtype
    )
    weights = weights / weights.sum().clamp_min(1e-8)
    logits = torch.sum(score_stack * weights.unsqueeze(0), dim=1)
    logits = logits + self.output_bias

    if not torch.isfinite(logits).all():
        raise FloatingPointError(
            "NTGL-CDA structural decoder produced non-finite logits"
        )

    with torch.no_grad():
        self.last_diagnostics = {
            "pair_count": pair_count,
            "configuration": self.configuration,
            "view_logit_mean": _mean_list(score_stack),
            "fusion_weight_mean": [
                float(x) for x in weights.detach().cpu()
            ],
            "output_bias": float(self.output_bias.detach().cpu().item()),
            "logit_mean": (
                float(logits.mean().item()) if pair_count else 0.0
            ),
            "logit_std": (
                float(logits.std(unbiased=False).item())
                if pair_count else 0.0
            ),
            "circ_relation_view_weight_mean": _mean_list(circ_weights),
            "disease_relation_view_weight_mean": _mean_list(disease_weights),
            "circ_local_gate_mean": _mean_list(
                circ_diag["local_weights"]
            ),
            "circ_global_gate_mean": _mean_list(
                circ_diag["global_weights"]
            ),
            "disease_local_gate_mean": _mean_list(
                disease_diag["local_weights"]
            ),
            "disease_global_gate_mean": _mean_list(
                disease_diag["global_weights"]
            ),
            "circ_zero_bipartite_fraction": float(
                (circ_bip_degree <= 1e-8).float().mean().item()
            ),
            "disease_zero_bipartite_fraction": float(
                (disease_bip_degree <= 1e-8).float().mean().item()
            ),
        }
    return logits



base.a2.FixedDHRFA2Decoder.forward = uniform_short_forward


class NTGLCDADecoder(base.RSLELRRCDecoder):


    def __init__(
        self,
        *args: Any,
        fixed_factor_alpha: float = 0.20,
        ablation_mode: str = "final",
        **kwargs: Any,
    ) -> None:
        self.ablation_mode = final_runtime.model_name()
        self.tensor_only = self.ablation_mode == "tensor_only"
        self.tensor_with_inherited_structural_view = self.ablation_mode == "tensor_with_inherited_structural_view"
        self.tensor_plus_lowrank = final_runtime.direct_tensor_to_lowrank()
        super().__init__(*args, **kwargs)
        self.short_hop_mode = "relation_view"
        self.short_view_mode = "all"
        self.final_fusion_mode = "fixed_factor"
        self.fixed_factor_alpha = float(fixed_factor_alpha)
        self.residual_head = BoundedScoreFusionHead(
            alpha=self.fixed_factor_alpha
        ).to(next(self.parameters()).device)
        self.residual_feature_mode = str(self.residual_head.feature_mode)


        for parameter in self.hierarchical_fusion.parameters():
            parameter.requires_grad_(False)

    @property
    def configuration(self) -> Dict[str, Any]:
        config = dict(super().configuration)
        config.update(
            {
                "model": "NTGL-CDA",
                "paper_modules": [
                    "RRIM",
                    "ACBA",
                    "NTI",
                    "GLM",
                    "Bounded Score Fusion",
                ],
                "relation_view_mode": "base_circ_disease",
                "short_view_mode": "all",
                "final_fusion_mode": "fixed_factor",
                "fixed_factor_alpha": self.fixed_factor_alpha,
                "ablation_mode": self.ablation_mode,
                "tensor_only": bool(self.tensor_only),
                "tensor_with_inherited_structural_view": bool(self.tensor_with_inherited_structural_view),
                "tensor_plus_lowrank": bool(self.tensor_plus_lowrank),
            }
        )
        return config

    @property
    def glm(self) -> Optional[nn.Module]:

        return self.factor_bank

    @property
    def bounded_score_fusion(self) -> nn.Module:

        return self.residual_head

    def _forward_tensor_plus_lowrank(self, *inputs: Any, **kwargs: Any) -> torch.Tensor:





        if self._input_mapping is None:
            self._input_mapping = base.a2.identify_decoder_inputs(
                inputs=inputs,
                kwargs=kwargs,
                n_circ=self.n_circ,
                n_dis=self.n_dis,
                dim=self.dim,
            )
        mapping = self._input_mapping
        pairs = base.a2.read_mapped_tensor(
            mapping, "pairs", inputs, kwargs
        ).long()
        pair_count = int(pairs.size(0))
        structural_anchor = self._extract_base_logits(
            self.base_decoder(*inputs, **kwargs), pair_count
        )
        inactive_structural_increment = torch.zeros_like(structural_anchor)
        structural_logit = structural_anchor

        if self.factor_bank is not None:
            factor_logit, left, right = self.factor_bank.pair_outputs(pairs)
            factor_regularization = self.factor_bank.regularization()
        else:
            factor_logit = torch.zeros_like(structural_logit)
            left = None
            right = None
            factor_regularization = structural_logit.new_zeros(())

        if self.factor_bank is None:


            correction = torch.zeros_like(structural_logit)
        else:
            correction = self.residual_head(
                struct_logit=structural_logit,
                factor_logit=factor_logit,
                left=left,
                right=right,
            )
        logits = structural_logit + correction
        if not torch.isfinite(logits).all():
            raise FloatingPointError(
                "NTGL-CDA NTI + GLM fusion produced non-finite logits"
            )

        zero_vector = torch.zeros_like(structural_anchor)
        self.last_aux_tensors = {
            "nti_logits": structural_anchor,
            "tensor_completion_logits": structural_anchor,
            "a2_core_logits": structural_anchor,
            "structural_anchor_logits": structural_anchor,
            "inactive_structural_increment": inactive_structural_increment,
            "diffusion_correction": inactive_structural_increment,
            "inactive_null_weight": zero_vector,
            "diffusion_null_weight": zero_vector,
            "inactive_long_mass": zero_vector,
            "diffusion_long_mass": zero_vector,
            "inactive_reliability_gate": zero_vector,
            "diffusion_reliability_gate": zero_vector,
            "inactive_expert_disagreement": zero_vector,
            "diffusion_expert_disagreement": zero_vector,
            "structural_logits": structural_logit,
            "glm_logits": factor_logit,
            "factor_logits": factor_logit,
            "glm_regularization": factor_regularization,
            "factor_regularization": factor_regularization,
            "bounded_fusion_delta": correction,
            "correction": correction,
            "ntgl_cda_logits": logits,
            "final_logits": logits,
        }

        with torch.no_grad():
            factor_scale = 0.0
            if self.factor_bank is not None:
                factor_scale = float(self.factor_bank.mean_logit_scale())
            pair_aux = (
                self.factor_bank.last_pair_aux
                if self.factor_bank is not None else None
            )
            diagnostics = {
                "configuration": self.configuration,
                "pair_count": pair_count,
                "tensor_plus_lowrank": True,
                "logit_mean": (
                    float(structural_logit.mean().item()) if pair_count else 0.0
                ),
                "logit_std": (
                    float(structural_logit.std(unbiased=False).item())
                    if pair_count else 0.0
                ),
                "inactive_long_range_path": {
                    "mode": "none",
                    "structural_anchor_mean": float(structural_anchor.mean().item()),
                    "structural_anchor_std": float(
                        structural_anchor.std(unbiased=False).item()
                    ),
                    "inactive_structural_increment_mean": 0.0,
                    "inactive_structural_increment_rms": 0.0,
                    "inactive_structural_increment_max_abs": 0.0,
                    "expert_names": [],
                    "route_weight_mean": [],
                    "selected_frequency": [],
                    "route_entropy_mean": 0.0,
                    "inactive_path_score_mean": 0.0,
                    "null_weight_mean": 0.0,
                    "selected_long_mass_mean": 0.0,
                    "reliability_gate_mean": 0.0,
                    "reliability_gate_std": 0.0,
                    "expert_disagreement_mean": 0.0,
                    "structural_uncertainty_mean": 0.0,
                    "score_discrepancy_mean": 0.0,
                },
                "low_rank_calibration": {
                    "struct_logit_mean": float(structural_logit.mean().item()),
                    "struct_logit_std": float(
                        structural_logit.std(unbiased=False).item()
                    ),
                    "factor_logit_mean": float(factor_logit.mean().item()),
                    "factor_logit_std": float(
                        factor_logit.std(unbiased=False).item()
                    ),
                    "factor_scale": factor_scale,
                    "factor_regularization": float(factor_regularization.item()),
                    "module3_mode": str(self.module3_mode),
                    "scale_weight_mean": (
                        pair_aux["scale_weights"].mean(dim=0).detach().cpu().tolist()
                        if pair_aux and "scale_weights" in pair_aux else []
                    ),
                    "low_rank_uncertainty_mean": (
                        float(pair_aux["uncertainty"].mean().item())
                        if pair_aux and "uncertainty" in pair_aux else 0.0
                    ),
                    "low_rank_confidence_mean": (
                        float(pair_aux["low_rank_confidence"].mean().item())
                        if pair_aux and "low_rank_confidence" in pair_aux else 1.0
                    ),
                    "factor_increment_mean": (
                        float(pair_aux.get(
                            "factor_increment", factor_logit.new_zeros(())
                        ).mean().item())
                        if pair_aux else 0.0
                    ),
                    "factor_increment_rms": (
                        base.tensor_rms(pair_aux.get(
                            "factor_increment", factor_logit.new_zeros(())
                        ))
                        if pair_aux else 0.0
                    ),
                    "representation_mix_mean": (
                        float(pair_aux.get(
                            "representation_mix", factor_logit.new_zeros(())
                        ).mean().item())
                        if pair_aux else 0.0
                    ),
                    "correction_mean": float(correction.mean().item()),
                    "correction_rms": base.tensor_rms(correction),
                    "correction_max_abs": (
                        float(correction.abs().max().item())
                        if correction.numel() else 0.0
                    ),
                },
                "final_logit_mean": float(logits.mean().item()),
                "final_logit_std": float(logits.std(unbiased=False).item()),
            }
            self.last_diagnostics = diagnostics
        return logits

    def forward(self, *inputs: Any, **kwargs: Any) -> torch.Tensor:
        if self.tensor_plus_lowrank:
            return self._forward_tensor_plus_lowrank(*inputs, **kwargs)
        if not self.tensor_only and not self.tensor_with_inherited_structural_view:
            return super().forward(*inputs, **kwargs)

        if self.tensor_with_inherited_structural_view:
            structural_logits = base.a2.FixedDHRFA2Decoder.forward(
                self, *inputs, **kwargs
            )
            zero_vector = torch.zeros_like(structural_logits)
            zero_scalar = structural_logits.new_zeros(())
            self.last_aux_tensors = {
                "nti_logits": structural_logits,
                "tensor_completion_logits": structural_logits,
                "a2_core_logits": structural_logits,
                "structural_anchor_logits": structural_logits,
                "inactive_structural_increment": zero_vector,
                "diffusion_correction": zero_vector,
                "inactive_null_weight": zero_vector,
                "diffusion_null_weight": zero_vector,
                "inactive_long_mass": zero_vector,
                "diffusion_long_mass": zero_vector,
                "inactive_reliability_gate": zero_vector,
                "diffusion_reliability_gate": zero_vector,
                "inactive_expert_disagreement": zero_vector,
                "diffusion_expert_disagreement": zero_vector,
                "structural_logits": structural_logits,
                "glm_logits": zero_vector,
                "factor_logits": zero_vector,
                "glm_regularization": zero_scalar,
                "factor_regularization": zero_scalar,
                "bounded_fusion_delta": zero_vector,
                "correction": zero_vector,
                "ntgl_cda_logits": structural_logits,
                "final_logits": structural_logits,
            }
            with torch.no_grad():
                diagnostics = dict(self.last_diagnostics)
                diagnostics.update(
                    {
                        "configuration": self.configuration,
                        "tensor_with_inherited_structural_view": True,
                        "final_logit_mean": float(
                            structural_logits.mean().item()
                        ),
                        "final_logit_std": float(
                            structural_logits.std(unbiased=False).item()
                        ),
                    }
                )
                self.last_diagnostics = diagnostics
            return structural_logits

        if self._input_mapping is None:
            self._input_mapping = base.a2.identify_decoder_inputs(
                inputs=inputs,
                kwargs=kwargs,
                n_circ=self.n_circ,
                n_dis=self.n_dis,
                dim=self.dim,
            )
        mapping = self._input_mapping
        pairs = base.a2.read_mapped_tensor(
            mapping, "pairs", inputs, kwargs
        ).long()
        pair_count = int(pairs.size(0))
        base_logits = self._extract_base_logits(
            self.base_decoder(*inputs, **kwargs), pair_count
        )
        zero_vector = torch.zeros_like(base_logits)
        zero_scalar = base_logits.new_zeros(())
        self.last_aux_tensors = {
            "nti_logits": base_logits,
            "tensor_completion_logits": base_logits,
            "a2_core_logits": base_logits,
            "structural_anchor_logits": base_logits,
            "inactive_structural_increment": zero_vector,
            "diffusion_correction": zero_vector,
            "inactive_null_weight": zero_vector,
            "diffusion_null_weight": zero_vector,
            "inactive_long_mass": zero_vector,
            "diffusion_long_mass": zero_vector,
            "inactive_reliability_gate": zero_vector,
            "diffusion_reliability_gate": zero_vector,
            "inactive_expert_disagreement": zero_vector,
            "diffusion_expert_disagreement": zero_vector,
            "structural_logits": base_logits,
            "glm_logits": zero_vector,
            "factor_logits": zero_vector,
            "glm_regularization": zero_scalar,
            "factor_regularization": zero_scalar,
            "bounded_fusion_delta": zero_vector,
            "correction": zero_vector,
            "ntgl_cda_logits": base_logits,
            "final_logits": base_logits,
        }
        with torch.no_grad():
            self.last_diagnostics = {
                "configuration": self.configuration,
                "pair_count": pair_count,
                "tensor_only": True,
                "logit_mean": (
                    float(base_logits.mean().item()) if pair_count else 0.0
                ),
                "logit_std": (
                    float(base_logits.std(unbiased=False).item())
                    if pair_count else 0.0
                ),
            }
        return base_logits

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
        diagnostics = super().initialize_factorization(
            A_train=A_train,
            method=method,
            factor_scale=factor_scale,
            smoothing=smoothing,
            random_std=random_std,
            init_seed=init_seed,
        )
        if (
            self.factor_bank is not None
            and hasattr(self.factor_bank, "global_bias")
        ):
            self.residual_head.set_center(self.factor_bank.global_bias)
        return diagnostics


class NTGLCDA(nn.Module):


    def __init__(
        self,
        args: argparse.Namespace,
        n_circ: int,
        n_dis: int,
        device: torch.device,
    ) -> None:
        super().__init__()
        ablation_mode = final_runtime.model_name()
        base_model = base.mother.build_v1_model(
            args, n_circ, n_dis, device
        )
        final_runtime.freeze_inactive_modules(base_model)
        decoder_path, old_decoder = base.a2.find_decoder_module(
            base_model, requested_path=str(args.decoder_path)
        )
        self.decoder_path = decoder_path
        self.old_decoder_class = old_decoder.__class__.__name__
        self.old_decoder_parameters = base.a2.count_parameters(old_decoder)

        new_decoder = NTGLCDADecoder(
            base_decoder=old_decoder,
            n_circ=n_circ,
            n_dis=n_dis,
            dim=int(args.dim),
            dhrf_rank=int(args.dhrf_rank),
            fusion_hidden=int(args.dhrf_fusion_hidden),
            dhrf_dropout=float(args.dhrf_dropout),
            keep_relation_diagonal=bool(
                args.dhrf_keep_relation_diagonal
            ),
            base_weight=float(args.dhrf_base_weight),
            circ_weight=float(args.dhrf_circ_weight),
            disease_weight=float(args.dhrf_disease_weight),
            use_factor_bank=bool(args.use_factor_bank),
            factor_rank=int(args.factor_rank),
            factor_ranks=base.parse_int_list(args.factor_ranks),
            module3_mode=str(args.module3_mode),
            factor_gate_hidden=int(args.factor_gate_hidden),
            factor_gate_temperature=float(
                args.factor_gate_temperature
            ),
            factor_uncertainty_temperature=float(
                args.factor_uncertainty_temperature
            ),
            factor_min_confidence=float(args.factor_min_confidence),
            factor_anchor_rank=int(args.factor_anchor_rank),
            factor_increment_hidden=int(args.factor_increment_hidden),
            factor_increment_max_abs=float(
                args.factor_increment_max_abs
            ),
            factor_representation_increment_max_abs=float(
                args.factor_representation_increment_max_abs
            ),
            factor_logit_scale_init=float(
                args.factor_logit_scale_init
            ),
            residual_hidden=int(args.residual_hidden),
            residual_dropout=float(args.residual_dropout),
            residual_max_abs=float(args.residual_max_abs),
            residual_feature_mode="full",
            factor_trainable=bool(args.factor_trainable),
            diffusion_mode="none",
            diffusion_scales=[6, 8],
            diffusion_restart=float(args.diffusion_restart),
            diffusion_route_dim=int(args.diffusion_route_dim),
            diffusion_hidden=int(args.diffusion_hidden),
            diffusion_dropout=float(args.diffusion_dropout),
            diffusion_route_temperature=float(
                args.diffusion_route_temperature
            ),
            diffusion_max_abs=float(args.diffusion_max_abs),
            diffusion_topk=int(args.diffusion_topk),
            diffusion_null_prior=float(args.diffusion_null_prior),
            diffusion_reliability_hidden=int(
                args.diffusion_reliability_hidden
            ),
            diffusion_reliability_init=float(
                args.diffusion_reliability_init
            ),
            diffusion_use_null_expert=True,
            diffusion_use_reliability_gate=True,
            fixed_factor_alpha=float(args.fixed_factor_alpha),
            ablation_mode=ablation_mode,
        ).to(device)
        if ablation_mode == "tensor_only":
            base_ids = {
                id(parameter)
                for parameter in new_decoder.base_decoder.parameters()
            }
            for parameter in new_decoder.parameters():
                if id(parameter) not in base_ids:
                    parameter.requires_grad_(False)
        if final_runtime.direct_tensor_to_lowrank():
            for parameter in new_decoder.dhrf_only_parameters():
                parameter.requires_grad_(False)
        if new_decoder.factor_bank is not None and not bool(args.factor_trainable):
            for parameter in new_decoder.factor_bank.parameters():
                parameter.requires_grad_(False)

        base.a2.replace_submodule(base_model, decoder_path, new_decoder)

        occurrences = sum(
            1 for module in base_model.modules() if module is old_decoder
        )
        if occurrences != 1:
            raise RuntimeError(
                "base decoder must remain registered exactly once; found %d"
                % occurrences
            )
        self.mother_model = base_model
        self.ablation_mode = ablation_mode
        self.__dict__["_ntgl_decoder_ref"] = new_decoder

    @property
    def ntgl_decoder(self) -> NTGLCDADecoder:

        return self.__dict__["_ntgl_decoder_ref"]

    @property
    def rrim_backbone(self) -> nn.Module:

        return self.mother_model

    @property
    def lrrc_decoder(self) -> NTGLCDADecoder:

        return self.ntgl_decoder

    @property
    def dhrf(self) -> NTGLCDADecoder:

        return self.ntgl_decoder

    def initialize_factorization(
        self,
        A_train: np.ndarray,
        args: argparse.Namespace,
        init_seed: int,
    ) -> Dict[str, Any]:
        return self.ntgl_decoder.initialize_factorization(
            A_train=A_train,
            method="svd",
            factor_scale=float(args.factor_svd_scale),
            smoothing=float(args.factor_bias_smoothing),
            random_std=float(args.factor_random_std),
            init_seed=int(init_seed),
        )

    def forward(self, A: torch.Tensor, pairs: torch.Tensor) -> Any:
        return self.rrim_backbone(A, pairs)



base.MotherWithRSLELRRC = NTGLCDA
base.RSLELRRCDecoder = NTGLCDADecoder
base.protocol.build_model_and_optimizer = base.build_model_and_optimizer
base.protocol.select_best_epoch = base.select_best_epoch
base.protocol.refit_outer_training_fold = base.refit_outer_training_fold
