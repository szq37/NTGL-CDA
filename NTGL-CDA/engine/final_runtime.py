from __future__ import print_function

import torch

import rrim_backbone as mother_base


MODEL_NAME = "final_rank35_alpha_0_20"
_INSTALLED = False

_ORIGINAL_BLOCK_FORWARD = mother_base.DualRelationGraphTransformerBlock.forward
_ORIGINAL_GRAPH_FORWARD = mother_base.LatentRelationGraphGenerator.forward
_ORIGINAL_DECODER_FORWARD = mother_base.EdgeTokenDenoisingDecoder.forward


def model_name() -> str:
    return MODEL_NAME


def direct_tensor_to_lowrank() -> bool:
    return True


def glm_enabled() -> bool:
    return True


def same_type_graph_disabled() -> bool:
    return True


def fusion_alpha() -> float:
    return 0.20


def factor_ranks():
    return [35], 35


def factor_trainable() -> bool:
    return True


def use_factor_loss() -> bool:
    return True


def _stage1_mode() -> str:
    return "pure_stage1"


def _block_forward(self, Hc, Hd, Sc, Sd, A):
    mode = _stage1_mode()
    if mode not in ("pure_stage1", "pure_wo_cross_type"):
        return _ORIGINAL_BLOCK_FORWARD(self, Hc, Hd, Sc, Sd, A)

    same_c_update = self.dropout(self.same_c(Sc @ Hc))
    same_d_update = self.dropout(self.same_d(Sd @ Hd))
    Hc1 = Hc
    Hd1 = Hd

    cross_c_raw = self.cross_c_from_d(Hc1, Hd1, A > 0.5)
    cross_d_raw = self.cross_d_from_c(Hd1, Hc1, A.t() > 0.5)
    cross_c_update = self.dropout(cross_c_raw)
    cross_d_update = self.dropout(cross_d_raw)
    if mode == "pure_wo_cross_type":
        Hc2 = Hc1
        Hd2 = Hd1
    else:
        Hc2 = self.ln_c2(Hc1 + cross_c_update)
        Hd2 = self.ln_d2(Hd1 + cross_d_update)

    ffn_c_update = self.dropout(self.ffn_c(Hc2))
    ffn_d_update = self.dropout(self.ffn_d(Hd2))
    Hc3 = self.ln_c3(Hc2 + ffn_c_update)
    Hd3 = self.ln_d3(Hd2 + ffn_d_update)
    return Hc3, Hd3


def _identity_graph(H: torch.Tensor) -> torch.Tensor:
    n = int(H.size(0))
    return torch.eye(n, device=H.device, dtype=H.dtype)


def _graph_forward(self, Hc, Hd):
    return _identity_graph(Hc), _identity_graph(Hd)


def _decoder_forward(self, Hc, Hd, Sc, Sd, A, pairs):
    mode = _stage1_mode()
    if mode not in ("pure_stage1", "pure_wo_tensor", "pure_wo_cross_type"):
        return _ORIGINAL_DECODER_FORWARD(self, Hc, Hd, Sc, Sd, A, pairs)

    del Sc, Sd, A
    ci = pairs[:, 0]
    dj = pairs[:, 1]
    hc = Hc[ci]
    hd = Hd[dj]

    tensor_interaction = torch.einsum("bd,rdk,bk->br", hc, self.tensor, hd)
    linear_edge = self.edge_linear(torch.cat([hc, hd], dim=-1))
    if mode == "pure_wo_tensor":
        edge = torch.tanh(linear_edge)
    else:
        edge = torch.tanh(self.tensor_proj(tensor_interaction) + linear_edge)

    edge = self.ln1(edge)
    edge = self.ln2(edge + self.dropout(self.ffn(edge)))
    return self.out(edge).squeeze(-1)


def install_runtime_patches() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    mother_base.DualRelationGraphTransformerBlock.forward = _block_forward
    mother_base.LatentRelationGraphGenerator.forward = _graph_forward
    mother_base.EdgeTokenDenoisingDecoder.forward = _decoder_forward
    _INSTALLED = True


def _freeze_module(module) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(False)


def freeze_inactive_modules(model) -> None:
    mode = _stage1_mode()

    for module in model.modules():
        if isinstance(module, mother_base.DualRelationGraphTransformerBlock):
            _freeze_module(module.same_c)
            _freeze_module(module.same_d)
            _freeze_module(module.ln_c1)
            _freeze_module(module.ln_d1)
            if mode == "pure_wo_cross_type":
                _freeze_module(module.cross_c_from_d)
                _freeze_module(module.cross_d_from_c)
                _freeze_module(module.ln_c2)
                _freeze_module(module.ln_d2)
        if isinstance(module, mother_base.EdgeTokenDenoisingDecoder):
            _freeze_module(module.q_edge)
            _freeze_module(module.k_c)
            _freeze_module(module.v_c)
            _freeze_module(module.k_d)
            _freeze_module(module.v_d)
            module.obs_bias.requires_grad_(False)
            _freeze_module(module.ctx_gate)
            if mode == "pure_wo_tensor":
                module.tensor.requires_grad_(False)
                _freeze_module(module.tensor_proj)
        if isinstance(module, mother_base.LatentRelationGraphGenerator):
            _freeze_module(module.q_c)
            _freeze_module(module.k_c)
            _freeze_module(module.q_d)
            _freeze_module(module.k_d)


install_runtime_patches()
