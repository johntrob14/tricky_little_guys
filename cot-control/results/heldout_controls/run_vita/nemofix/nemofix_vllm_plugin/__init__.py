"""vLLM 0.32.0 general plugin: Marlin FP8 MoE padding for non-gated experts.

Bug: on GPUs without native FP8 (Ampere), FP8 MoE layers use the Marlin
weight-only kernel. When the per-rank expert intermediate size n is not a
multiple of 64 (Nemotron-3 Super: 2688 / TP4 = 672), prepare_fp8_moe_layer_for_marlin
zero-pads it to padded_n (704). The padding helpers assume a gated w13 of shape
(E, 2*n, K) (`x.view(e, 2, n, ...)`, and the scale padding `view(e, g, 2, n)`),
but Nemotron-H experts are non-gated (relu2, no mul): w13 is (E, n, K). Loading
then dies with "shape '[512, 2, 672, 1024]' is invalid".

Fix: for a non-gated w13 (w13.size(1) == n) with per-tensor (per-expert)
weight scales, zero-pad w13 rows and w2 columns to padded_n here, then call the
original function with layer.intermediate_size_per_partition temporarily set to
padded_n so it does no further padding. FP8 zero decodes to 0, relu2(0) = 0, and
the zero w2 columns ignore the padded channels, so the result is exact.
The layer attribute is restored afterwards. Gated layers are untouched.
"""

import sys

_STATE = {"logged": False}


def _patched_factory(orig):
    import torch
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        marlin_moe_padded_intermediate,
    )

    def prepare_fp8_moe_layer_for_marlin(layer, w13_weight, w2_weight,
                                         w13_weight_scale, w2_weight_scale):
        n = layer.intermediate_size_per_partition
        e = layer.num_experts
        wbs = getattr(layer, "weight_block_size", None)
        group_size = -1 if wbs is None else wbs[1]
        padded_n = marlin_moe_padded_intermediate(n, group_size)
        if w13_weight.size(1) != n or padded_n == n:
            return orig(layer, w13_weight, w2_weight, w13_weight_scale, w2_weight_scale)
        # Non-gated and misaligned.
        if wbs is not None or w13_weight_scale.nelement() != e or w2_weight_scale.nelement() != e:
            raise NotImplementedError(
                "nemofix plugin: non-gated Marlin FP8 MoE padding implemented only for "
                f"per-tensor scales (got w13_scale {tuple(w13_weight_scale.shape)}, "
                f"w2_scale {tuple(w2_weight_scale.shape)}, block {wbs})")
        w13_p = torch.nn.functional.pad(w13_weight, (0, 0, 0, padded_n - n))
        w2_p = torch.nn.functional.pad(w2_weight, (0, padded_n - n))
        if not _STATE["logged"]:
            _STATE["logged"] = True
            print(f"[nemofix plugin] non-gated Marlin FP8 MoE: padding n={n} -> {padded_n} "
                  f"(w13 {tuple(w13_weight.shape)} -> {tuple(w13_p.shape)}, "
                  f"w2 {tuple(w2_weight.shape)} -> {tuple(w2_p.shape)})",
                  file=sys.stderr, flush=True)
        layer.intermediate_size_per_partition = padded_n
        try:
            return orig(layer, w13_p, w2_p, w13_weight_scale, w2_weight_scale)
        finally:
            layer.intermediate_size_per_partition = n

    prepare_fp8_moe_layer_for_marlin._nemofix = True
    return prepare_fp8_moe_layer_for_marlin


def register():
    from vllm.model_executor.layers.quantization.utils import marlin_utils_fp8 as m
    from vllm.model_executor.layers.fused_moe.oracle import fp8 as oracle_fp8

    if getattr(m.prepare_fp8_moe_layer_for_marlin, "_nemofix", False):
        return
    new = _patched_factory(m.prepare_fp8_moe_layer_for_marlin)
    m.prepare_fp8_moe_layer_for_marlin = new
    oracle_fp8.prepare_fp8_moe_layer_for_marlin = new
    register_lora()


def register_lora():
    """The expert LoRA buffers must have the padded number of rows (704), because the Marlin kernel's
    intermediate output has them; rows past the real shard stay zero (nocotrl plugin slices 672 real rows)."""
    from vllm.lora.layers import fused_moe as lfm

    M = lfm.FusedMoEWithLoRA
    if getattr(M, "_nemofix_pad", False):
        return

    def size(self):
        n = self.moe_config.intermediate_size_per_partition
        if self._w13_slices == 2:
            return n
        w2 = next(p for k, p in self.base_layer.named_parameters() if k.endswith("w2_weight"))
        # packed Marlin weights are (experts, N/16, K*4 bytes); an unquantized layer keeps (experts, K, n)
        N = n if n in tuple(w2.shape[1:]) else w2.size(1) * 16
        if not _STATE.get(("lora", N)):
            _STATE[("lora", N)] = True
            print(f"[nemofix plugin] expert LoRA rows n={n} -> {N}, w2 {tuple(w2.shape)}", file=sys.stderr, flush=True)
        assert N >= n and N - n < 64, (n, N, tuple(w2.shape))
        return N

    M.intermediate_size_per_partition = property(size)
    M._nemofix_pad = True
