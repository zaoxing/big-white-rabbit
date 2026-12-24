# Metal source from oMLX 0.8.5 (Apache-2.0), patches/qwen35_gdn_prework.py, whose recurrence
# follows mlx-lm's gated_delta_kernel (MIT). See NOTICE. Changed: only names.
"""Qwen4's linear attention: one token between its two projections, in one GPU launch.

It replaces the convolution, the split and normalization of queries and keys, the gates, the
recurrence and the output norm, about fifteen launches per layer.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import mlx.core as mx
import mlx.nn as nn

MAX_ROWS = 6

_L2_SUM_HEADER = """
    template <typename T>
    inline float omlx_l2_row_sum(T partial) {
        if constexpr (metal::is_same_v<T, half>) {
            return float(simd_sum(partial));
        } else {
            float tv = float(partial);
            tv += simd_shuffle_xor(tv, short(16));
            tv += simd_shuffle_xor(tv, short(8));
            tv += simd_shuffle_xor(tv, short(4));
            tv += simd_shuffle_xor(tv, short(2));
            tv += simd_shuffle_xor(tv, short(1));
            return tv;
        }
    }
"""

_HEADER = """
    inline float omlx_log1p(float x) {
        float xp1 = 1.0f + x;
        if (xp1 == metal::numeric_limits<float>::max()) {
            return metal::numeric_limits<float>::max();
        }
        if (xp1 == 1.0f) {
            return x;
        }
        return x * (metal::log(xp1) / (xp1 - 1.0f));
    }

    // nn.softplus(x) = logaddexp(x, 0) as MLX's LogAddExp runs it in T:
    // BF16 rounds exp and log1p to T, while FP16 takes the native half exp
    // and adds MLX's float log1p unrounded.
    template <typename T>
    inline T omlx_softplus(T x) {
        const T neg_abs = -metal::abs(x);
        const T positive = metal::max(x, T(0));
        if constexpr (metal::is_same_v<T, half>) {
            return T(float(positive) + omlx_log1p(float(metal::exp(neg_abs))));
        } else {
            const T exp_term = T(metal::precise::exp(float(neg_abs)));
            const T log_term = T(omlx_log1p(float(exp_term)));
            return T(float(positive) + float(log_term));
        }
    }
"""

_STEP_SOURCE = """
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint hv = threadgroup_position_in_grid.z;
    const uint hk = hv / uint(HV / HK);
    threadgroup T tq[DK];
    threadgroup T tk[DK];
    threadgroup T tv[DV];
    threadgroup T ty[DV];
    threadgroup float tg_g[1];
    threadgroup T tg_beta[1];

    // Recurrence geometry (packed kernel): four lanes per value row.
    constexpr int lanes_per_row = 4;
    constexpr int rows_per_simdgroup = 32 / lanes_per_row;
    constexpr int values_per_lane = DK / lanes_per_row;
    constexpr int partials_per_lane = values_per_lane / 4;
    const int lane_in_row = int(lane) & (lanes_per_row - 1);
    const int dv_idx = int(sg) * rows_per_simdgroup + int(lane) / lanes_per_row;
    auto i_state = state_in + (int(hv) * DV + dv_idx) * DK + lane_in_row * values_per_lane;
    auto o_state = state_out + (int(hv) * DV + dv_idx) * DK + lane_in_row * values_per_lane;

    float state[values_per_lane];
    for (int i = 0; i < values_per_lane; ++i) {
      state[i] = static_cast<float>(i_state[i]);
    }

    if (sg < 3) {
        const bool is_q = sg == 0;
        const bool is_k = sg == 1;
        const uint head = (is_q || is_k) ? hk : hv;
        const uint channel_base = is_q ? head * uint(DK)
                           : (is_k ? uint(HK) * uint(DK) + head * uint(DK)
                                   : 2 * uint(HK) * uint(DK) + head * uint(DV));
        const bool write_conv = !(is_q || is_k) || (hv % uint(HV / HK)) == 0;

        T activated[4];
        T l2acc = T(0);
        for (uint i = 0; i < 4; ++i) {
            uint channel = channel_base + lane * 4 + i;
            float acc = 0.0f;
            for (uint tap = 0; tap < 3; ++tap) {
                acc += float(conv_state[tap * uint(C) + channel])
                     * float(conv_w[channel * 4 + tap]);
            }
            acc += float(qkv[channel]) * float(conv_w[channel * 4 + 3]);
            const T conv = T(acc);
            const auto sy = 1 / (1 + metal::precise::exp(metal::abs(conv)));
            const T act = conv * T((conv < T(0)) ? sy : 1 - sy);
            activated[i] = act;
            const T sqv = T(float(act) * float(act));
            l2acc = T(float(l2acc) + float(sqv));
            if (write_conv) {
                conv_out[channel] = conv_state[uint(C) + channel];
                conv_out[uint(C) + channel] = conv_state[2 * uint(C) + channel];
                conv_out[2 * uint(C) + channel] = qkv[channel];
            }
        }

        if (is_q || is_k) {
            float tv_sum = omlx_l2_row_sum(l2acc);
            const T eps_l2 = T(float(T(tv_sum)) + float(T(1e-6f)));
            const T inv = T(metal::precise::rsqrt(float(eps_l2)));
            for (uint i = 0; i < 4; ++i) {
                const T l2 = T(float(activated[i]) * float(inv));
                if (is_q) {
                    tq[lane * 4 + i] = T(float(l2) * float(q_scale));
                } else {
                    tk[lane * 4 + i] = l2;
                }
            }
        } else {
            for (uint i = 0; i < 4; ++i) {
                tv[lane * 4 + i] = activated[i];
            }
        }
    } else if (sg == 3 && lane == 0) {
        const uint head = hv;
        const T bv = b_in[head];
        // MLX's Sigmoid functor, rounded to T once.
        const auto by = 1 / (1 + metal::precise::exp(metal::abs(bv)));
        tg_beta[0] = T((bv < T(0)) ? by : 1 - by);

        const T apd = T(float(a_in[head]) + float(dt_bias[head]));
        const T sp = omlx_softplus(apd);
        float ea = metal::precise::exp(float(A_log[head]));
        tg_g[0] = metal::precise::exp(-(ea * float(sp)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        float gt = static_cast<float>(tg_g[0]);
        const threadgroup T* q_ = tq + lane_in_row * values_per_lane;
        const threadgroup T* k_ = tk + lane_in_row * values_per_lane;

        float part[partials_per_lane];
        for (int pb = 0; pb < partials_per_lane; ++pb) {
          float acc = 0.0f;
          for (int i = 0; i < 4; ++i) {
            int e = pb * 4 + i;
            state[e] = state[e] * gt;
            acc += state[e] * static_cast<float>(k_[e]);
          }
          part[pb] = acc;
        }
        float kv_mem =
            ((part[0] + part[1]) + (part[2] + part[3])) +
            ((part[4] + part[5]) + (part[6] + part[7]));
        kv_mem += simd_shuffle_xor(kv_mem, 1);
        kv_mem += simd_shuffle_xor(kv_mem, 2);

        auto delta =
            (static_cast<float>(tv[dv_idx]) - kv_mem) *
            static_cast<float>(tg_beta[0]);

        for (int pb = 0; pb < partials_per_lane; ++pb) {
          float acc = 0.0f;
          for (int i = 0; i < 4; ++i) {
            int e = pb * 4 + i;
            state[e] = state[e] + static_cast<float>(k_[e]) * delta;
            acc += state[e] * static_cast<float>(q_[e]);
          }
          part[pb] = acc;
        }
        float row_out =
            ((part[0] + part[1]) + (part[2] + part[3])) +
            ((part[4] + part[5]) + (part[6] + part[7]));
        row_out += simd_shuffle_xor(row_out, 1);
        row_out += simd_shuffle_xor(row_out, 2);
        if (lane_in_row == 0) {
          ty[dv_idx] = static_cast<T>(row_out);
        }

        for (int i = 0; i < values_per_lane; ++i) {
          o_state[i] = static_cast<float>(state[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        uint base = hv * uint(DV) + lane * 4;
        float xs[4];
        float sumsq = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            xs[i] = float(ty[lane * 4 + i]);
            sumsq += xs[i] * xs[i];
        }
        sumsq = simd_sum(sumsq);
        float inv = metal::precise::rsqrt(sumsq / float(DV) + float(eps));
        for (uint i = 0; i < 4; ++i) {
            const T normed = norm_w[lane * 4 + i] * T(xs[i] * inv);
            float zv = float(z[base + i]);
            float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(zv)));
            float sig = zv < 0.0f ? sy : 1.0f - sy;
            out[base + i] = T(float(normed) * sig);
        }
    }
"""

# Every row of a batch runs the source above on its own slices of the buffers.
_BATCH_HEAD = """
    const uint batch_row = threadgroup_position_in_grid.z / uint(HV);
    const uint head_in_row = threadgroup_position_in_grid.z % uint(HV);
    const auto qkv_row = qkv + batch_row * uint(C);
    const auto z_row = z + batch_row * uint(HV) * uint(DV);
    const auto b_row = b_in + batch_row * uint(HV);
    const auto a_row = a_in + batch_row * uint(HV);
    const auto conv_state_row = conv_state + batch_row * 3 * uint(C);
    const auto state_in_row = state_in + batch_row * uint(HV) * uint(DV) * uint(DK);
    const auto conv_out_row = conv_out + batch_row * 3 * uint(C);
    const auto state_out_row = state_out + batch_row * uint(HV) * uint(DV) * uint(DK);
    const auto out_row = out + batch_row * uint(HV) * uint(DV);
    {
    const auto qkv = qkv_row;
    const auto z = z_row;
    const auto b_in = b_row;
    const auto a_in = a_row;
    const auto conv_state = conv_state_row;
    const auto state_in = state_in_row;
    const auto conv_out = conv_out_row;
    const auto state_out = state_out_row;
    const auto out = out_row;
"""

_step = mx.fast.metal_kernel(
    name="bwr_qwen4_linear_step",
    input_names=["qkv", "z", "b_in", "a_in", "conv_state", "conv_w", "q_scale", "A_log",
                 "dt_bias", "state_in", "norm_w", "eps"],
    output_names=["conv_out", "state_out", "out"],
    header=_HEADER + _L2_SUM_HEADER,
    source=_BATCH_HEAD
    + _STEP_SOURCE.replace("threadgroup_position_in_grid.z", "head_in_row") + "}\n",
)


class Plan(NamedTuple):
    dtype: Any
    split: list
    weights: tuple
    quant: dict
    constants: list
    tail: list
    template: list


def plan(module: Any) -> Plan | None:
    """Operands for a `GatedDeltaNet`, or None if the kernel does not take its layout."""
    ins = [module.in_proj_qkv, module.in_proj_z, module.in_proj_b, module.in_proj_a]
    first, dtype, heads = ins[0], module.conv1d.weight.dtype, module.n_v
    if not (
        mx.default_device() == mx.gpu and mx.metal.is_available()
        and dtype in (mx.bfloat16, mx.float16)
        and module.dk == module.dv == 128 and heads % module.n_k == 0
        and module.conv1d.weight.shape == (module.conv_dim, 4, 1) and "bias" not in module.conv1d
        and module.norm.activation == "sigmoid"
        and all(w.dtype == dtype for w in (module.norm.weight, module.A_log, module.dt_bias))
        and all(type(p) is nn.QuantizedLinear and p.mode == "affine" and "bias" not in p
                and (p.bits, p.group_size) == (first.bits, first.group_size)
                and p.scales.dtype == dtype for p in ins)
    ):
        return None
    # One matmul for the four projections. They become views of the stacked rows, so the
    # weights are still held once.
    stacked, rows = [], [p.weight.shape[0] for p in ins]
    split = [sum(rows[:i]) for i in range(1, 4)]
    for name in ("weight", "scales", "biases"):
        whole = mx.concatenate([p[name] for p in ins])
        mx.eval(whole)
        for p, part in zip(ins, mx.split(whole, split)):
            p[name] = part
        stacked.append(whole)
    mx.eval([p[name] for p in ins for name in ("weight", "scales", "biases")])
    scale, eps = mx.array(module.dk**-0.5, dtype=dtype), mx.array(module.norm.eps, dtype=mx.float32)
    mx.eval(scale, eps)
    return Plan(
        dtype, split, tuple(stacked), {"group_size": first.group_size, "bits": first.bits},
        [module.conv1d.weight, scale, module.A_log, module.dt_bias], [module.norm.weight, eps],
        [("T", dtype), ("HK", module.n_k), ("HV", heads), ("DK", 128), ("DV", 128),
         ("C", module.conv_dim)],
    )


def takes(p: Plan, x: Any, mask: Any, cache: Any) -> bool:
    return (
        x.shape[1] == 1 and x.shape[0] <= MAX_ROWS and x.dtype == p.dtype and mask is None
        and cache is not None and cache.lengths is None
        and cache[0] is not None and cache[0].dtype == p.dtype
        and cache[1] is not None and cache[1].dtype == mx.float32
    )


def step(p: Plan, x: Any, conv: Any, state: Any) -> tuple[Any, Any, Any]:
    """(next convolution state, next recurrent state, input of the output projection)."""
    parts = mx.split(mx.quantized_matmul(x, *p.weights, transpose=True, **p.quant), p.split, axis=-1)
    heads = state.shape[1]
    return tuple(_step(
        inputs=[*parts, conv, *p.constants, state, *p.tail],
        template=p.template,
        grid=(32, 16, heads * x.shape[0]), threadgroup=(32, 16, 1),
        output_shapes=[conv.shape, state.shape, (x.shape[0], 1, heads * 128)],
        output_dtypes=[p.dtype, mx.float32, p.dtype],
    ))
