# Metal sources from oMLX 0.8.5 (Apache-2.0), patches/{qwen35_moe_routed_decode,qwen35_moe_router,
# moe_verify_gather}.py; the matrix-vector loops follow MLX (MIT, Copyright (c) 2023 Apple Inc.).
# See NOTICE. Changed: routing stays in float32, as in mlx-lm; intermediate sums are not
# rounded to 16 bits; gate and up weights are read where they are instead of being merged.
"""Qwen4's expert block for a few tokens in four GPU launches: router, top k, up, down.

The shared expert and its gate run inside the same launches. The stacked expert weights are
bound through one-expert views: MLX submits its queue whenever the arrays bound to it exceed
50 MB, which every launch over the whole stack would.
"""

from __future__ import annotations

from functools import cache
from typing import Any, NamedTuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.layers.moe import QuantizedSwitchLinear

MAX_ROWS = 6
_PARTS = ("weight", "scales", "biases")

# One quantized format's vector loading and dot product.
_FORMAT_HEADER = r"""
using namespace metal;

constant constexpr int SIMD_SIZE = 32;
constant constexpr int BITS = __BITS__;
constant constexpr int GS = __GS__;
constant constexpr int FAST = __FAST__;
constant constexpr int PACK_FACTOR =
    (BITS == 3 || BITS == 5) ? 8 : (BITS == 6 ? 4 : 32 / BITS);
constant constexpr int BYTES_PER_PACK =
    ((BITS & (BITS - 1)) == 0) ? 4 : (BITS == 5 ? 5 : 3);
constant constexpr int PACKS_PER_THREAD = (FAST && BITS > 2) ? 2 : 1;
constant constexpr int VALUES_PER_THREAD = PACK_FACTOR * PACKS_PER_THREAD;
constant constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
constant constexpr int SCALE_STEP_PER_THREAD = GS / VALUES_PER_THREAD;

template <typename T>
inline float load_vector(const device T* x, thread float* x_thread) {
  float sum = 0;
  if (BITS == 2) {
    for (int i = 0; i < VALUES_PER_THREAD; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 4.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 64.0f;
    }
  } else if (BITS == 3) {
    for (int i = 0; i < VALUES_PER_THREAD; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 8.0f;
      x_thread[i + 2] = x[i + 2] / 64.0f;
      x_thread[i + 3] = x[i + 3] / 2.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 128.0f;
      x_thread[i + 6] = x[i + 6] / 4.0f;
      x_thread[i + 7] = x[i + 7] / 32.0f;
    }
  } else if (BITS == 4) {
    for (int i = 0; i < VALUES_PER_THREAD; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 16.0f;
      x_thread[i + 2] = x[i + 2] / 256.0f;
      x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
  } else if (BITS == 5) {
    for (int i = 0; i < VALUES_PER_THREAD; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 32.0f;
      x_thread[i + 2] = x[i + 2] / 4.0f;
      x_thread[i + 3] = x[i + 3] / 128.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 2.0f;
      x_thread[i + 6] = x[i + 6] / 64.0f;
      x_thread[i + 7] = x[i + 7] / 8.0f;
    }
  } else if (BITS == 6) {
    for (int i = 0; i < VALUES_PER_THREAD; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 64.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 4.0f;
    }
  } else if (BITS == 8) {
    for (int i = 0; i < VALUES_PER_THREAD; i++) {
      sum += x[i];
      x_thread[i] = x[i];
    }
  }
  return sum;
}

template <typename T>
inline float load_vector_safe(const device T* x, thread float* x_thread, int N) {
  float sum = 0;
  if (BITS == 2) {
    for (int i = 0; i < N; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 4.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 64.0f;
    }
  } else if (BITS == 3) {
    for (int i = 0; i < N; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 8.0f;
      x_thread[i + 2] = x[i + 2] / 64.0f;
      x_thread[i + 3] = x[i + 3] / 2.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 128.0f;
      x_thread[i + 6] = x[i + 6] / 4.0f;
      x_thread[i + 7] = x[i + 7] / 32.0f;
    }
  } else if (BITS == 4) {
    for (int i = 0; i < N; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 16.0f;
      x_thread[i + 2] = x[i + 2] / 256.0f;
      x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
  } else if (BITS == 5) {
    for (int i = 0; i < N; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 32.0f;
      x_thread[i + 2] = x[i + 2] / 4.0f;
      x_thread[i + 3] = x[i + 3] / 128.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 2.0f;
      x_thread[i + 6] = x[i + 6] / 64.0f;
      x_thread[i + 7] = x[i + 7] / 8.0f;
    }
  } else if (BITS == 6) {
    for (int i = 0; i < N; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 64.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 4.0f;
    }
  } else if (BITS == 8) {
    for (int i = 0; i < N; i++) {
      sum += x[i];
      x_thread[i] = x[i];
    }
  }
  for (int i = N; i < VALUES_PER_THREAD; i++) {
    x_thread[i] = 0;
  }
  return sum;
}

inline float qdot_n(
    const device uint8_t* w,
    const thread float* x_thread,
    float scale,
    float bias,
    float sum,
    int N) {
  float accum = 0;
  if (BITS == 2) {
    for (int i = 0; i < (N / 4); i++) {
      accum +=
          (x_thread[4 * i] * (w[i] & 0x03) +
           x_thread[4 * i + 1] * (w[i] & 0x0c) +
           x_thread[4 * i + 2] * (w[i] & 0x30) +
           x_thread[4 * i + 3] * (w[i] & 0xc0));
    }
  } else if (BITS == 3) {
    for (int i = 0; i < (N / 8); i++) {
      x_thread += 8 * i;
      w += 3 * i;

      accum += (w[0] & 0x07) * x_thread[0];
      accum += (w[0] & 0x38) * x_thread[1];
      accum += (w[0] & 0xc0) * x_thread[2];
      accum += (w[1] & 0x01) * (x_thread[2] * 256.0f);

      accum += (w[1] & 0x0e) * x_thread[3];
      accum += (w[1] & 0x70) * x_thread[4];
      accum += (w[1] & 0x80) * x_thread[5];
      accum += (w[2] & 0x03) * (x_thread[5] * 256.0f);

      accum += (w[2] & 0x1c) * x_thread[6];
      accum += (w[2] & 0xe0) * x_thread[7];
    }
  } else if (BITS == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (N / 4); i++) {
      accum +=
          (x_thread[4 * i] * (ws[i] & 0x000f) +
           x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
           x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
           x_thread[4 * i + 3] * (ws[i] & 0xf000));
    }
  } else if (BITS == 5) {
    for (int i = 0; i < (N / 8); i++) {
      x_thread += 8 * i;
      w += 5 * i;

      accum += (w[0] & 0x1f) * x_thread[0];
      accum += (w[0] & 0xe0) * x_thread[1];
      accum += (w[1] & 0x3) * (x_thread[1] * 256.0f);
      accum += (w[1] & 0x7c) * x_thread[2];
      accum += (w[1] & 0x80) * x_thread[3];
      accum += (w[2] & 0xf) * (x_thread[3] * 256.0f);
      accum += (w[2] & 0xf0) * x_thread[4];
      accum += (w[3] & 0x1) * (x_thread[4] * 256.0f);
      accum += (w[3] & 0x3e) * x_thread[5];
      accum += (w[3] & 0xc0) * x_thread[6];
      accum += (w[4] & 0x7) * (x_thread[6] * 256.0f);
      accum += (w[4] & 0xf8) * x_thread[7];
    }
  } else if (BITS == 6) {
    for (int i = 0; i < (N / 4); i++) {
      x_thread += 4 * i;
      w += 3 * i;

      accum += (w[0] & 0x3f) * x_thread[0];

      accum += (w[0] & 0xc0) * x_thread[1];
      accum += (w[1] & 0x0f) * (x_thread[1] * 256.0f);

      accum += (w[1] & 0xf0) * x_thread[2];
      accum += (w[2] & 0x03) * (x_thread[2] * 256.0f);

      accum += (w[2] & 0xfc) * x_thread[3];
    }
  } else if (BITS == 8) {
    for (int i = 0; i < N; i++) {
      accum += x_thread[i] * w[i];
    }
  }
  return scale * accum + sum * bias;
}
"""

# NA rows of one matrix and NB of another against one vector.
_ROWS = r"""
template <typename T, int K, int NA, int NB>
METAL_FUNC void qmv_rows(
    const device uint8_t* wa,
    const device T* sa,
    const device T* ba,
    size_t row_a,
    const device uint8_t* wb,
    const device T* sb,
    const device T* bb,
    size_t row_b,
    const device T* x,
    uint simd_lid,
    thread float* result) {
  constexpr int in_vec_size_w = K * BYTES_PER_PACK / PACK_FACTOR;
  constexpr int in_vec_size_g = K / GS;
  const int lane_w = int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
  const int lane_g = int(simd_lid) / SCALE_STEP_PER_THREAD;
  wa += row_a * in_vec_size_w + lane_w;
  sa += row_a * in_vec_size_g + lane_g;
  ba += row_a * in_vec_size_g + lane_g;
  wb += row_b * in_vec_size_w + lane_w;
  sb += row_b * in_vec_size_g + lane_g;
  bb += row_b * in_vec_size_g + lane_g;
  x += int(simd_lid) * VALUES_PER_THREAD;

  float x_thread[VALUES_PER_THREAD];
  for (int row = 0; row < NA + NB; row++) {
    result[row] = 0;
  }
  int k = 0;
  for (; k < (FAST ? K : K - BLOCK_SIZE); k += BLOCK_SIZE) {
    float sum = load_vector<T>(x, x_thread);
    for (int row = 0; row < NA + NB; row++) {
      const bool a = row < NA;
      const int r = a ? row : row - NA;
      const device uint8_t* wl = (a ? wa : wb) + r * in_vec_size_w;
      float s = (a ? sa : sb)[r * in_vec_size_g];
      float b = (a ? ba : bb)[r * in_vec_size_g];
      result[row] += qdot_n(wl, x_thread, s, b, sum, VALUES_PER_THREAD);
    }
    wa += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    wb += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    sa += BLOCK_SIZE / GS;
    ba += BLOCK_SIZE / GS;
    sb += BLOCK_SIZE / GS;
    bb += BLOCK_SIZE / GS;
    x += BLOCK_SIZE;
  }
  if (!FAST) {
    const int remaining = clamp(
        int(K - k - int(simd_lid) * VALUES_PER_THREAD), 0, VALUES_PER_THREAD);
    if (remaining > 0) {
      float sum = load_vector_safe<T>(x, x_thread, remaining);
      for (int row = 0; row < NA + NB; row++) {
        const bool a = row < NA;
        const int r = a ? row : row - NA;
        const device uint8_t* wl = (a ? wa : wb) + r * in_vec_size_w;
        float s = (a ? sa : sb)[r * in_vec_size_g];
        float b = (a ? ba : bb)[r * in_vec_size_g];
        result[row] += qdot_n(wl, x_thread, s, b, sum, remaining);
      }
    }
  }
  for (int row = 0; row < NA + NB; row++) {
    result[row] = simd_sum(result[row]);
  }
}
"""

_GEMV_ROWS_HEADER = """
template <typename T, int K, int R>
METAL_FUNC void omlx_router_gemv_rows(
    const device T* mat, const device T* x, uint lane, thread float* result) {
  for (int r = 0; r < R; r++) {
    result[r] = 0;
  }
  for (int i = 0; i < K / 128; i++) {
    const int bn = int(lane) * 4 + i * 128;
    float v_coeff[4];
    for (int tn = 0; tn < 4; tn++) {
      v_coeff[tn] = static_cast<float>(x[bn + tn]);
    }
    for (int r = 0; r < R; r++) {
      T inter[4];
      for (int tn = 0; tn < 4; tn++) {
        inter[tn] = mat[r * K + bn + tn];
      }
      for (int tn = 0; tn < 4; tn++) {
        result[r] += inter[tn] * v_coeff[tn];
      }
    }
  }
  for (int r = 0; r < R; r++) {
    for (ushort sn = 16; sn >= 1; sn >>= 1) {
      result[r] += simd_shuffle_down(result[r], sn);
    }
  }
}
"""

_SOFTMAX_ROW_HEADER = """
template <typename T, int NE>
METAL_FUNC void omlx_router_softmax_row(
    const device T* logits, uint lane, thread float* vals) {
  constexpr int S = NE / 128;
  float ld[S][4];
  for (int s = 0; s < S; s++) {
    for (int i = 0; i < 4; i++) {
      ld[s][i] = float(logits[(s * 32 + int(lane)) * 4 + i]);
    }
  }
  float lane_max = -metal::numeric_limits<float>::infinity();
  for (int s = 0; s < S; s++) {
    float m = -metal::numeric_limits<float>::max();
    for (int i = 0; i < 4; i++) {
      m = (m < ld[s][i]) ? ld[s][i] : m;
    }
    m = simd_max(m);
    lane_max = int(lane) == s ? m : lane_max;
  }
  const float maxval = simd_max(lane_max);
  float lane_sum = 0;
  for (int s = 0; s < S; s++) {
    float n = 0;
    for (int i = 0; i < 4; i++) {
      const float e = metal::fast::exp(ld[s][i] - maxval);
      ld[s][i] = e;
      n += e;
    }
    n = simd_sum(n);
    lane_sum = int(lane) == s ? n : lane_sum;
  }
  const float normalizer = 1 / simd_sum(lane_sum);
  for (int s = 0; s < S; s++) {
    for (int i = 0; i < 4; i++) {
      vals[s * 4 + i] = float(static_cast<T>(ld[s][i] * normalizer));
    }
  }
}
"""

_TOPK_STORE_HEADER = """
template <typename T, int K>
METAL_FUNC void omlx_router_topk_store(
    thread const float* sel_p, thread const uint* sel_i, uint lane,
    device uint32_t* indices, device T* scores) {
  if (lane == 0) {
    float total = 0.0f;
    for (uint j = 0; j < K; ++j) {
      total += sel_p[j];
    }
    float inv = 1.0f / total;
    for (uint j = 0; j < K; ++j) {
      indices[j] = sel_i[j];
      scores[j] = T(sel_p[j] * inv);
    }
  }
}
"""

_TOPK_SELECT_HEADER = _SOFTMAX_ROW_HEADER + """
template <typename T, int NE>
struct omlx_router_topk {
  enum : uint { PER = uint(NE) / 32 };

  static METAL_FUNC void select(
      thread const float* vals, thread bool* taken, uint lane, thread float& p, thread uint& i) {
    float best = -INFINITY;
    uint best_i = uint(NE);
    uint best_k = 0;
    for (uint k = 0; k < PER; ++k) {
      if (!taken[k] && vals[k] >= best) {
        best = vals[k];
        best_i = ((k / 4) * 32 + lane) * 4 + (k % 4);
        best_k = k;
      }
    }
    float gbest = simd_max(best);
    uint cand = (best == gbest) ? best_i : 0u;
    uint gbest_i = simd_max(cand);
    if (best == gbest && best_i == gbest_i) {
      taken[best_k] = true;
    }
    p = gbest;
    i = gbest_i;
  }

  static METAL_FUNC uint nth(const device T* logits, uint lane, int n) {
    float vals[PER];
    omlx_router_softmax_row<T, NE>(logits, lane, vals);
    bool taken[PER];
    for (uint k = 0; k < PER; ++k) {
      taken[k] = false;
    }
    float p;
    uint i = uint(NE);
    for (int j = 0; j <= n; ++j) {
      select(vals, taken, lane, p, i);
    }
    return i;
  }

  template <int K>
  static METAL_FUNC void write(
      const device T* logits, uint lane, device uint32_t* indices, device T* scores) {
    float vals[PER];
    omlx_router_softmax_row<T, NE>(logits, lane, vals);
    bool taken[PER];
    for (uint k = 0; k < PER; ++k) {
      taken[k] = false;
    }
    float sel_p[K];
    uint sel_i[K];
    for (int j = 0; j < K; ++j) {
      select(vals, taken, lane, sel_p[j], sel_i[j]);
    }
    omlx_router_topk_store<T, K>(sel_p, sel_i, lane, indices, scores);
  }
};

"""

_GEMV_SOURCE = """
    const uint lane = thread_index_in_simdgroup;
    const int s = int(threadgroup_position_in_grid.y) * NSG + int(simdgroup_index_in_threadgroup);
    const int expert = s / M;
    const int m = s % M;
    float result[1];
    omlx_router_gemv_rows<T, K, 1>(w + size_t(expert) * K, x + m * K, lane, result);
    if (lane == 0) {
      y[m * N + expert] = result[0];
    }
"""

_TOPK_SOURCE = """
    const uint row = threadgroup_position_in_grid.y;
    omlx_router_topk<float, NE>::template write<TOPK>(
        logits + row * NE, thread_index_in_simdgroup, indices + row * TOPK, scores + row * TOPK);
"""

_ACTIVATION = """
inline float bwr_sigmoid(float x) {
  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
  return x < 0 ? y : 1.0f - y;
}

template <typename T, int RPS>
METAL_FUNC void swiglu_store(thread const float* result, device T* y, uint lane) {
  if (lane == 0) {
    for (int row = 0; row < RPS; row++) {
      const float g = result[row];
      y[row] = T(g * bwr_sigmoid(g) * result[row + RPS]);
    }
  }
}
"""

# Blocks of NSG simdgroups, each RPS gate rows and the matching up rows: the shared expert's
# gate row, the shared expert, then every selected expert. Output per token:
# [TOPK * NI expert rows, NS shared rows, the gate row].
_UP_SOURCE = """
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int ROWS = NSG * RPS;
    const int token = int(threadgroup_position_in_grid.y) % M;
    int b = int(threadgroup_position_in_grid.y) / M;
    float result[2 * RPS];
    const device T* xt = x + token * K;
    device T* yt = y + token * (TOPK * NI + NS + 1);
    if (b == 0) {
      if (simd_gid == 0) {
        gt::qmv_rows<T, K, 1, 0>(
            (const device uint8_t*)g_w, g_s, g_b, 0, (const device uint8_t*)g_w, g_s, g_b, 0,
            xt, simd_lid, result);
        if (simd_lid == 0) {
          yt[TOPK * NI + NS] = T(result[0]);
        }
      }
      return;
    }
    if (b <= NS / ROWS) {
      const int out_row = (b - 1) * ROWS + int(simd_gid) * RPS;
      st::qmv_rows<T, K, RPS, RPS>(
          (const device uint8_t*)sg_w, sg_s, sg_b, out_row,
          (const device uint8_t*)su_w, su_s, su_b, out_row, xt, simd_lid, result);
      swiglu_store<T, RPS>(result, yt + TOPK * NI + out_row, simd_lid);
      return;
    }
    b -= 1 + NS / ROWS;
    const int slot = b / (NI / ROWS);
    const int out_row = (b % (NI / ROWS)) * ROWS + int(simd_gid) * RPS;
    const size_t row = size_t(indices[token * TOPK + slot]) * NI + out_row;
    rt::qmv_rows<T, K, RPS, RPS>(
        (const device uint8_t*)eg_w, eg_s, eg_b, row,
        (const device uint8_t*)eu_w, eu_s, eu_b, row, xt, simd_lid, result);
    swiglu_store<T, RPS>(result, yt + size_t(slot) * NI + out_row, simd_lid);
"""

# Simdgroup j < TOPK computes RPS rows of selected expert j, simdgroup TOPK the shared
# expert's; then the rows are weighted and added.
_DOWN_SOURCE = """
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int token = int(threadgroup_position_in_grid.y) % M;
    const int out_row = int(threadgroup_position_in_grid.y) / M * RPS;
    const int slot = int(simd_gid);
    threadgroup float part[(TOPK + 1) * RPS];
    float result[RPS];
    const device T* xt = x + token * (TOPK * K + KS + 1);
    if (slot == TOPK) {
      sd::qmv_rows<T, KS, RPS, 0>(
          (const device uint8_t*)sd_w, sd_s, sd_b, out_row,
          (const device uint8_t*)sd_w, sd_s, sd_b, out_row, xt + TOPK * K, simd_lid, result);
    } else {
      const size_t row = size_t(indices[token * TOPK + slot]) * N + out_row;
      rd::qmv_rows<T, K, RPS, 0>(
          (const device uint8_t*)ed_w, ed_s, ed_b, row,
          (const device uint8_t*)ed_w, ed_s, ed_b, row, xt + slot * K, simd_lid, result);
    }
    if (simd_lid == 0) {
      for (int r = 0; r < RPS; r++) {
        part[slot * RPS + r] = result[r];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0 && int(simd_lid) < RPS) {
      float acc = bwr_sigmoid(float(xt[TOPK * K + KS])) * part[TOPK * RPS + int(simd_lid)];
      for (int j = 0; j < TOPK; ++j) {
        acc += part[j * RPS + int(simd_lid)] * scores[token * TOPK + j];
      }
      y[token * N + out_row + int(simd_lid)] = T(acc);
    }
"""

_UP_ROWS, _UP_SIMDGROUPS, _GEMV_SIMDGROUPS = 2, 2, 4


class _Format(NamedTuple):
    bits: int
    group_size: int
    fast: bool  # MLX's loop for whole blocks of the input, else the one with a tail


def _format(layer: Any, k: int, n: int, dtype: Any) -> _Format | None:
    """`layer`'s format if it maps k inputs to n outputs in one the kernels know."""
    if not (
        type(layer) in (nn.QuantizedLinear, QuantizedSwitchLinear) and layer.mode == "affine"
        and layer.bits in (3, 4, 5, 6, 8) and layer.group_size in (32, 64, 128)
        and layer.get("bias") is None and layer.scales.dtype == dtype
        and layer.weight.shape[-2:] == (n, k * layer.bits // 32) and k % layer.group_size == 0
    ):
        return None
    pack = 8 if layer.bits in (3, 5) else 4 if layer.bits == 6 else 32 // layer.bits
    return _Format(layer.bits, layer.group_size, k % (pack * 64) == 0)


def _space(name: str, f: _Format) -> str:
    header = (_FORMAT_HEADER.replace("__BITS__", str(f.bits)).replace("__GS__", str(f.group_size))
              .replace("__FAST__", str(int(f.fast))))
    return f"namespace {name} {{\n{header}\n{_ROWS}\n}}\n"


def _tensors(*prefixes: str) -> list[str]:
    return [f"{p}_{t}" for p in prefixes for t in "wsb"]


def _name(kind: str, formats: tuple) -> str:
    return f"bwr_qwen4_{kind}_" + "_".join(f"b{f.bits}g{f.group_size}{'fs'[not f.fast]}" for f in formats)


@cache
def _kernels(up: _Format, down: _Format, s_up: _Format, s_down: _Format, gate: _Format) -> tuple:
    common = "using namespace metal;\n" + _ACTIVATION
    return (
        mx.fast.metal_kernel(
            name=_name("experts_up", (up, s_up, gate)),
            input_names=["x", "indices", *_tensors("eg", "eu", "sg", "su", "g")], output_names=["y"],
            header=common + _space("rt", up) + _space("st", s_up) + _space("gt", gate), source=_UP_SOURCE),
        mx.fast.metal_kernel(
            name=_name("experts_down", (down, s_down)),
            input_names=["x", "indices", "scores", *_tensors("ed", "sd")], output_names=["y"],
            header=common + _space("rd", down) + _space("sd", s_down), source=_DOWN_SOURCE),
    )


_gemv = mx.fast.metal_kernel(
    name="bwr_qwen4_router", input_names=["x", "w"], output_names=["y"],
    header=_GEMV_ROWS_HEADER, source=_GEMV_SOURCE)
_topk = mx.fast.metal_kernel(
    name="bwr_qwen4_topk", input_names=["logits"], output_names=["indices", "scores"],
    header=_TOPK_STORE_HEADER + _TOPK_SELECT_HEADER, source=_TOPK_SOURCE)


def _first_expert(a: mx.array) -> mx.array:
    """`a[:1]` if it is the start of `a`'s own buffer, else `a`: the kernels index from there."""
    view = a[:1]
    mx.eval(view)
    at = [np.frombuffer(memoryview(v), dtype=np.uint8).ctypes.data for v in (a, view)] if (
        memoryview(a).c_contiguous and memoryview(view).c_contiguous) else [0, 1]
    return view if at[0] == at[1] else a


class Plan(NamedTuple):
    dtype: Any
    hidden: int
    inner: int
    shared: int
    top_k: int
    experts: int
    router: Any
    up: Any
    up_operands: list
    down: Any
    down_operands: list


def plan(block: Any) -> Plan | None:
    """Operands for a `SparseMoeBlock`, or None if the kernels do not take its layout."""
    moe, shared, gate = block.switch_mlp, block.shared_expert, block.gate.weight
    if not (mx.default_device() == mx.gpu and mx.metal.is_available()
            and type(block.gate) is nn.Linear and "bias" not in block.gate
            and type(moe.gate_proj) is QuantizedSwitchLinear
            and type(shared.gate_proj) is nn.QuantizedLinear):
        return None
    (experts, hidden), dtype = gate.shape, gate.dtype
    inner, wide = moe.gate_proj.weight.shape[1], shared.gate_proj.weight.shape[0]
    block_rows = _UP_ROWS * _UP_SIMDGROUPS
    formats = (
        _format(moe.up_proj, hidden, inner, dtype), _format(moe.down_proj, inner, hidden, dtype),
        _format(shared.up_proj, hidden, wide, dtype), _format(shared.down_proj, wide, hidden, dtype),
        _format(block.shared_expert_gate, hidden, 1, dtype))
    if (
        dtype not in (mx.bfloat16, mx.float16) or None in formats
        or _format(moe.gate_proj, hidden, inner, dtype) != formats[0]
        or _format(shared.gate_proj, hidden, wide, dtype) != formats[2]
        or inner % block_rows or wide % block_rows or hidden % 4 or hidden % 128
        or experts % 128 or block.top_k > 16
    ):
        return None
    up, down = _kernels(*formats)
    views = {n: [_first_expert(getattr(moe, n)[t]) for t in _PARTS]
             for n in ("gate_proj", "up_proj", "down_proj")}
    parts = lambda layer: [layer[t] for t in _PARTS]  # noqa: E731
    return Plan(
        dtype, hidden, inner, wide, block.top_k, experts, gate,
        up, [*views["gate_proj"], *views["up_proj"], *parts(shared.gate_proj),
             *parts(shared.up_proj), *parts(block.shared_expert_gate)],
        down, [*views["down_proj"], *parts(shared.down_proj)],
    )


def takes(p: Plan, x: Any) -> bool:
    return x.shape[0] * x.shape[1] <= MAX_ROWS and x.dtype == p.dtype


def step(p: Plan, x: Any) -> Any:
    return apply(p, x, *route(p, x))


def route(p: Plan, x: Any) -> tuple[Any, Any]:
    """Each row's top-k experts and their weights."""
    rows = x.shape[0] * x.shape[1]
    logits = _gemv(
        inputs=[x, p.router],
        template=[("T", p.dtype), ("K", p.hidden), ("N", p.experts), ("M", rows),
                  ("NSG", _GEMV_SIMDGROUPS)],
        grid=(32, p.experts * rows, 1), threadgroup=(32, _GEMV_SIMDGROUPS, 1),
        output_shapes=[(rows, p.experts)], output_dtypes=[mx.float32])[0]
    return _topk(
        inputs=[logits], template=[("NE", p.experts), ("TOPK", p.top_k)],
        grid=(32, rows, 1), threadgroup=(32, 1, 1),
        output_shapes=[(rows, p.top_k), (rows, p.top_k)], output_dtypes=[mx.uint32, mx.float32])


def apply(p: Plan, x: Any, indices: Any, scores: Any) -> Any:
    """The block's output given `route`'s. `indices` say where each expert is in the stacked
    weights, which is not its number when only some are loaded (qwen4_experts.py)."""
    rows, k = x.shape[0] * x.shape[1], p.top_k
    blocks = 1 + (p.shared + k * p.inner) // (_UP_ROWS * _UP_SIMDGROUPS)
    h = p.up(
        inputs=[x, indices, *p.up_operands],
        template=[("T", p.dtype), ("K", p.hidden), ("NI", p.inner), ("NS", p.shared), ("TOPK", k),
                  ("RPS", _UP_ROWS), ("NSG", _UP_SIMDGROUPS), ("M", rows)],
        grid=(32, _UP_SIMDGROUPS * blocks * rows, 1), threadgroup=(32, _UP_SIMDGROUPS, 1),
        output_shapes=[(rows, k * p.inner + p.shared + 1)], output_dtypes=[p.dtype])[0]
    per_simdgroup = 2 if rows == 1 else 4
    return p.down(
        inputs=[h, indices, scores, *p.down_operands],
        template=[("T", p.dtype), ("K", p.inner), ("KS", p.shared), ("N", p.hidden), ("TOPK", k),
                  ("RPS", per_simdgroup), ("M", rows)],
        grid=(32, (k + 1) * p.hidden // per_simdgroup * rows, 1), threadgroup=(32, k + 1, 1),
        output_shapes=[x.shape], output_dtypes=[p.dtype])[0]
