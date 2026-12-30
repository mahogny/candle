// Softmax attention that never writes the score matrix to global memory.
#include <math.h>
#include <stdint.h>

#define DIM 64
// Each block handles 32 query rows and walks over the keys, 32 at a time.
#define ROWS 32
#define KEYS 32
// Threads come in groups of 8. A group shares 4 query rows, each thread computes the scores of 4
// keys and accumulates 8 output dimensions.
#define GROUP 8
#define UNROLL _Pragma("unroll")

// Shared memory has 32 banks of 4 bytes. In all tiles below the threads of a warp read
// neighbouring vectors at the same time, any other order of dimensions causes bank conflicts.

// Transpose keys from [heads, n, 64] to tiles of [64, KEYS]. Missing keys are zero.
extern "C" __global__ void attention_pack_keys_f32(const float *src, float *dst, const int n) {
  const int padded = (n + KEYS - 1) / KEYS * KEYS;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= padded * DIM)
    return;
  const size_t head = blockIdx.y;
  const int key = i / (KEYS * DIM) * KEYS + i % KEYS;
  const int d = i / KEYS % DIM;
  dst[head * padded * DIM + i] = key < n ? src[(head * n + key) * DIM + d] : 0.f;
}

// softmax(q @ k^T * scale) @ v, with q and v as [heads, n, 64] and k from the kernel above.
// The softmax is computed online: all sums are rescaled whenever the maximum of a row grows.
extern "C" __global__ __launch_bounds__(ROWS / 4 * GROUP) void attention_64_f32(
    const float *q, const float *k, const float *v, float *dst, const int q_len, const int k_len,
    const float scale) {
  // A vector holds one dimension of 4 rows, and the weights of 4 rows for one key.
  __shared__ float4 q_tile[DIM][ROWS / 4];
  __shared__ float4 p_tile[KEYS][ROWS / 4];

  const int tid = threadIdx.x;
  const int group = tid / GROUP;
  const int lane = tid % GROUP;
  const int row0 = blockIdx.x * ROWS;
  const size_t head = blockIdx.y;
  q += head * q_len * DIM;
  k += head * ((k_len + KEYS - 1) / KEYS * KEYS) * DIM;
  v += head * k_len * DIM;
  dst += head * q_len * DIM;

  for (int i = tid; i < ROWS * DIM / 4; i += blockDim.x) {
    const int r = i / (DIM / 4);
    const int d = i % (DIM / 4) * 4;
    float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
    if (row0 + r < q_len)
      x = *(const float4 *)(q + (size_t)(row0 + r) * DIM + d);
    ((float *)q_tile[d])[r] = x.x * scale;
    ((float *)q_tile[d + 1])[r] = x.y * scale;
    ((float *)q_tile[d + 2])[r] = x.z * scale;
    ((float *)q_tile[d + 3])[r] = x.w * scale;
  }
  __syncthreads();

  float max_val[4], sum[4], acc[4][8];
  UNROLL for (int r = 0; r < 4; ++r) {
    max_val[r] = -INFINITY;
    sum[r] = 0.f;
    UNROLL for (int d = 0; d < 8; ++d) acc[r][d] = 0.f;
  }

  for (int key0 = 0; key0 < k_len; key0 += KEYS) {
    const float4 *k_tile = (const float4 *)(k + (size_t)key0 * DIM);
    float s[4][4];
    UNROLL for (int i = 0; i < 16; ++i) s[i / 4][i % 4] = 0.f;
#pragma unroll 8
    for (int d = 0; d < DIM; ++d) {
      const float4 a = q_tile[d][group];
      const float4 b = k_tile[d * (KEYS / 4) + lane];
      const float qs[4] = {a.x, a.y, a.z, a.w};
      const float ks[4] = {b.x, b.y, b.z, b.w};
      UNROLL for (int i = 0; i < 16; ++i) s[i / 4][i % 4] += qs[i / 4] * ks[i % 4];
    }
    UNROLL for (int c = 0; c < 4; ++c) {
      if (key0 + lane * 4 + c >= k_len)
        s[0][c] = s[1][c] = s[2][c] = s[3][c] = -INFINITY;
    }

    UNROLL for (int r = 0; r < 4; ++r) {
      float m = fmaxf(fmaxf(s[r][0], s[r][1]), fmaxf(s[r][2], s[r][3]));
      UNROLL for (int mask = GROUP / 2; mask > 0; mask >>= 1)
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, mask, 32));
      m = fmaxf(m, max_val[r]);
      const float rescale = expf(max_val[r] - m);
      max_val[r] = m;
      sum[r] *= rescale;
      UNROLL for (int d = 0; d < 8; ++d) acc[r][d] *= rescale;
      UNROLL for (int c = 0; c < 4; ++c) {
        s[r][c] = expf(s[r][c] - m);
        sum[r] += s[r][c];
      }
    }
    UNROLL for (int c = 0; c < 4; ++c)
      p_tile[lane * 4 + c][group] = make_float4(s[0][c], s[1][c], s[2][c], s[3][c]);
    __syncthreads();

    const float4 *v_tile = (const float4 *)(v + (size_t)key0 * DIM);
    const int keys = min(KEYS, k_len - key0);
#pragma unroll 8
    for (int c = 0; c < keys; ++c) {
      const float4 p = p_tile[c][group];
      const float4 a = v_tile[c * (DIM / 4) + 2 * lane];
      const float4 b = v_tile[c * (DIM / 4) + 2 * lane + 1];
      const float ps[4] = {p.x, p.y, p.z, p.w};
      const float vs[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
      UNROLL for (int i = 0; i < 32; ++i) acc[i / 8][i % 8] += ps[i / 8] * vs[i % 8];
    }
    __syncthreads();
  }

  UNROLL for (int r = 0; r < 4; ++r) {
    float total = sum[r];
    UNROLL for (int mask = GROUP / 2; mask > 0; mask >>= 1)
      total += __shfl_xor_sync(0xffffffff, total, mask, 32);
    const float inv = 1.f / total;
    const int row = row0 + group * 4 + r;
    if (row < q_len) {
      const float *a = acc[r];
      float4 *to = (float4 *)(dst + (size_t)row * DIM + 8 * lane);
      to[0] = make_float4(a[0] * inv, a[1] * inv, a[2] * inv, a[3] * inv);
      to[1] = make_float4(a[4] * inv, a[5] * inv, a[6] * inv, a[7] * inv);
    }
  }
}
