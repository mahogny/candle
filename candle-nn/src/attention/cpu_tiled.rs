//! Softmax attention on the CPU without materializing the full score matrix.

use candle::{CpuStorage, CustomOp3, DType, Layout, Result, Shape, Tensor};
use rayon::prelude::*;

/// Scores that one task holds at a time; 512 KiB stay within the L2 cache of server CPUs.
const TILE_SCORES: usize = 128 * 1024;

/// Smaller tiles spend too much of the matrix products on packing `k` and `v`.
const MIN_TILE_ROWS: usize = 128;

/// Computes `softmax(q @ k^T * scale + bias) @ v` for `f32` tensors on the CPU.
///
/// `q` is `[heads, q_len, dim]`, `k` is `[heads, k_len, dim]` and `v` is `[heads, k_len, v_dim]`,
/// all contiguous. Heads and rows of `q` are split into tiles that threads work on independently,
/// so memory use does not grow with `q_len * k_len`.
///
/// `rel_pos` holds decomposed relative positions as in SAM, `[heads, q_len, k_h]` and
/// `[heads, q_len, k_w]` with `k_h * k_w == k_len`. Their sum is the bias. There is no backward
/// pass.
pub fn tiled_attention_cpu(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    rel_pos: Option<(&Tensor, &Tensor)>,
) -> Result<Tensor> {
    let (heads, q_len, dim) = q.dims3()?;
    let (k_heads, k_len, k_dim) = k.dims3()?;
    let (v_heads, v_len, _) = v.dims3()?;
    if (k_heads, k_dim) != (heads, dim) || (v_heads, v_len) != (heads, k_len) {
        candle::bail!(
            "attention shape mismatch q: {:?}, k: {:?}, v: {:?}",
            q.shape(),
            k.shape(),
            v.shape()
        )
    }
    for x in [q, k, v] {
        if !x.device().is_cpu() || x.dtype() != DType::F32 {
            candle::bail!("tiled attention needs f32 tensors on the CPU")
        }
    }
    let rel_pos = match rel_pos {
        None => None,
        Some((h, w)) => {
            let (h_dims, w_dims) = (h.dims3()?, w.dims3()?);
            if (h_dims.0, h_dims.1) != (heads, q_len)
                || (w_dims.0, w_dims.1) != (heads, q_len)
                || h_dims.2 * w_dims.2 != k_len
            {
                candle::bail!("relative positions {h_dims:?} {w_dims:?} do not fit the attention")
            }
            Some(RelPos {
                h: h.flatten_all()?.to_vec1()?,
                w: w.flatten_all()?.to_vec1()?,
                k_h: h_dims.2,
                k_w: w_dims.2,
            })
        }
    };
    q.apply_op3_no_bwd(k, v, &TiledAttention { scale, rel_pos })
}

struct RelPos {
    h: Vec<f32>,
    w: Vec<f32>,
    k_h: usize,
    k_w: usize,
}

impl RelPos {
    /// Add the bias of query `row`, counted over all heads, to its scores.
    fn add_to(&self, row: usize, scores: &mut [f32]) {
        let h = &self.h[row * self.k_h..(row + 1) * self.k_h];
        let w = &self.w[row * self.k_w..(row + 1) * self.k_w];
        for (scores, h) in scores.chunks_exact_mut(self.k_w).zip(h) {
            for (score, w) in scores.iter_mut().zip(w) {
                *score += h + w;
            }
        }
    }
}

struct TiledAttention {
    scale: f32,
    rel_pos: Option<RelPos>,
}

fn contiguous<'a>(storage: &'a CpuStorage, layout: &Layout) -> Result<&'a [f32]> {
    match layout.contiguous_offsets() {
        Some((start, end)) => Ok(&storage.as_slice::<f32>()?[start..end]),
        None => candle::bail!("tiled attention needs contiguous tensors"),
    }
}

/// `dst = scale * lhs @ rhs` for a row-major `[m, k]` lhs and `[m, n]` dst on this thread.
///
/// `rhs` is `[n, k]` if `rhs_transposed` and `[k, n]` otherwise.
fn matmul(
    dst: &mut [f32],
    lhs: &[f32],
    rhs: &[f32],
    (m, n, k): (usize, usize, usize),
    scale: f32,
    rhs_transposed: bool,
) {
    assert!(dst.len() == m * n && lhs.len() == m * k && rhs.len() == n * k);
    let (rhs_cs, rhs_rs) = if rhs_transposed { (k, 1) } else { (1, n) };
    // SAFETY: the assertion above covers every element that these shapes and strides reach.
    unsafe {
        gemm::gemm(
            m,
            n,
            k,
            dst.as_mut_ptr(),
            1,
            n as isize,
            false,
            lhs.as_ptr(),
            1,
            k as isize,
            rhs.as_ptr(),
            rhs_cs as isize,
            rhs_rs as isize,
            0f32,
            scale,
            false,
            false,
            false,
            gemm::Parallelism::None,
        )
    }
}

impl CustomOp3 for TiledAttention {
    fn name(&self) -> &'static str {
        "tiled-attention"
    }

    fn cpu_fwd(
        &self,
        q: &CpuStorage,
        q_l: &Layout,
        k: &CpuStorage,
        k_l: &Layout,
        v: &CpuStorage,
        v_l: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let (heads, q_len, dim) = q_l.shape().dims3()?;
        let (_, k_len, v_dim) = v_l.shape().dims3()?;
        let shape = Shape::from((heads, q_len, v_dim));
        let (q, k, v) = (
            contiguous(q, q_l)?,
            contiguous(k, k_l)?,
            contiguous(v, v_l)?,
        );
        let mut dst = vec![0f32; shape.elem_count()];
        if dst.is_empty() || k_len == 0 || dim == 0 {
            return Ok((CpuStorage::F32(dst), shape));
        }

        let rows = (TILE_SCORES / k_len).max(MIN_TILE_ROWS).min(q_len);
        let tiles: Vec<_> = dst
            .chunks_mut(q_len * v_dim)
            .enumerate()
            .flat_map(|(head, dst)| {
                dst.chunks_mut(rows * v_dim)
                    .enumerate()
                    .map(move |(tile, dst)| (head, tile * rows, dst))
            })
            .collect();
        tiles.into_par_iter().for_each_init(
            || (vec![0f32; rows * k_len], vec![0f32; k_len]),
            |(scores, row_scores), (head, start, dst)| {
                let len = dst.len() / v_dim;
                let first = head * q_len + start;
                let q = &q[first * dim..(first + len) * dim];
                let k = &k[head * k_len * dim..(head + 1) * k_len * dim];
                let v = &v[head * k_len * v_dim..(head + 1) * k_len * v_dim];
                let scores = &mut scores[..len * k_len];
                matmul(scores, q, k, (len, k_len, dim), self.scale, true);
                for (row, scores) in scores.chunks_exact_mut(k_len).enumerate() {
                    if let Some(rel_pos) = &self.rel_pos {
                        rel_pos.add_to(first + row, scores);
                    }
                    row_scores.copy_from_slice(scores);
                    candle::cpu::vec_math::softmax_f32(row_scores, scores);
                }
                matmul(dst, scores, v, (len, v_dim, k_len), 1.0, false);
            },
        );
        Ok((CpuStorage::F32(dst), shape))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle::{Device, D};

    fn max_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
        (a - b)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()
    }

    #[test]
    fn matches_plain_attention() -> Result<()> {
        let dev = Device::Cpu;
        // The query length leaves a partial tile and differs from the key length.
        let (heads, q_len, k_h, k_w, dim, v_dim) = (3, 301, 21, 40, 16, 24);
        let k_len = k_h * k_w;
        let q = Tensor::randn(0f32, 1., (heads, q_len, dim), &dev)?;
        let k = Tensor::randn(0f32, 1., (heads, k_len, dim), &dev)?;
        let v = Tensor::randn(0f32, 1., (heads, k_len, v_dim), &dev)?;
        let h = Tensor::randn(0f32, 1., (heads, q_len, k_h), &dev)?;
        let w = Tensor::randn(0f32, 1., (heads, q_len, k_w), &dev)?;
        let scores = (q.matmul(&k.t()?)? * 0.25)?;
        let attend = |s: &Tensor| crate::ops::softmax(s, D::Minus1)?.matmul(&v);

        let actual = tiled_attention_cpu(&q, &k, &v, 0.25, None)?;
        assert!(max_diff(&actual, &attend(&scores)?)? < 1e-5);

        let bias = h
            .unsqueeze(3)?
            .broadcast_add(&w.unsqueeze(2)?)?
            .reshape((heads, q_len, k_len))?;
        let actual = tiled_attention_cpu(&q, &k, &v, 0.25, Some((&h, &w)))?;
        assert!(max_diff(&actual, &attend(&(scores + bias)?)?)? < 1e-5);
        Ok(())
    }

    #[test]
    fn rejects_bad_shapes() -> Result<()> {
        let x = |shape: (usize, usize, usize)| Tensor::zeros(shape, DType::F32, &Device::Cpu);
        let (q, k) = (x((2, 4, 8))?, x((2, 6, 8))?);
        assert!(tiled_attention_cpu(&q, &k, &x((2, 5, 8))?, 1., None).is_err());
        assert!(tiled_attention_cpu(&q, &x((1, 6, 8))?, &k, 1., None).is_err());
        let (h, w) = (x((2, 4, 2))?, x((2, 4, 2))?);
        assert!(tiled_attention_cpu(&q, &k, &k, 1., Some((&h, &w))).is_err());
        Ok(())
    }
}
