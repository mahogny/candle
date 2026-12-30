//! Softmax attention that avoids storing the full score matrix where the device allows it.

use candle::{Result, Tensor};

/// Computes `softmax(q @ k^T * scale) @ v`, without a backward pass.
///
/// `q` is `[heads, q_len, dim]`, `k` is `[heads, k_len, dim]` and `v` is `[heads, k_len, v_dim]`,
/// all contiguous. The CPU uses [`super::tiled_attention_cpu`] for `f32`, and CUDA has a kernel
/// for `f32` heads with 64 dimensions. Anything else goes through the separate operations and
/// holds `heads * q_len * k_len` scores.
pub fn tiled_attention(q: &Tensor, k: &Tensor, v: &Tensor, scale: f64) -> Result<Tensor> {
    if q.device().is_cpu() && q.dtype() == candle::DType::F32 {
        return super::tiled_attention_cpu(q, k, v, scale as f32, None);
    }
    #[cfg(feature = "cuda")]
    if cuda::supports(q, k, v) {
        let op = cuda::Attention64 {
            scale: scale as f32,
        };
        return q.apply_op3_no_bwd(k, v, &op);
    }
    let scores = (q * scale)?.matmul(&k.t()?)?;
    crate::ops::softmax_last_dim(&scores)?.matmul(v)
}

#[cfg(feature = "cuda")]
mod cuda {
    use candle::backend::BackendStorage;
    use candle::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use candle::cuda_backend::{kernels, CudaStorageSlice, WrapErr};
    use candle::{CpuStorage, CudaStorage, DType, Layout, Result, Shape, Tensor};

    /// These match `attention.cu`.
    const DIM: usize = 64;
    const ROWS: usize = 32;
    const KEYS: usize = 32;
    const THREADS: u32 = 64;

    /// The CUDA grid has at most this many blocks along y, which counts the heads.
    const MAX_HEADS: usize = 65_535;
    /// Keeps the indices within one head far from the limit of 32 bits.
    const MAX_LEN: usize = 1 << 20;

    pub(super) fn supports(q: &Tensor, k: &Tensor, v: &Tensor) -> bool {
        let (&[heads, q_len, _], &[_, k_len, _]) = (q.dims(), k.dims()) else {
            return false;
        };
        k.dims() == v.dims()
            && k.dims()[0] == heads
            && [q, k, v].iter().all(|x| {
                x.device().is_cuda()
                    && x.dtype() == DType::F32
                    && x.dims()[2] == DIM
                    && x.is_contiguous()
                    // The kernel reads vectors of 4 values, which need to be aligned.
                    && x.layout().start_offset() % 4 == 0
            })
            && (1..=MAX_HEADS).contains(&heads)
            && (1..=MAX_LEN).contains(&q_len)
            && (1..=MAX_LEN).contains(&k_len)
    }

    pub(super) struct Attention64 {
        pub(super) scale: f32,
    }

    impl candle::CustomOp3 for Attention64 {
        fn name(&self) -> &'static str {
            "attention-64"
        }

        fn cpu_fwd(
            &self,
            _: &CpuStorage,
            _: &Layout,
            _: &CpuStorage,
            _: &Layout,
            _: &CpuStorage,
            _: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            candle::bail!("attention-64 is only implemented for cuda")
        }

        fn cuda_fwd(
            &self,
            q: &CudaStorage,
            q_l: &Layout,
            k: &CudaStorage,
            k_l: &Layout,
            v: &CudaStorage,
            v_l: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let (heads, q_len, _) = q_l.shape().dims3()?;
            let k_len = k_l.shape().dims3()?.1;
            let (
                CudaStorageSlice::F32(q_slice),
                CudaStorageSlice::F32(k_slice),
                CudaStorageSlice::F32(v_slice),
            ) = (&q.slice, &k.slice, &v.slice)
            else {
                candle::bail!("attention-64 needs f32 tensors")
            };
            let (Some((q0, q1)), Some((k0, k1)), Some((v0, v1))) = (
                q_l.contiguous_offsets(),
                k_l.contiguous_offsets(),
                v_l.contiguous_offsets(),
            ) else {
                candle::bail!("attention-64 needs contiguous tensors")
            };
            let (q_slice, k_slice, v_slice) = (
                q_slice.slice(q0..q1),
                k_slice.slice(k0..k1),
                v_slice.slice(v0..v1),
            );
            let dev = q.device();
            let grid = |blocks: usize, threads: u32| LaunchConfig {
                grid_dim: (blocks as u32, heads as u32, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            };

            let packed_len = k_len.next_multiple_of(KEYS) * DIM;
            let pack = dev.get_or_load_func("attention_pack_keys_f32", &kernels::ATTENTION)?;
            // SAFETY: the kernel below writes every element.
            let packed = unsafe { dev.alloc::<f32>(heads * packed_len)? };
            let mut builder = pack.builder();
            builder.arg(&k_slice);
            builder.arg(&packed);
            candle::builder_arg!(builder, k_len as i32);
            // SAFETY: `supports` checked the shapes that the kernel derives its indices from.
            unsafe { builder.launch(grid(packed_len.div_ceil(256), 256)) }.w()?;

            let attention = dev.get_or_load_func("attention_64_f32", &kernels::ATTENTION)?;
            // SAFETY: the kernel below writes every element.
            let dst = unsafe { dev.alloc::<f32>(heads * q_len * DIM)? };
            let mut builder = attention.builder();
            builder.arg(&q_slice);
            builder.arg(&packed);
            builder.arg(&v_slice);
            builder.arg(&dst);
            candle::builder_arg!(builder, q_len as i32, k_len as i32, self.scale);
            // SAFETY: as above.
            unsafe { builder.launch(grid(q_len.div_ceil(ROWS), THREADS)) }.w()?;

            let dst = CudaStorage {
                slice: CudaStorageSlice::F32(dst),
                device: dev.clone(),
            };
            Ok((dst, q_l.shape().clone()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle::{Device, D};

    fn matches_plain_attention(device: &Device) -> Result<()> {
        for (heads, q_len, k_len, dim) in [
            (3, 70, 101, 64),
            (2, 1, 1, 64),
            (2, 32, 64, 64),
            (1, 5, 33, 64),
            (4, 129, 31, 64),
            (2, 40, 50, 48),
        ] {
            // The extra head makes the tensors start at an offset.
            let randn = |len: usize| {
                Tensor::randn(0f32, 2., (heads + 1, len, dim), device)?.narrow(0, 1, heads)
            };
            let (q, k, v) = (randn(q_len)?, randn(k_len)?, randn(k_len)?);
            // The large scale gives scores that would overflow an exponential.
            for scale in [0.125, 10.] {
                let scores = (q.matmul(&k.t()?)? * scale)?;
                let expected = crate::ops::softmax(&scores, D::Minus1)?.matmul(&v)?;
                let actual = tiled_attention(&q, &k, &v, scale)?;
                assert_eq!(actual.dims(), [heads, q_len, dim]);
                let diff = (actual - expected)?.abs()?.flatten_all()?.max(0)?;
                let diff = diff.to_scalar::<f32>()?;
                assert!(diff < 1e-3, "{heads} {q_len} {k_len} {dim} {scale}: {diff}");
            }
        }
        Ok(())
    }

    #[test]
    fn matches_plain_attention_cpu() -> Result<()> {
        matches_plain_attention(&Device::Cpu)
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn matches_plain_attention_cuda() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        matches_plain_attention(&device)
    }
}
