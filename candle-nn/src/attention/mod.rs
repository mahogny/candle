pub mod cpu_flash;
pub mod cpu_tiled;
pub mod tiled;
pub mod varlen;

use candle::Tensor;

pub use cpu_flash::varlen::flash_attn_varlen_cpu;
pub use cpu_flash::{
    flash_attn, flash_attn_nhsd_f32, flash_attn_nhsd_f32_batched,
    flash_attn_nhsd_f32_decoder_blocked,
};
pub use cpu_tiled::tiled_attention_cpu;
pub use tiled::tiled_attention;
pub use varlen::flash_attn_varlen_unfused;

#[derive(Debug, Clone, Default)]
pub enum AttnMask {
    #[default]
    None,
    Causal {
        kv_offset: usize,
    },
    Mask(Tensor),
}

impl AttnMask {
    #[inline]
    pub fn causal() -> Self {
        AttnMask::Causal { kv_offset: 0 }
    }

    #[inline]
    pub fn causal_with_offset(kv_offset: usize) -> Self {
        AttnMask::Causal { kv_offset }
    }

    #[inline]
    pub fn is_causal(&self) -> bool {
        matches!(self, AttnMask::Causal { .. })
    }

    #[inline]
    pub fn kv_offset(&self) -> usize {
        match self {
            AttnMask::Causal { kv_offset } => *kv_offset,
            _ => 0,
        }
    }
}
