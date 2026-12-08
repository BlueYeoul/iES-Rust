//! Compact checkpoints. The least significant digit is the first weight.
use crate::{kernels, Result};
pub fn pack(weights: &[i8]) -> Result<Vec<u8>> {
    if weights.iter().any(|&w| !(-1..=1).contains(&w)) {
        return Err("expected weights in {-1, 0, 1}");
    }
    Ok(kernels::pack(weights))
}
pub fn unpack(bytes: &[u8], length: usize) -> Result<Vec<i8>> {
    if bytes.len() != length.div_ceil(5) || bytes.iter().any(|&b| b >= 243) {
        return Err("invalid packed length or byte");
    }
    let rest = length % 5;
    if rest > 0 && bytes[bytes.len() - 1] >= 3u8.pow(rest as u32) {
        return Err("nonzero padding");
    }
    Ok(kernels::unpack(bytes, length))
}
