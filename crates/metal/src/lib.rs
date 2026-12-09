//! Native Rust + Apple Metal 4 / MPSGraph `bfloat16` engine for forward-only Transformer ES (`align_el_es`).

#![allow(clippy::too_many_arguments)]

#[cfg(target_os = "macos")]
use std::ffi::{c_char, c_int, c_void, CString};

#[cfg(target_os = "macos")]
const METAL_SRC: &str = include_str!("../csrc/metal_es_kernels.metal");

#[cfg(target_os = "macos")]
extern "C" {
    fn ies_metal_create(
        is_lang: c_int,
        b: u32,
        t: u32,
        d: u32,
        l: u32,
        nh: u32,
        c: u32,
        patch_dim: u32,
        metal_src: *const c_char,
    ) -> *mut c_void;
    fn ies_metal_destroy(handle: *mut c_void);
    fn ies_metal_set_global_weights(
        handle: *mut c_void,
        in_proj: *const u16,
        pos: *const u16,
        ln_f_w: *const u16,
        ln_f_b: *const u16,
        head_w: *const u16,
        head_b: *const u16,
    );
    fn ies_metal_get_global_weights(
        handle: *mut c_void,
        in_proj: *mut u16,
        pos: *mut u16,
        ln_f_w: *mut u16,
        ln_f_b: *mut u16,
        head_w: *mut u16,
        head_b: *mut u16,
    );
    fn ies_metal_set_block_weights(
        handle: *mut c_void,
        s: u32,
        ln1_w: *const u16,
        ln1_b: *const u16,
        wq: *const u16,
        wk: *const u16,
        wv: *const u16,
        wo: *const u16,
        ln2_w: *const u16,
        ln2_b: *const u16,
        wfc1: *const u16,
        wfc2: *const u16,
    );
    fn ies_metal_get_block_weights(
        handle: *mut c_void,
        s: u32,
        wq: *mut u16,
        wk: *mut u16,
        wv: *mut u16,
        wo: *mut u16,
        wfc1: *mut u16,
        wfc2: *mut u16,
    );
    fn ies_metal_forward_eval(handle: *mut c_void, x_ptr: *const c_void, logits_out_f32: *mut f32);
    fn ies_metal_train_step(
        handle: *mut c_void,
        x_ptr: *const c_void,
        y_ptr: *const i32,
        step_idx: u32,
        lr_trunk: f32,
        lr_head: f32,
        wd: f32,
        do_tr_check: c_int,
        tr_tol: f32,
        out_loss: *mut f32,
        out_tr_accepted: *mut c_int,
        out_fwds: *mut f32,
    );
    fn ies_metal_memory_bytes(handle: *mut c_void, out_alloc: *mut u64, out_driver: *mut u64);
    fn ies_metal_forward_features(
        handle: *mut c_void,
        x_ptr: *const c_void,
        save_cache: c_int,
        out_hf_bf16: *mut u16,
    );
    fn ies_metal_local_update_with_dh(
        handle: *mut c_void,
        dh_bf16: *const u16,
        lr_trunk: f32,
        wd: f32,
    );
    fn ies_metal_enable_spatial_local(handle: *mut c_void, boost_mode: c_int, seed: u64);
    fn ies_metal_train_step_spatial(
        handle: *mut c_void,
        x_ptr: *const c_void,
        y_ptr: *const i32,
        step_idx: u32,
        lr_trunk: f32,
        lr_head: f32,
        wd: f32,
        out_loss: *mut f32,
    );
    fn ies_metal_train_step_spatial_soft(
        handle: *mut c_void,
        x_ptr: *const c_void,
        y_soft_ptr: *const f32,
        step_idx: u32,
        lr_trunk: f32,
        lr_head: f32,
        wd: f32,
        out_loss: *mut f32,
    );
    fn ies_metal_forward_eval_ds(
        handle: *mut c_void,
        x_ptr: *const c_void,
        logits_out_f32: *mut f32,
    );
}

#[derive(Debug, Clone, Copy)]
pub struct StepMetrics {
    pub loss: f32,
    pub tr_accepted: i32,
    pub forward_equivs: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct MemoryStats {
    pub alloc_bytes: u64,
    pub driver_bytes: u64,
}

pub struct MetalTransformerES {
    #[cfg(target_os = "macos")]
    handle: *mut c_void,
    pub is_lang: bool,
    pub b: usize,
    pub t: usize,
    pub d: usize,
    pub l: usize,
    pub nh: usize,
    pub c: usize,
    pub patch_dim: usize,
}

// SAFETY: MetalEngine is exclusively accessed through &mut self for GPU command encoding,
// and read-only &self methods read completed Unified Memory buffers under PyO3/Rust borrow rules.
#[cfg(target_os = "macos")]
unsafe impl Send for MetalTransformerES {}
#[cfg(target_os = "macos")]
unsafe impl Sync for MetalTransformerES {}

impl MetalTransformerES {
    pub fn is_available() -> bool {
        cfg!(target_os = "macos")
    }

    pub fn new(
        is_lang: bool,
        b: usize,
        t: usize,
        d: usize,
        l: usize,
        nh: usize,
        c: usize,
        patch_dim: usize,
    ) -> Result<Self, &'static str> {
        if d == 0 || nh == 0 || !d.is_multiple_of(nh) || b == 0 || t == 0 || l == 0 || c == 0 {
            return Err("invalid MetalTransformerES dimensions");
        }
        #[cfg(target_os = "macos")]
        {
            let src = CString::new(METAL_SRC).map_err(|_| "invalid metal source")?;
            let handle = unsafe {
                ies_metal_create(
                    c_int::from(is_lang),
                    b as u32,
                    t as u32,
                    d as u32,
                    l as u32,
                    nh as u32,
                    c as u32,
                    patch_dim as u32,
                    src.as_ptr(),
                )
            };
            if handle.is_null() {
                return Err("failed to initialize MetalTransformerES device/shaders");
            }
            Ok(Self {
                handle,
                is_lang,
                b,
                t,
                d,
                l,
                nh,
                c,
                patch_dim,
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (is_lang, b, t, d, l, nh, c, patch_dim);
            Err("Metal backend requires macOS")
        }
    }

    pub fn set_global_weights(
        &mut self,
        in_proj: &[u16],
        pos: &[u16],
        ln_f_w: &[u16],
        ln_f_b: &[u16],
        head_w: &[u16],
        head_b: &[u16],
    ) -> Result<(), &'static str> {
        let in_expected = if self.is_lang {
            self.c * self.d
        } else {
            self.d * self.patch_dim
        };
        if in_proj.len() != in_expected
            || pos.len() != self.t * self.d
            || ln_f_w.len() != self.d
            || ln_f_b.len() != self.d
            || head_w.len() != self.c * self.d
            || head_b.len() != self.c
        {
            return Err("global weight slice length mismatch");
        }
        #[cfg(target_os = "macos")]
        unsafe {
            ies_metal_set_global_weights(
                self.handle,
                in_proj.as_ptr(),
                pos.as_ptr(),
                ln_f_w.as_ptr(),
                ln_f_b.as_ptr(),
                head_w.as_ptr(),
                head_b.as_ptr(),
            );
        }
        Ok(())
    }

    pub fn get_global_weights(
        &self,
        in_proj: &mut [u16],
        pos: &mut [u16],
        ln_f_w: &mut [u16],
        ln_f_b: &mut [u16],
        head_w: &mut [u16],
        head_b: &mut [u16],
    ) -> Result<(), &'static str> {
        let in_expected = if self.is_lang {
            self.c * self.d
        } else {
            self.d * self.patch_dim
        };
        if in_proj.len() != in_expected
            || pos.len() != self.t * self.d
            || ln_f_w.len() != self.d
            || ln_f_b.len() != self.d
            || head_w.len() != self.c * self.d
            || head_b.len() != self.c
        {
            return Err("global weight output slice length mismatch");
        }
        #[cfg(target_os = "macos")]
        unsafe {
            ies_metal_get_global_weights(
                self.handle,
                in_proj.as_mut_ptr(),
                pos.as_mut_ptr(),
                ln_f_w.as_mut_ptr(),
                ln_f_b.as_mut_ptr(),
                head_w.as_mut_ptr(),
                head_b.as_mut_ptr(),
            );
        }
        Ok(())
    }

    pub fn set_block_weights(
        &mut self,
        s: usize,
        ln1_w: &[u16],
        ln1_b: &[u16],
        wq: &[u16],
        wk: &[u16],
        wv: &[u16],
        wo: &[u16],
        ln2_w: &[u16],
        ln2_b: &[u16],
        wfc1: &[u16],
        wfc2: &[u16],
    ) -> Result<(), &'static str> {
        let dd = self.d * self.d;
        if s >= self.l
            || ln1_w.len() != self.d
            || ln1_b.len() != self.d
            || wq.len() != dd
            || wk.len() != dd
            || wv.len() != dd
            || wo.len() != dd
            || ln2_w.len() != self.d
            || ln2_b.len() != self.d
            || wfc1.len() != 4 * dd
            || wfc2.len() != 4 * dd
        {
            return Err("block weight slice length mismatch");
        }
        #[cfg(target_os = "macos")]
        unsafe {
            ies_metal_set_block_weights(
                self.handle,
                s as u32,
                ln1_w.as_ptr(),
                ln1_b.as_ptr(),
                wq.as_ptr(),
                wk.as_ptr(),
                wv.as_ptr(),
                wo.as_ptr(),
                ln2_w.as_ptr(),
                ln2_b.as_ptr(),
                wfc1.as_ptr(),
                wfc2.as_ptr(),
            );
        }
        Ok(())
    }

    pub fn get_block_weights(
        &self,
        s: usize,
        wq: &mut [u16],
        wk: &mut [u16],
        wv: &mut [u16],
        wo: &mut [u16],
        wfc1: &mut [u16],
        wfc2: &mut [u16],
    ) -> Result<(), &'static str> {
        let dd = self.d * self.d;
        if s >= self.l
            || wq.len() != dd
            || wk.len() != dd
            || wv.len() != dd
            || wo.len() != dd
            || wfc1.len() != 4 * dd
            || wfc2.len() != 4 * dd
        {
            return Err("block weight output slice length mismatch");
        }
        #[cfg(target_os = "macos")]
        unsafe {
            ies_metal_get_block_weights(
                self.handle,
                s as u32,
                wq.as_mut_ptr(),
                wk.as_mut_ptr(),
                wv.as_mut_ptr(),
                wo.as_mut_ptr(),
                wfc1.as_mut_ptr(),
                wfc2.as_mut_ptr(),
            );
        }
        Ok(())
    }

    pub fn forward_eval_lang(&mut self, tokens: &[i32]) -> Result<Vec<f32>, &'static str> {
        if !self.is_lang || tokens.len() != self.b * self.t {
            return Err("invalid language input length");
        }
        let mut out = vec![0.0f32; self.b * self.t * self.c];
        #[cfg(target_os = "macos")]
        unsafe {
            ies_metal_forward_eval(self.handle, tokens.as_ptr().cast(), out.as_mut_ptr());
        }
        Ok(out)
    }

    pub fn forward_eval_vision(&mut self, patches_bf16: &[u16]) -> Result<Vec<f32>, &'static str> {
        if self.is_lang || patches_bf16.len() != self.b * self.t * self.patch_dim {
            return Err("invalid vision input length");
        }
        let mut out = vec![0.0f32; self.b * self.c];
        #[cfg(target_os = "macos")]
        unsafe {
            ies_metal_forward_eval(self.handle, patches_bf16.as_ptr().cast(), out.as_mut_ptr());
        }
        Ok(out)
    }

    pub fn train_step_lang(
        &mut self,
        tokens: &[i32],
        targets: &[i32],
        step_idx: u32,
        lr_trunk: f32,
        lr_head: f32,
        wd: f32,
        do_tr_check: bool,
        tr_tol: f32,
    ) -> Result<StepMetrics, &'static str> {
        if !self.is_lang || tokens.len() != self.b * self.t || targets.len() != self.b * self.t {
            return Err("invalid language batch dimensions");
        }
        let mut loss = 0.0f32;
        let mut tr_acc: i32 = -1;
        let mut fwds = 0.0f32;
        #[cfg(target_os = "macos")]
        unsafe {
            ies_metal_train_step(
                self.handle,
                tokens.as_ptr().cast(),
                targets.as_ptr(),
                step_idx,
                lr_trunk,
                lr_head,
                wd,
                c_int::from(do_tr_check),
                tr_tol,
                &mut loss,
                &mut tr_acc,
                &mut fwds,
            );
        }
        Ok(StepMetrics {
            loss,
            tr_accepted: tr_acc,
            forward_equivs: fwds,
        })
    }

    pub fn train_step_vision(
        &mut self,
        patches_bf16: &[u16],
        targets: &[i32],
        step_idx: u32,
        lr_trunk: f32,
        lr_head: f32,
        wd: f32,
        do_tr_check: bool,
        tr_tol: f32,
    ) -> Result<StepMetrics, &'static str> {
        if self.is_lang
            || patches_bf16.len() != self.b * self.t * self.patch_dim
            || targets.len() != self.b
        {
            return Err("invalid vision batch dimensions");
        }
        let mut loss = 0.0f32;
        let mut tr_acc: i32 = -1;
        let mut fwds = 0.0f32;
        #[cfg(target_os = "macos")]
        unsafe {
            ies_metal_train_step(
                self.handle,
                patches_bf16.as_ptr().cast(),
                targets.as_ptr(),
                step_idx,
                lr_trunk,
                lr_head,
                wd,
                c_int::from(do_tr_check),
                tr_tol,
                &mut loss,
                &mut tr_acc,
                &mut fwds,
            );
        }
        Ok(StepMetrics {
            loss,
            tr_accepted: tr_acc,
            forward_equivs: fwds,
        })
    }

    pub fn memory_stats(&self) -> MemoryStats {
        let mut alloc_bytes = 0u64;
        let mut driver_bytes = 0u64;
        #[cfg(target_os = "macos")]
        unsafe {
            ies_metal_memory_bytes(self.handle, &mut alloc_bytes, &mut driver_bytes);
        }
        MemoryStats {
            alloc_bytes,
            driver_bytes,
        }
    }

    pub fn forward_features_vision(
        &mut self,
        patches_bf16: &[u16],
        save_cache: bool,
    ) -> Result<Vec<u16>, &'static str> {
        if self.is_lang || patches_bf16.len() != self.b * self.t * self.patch_dim {
            return Err("invalid vision input length for forward_features");
        }
        let mut out = vec![0u16; self.b * self.t * self.d];
        #[cfg(target_os = "macos")]
        unsafe {
            ies_metal_forward_features(
                self.handle,
                patches_bf16.as_ptr().cast(),
                c_int::from(save_cache),
                out.as_mut_ptr(),
            );
        }
        Ok(out)
    }

    pub fn local_update_with_dh(
        &mut self,
        dh_bf16: &[u16],
        lr_trunk: f32,
        wd: f32,
    ) -> Result<(), &'static str> {
        if dh_bf16.len() != self.b * self.t * self.d {
            return Err("invalid dh_bf16 length");
        }
        #[cfg(target_os = "macos")]
        unsafe {
            ies_metal_local_update_with_dh(self.handle, dh_bf16.as_ptr(), lr_trunk, wd);
        }
        Ok(())
    }

    pub fn enable_spatial_local(
        &mut self,
        boost_mode: bool,
        seed: u64,
    ) -> Result<(), &'static str> {
        if self.is_lang || self.t != 64 {
            return Err("spatial_local requires vision mode with T=64 (8x8 patch grid)");
        }
        #[cfg(target_os = "macos")]
        unsafe {
            ies_metal_enable_spatial_local(self.handle, c_int::from(boost_mode), seed);
        }
        Ok(())
    }

    pub fn forward_eval_ds_vision(&self, patches_bf16: &[u16]) -> Result<Vec<f32>, &'static str> {
        if self.is_lang || patches_bf16.len() != self.b * self.t * self.patch_dim {
            return Err("invalid vision input length for forward_eval_ds");
        }
        let mut out = vec![0.0f32; self.b * self.c];
        #[cfg(target_os = "macos")]
        unsafe {
            ies_metal_forward_eval_ds(self.handle, patches_bf16.as_ptr().cast(), out.as_mut_ptr());
        }
        Ok(out)
    }

    pub fn train_step_spatial_vision(
        &mut self,
        patches_bf16: &[u16],
        labels: &[i32],
        step_idx: u32,
        lr_trunk: f32,
        lr_head: f32,
        wd: f32,
    ) -> Result<f32, &'static str> {
        if self.is_lang
            || patches_bf16.len() != self.b * self.t * self.patch_dim
            || labels.len() != self.b
        {
            return Err("invalid vision spatial step input length");
        }
        let mut loss = 0.0f32;
        #[cfg(target_os = "macos")]
        unsafe {
            ies_metal_train_step_spatial(
                self.handle,
                patches_bf16.as_ptr().cast(),
                labels.as_ptr(),
                step_idx,
                lr_trunk,
                lr_head,
                wd,
                &mut loss,
            );
        }
        Ok(loss)
    }

    pub fn train_step_spatial_vision_soft(
        &mut self,
        patches_bf16: &[u16],
        y_soft: &[f32],
        step_idx: u32,
        lr_trunk: f32,
        lr_head: f32,
        wd: f32,
    ) -> Result<f32, &'static str> {
        if self.is_lang
            || patches_bf16.len() != self.b * self.t * self.patch_dim
            || y_soft.len() != self.b * self.c
        {
            return Err("invalid vision spatial soft-target input length");
        }
        let mut loss = 0.0f32;
        #[cfg(target_os = "macos")]
        unsafe {
            ies_metal_train_step_spatial_soft(
                self.handle,
                patches_bf16.as_ptr().cast(),
                y_soft.as_ptr(),
                step_idx,
                lr_trunk,
                lr_head,
                wd,
                &mut loss,
            );
        }
        Ok(loss)
    }
}

#[cfg(target_os = "macos")]
impl Drop for MetalTransformerES {
    fn drop(&mut self) {
        unsafe {
            ies_metal_destroy(self.handle);
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    fn f32_to_bf16(f: f32) -> u16 {
        let mut bits = f.to_bits();
        let lsb = (bits >> 16) & 1;
        bits = bits.wrapping_add(0x7FFF + lsb);
        (bits >> 16) as u16
    }

    #[test]
    fn metal_engine_trains_and_reduces_loss() {
        let (b, t, d, l, nh, c) = (4, 16, 64, 2, 2, 16);
        let mut eng = MetalTransformerES::new(true, b, t, d, l, nh, c, 48).expect("metal init");
        let ones_d = vec![f32_to_bf16(1.0); d];
        let zeros_d = vec![0u16; d];
        let emb: Vec<u16> = (0..c * d)
            .map(|i| f32_to_bf16(((i % 13) as f32 - 6.0) * 0.01))
            .collect();
        let pos = vec![0u16; t * d];
        let hw = vec![0u16; c * d];
        let hb = vec![0u16; c];
        eng.set_global_weights(&emb, &pos, &ones_d, &zeros_d, &hw, &hb)
            .unwrap();
        let wdd: Vec<u16> = (0..d * d)
            .map(|i| f32_to_bf16(((i % 7) as f32 - 3.0) * 0.02))
            .collect();
        let w4d: Vec<u16> = (0..4 * d * d)
            .map(|i| f32_to_bf16(((i % 11) as f32 - 5.0) * 0.01))
            .collect();
        for s in 0..l {
            eng.set_block_weights(
                s, &ones_d, &zeros_d, &wdd, &wdd, &wdd, &wdd, &ones_d, &zeros_d, &w4d, &w4d,
            )
            .unwrap();
        }
        let x: Vec<i32> = (0..b * t).map(|i| (i % c) as i32).collect();
        let y: Vec<i32> = (0..b * t).map(|i| ((i + 1) % c) as i32).collect();
        let m1 = eng
            .train_step_lang(&x, &y, 1, 0.03, 0.01, 0.01, false, 0.02)
            .unwrap();
        let mut last = m1;
        for step in 2..=12 {
            last = eng
                .train_step_lang(&x, &y, step, 0.03, 0.01, 0.01, step % 4 == 0, 0.02)
                .unwrap();
        }
        assert!(last.loss.is_finite());
        assert!(
            last.loss < m1.loss - 0.5,
            "expected loss drop: start={} end={}",
            m1.loss,
            last.loss
        );
    }
}
