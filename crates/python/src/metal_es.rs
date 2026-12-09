use ies_metal::MetalTransformerES as CoreMetalES;
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyBytes, PyDict},
};

fn metal_err(msg: &'static str) -> PyErr {
    PyValueError::new_err(msg)
}

fn bytes_as_u16_slice(b: &[u8]) -> PyResult<Vec<u16>> {
    let (chunks, rem) = b.as_chunks::<2>();
    if !rem.is_empty() {
        return Err(PyValueError::new_err("bf16 byte length must be even"));
    }
    Ok(chunks.iter().map(|&c| u16::from_ne_bytes(c)).collect())
}

fn bytes_as_i32_slice(b: &[u8]) -> PyResult<Vec<i32>> {
    let (chunks, rem) = b.as_chunks::<4>();
    if !rem.is_empty() {
        return Err(PyValueError::new_err(
            "i32 byte length must be multiple of 4",
        ));
    }
    Ok(chunks.iter().map(|&c| i32::from_ne_bytes(c)).collect())
}

fn u16_vec_to_bytes<'py>(py: Python<'py>, data: &[u16]) -> Bound<'py, PyBytes> {
    let mut out = Vec::with_capacity(data.len() * 2);
    for &v in data {
        out.extend_from_slice(&v.to_ne_bytes());
    }
    PyBytes::new(py, &out)
}

#[pyclass(module = "ies_rust")]
pub struct MetalTransformerES(CoreMetalES);

#[pymethods]
impl MetalTransformerES {
    #[staticmethod]
    fn is_available() -> bool {
        CoreMetalES::is_available()
    }

    #[new]
    #[pyo3(signature=(is_lang, b, t, d, l, nh, c, patch_dim=48))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        is_lang: bool,
        b: usize,
        t: usize,
        d: usize,
        l: usize,
        nh: usize,
        c: usize,
        patch_dim: usize,
    ) -> PyResult<Self> {
        py.detach(|| CoreMetalES::new(is_lang, b, t, d, l, nh, c, patch_dim))
            .map(Self)
            .map_err(metal_err)
    }

    fn set_global_weights(
        &mut self,
        in_proj: &[u8],
        pos: &[u8],
        ln_f_w: &[u8],
        ln_f_b: &[u8],
        head_w: &[u8],
        head_b: &[u8],
    ) -> PyResult<()> {
        let in_p = bytes_as_u16_slice(in_proj)?;
        let pos_u = bytes_as_u16_slice(pos)?;
        let lfw = bytes_as_u16_slice(ln_f_w)?;
        let lfb = bytes_as_u16_slice(ln_f_b)?;
        let hw = bytes_as_u16_slice(head_w)?;
        let hb = bytes_as_u16_slice(head_b)?;
        self.0
            .set_global_weights(&in_p, &pos_u, &lfw, &lfb, &hw, &hb)
            .map_err(metal_err)
    }

    #[allow(clippy::type_complexity)]
    fn get_global_weights<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
    )> {
        let in_len = if self.0.is_lang {
            self.0.c * self.0.d
        } else {
            self.0.d * self.0.patch_dim
        };
        let mut in_p = vec![0u16; in_len];
        let mut pos_u = vec![0u16; self.0.t * self.0.d];
        let mut lfw = vec![0u16; self.0.d];
        let mut lfb = vec![0u16; self.0.d];
        let mut hw = vec![0u16; self.0.c * self.0.d];
        let mut hb = vec![0u16; self.0.c];
        self.0
            .get_global_weights(&mut in_p, &mut pos_u, &mut lfw, &mut lfb, &mut hw, &mut hb)
            .map_err(metal_err)?;
        Ok((
            u16_vec_to_bytes(py, &in_p),
            u16_vec_to_bytes(py, &pos_u),
            u16_vec_to_bytes(py, &lfw),
            u16_vec_to_bytes(py, &lfb),
            u16_vec_to_bytes(py, &hw),
            u16_vec_to_bytes(py, &hb),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn set_block_weights(
        &mut self,
        s: usize,
        ln1_w: &[u8],
        ln1_b: &[u8],
        wq: &[u8],
        wk: &[u8],
        wv: &[u8],
        wo: &[u8],
        ln2_w: &[u8],
        ln2_b: &[u8],
        wfc1: &[u8],
        wfc2: &[u8],
    ) -> PyResult<()> {
        let ln1w = bytes_as_u16_slice(ln1_w)?;
        let ln1b = bytes_as_u16_slice(ln1_b)?;
        let q = bytes_as_u16_slice(wq)?;
        let k = bytes_as_u16_slice(wk)?;
        let v = bytes_as_u16_slice(wv)?;
        let o = bytes_as_u16_slice(wo)?;
        let ln2w = bytes_as_u16_slice(ln2_w)?;
        let ln2b = bytes_as_u16_slice(ln2_b)?;
        let fc1 = bytes_as_u16_slice(wfc1)?;
        let fc2 = bytes_as_u16_slice(wfc2)?;
        self.0
            .set_block_weights(s, &ln1w, &ln1b, &q, &k, &v, &o, &ln2w, &ln2b, &fc1, &fc2)
            .map_err(metal_err)
    }

    #[allow(clippy::type_complexity)]
    fn get_block_weights<'py>(
        &self,
        py: Python<'py>,
        s: usize,
    ) -> PyResult<(
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
    )> {
        let dd = self.0.d * self.0.d;
        let mut q = vec![0u16; dd];
        let mut k = vec![0u16; dd];
        let mut v = vec![0u16; dd];
        let mut o = vec![0u16; dd];
        let mut fc1 = vec![0u16; 4 * dd];
        let mut fc2 = vec![0u16; 4 * dd];
        self.0
            .get_block_weights(s, &mut q, &mut k, &mut v, &mut o, &mut fc1, &mut fc2)
            .map_err(metal_err)?;
        Ok((
            u16_vec_to_bytes(py, &q),
            u16_vec_to_bytes(py, &k),
            u16_vec_to_bytes(py, &v),
            u16_vec_to_bytes(py, &o),
            u16_vec_to_bytes(py, &fc1),
            u16_vec_to_bytes(py, &fc2),
        ))
    }

    fn forward_eval(&mut self, py: Python<'_>, x_bytes: &[u8]) -> PyResult<Vec<f32>> {
        if self.0.is_lang {
            let toks = bytes_as_i32_slice(x_bytes)?;
            py.detach(|| self.0.forward_eval_lang(&toks))
                .map_err(metal_err)
        } else {
            let patches = bytes_as_u16_slice(x_bytes)?;
            py.detach(|| self.0.forward_eval_vision(&patches))
                .map_err(metal_err)
        }
    }

    /// Run a full multi-step cosine-scheduled training loop completely inside Rust+Metal (GIL released!).
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(x_batches, y_batches, lr_trunk, lr_head, wd=0.01, tr_every=4, tr_tol=0.02, decay_cosine=true, step_offset=0))]
    fn train_epoch<'py>(
        &mut self,
        py: Python<'py>,
        x_batches: Vec<Vec<u8>>,
        y_batches: Vec<Vec<u8>>,
        lr_trunk: f32,
        lr_head: f32,
        wd: f32,
        tr_every: usize,
        tr_tol: f32,
        decay_cosine: bool,
        step_offset: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        if x_batches.len() != y_batches.len() || x_batches.is_empty() {
            return Err(PyValueError::new_err(
                "x_batches and y_batches must be non-empty and equal length",
            ));
        }
        let is_lang = self.0.is_lang;
        let ys: Vec<Vec<i32>> = y_batches
            .iter()
            .map(|b| bytes_as_i32_slice(b))
            .collect::<PyResult<_>>()?;
        let xs_lang: Vec<Vec<i32>> = if is_lang {
            x_batches
                .iter()
                .map(|b| bytes_as_i32_slice(b))
                .collect::<PyResult<_>>()?
        } else {
            Vec::new()
        };
        let xs_vis: Vec<Vec<u16>> = if !is_lang {
            x_batches
                .iter()
                .map(|b| bytes_as_u16_slice(b))
                .collect::<PyResult<_>>()?
        } else {
            Vec::new()
        };

        let n_steps = ys.len();
        let (total_fwds, tr_total, tr_accept, last_loss, alloc_b, drv_b) = py
            .detach(|| {
                let mut total_fwds = 0.0f64;
                let mut tr_total = 0usize;
                let mut tr_accept = 0usize;
                let mut last_loss = 0.0f32;
                let mut force_next_check = false;

                for step_0 in 0..n_steps {
                    let step = (step_offset + step_0 + 1) as u32;
                    let lr_cur = if decay_cosine {
                        let prog = (step_0 as f64) / ((n_steps.saturating_sub(1)).max(1) as f64);
                        let cos_f = 0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * prog).cos());
                        (lr_trunk as f64 * cos_f) as f32
                    } else {
                        lr_trunk
                    };
                    let do_tr = step > 1
                        && tr_every > 0
                        && (step <= 3
                            || (step as usize).is_multiple_of(tr_every)
                            || force_next_check);

                    let m = if is_lang {
                        self.0.train_step_lang(
                            &xs_lang[step_0],
                            &ys[step_0],
                            step,
                            lr_cur,
                            lr_head,
                            wd,
                            do_tr,
                            tr_tol,
                        )?
                    } else {
                        self.0.train_step_vision(
                            &xs_vis[step_0],
                            &ys[step_0],
                            step,
                            lr_cur,
                            lr_head,
                            wd,
                            do_tr,
                            tr_tol,
                        )?
                    };
                    total_fwds += m.forward_equivs as f64;
                    last_loss = m.loss;
                    if m.tr_accepted >= 0 {
                        tr_total += 1;
                        if m.tr_accepted == 1 {
                            tr_accept += 1;
                            force_next_check = false;
                        } else {
                            force_next_check = true;
                        }
                    }
                }
                let mem = self.0.memory_stats();
                Ok::<_, &'static str>((
                    total_fwds,
                    tr_total,
                    tr_accept,
                    last_loss,
                    mem.alloc_bytes,
                    mem.driver_bytes,
                ))
            })
            .map_err(metal_err)?;

        let d = PyDict::new(py);
        d.set_item("forward_equivs", total_fwds)?;
        d.set_item("backprop_steps", 0usize)?;
        d.set_item("tr_total", tr_total)?;
        d.set_item("tr_accept", tr_accept)?;
        d.set_item(
            "tr_accept_rate",
            if tr_total > 0 {
                (tr_accept as f64) / (tr_total as f64)
            } else {
                1.0
            },
        )?;
        d.set_item("last_loss", last_loss)?;
        d.set_item("alloc_bytes", alloc_b)?;
        d.set_item("driver_bytes", drv_b)?;
        Ok(d)
    }

    fn memory_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let m = self.0.memory_stats();
        let d = PyDict::new(py);
        d.set_item("alloc_bytes", m.alloc_bytes)?;
        d.set_item("driver_bytes", m.driver_bytes)?;
        Ok(d)
    }

    #[pyo3(signature=(x_bytes, save_cache=true))]
    fn forward_features<'py>(
        &mut self,
        py: Python<'py>,
        x_bytes: &[u8],
        save_cache: bool,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let patches = bytes_as_u16_slice(x_bytes)?;
        let out = py
            .detach(|| self.0.forward_features_vision(&patches, save_cache))
            .map_err(metal_err)?;
        Ok(u16_vec_to_bytes(py, &out))
    }

    #[pyo3(signature=(dh_bytes, lr_trunk, wd=0.01))]
    fn local_update_with_dh(
        &mut self,
        py: Python<'_>,
        dh_bytes: &[u8],
        lr_trunk: f32,
        wd: f32,
    ) -> PyResult<()> {
        let dh = bytes_as_u16_slice(dh_bytes)?;
        py.detach(|| self.0.local_update_with_dh(&dh, lr_trunk, wd))
            .map_err(metal_err)
    }

    #[pyo3(signature=(boost_mode=false, seed=9001))]
    fn enable_spatial_local(&mut self, boost_mode: bool, seed: u64) -> PyResult<()> {
        self.0
            .enable_spatial_local(boost_mode, seed)
            .map_err(metal_err)
    }

    fn forward_eval_ds(&self, py: Python<'_>, x_bytes: &[u8]) -> PyResult<Vec<f32>> {
        let patches = bytes_as_u16_slice(x_bytes)?;
        py.detach(|| self.0.forward_eval_ds_vision(&patches))
            .map_err(metal_err)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(x_batches, y_batches, lr_trunk, lr_head, wd=0.05, step_offset=0))]
    fn train_epoch_spatial<'py>(
        &mut self,
        py: Python<'py>,
        x_batches: Vec<Vec<u8>>,
        y_batches: Vec<Vec<u8>>,
        lr_trunk: f32,
        lr_head: f32,
        wd: f32,
        step_offset: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        if x_batches.len() != y_batches.len() || x_batches.is_empty() {
            return Err(PyValueError::new_err(
                "x_batches and y_batches must be non-empty and equal length",
            ));
        }
        let ys: Vec<Vec<i32>> = y_batches
            .iter()
            .map(|b| bytes_as_i32_slice(b))
            .collect::<PyResult<_>>()?;
        let xs: Vec<Vec<u16>> = x_batches
            .iter()
            .map(|b| bytes_as_u16_slice(b))
            .collect::<PyResult<_>>()?;
        let n_steps = ys.len();
        let (last_loss, alloc_b, drv_b) = py
            .detach(|| {
                let mut last_loss = 0.0f32;
                for step_0 in 0..n_steps {
                    let step = (step_offset + step_0 + 1) as u32;
                    last_loss = self.0.train_step_spatial_vision(
                        &xs[step_0],
                        &ys[step_0],
                        step,
                        lr_trunk,
                        lr_head,
                        wd,
                    )?;
                }
                let mem = self.0.memory_stats();
                Ok::<_, &'static str>((last_loss, mem.alloc_bytes, mem.driver_bytes))
            })
            .map_err(metal_err)?;
        let d = PyDict::new(py);
        d.set_item("backprop_steps", 0usize)?;
        d.set_item("last_loss", last_loss)?;
        d.set_item("alloc_bytes", alloc_b)?;
        d.set_item("driver_bytes", drv_b)?;
        Ok(d)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(x_batches, y_soft_batches, lr_trunk, lr_head, wd=0.05, step_offset=0))]
    fn train_epoch_spatial_soft<'py>(
        &mut self,
        py: Python<'py>,
        x_batches: Vec<Vec<u8>>,
        y_soft_batches: Vec<Vec<u8>>,
        lr_trunk: f32,
        lr_head: f32,
        wd: f32,
        step_offset: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        if x_batches.len() != y_soft_batches.len() || x_batches.is_empty() {
            return Err(PyValueError::new_err(
                "x_batches and y_soft_batches must be non-empty and equal length",
            ));
        }
        let ys: Vec<Vec<f32>> = y_soft_batches
            .iter()
            .map(|b| {
                let (chunks, rem) = b.as_chunks::<4>();
                if !rem.is_empty() {
                    return Err(PyValueError::new_err(
                        "byte buffer length must be a multiple of 4",
                    ));
                }
                Ok(chunks.iter().map(|c| f32::from_ne_bytes(*c)).collect())
            })
            .collect::<PyResult<_>>()?;
        let xs: Vec<Vec<u16>> = x_batches
            .iter()
            .map(|b| bytes_as_u16_slice(b))
            .collect::<PyResult<_>>()?;
        let n_steps = ys.len();
        let (last_loss, alloc_b, drv_b) = py
            .detach(|| {
                let mut last_loss = 0.0f32;
                for step_0 in 0..n_steps {
                    let step = (step_offset + step_0 + 1) as u32;
                    last_loss = self.0.train_step_spatial_vision_soft(
                        &xs[step_0],
                        &ys[step_0],
                        step,
                        lr_trunk,
                        lr_head,
                        wd,
                    )?;
                }
                let mem = self.0.memory_stats();
                Ok::<_, &'static str>((last_loss, mem.alloc_bytes, mem.driver_bytes))
            })
            .map_err(metal_err)?;
        let d = PyDict::new(py);
        d.set_item("backprop_steps", 0usize)?;
        d.set_item("last_loss", last_loss)?;
        d.set_item("alloc_bytes", alloc_b)?;
        d.set_item("driver_bytes", drv_b)?;
        Ok(d)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<MetalTransformerES>()?;
    Ok(())
}
