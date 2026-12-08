//! Copy-only f64 boundary for forward-only ES optimizers (`bb_es`, `lhl_es`, `frozen_lh`).
use super::error;
use pyo3::{prelude::*, types::PyBytes};

fn parse_f64s(bytes: &[u8]) -> ies_core::Result<Vec<f64>> {
    if !bytes.len().is_multiple_of(8) {
        return Err("malformed f64 buffer");
    }
    Ok(bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| f64::from_ne_bytes(*chunk))
        .collect())
}

fn to_pybytes<'py>(py: Python<'py>, data: &[f64]) -> PyResult<Bound<'py, PyBytes>> {
    PyBytes::new_with(py, data.len() * 8, |dst| {
        for (bytes, x) in dst.as_chunks_mut::<8>().0.iter_mut().zip(data) {
            bytes.copy_from_slice(&x.to_ne_bytes());
        }
        Ok(())
    })
}

#[pyfunction]
#[pyo3(signature=(arch, marked, mode, weights, x, labels, batch_size, budget_fwds, head_lr, trunk_radius, seed))]
#[allow(clippy::too_many_arguments)]
fn es_push_train<'py>(
    py: Python<'py>,
    arch: &str,
    marked: bool,
    mode: &str,
    weights: Bound<'py, PyBytes>,
    x: Bound<'py, PyBytes>,
    labels: Vec<usize>,
    batch_size: usize,
    budget_fwds: usize,
    head_lr: f64,
    trunk_radius: f64,
    seed: u64,
) -> PyResult<(Bound<'py, PyBytes>, usize, usize)> {
    let wb = weights.as_bytes();
    let xb = x.as_bytes();
    let (final_w, fwds, updates) = py
        .detach(|| {
            let w = parse_f64s(wb)?;
            let xv = parse_f64s(xb)?;
            ies_core::es_push::train(
                arch,
                marked,
                mode,
                &w,
                &xv,
                &labels,
                batch_size,
                budget_fwds,
                head_lr,
                trunk_radius,
                seed,
            )
        })
        .map_err(error)?;
    Ok((to_pybytes(py, &final_w)?, fwds, updates))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(es_push_train, m)?)
}
