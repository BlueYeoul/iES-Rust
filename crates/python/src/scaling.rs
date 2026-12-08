//! Copy-only f64 boundary for ResMLP scaling forward and optimizers.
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
fn scaling_forward<'py>(
    py: Python<'py>,
    in_dim: usize,
    d: usize,
    depth: usize,
    classes: usize,
    weights: Bound<'py, PyBytes>,
    x: Bound<'py, PyBytes>,
) -> PyResult<Bound<'py, PyBytes>> {
    let wb = weights.as_bytes();
    let xb = x.as_bytes();
    let out = py
        .detach(|| {
            let w = parse_f64s(wb)?;
            let xv = parse_f64s(xb)?;
            ies_core::scaling::forward(in_dim, d, depth, classes, &w, &xv)
        })
        .map_err(error)?;
    to_pybytes(py, &out)
}

#[pyfunction]
#[pyo3(signature=(in_dim, d, depth, classes, mode, weights, x, labels, batch_size, budget_fwds, lr, rho=0.08, seed=0))]
#[allow(clippy::too_many_arguments)]
fn scaling_train<'py>(
    py: Python<'py>,
    in_dim: usize,
    d: usize,
    depth: usize,
    classes: usize,
    mode: &str,
    weights: Bound<'py, PyBytes>,
    x: Bound<'py, PyBytes>,
    labels: Vec<usize>,
    batch_size: usize,
    budget_fwds: usize,
    lr: f64,
    rho: f64,
    seed: u64,
) -> PyResult<(Bound<'py, PyBytes>, f64, usize)> {
    let wb = weights.as_bytes();
    let xb = x.as_bytes();
    let (final_w, fwds, updates) = py
        .detach(|| {
            let w = parse_f64s(wb)?;
            let xv = parse_f64s(xb)?;
            ies_core::scaling::train(
                in_dim,
                d,
                depth,
                classes,
                mode,
                &w,
                &xv,
                &labels,
                batch_size,
                budget_fwds,
                lr,
                rho,
                seed,
            )
        })
        .map_err(error)?;
    Ok((to_pybytes(py, &final_w)?, fwds, updates))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(scaling_forward, m)?)?;
    m.add_function(wrap_pyfunction!(scaling_train, m)?)
}
