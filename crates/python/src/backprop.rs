//! Copy-only f64 boundary for reverse-mode gradients and decoupled AdamW.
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
fn backprop_forward<'py>(
    py: Python<'py>,
    arch: &str,
    marked: bool,
    weights: Bound<'py, PyBytes>,
    x: Bound<'py, PyBytes>,
) -> PyResult<Bound<'py, PyBytes>> {
    let wb = weights.as_bytes();
    let xb = x.as_bytes();
    let out = py
        .detach(|| {
            let w = parse_f64s(wb)?;
            let xv = parse_f64s(xb)?;
            ies_core::backprop::forward(arch, marked, &w, &xv)
        })
        .map_err(error)?;
    to_pybytes(py, &out)
}

#[pyfunction]
fn backprop_grad<'py>(
    py: Python<'py>,
    arch: &str,
    marked: bool,
    weights: Bound<'py, PyBytes>,
    x: Bound<'py, PyBytes>,
    labels: Vec<usize>,
) -> PyResult<(f64, Bound<'py, PyBytes>)> {
    let wb = weights.as_bytes();
    let xb = x.as_bytes();
    let (loss, dw) = py
        .detach(|| {
            let w = parse_f64s(wb)?;
            let xv = parse_f64s(xb)?;
            ies_core::backprop::grad(arch, marked, &w, &xv, &labels)
        })
        .map_err(error)?;
    Ok((loss, to_pybytes(py, &dw)?))
}

#[pyfunction]
#[pyo3(signature=(arch, marked, weights, x, labels, batch_size, passes, lr, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01))]
#[allow(clippy::too_many_arguments)]
fn backprop_adamw<'py>(
    py: Python<'py>,
    arch: &str,
    marked: bool,
    weights: Bound<'py, PyBytes>,
    x: Bound<'py, PyBytes>,
    labels: Vec<usize>,
    batch_size: usize,
    passes: usize,
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
) -> PyResult<(Bound<'py, PyBytes>, f64, usize)> {
    let wb = weights.as_bytes();
    let xb = x.as_bytes();
    let (final_w, last_loss, steps) = py
        .detach(|| {
            let w = parse_f64s(wb)?;
            let xv = parse_f64s(xb)?;
            ies_core::backprop::train_adamw(
                arch,
                marked,
                &w,
                &xv,
                &labels,
                batch_size,
                passes,
                lr,
                beta1,
                beta2,
                eps,
                weight_decay,
            )
        })
        .map_err(error)?;
    Ok((to_pybytes(py, &final_w)?, last_loss, steps))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(backprop_forward, m)?)?;
    m.add_function(wrap_pyfunction!(backprop_grad, m)?)?;
    m.add_function(wrap_pyfunction!(backprop_adamw, m)?)
}
