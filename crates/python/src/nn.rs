//! Copy-only native-endian f64 boundary. No borrowed tensor pointers cross
//! the GIL release, and no unsafe Torch ABI or libtorch linkage is required.
use super::error;
use pyo3::{prelude::*, types::PyBytes};

#[pyfunction]
fn nn_run<'py>(
    py: Python<'py>,
    op: &str,
    dims: Vec<usize>,
    buffers: Vec<Bound<'py, PyBytes>>,
    options: Vec<f64>,
) -> PyResult<Vec<Bound<'py, PyBytes>>> {
    let buffers: Vec<&[u8]> = buffers.iter().map(|b| b.as_bytes()).collect();
    let result = py
        .detach(|| {
            let args = buffers
                .iter()
                .map(|bytes| {
                    if bytes.len() % 8 != 0 {
                        return Err("malformed f64 buffer");
                    }
                    Ok(bytes
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|chunk| f64::from_ne_bytes(*chunk))
                        .collect::<Vec<_>>())
                })
                .collect::<ies_core::Result<Vec<_>>>()?;
            ies_core::nn::run(op, &dims, &args, &options)
        })
        .map_err(error)?;
    result
        .iter()
        .map(|buf| {
            PyBytes::new_with(py, buf.len() * 8, |dst| {
                for (bytes, x) in dst.as_chunks_mut::<8>().0.iter_mut().zip(buf) {
                    bytes.copy_from_slice(&x.to_ne_bytes())
                }
                Ok(())
            })
        })
        .collect()
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(nn_run, m)?)
}
