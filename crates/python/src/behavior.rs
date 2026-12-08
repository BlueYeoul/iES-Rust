//! Native-endian f64 byte buffers, matching the nn bridge.
use super::error;
use ies_core::behavior::{self, Batch, Rule};
use pyo3::{prelude::*, types::PyBytes};

fn read(x: &[u8]) -> PyResult<Vec<f64>> {
    let (values, tail) = x.as_chunks::<8>();
    if !tail.is_empty() {
        return Err(error("malformed f64 vector"));
    }
    Ok(values.iter().map(|b| f64::from_ne_bytes(*b)).collect())
}
fn write<'py>(py: Python<'py>, x: &[f64]) -> PyResult<Bound<'py, PyBytes>> {
    PyBytes::new_with(py, std::mem::size_of_val(x), |buf| {
        for (dest, &src) in buf.as_chunks_mut::<8>().0.iter_mut().zip(x) {
            *dest = src.to_ne_bytes()
        }
        Ok(())
    })
}
type Bytes<'py> = Bound<'py, PyBytes>;
type Merge<'py> = (Bytes<'py>, usize, f64, f64, usize);

#[pyfunction]
fn behavior_grid<'py>(
    py: Python<'py>,
    weights: &[u8],
    sizes: Vec<usize>,
    levels: usize,
) -> PyResult<(Bytes<'py>, Bytes<'py>)> {
    let (w, s) = behavior::grid(&read(weights)?, &sizes, levels).map_err(error)?;
    Ok((write(py, &w)?, write(py, &s)?))
}

#[pyfunction]
fn behavior_best(losses: Vec<f64>) -> PyResult<usize> {
    behavior::best(&losses).map_err(error)
}

#[pyclass(frozen, module = "ies_rust._native")]
struct MutationBatch(Batch);

#[pymethods]
impl MutationBatch {
    #[new]
    fn new(
        parent: &[u8],
        scales: &[u8],
        levels: usize,
        blocks: usize,
        edits: usize,
        radius: f64,
        seed: u64,
    ) -> PyResult<Self> {
        Batch::new(
            &read(parent)?,
            &read(scales)?,
            levels,
            blocks,
            edits,
            radius,
            seed,
        )
        .map(Self)
        .map_err(error)
    }
    #[staticmethod]
    fn rays(
        parent: &[u8],
        scales: &[u8],
        levels: usize,
        blocks: usize,
        edits: usize,
        radius: f64,
        seed: u64,
    ) -> PyResult<Self> {
        Batch::rays(
            &read(parent)?,
            &read(scales)?,
            levels,
            blocks,
            edits,
            radius,
            seed,
        )
        .map(Self)
        .map_err(error)
    }
    fn probes<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bytes<'py>>> {
        self.0.probes().iter().map(|x| write(py, x)).collect()
    }
    fn merge<'py>(&self, py: Python<'py>, code: usize) -> PyResult<Bytes<'py>> {
        write(py, &self.0.merge(code).map_err(error)?)
    }
    fn select<'py>(
        &self,
        py: Python<'py>,
        losses: Vec<f64>,
        outputs: Vec<Bytes<'py>>,
        traces: Vec<Bytes<'py>>,
        rule: &str,
        classes: usize,
    ) -> PyResult<Vec<Merge<'py>>> {
        let rule = match rule {
            "additive" => Rule::Additive,
            "mse" => Rule::Mse,
            "ce" => Rule::CrossEntropy(classes),
            _ => return Err(error("unknown surrogate")),
        };
        let unpack = |xs: &[Bytes<'py>]| {
            xs.iter()
                .map(|x| read(x.as_bytes()))
                .collect::<PyResult<Vec<_>>>()
        };
        let x = unpack(&outputs)?;
        let h = unpack(&traces)?;
        let choices = py
            .detach(|| self.0.select(&losses, &x, &h, rule))
            .map_err(error)?;
        choices
            .iter()
            .map(|v| {
                Ok((
                    write(py, &self.0.merge(v.code).map_err(error)?)?,
                    v.code,
                    v.prediction,
                    v.drift_squared,
                    v.changed_blocks,
                ))
            })
            .collect()
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<MutationBatch>()?;
    m.add_function(wrap_pyfunction!(behavior_grid, m)?)?;
    m.add_function(wrap_pyfunction!(behavior_best, m)?)
}
