mod backprop;
mod behavior;
mod es_push;
use ies_core::{mqar, search, ternary, vision};
mod metal_es;
mod nn;
mod numeric;
mod scaling;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};

fn error(message: &'static str) -> PyErr {
    PyValueError::new_err(message)
}
#[pyfunction]
fn pack<'py>(py: Python<'py>, weights: Vec<i8>) -> PyResult<Bound<'py, PyBytes>> {
    Ok(PyBytes::new(py, &ternary::pack(&weights).map_err(error)?))
}
#[pyfunction]
fn unpack(data: &[u8], length: usize) -> PyResult<Vec<i8>> {
    ternary::unpack(data, length).map_err(error)
}
#[pyclass(frozen, module = "ies_rust")]
struct Images(vision::Images);
#[pymethods]
impl Images {
    #[new]
    #[pyo3(signature=(pixels,labels,channels=1))]
    fn new(py: Python<'_>, pixels: &[u8], labels: &[u8], channels: usize) -> PyResult<Self> {
        py.detach(|| vision::Images::new(pixels, labels, channels))
            .map(Self)
            .map_err(error)
    }
    fn __len__(&self) -> usize {
        self.0.len()
    }
}
#[pyclass(module = "ies_rust")]
struct Cnn(vision::Cnn);
#[pymethods]
impl Cnn {
    #[new]
    #[pyo3(signature=(seed,depth=1,channels=1))]
    fn new(seed: u64, depth: usize, channels: usize) -> PyResult<Self> {
        vision::Cnn::new(seed, depth, channels)
            .map(Self)
            .map_err(error)
    }
    #[getter]
    fn n_weights(&self) -> usize {
        self.0.n_weights()
    }
    #[pyo3(signature=(data,arm="refit",batch=1000))]
    fn epoch(
        &mut self,
        py: Python<'_>,
        data: &Images,
        arm: &str,
        batch: usize,
    ) -> PyResult<[usize; 4]> {
        py.detach(|| self.0.epoch(&data.0, arm, batch))
            .map_err(error)
    }
    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        data: &Images,
    ) -> PyResult<(usize, i64, Bound<'py, PyBytes>)> {
        let (hits, sse, p) = py.detach(|| self.0.evaluate(&data.0)).map_err(error)?;
        Ok((hits, sse, PyBytes::new(py, &p)))
    }
    #[pyo3(signature=(train,test,penalty=100.0))]
    fn ridge<'py>(
        &self,
        py: Python<'py>,
        train: &Images,
        test: &Images,
        penalty: f64,
    ) -> PyResult<(usize, Bound<'py, PyBytes>)> {
        let (hits, p) = py
            .detach(|| self.0.ridge(&train.0, &test.0, penalty))
            .map_err(error)?;
        Ok((hits, PyBytes::new(py, &p)))
    }
    #[pyo3(signature=(train,sweeps=16))]
    fn polish(&mut self, py: Python<'_>, train: &Images, sweeps: usize) -> PyResult<usize> {
        py.detach(|| self.0.polish(&train.0, sweeps)).map_err(error)
    }
    fn checkpoint<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.0.checkpoint())
    }
    fn restore(&mut self, weights: &[u8]) -> PyResult<()> {
        self.0.restore(weights).map_err(error)
    }
}
#[pyclass(module = "ies_rust")]
struct Search(search::Search);
#[pymethods]
impl Search {
    #[new]
    #[pyo3(signature=(weights,seed=0))]
    fn new(weights: Vec<i8>, seed: u64) -> PyResult<Self> {
        search::Search::new(weights, seed).map(Self).map_err(error)
    }
    #[getter]
    fn weights(&self) -> Vec<i8> {
        self.0.weights().to_vec()
    }
    #[pyo3(signature=(edits=1))]
    fn ask(&mut self, edits: usize) -> PyResult<[Vec<i8>; 3]> {
        self.0.ask(edits).map_err(error)
    }
    fn tell(&mut self, losses: [f64; 3]) -> PyResult<usize> {
        self.0.tell(losses).map_err(error)
    }
    fn cancel(&mut self) {
        self.0.cancel()
    }
}
#[pyclass(module = "ies_rust")]
struct Mqar(mqar::Mqar);
type Predictions<'py> = (usize, i64, Bound<'py, PyBytes>, Bound<'py, PyBytes>);
#[pymethods]
impl Mqar {
    #[new]
    fn new(model: &str, seed: u64) -> PyResult<Self> {
        mqar::Mqar::new(model, seed).map(Self).map_err(error)
    }
    #[getter]
    fn n_weights(&self) -> usize {
        self.0.n_weights()
    }
    #[pyo3(signature=(arm="refit",steps=256))]
    fn train_phase(&mut self, py: Python<'_>, arm: &str, steps: usize) -> PyResult<[usize; 3]> {
        py.detach(|| self.0.train_phase(arm, steps)).map_err(error)
    }
    #[pyo3(signature=(seed,n=512,length=32,pairs=4,rotate=false))]
    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        seed: u64,
        n: usize,
        length: usize,
        pairs: usize,
        rotate: bool,
    ) -> PyResult<Predictions<'py>> {
        let v = py
            .detach(|| self.0.evaluate(seed, n, length, pairs, rotate))
            .map_err(error)?;
        Ok((
            v.hits,
            v.sse,
            PyBytes::new(py, &v.labels),
            PyBytes::new(py, &v.predictions),
        ))
    }
    fn checkpoint<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.0.checkpoint())
    }
    fn restore(&mut self, weights: &[u8]) -> PyResult<()> {
        self.0.restore(weights).map_err(error)
    }
}
#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    numeric::register(m)?;
    backprop::register(m)?;
    behavior::register(m)?;
    es_push::register(m)?;
    nn::register(m)?;
    scaling::register(m)?;
    metal_es::register(m)?;
    m.add_class::<Images>()?;
    m.add_class::<Search>()?;
    m.add_class::<Mqar>()?;
    m.add_class::<Cnn>()?;
    m.add_function(wrap_pyfunction!(pack, m)?)?;
    m.add_function(wrap_pyfunction!(unpack, m)?)?;
    Ok(())
}
