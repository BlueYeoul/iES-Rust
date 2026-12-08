use super::error;
use ies_core::vision::precision;
use pyo3::{prelude::*, types::PyBytes};

#[pyclass(frozen, module = "ies_rust")]
struct GrayImages(precision::GrayImages);
#[pymethods]
impl GrayImages {
    #[new]
    #[pyo3(signature=(pixels,labels,binary=false))]
    fn new(py: Python<'_>, pixels: &[u8], labels: &[u8], binary: bool) -> PyResult<Self> {
        py.detach(|| precision::GrayImages::new(pixels, labels, binary))
            .map(Self)
            .map_err(error)
    }
    fn __len__(&self) -> usize {
        self.0.len()
    }
}

#[pyclass(module = "ies_rust")]
struct NumericCnn(precision::NumericCnn);
#[pymethods]
impl NumericCnn {
    #[new]
    #[pyo3(signature=(seed,filters="real",head="real"))]
    fn new(seed: u64, filters: &str, head: &str) -> PyResult<Self> {
        precision::NumericCnn::new(seed, filters, head)
            .map(Self)
            .map_err(error)
    }
    #[pyo3(signature=(data,arm="refit",batch=1000,penalty=0.0))]
    fn epoch(
        &mut self,
        py: Python<'_>,
        data: &GrayImages,
        arm: &str,
        batch: usize,
        penalty: f64,
    ) -> PyResult<[usize; 2]> {
        py.detach(|| self.0.epoch(&data.0, arm, batch, penalty))
            .map_err(error)
    }
    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        data: &GrayImages,
    ) -> (usize, f64, Bound<'py, PyBytes>) {
        let (hits, sse, p) = py.detach(|| self.0.evaluate(&data.0));
        (hits, sse, PyBytes::new(py, &p))
    }
    #[pyo3(signature=(train,test,penalty=100.0))]
    fn ridge<'py>(
        &self,
        py: Python<'py>,
        train: &GrayImages,
        test: &GrayImages,
        penalty: f64,
    ) -> PyResult<(usize, Bound<'py, PyBytes>)> {
        let (hits, p) = py
            .detach(|| self.0.ridge(&train.0, &test.0, penalty))
            .map_err(error)?;
        Ok((hits, PyBytes::new(py, &p)))
    }
    fn checkpoint(&self) -> Vec<f64> {
        self.0.weights().to_vec()
    }
    fn restore(&mut self, weights: Vec<f64>) -> PyResult<()> {
        self.0.restore(&weights).map_err(error)
    }
}
#[pyclass(module = "ies_rust")]
struct RealSearch(ies_core::search::RealSearch);
#[pymethods]
impl RealSearch {
    #[new]
    #[pyo3(signature=(weights,seed=0))]
    fn new(weights: Vec<f64>, seed: u64) -> PyResult<Self> {
        ies_core::search::RealSearch::new(weights, seed)
            .map(Self)
            .map_err(error)
    }
    #[getter]
    fn weights(&self) -> Vec<f64> {
        self.0.weights().to_vec()
    }
    #[pyo3(signature=(radius,edits=1))]
    fn ask(&mut self, radius: f64, edits: usize) -> PyResult<[Vec<f64>; 3]> {
        self.0.ask(radius, edits).map_err(error)
    }
    fn tell(&mut self, losses: [f64; 3]) -> PyResult<usize> {
        self.0.tell(losses).map_err(error)
    }
    fn cancel(&mut self) {
        self.0.cancel()
    }
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RealSearch>()?;
    m.add_class::<GrayImages>()?;
    m.add_class::<NumericCnn>()
}
