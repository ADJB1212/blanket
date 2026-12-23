use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyFloat, PyList, PyString, PyTuple};

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Path>()
}

fn coordinate(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    if let Ok(value) = value.cast::<PyFloat>() {
        return Ok(value.value());
    }
    if value.is_instance_of::<PyString>() || value.is_instance_of::<PyBytes>() || value.is_instance_of::<PyByteArray>() {
        return Err(PyValueError::new_err("coordinate list must contain numbers"));
    }
    value.extract()
}

#[pyclass(name = "_Path")]
#[derive(Debug, Default)]
pub struct Path {
    points: Vec<(f64, f64)>,
    objects: Option<Py<PyList>>,
}

impl From<Vec<(f64, f64)>> for Path {
    fn from(mut points: Vec<(f64, f64)>) -> Self {
        points.shrink_to_fit();
        Self { points, objects: None }
    }
}

impl Path {
    fn position(&self, index: isize) -> PyResult<usize> {
        let index = if index < 0 { self.points.len().cast_signed() + index } else { index };
        if index < 0 || index as usize >= self.points.len() {
            return Err(PyIndexError::new_err("path index out of range"));
        }
        Ok(index as usize)
    }

    fn set(&mut self, py: Python<'_>, index: usize, point: (f64, f64)) -> PyResult<()> {
        self.points[index] = point;
        if let Some(objects) = &self.objects {
            objects.bind(py).set_item(index, point)?;
        }
        Ok(())
    }
}

pub(crate) fn parse_points(xy: &Bound<'_, PyAny>) -> PyResult<Vec<(f64, f64)>> {
    let length = match xy.len() {
        Ok(length) => length,
        Err(error) if error.is_instance_of::<PyTypeError>(xy.py()) => 0,
        Err(error) => return Err(error),
    };
    let flat = length > 0
        && (xy.is_exact_instance_of::<PyList>() || xy.is_exact_instance_of::<PyTuple>())
        && xy.get_item(0).is_ok_and(|first| !first.is_instance_of::<PyTuple>() && !first.is_instance_of::<PyList>());
    let mut points = blanket_core::buffers::reserved(if flat { length.div_ceil(2) } else { length })?;
    let mut pending = None;
    for value in xy.try_iter()? {
        let value = value?;
        if pending.is_none()
            && let Ok(pair) = value.cast_exact::<PyTuple>()
        {
            if pair.len() != 2 {
                return Err(PyValueError::new_err("coordinate list must contain exactly 2 coordinates"));
            }
            points.push((coordinate(&pair.get_item(0)?)?, coordinate(&pair.get_item(1)?)?));
        } else if value.is_instance_of::<PyTuple>() || value.is_instance_of::<PyList>() {
            if value.len()? != 2 {
                return Err(PyValueError::new_err("coordinate list must contain exactly 2 coordinates"));
            }
            for item in [value.get_item(0)?, value.get_item(1)?] {
                let number = coordinate(&item)?;
                if let Some(x) = pending.take() {
                    points.push((x, number));
                } else {
                    pending = Some(number);
                }
            }
        } else {
            let number = coordinate(&value)?;
            if let Some(x) = pending.take() {
                points.push((x, number));
            } else {
                pending = Some(number);
            }
        }
    }
    if pending.is_some() {
        return Err(PyValueError::new_err("wrong number of coordinates"));
    }
    Ok(points)
}

#[pymethods]
impl Path {
    #[new]
    fn new(xy: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self { points: parse_points(xy)?, objects: None })
    }

    #[staticmethod]
    fn zeros(count: usize) -> PyResult<Self> {
        let mut points = Vec::new();
        points.try_reserve_exact(count).map_err(|_| pyo3::exceptions::PyMemoryError::new_err("cannot allocate path"))?;
        points.resize(count, (0.0, 0.0));
        Ok(Self { points, objects: None })
    }

    #[staticmethod]
    fn from_buffer(data: &[u8]) -> Self {
        let points = data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|pair| (f64::from(f32::from_ne_bytes(pair[..4].try_into().unwrap())), f64::from(f32::from_ne_bytes(pair[4..].try_into().unwrap()))))
            .collect();
        Self { points, objects: None }
    }

    fn copy(&self, py: Python<'_>) -> PyResult<Self> {
        let source = &self.points;
        let points = if source.len() >= blanket_core::parallel::CHUNK_PIXELS {
            py.detach(|| blanket_core::buffers::copy(source))?
        } else {
            blanket_core::buffers::copy(source)?
        };
        Ok(Self { points, objects: None })
    }

    fn slice(&self, py: Python<'_>, start: usize, stop: usize) -> PyResult<Self> {
        let points = self.points.get(start..stop).ok_or_else(|| PyIndexError::new_err("invalid path slice"))?;
        Ok(Self {
            points: blanket_core::buffers::copy(points)?,
            objects: self.objects.as_ref().map(|objects| objects.bind(py).get_slice(start, stop).unbind()),
        })
    }

    fn __len__(&self) -> usize {
        self.points.len()
    }

    fn __getitem__<'py>(&self, py: Python<'py>, index: isize) -> PyResult<Bound<'py, PyAny>> {
        let index = self.position(index)?;
        if let Some(objects) = &self.objects {
            return objects.bind(py).get_item(index);
        }
        Ok(self.points[index].into_pyobject(py)?.into_any())
    }

    fn __setitem__(&mut self, py: Python<'_>, index: isize, point: (f64, f64)) -> PyResult<()> {
        let index = self.position(index)?;
        self.set(py, index, point)
    }

    fn compact(&mut self, py: Python<'_>, distance: f64) -> PyResult<usize> {
        let length = self.points.len();
        let Some(mut previous) = self.points.first().copied() else {
            return Ok(0);
        };
        let mut kept = 1;
        for index in 1..length {
            let point = self.points[index];
            if (point.0 - previous.0).abs() + (point.1 - previous.1).abs() >= distance {
                if index != kept {
                    self.points[kept] = point;
                    if let Some(objects) = &self.objects {
                        let objects = objects.bind(py);
                        objects.set_item(kept, objects.get_item(index)?)?;
                    }
                }
                previous = point;
                kept += 1;
            }
        }
        if kept == length {
            return Ok(0);
        }
        self.points.truncate(kept);
        if let Some(objects) = &self.objects {
            objects.bind(py).del_slice(kept, length)?;
        }
        Ok(length - kept)
    }

    fn getbbox(&self) -> (f64, f64, f64, f64) {
        let Some(&(mut left, mut top)) = self.points.first() else {
            return (0.0, 0.0, 0.0, 0.0);
        };
        let (mut right, mut bottom) = (left, top);
        for &(x, y) in self.points.iter().skip(1) {
            if x < left {
                left = x;
            }
            if x > right {
                right = x;
            }
            if y < top {
                top = y;
            }
            if y > bottom {
                bottom = y;
            }
        }
        (left, top, right, bottom)
    }

    fn map(slf: Py<Self>, py: Python<'_>, function: &Bound<'_, PyAny>) -> PyResult<()> {
        let length = slf.try_borrow(py)?.points.len();
        let compacted = || PyValueError::new_err("Path compacted during mapping");
        for index in 0..length {
            let point = *slf.try_borrow(py)?.points.get(index).ok_or_else(compacted)?;
            let result = function.call1(point)?;
            let pair = result.cast::<PyTuple>().map_err(|_| PyTypeError::new_err("coordinate must be a tuple"))?;
            if pair.len() != 2 {
                return Err(PyValueError::new_err("coordinate list must contain exactly 2 coordinates"));
            }
            let point = (coordinate(&pair.get_item(0)?)?, coordinate(&pair.get_item(1)?)?);
            let mut path = slf.try_borrow_mut(py)?;
            if path.points.len() != length {
                return Err(compacted());
            }
            path.set(py, index, point)?;
        }
        Ok(())
    }

    fn tolist<'py>(&mut self, py: Python<'py>, flat: bool) -> PyResult<Bound<'py, PyList>> {
        if flat {
            return PyList::new(py, self.points.iter().flat_map(|&point| <[f64; 2]>::from(point)));
        }
        if self.objects.is_none() {
            self.objects = Some(PyList::new(py, &self.points)?.unbind());
        }
        Ok(self.objects.as_ref().unwrap().bind(py).get_slice(0, self.points.len()))
    }

    fn transform(&mut self, py: Python<'_>, matrix: [f64; 6], wrap: f64) -> PyResult<()> {
        use blanket_core::parallel::{CHUNK_PIXELS, chunks_mut_above};

        let [a, b, c, d, e, f] = matrix;
        self.objects = None;
        let affine = |(x, y)| (a * x + b * y + c, d * x + e * y + f);
        if wrap == 0.0 {
            let points = &mut self.points;
            let apply = |points: &mut [(f64, f64)]| {
                for point in points {
                    *point = affine(*point);
                }
            };
            if points.len() < CHUNK_PIXELS {
                apply(points);
            } else {
                py.detach(|| chunks_mut_above(points, CHUNK_PIXELS, 4 << 20, |_, chunk| apply(chunk)));
            }
            return Ok(());
        }
        // A domain error must leave the failing vertex and all later vertices untouched.
        for point in &mut self.points {
            let (tx, ty) = affine(*point);
            if tx.is_infinite() && !wrap.is_nan() {
                return Err(PyValueError::new_err("math domain error"));
            }
            *point = (tx % wrap, ty);
        }
        Ok(())
    }
}
