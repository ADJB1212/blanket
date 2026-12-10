pub(super) mod dicom;

use blanket_codec_extended::legacy::fits;
use blanket_core::{Image, UnidentifiedImageError};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;

type FitsHdu = (usize, Vec<usize>, i32, Option<String>, Option<i64>);

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_fits_hdus, module)?)?;
    module.add_function(wrap_pyfunction!(_open_fits, module)?)?;
    module.add_function(wrap_pyfunction!(_open_dicom, module)?)
}

fn check_fits(data: &[u8]) -> PyResult<()> {
    if data.starts_with(b"SIMPLE  =") { Ok(()) } else { Err(UnidentifiedImageError::new_err("expected a FITS file")) }
}

#[pyfunction]
fn _fits_hdus(py: Python<'_>, data: &[u8]) -> PyResult<Vec<FitsHdu>> {
    check_fits(data)?;
    let hdus = py.detach(|| fits::image_hdus(data)).map_err(|error| error.kind().into_pyerr(error.to_string(), Some("FITS"), "inspect"))?;
    Ok(hdus.into_iter().map(|hdu| (hdu.index, hdu.axes, hdu.bitpix, hdu.extname, hdu.extver)).collect())
}

#[pyfunction]
fn _open_fits(py: Python<'_>, data: &[u8], hdu: usize, plane: usize, size_check: &Bound<'_, PyAny>) -> PyResult<Image> {
    check_fits(data)?;
    let plane = py
        .detach(|| fits::plane(data, hdu, plane))
        .map_err(|error| error.into_pyerr(Some("FITS")))?
        .ok_or_else(|| PyIndexError::new_err(format!("FITS HDU {hdu} has no image plane {plane}")))?;
    size_check.call1((plane.size,))?;
    py.detach(|| plane.decode()).map_err(|error| error.into_pyerr(Some("FITS")))
}

#[pyfunction(signature = (data, center, width, bit_depth, size_check))]
fn _open_dicom(
    py: Python<'_>, data: &[u8], center: Option<f64>, width: Option<f64>, bit_depth: u8, size_check: &Bound<'_, PyAny>,
) -> PyResult<Image> {
    let window = match (center, width) {
        (None, None) => None,
        (Some(center), Some(width)) if center.is_finite() && width.is_finite() && width >= 1. => Some((center, width)),
        _ => return Err(PyValueError::new_err("supply a finite center and width of at least 1 together")),
    };
    if !matches!(bit_depth, 8 | 16) {
        return Err(PyValueError::new_err("DICOM output bit depth must be 8 or 16"));
    }
    if !dicom::detect(data) {
        return Err(UnidentifiedImageError::new_err("expected a DICOM Part 10 file"));
    }
    let document = py.detach(|| dicom::prepare(data)).map_err(|error| error.into_pyerr(Some("DICOM")))?;
    size_check.call1((document.size,))?;
    py.detach(|| document.decode(window, bit_depth)).map_err(|error| error.into_pyerr(Some("DICOM")))
}
