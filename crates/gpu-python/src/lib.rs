#![deny(clippy::undocumented_unsafe_blocks)]

use blanket_gpu::{BlurKind, GpuError};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

fn gpu_exception(error: GpuError, create: impl FnOnce(String) -> PyErr) -> PyErr {
    fn cause(source: &dyn std::error::Error) -> PyErr {
        let error = pyo3::exceptions::PyRuntimeError::new_err(source.to_string());
        if let Some(source) = source.source() {
            Python::attach(|py| error.set_cause(py, Some(cause(source))));
        }
        error
    }
    let result = create(error.to_string());
    if let Some(source) = std::error::Error::source(&error) {
        Python::attach(|py| result.set_cause(py, Some(cause(source))));
    }
    result
}

fn gpu_value_error(error: GpuError) -> PyErr {
    gpu_exception(error, PyValueError::new_err)
}

#[cfg(target_os = "macos")]
fn gpu_runtime_error(error: GpuError) -> PyErr {
    gpu_exception(error, pyo3::exceptions::PyRuntimeError::new_err)
}

fn unsigned_transfer(data: &[u8], output: &mut [u8], depth: u8, encode: bool) {
    let maximum = f32::from(u16::MAX >> (16 - depth));
    if encode {
        for (src, dst) in data.as_chunks::<4>().0.iter().zip(output.as_chunks_mut::<2>().0) {
            let value = f32::from_le_bytes(*src);
            let value = if value.is_nan() { 0.0 } else { value.clamp(0.0, 1.0) };
            *dst = ((value * maximum).round() as u16).to_le_bytes();
        }
    } else {
        for (src, dst) in data.as_chunks::<2>().0.iter().zip(output.as_chunks_mut::<4>().0) {
            *dst = (f32::from(u16::from_le_bytes(*src)).min(maximum) / maximum).to_le_bytes();
        }
    }
}

#[pyfunction]
fn _gpu_unsigned_bytes<'py>(py: Python<'py>, data: &[u8], depth: u8, encode: bool) -> PyResult<Bound<'py, PyBytes>> {
    if !matches!(depth, 10 | 12 | 16) || !data.len().is_multiple_of(if encode { 4 } else { 2 }) {
        return Err(PyValueError::new_err("invalid unsigned GPU transfer"));
    }
    let len = if encode { data.len() / 2 } else { data.len().checked_mul(2).ok_or_else(|| PyValueError::new_err("GPU transfer overflow"))? };
    PyBytes::new_with(py, len, |output| {
        py.detach(|| unsigned_transfer(data, output, depth, encode));
        Ok(())
    })
}

#[pyfunction]
fn _gpu_unsigned_image(py: Python<'_>, image: &blanket_core::Image, depth: u8, encode: bool) -> PyResult<blanket_core::Image> {
    use blanket_core::{Image, PixelMode};
    if !matches!(depth, 10 | 12 | 16) {
        return Err(PyValueError::new_err("invalid unsigned GPU transfer"));
    }
    let mode = match (encode, image.pixel_mode()) {
        (false, PixelMode::L) if image.bit_depth() == depth => PixelMode::F,
        (false, PixelMode::Rgb) if image.bit_depth() == depth => PixelMode::RgbF,
        (false, PixelMode::Rgba) if image.bit_depth() == depth => PixelMode::RgbaF,
        (true, PixelMode::F) => PixelMode::L,
        (true, PixelMode::RgbF) => PixelMode::Rgb,
        (true, PixelMode::RgbaF) => PixelMode::Rgba,
        _ => return Err(PyValueError::new_err("invalid unsigned GPU transfer")),
    };
    let data = image.raw_data()?;
    let len = if encode { data.len() / 2 } else { data.len().checked_mul(2).ok_or_else(|| PyValueError::new_err("GPU transfer overflow"))? };
    py.detach(|| {
        let mut pixels = blanket_core::raster::alloc_pixels(len)?;
        unsigned_transfer(data, &mut pixels, depth, encode);
        if encode {
            Image::from_sample_bytes(image.width(), image.height(), mode, pixels, depth, None)
        } else {
            Image::from_color_float_bytes(image.width(), image.height(), mode, pixels)
        }
    })
}

#[pyfunction]
#[pyo3(signature = (input, output, method, floating=false, bounds=None))]
fn _gpu_weights(py: Python<'_>, input: u32, output: u32, method: u8, floating: bool, bounds: Option<[u32; 2]>) -> PyResult<(u32, Vec<f32>)> {
    py.detach(|| blanket_gpu::resize_weights_in(input, bounds.unwrap_or([0, input]), output, method, floating)).map_err(gpu_value_error)
}

#[pyfunction]
fn _gpu_blur_parameters(radius: f32, gaussian: bool) -> PyResult<(u32, [f32; 2])> {
    let kind = if gaussian { BlurKind::Gaussian } else { BlurKind::Box };
    blanket_gpu::blur_parameters(radius, kind).map_err(gpu_value_error)
}

#[pyfunction]
fn _gpu_lut_controls(py: Python<'_>, size: [u32; 3], channels: u32, table: Vec<f32>, floating: bool) -> PyResult<Vec<f32>> {
    py.detach(|| blanket_gpu::lut_controls(size, channels, &table, floating)).map_err(gpu_value_error)
}

type PlanStep = (u32, u32, u32, Vec<f32>);
type PlanInfo = (usize, [u32; 2], [u32; 2], usize);

#[pyfunction]
fn _gpu_prepare_plan(
    width: u32, height: u32, channels: u32, float: bool, steps: Vec<PlanStep>, memory_limit: usize,
) -> PyResult<(Vec<PlanStep>, PlanInfo)> {
    let steps = steps.into_iter().map(|(operation, kernel, axis, values)| blanket_gpu::plan::Step { operation, kernel, axis, values }).collect();
    let plan =
        blanket_gpu::plan::Plan::new(blanket_gpu::Descriptor { width, height, channels, float }, steps, memory_limit).map_err(gpu_value_error)?;
    let steps = plan.steps().iter().map(|step| (step.operation, step.kernel, step.axis, step.values.clone())).collect();
    Ok((steps, (plan.steps().len(), plan.tile(), plan.halo(), plan.scratch_bytes())))
}

#[cfg(target_os = "macos")]
mod native {
    use std::sync::OnceLock;

    use blanket_gpu::protocol::{
        BINARY_CONTROL_LEN, BINARY_SUBTRACT, COLOR_ALPHA_CHANNELS, CONVOLUTION_HEADER_LEN, GRAY_ALPHA_CHANNELS, HORIZONTAL, LARGE_KERNEL_SIZE,
        LUT_ENTRIES, MAX_RANK_SIZE, PARAMETER_COUNT, SMALL_KERNEL_SIZE, VERTICAL, enhancement, format, lut, operation, parameter, reduction,
        transpose,
    };
    use blanket_gpu::{Backend, Descriptor, Dispatch};
    use blanket_gpu_metal::{Context, Image};
    use pyo3::types::PyBytes;

    use super::*;

    static CONTEXT: OnceLock<Result<Context, GpuError>> = OnceLock::new();
    fn context() -> PyResult<&'static Context> {
        CONTEXT.get_or_init(Context::new).as_ref().map_err(|error| gpu_runtime_error(error.clone()))
    }
    #[pyclass(frozen)]
    pub(super) struct MetalImage {
        context: &'static Context,
        image: Image,
    }
    // SAFETY: This wrapper contains only immutable Rust/Metal state. Completion waits
    // and downloads do not access Python objects while the GIL is released.
    unsafe impl pyo3::marker::Ungil for MetalImage {}
    #[pyclass(frozen)]
    pub(super) struct MetalPlan {
        context: &'static Context,
        plan: blanket_gpu_metal::Plan,
    }
    // SAFETY: The plan holds immutable Rust/Metal state and detached execution does not access Python.
    unsafe impl pyo3::marker::Ungil for MetalPlan {}

    #[pymethods]
    impl MetalPlan {
        #[new]
        fn new(
            py: Python<'_>, width: u32, height: u32, channels: u32, float: bool, steps: Vec<(u32, u32, u32, Vec<f32>)>, memory_limit: usize,
        ) -> PyResult<Self> {
            let steps =
                steps.into_iter().map(|(operation, kernel, axis, values)| blanket_gpu::plan::Step { operation, kernel, axis, values }).collect();
            let geometry =
                blanket_gpu::plan::Plan::new(Descriptor { width, height, channels, float }, steps, memory_limit).map_err(gpu_value_error)?;
            py.detach(|| {
                let context = context()?;
                let plan = context.prepare_plan(geometry).map_err(gpu_runtime_error)?;
                Ok(Self { context, plan })
            })
        }
        fn info(&self) -> (usize, [u32; 2], [u32; 2], usize) {
            Context::plan_info(&self.plan)
        }
        fn run_batch(&self, py: Python<'_>, images: Vec<Py<MetalImage>>) -> PyResult<Vec<MetalImage>> {
            let images = images.iter().map(|image| image.borrow(py)).collect::<Vec<_>>();
            let sources = images.iter().map(|image| &**image).collect::<Vec<&MetalImage>>();
            py.detach(|| {
                let sources = sources.iter().map(|image| &image.image).collect::<Vec<_>>();
                self.context
                    .execute_plan(&self.plan, &sources)
                    .map(|outputs| outputs.into_iter().map(|image| MetalImage { context: self.context, image }).collect())
            })
            .map_err(gpu_runtime_error)
        }
    }

    impl MetalImage {
        fn wait_bytes(&self) -> Result<&[u8], GpuError> {
            self.context.download_bytes(&self.image)
        }
        fn wait_download(&self) -> Result<Vec<u8>, GpuError> {
            self.context.download(&self.image)
        }
        fn wait_completion(&self) -> Result<(), GpuError> {
            self.context.synchronize(&self.image)
        }
    }

    struct TorchBuffer<'py> {
        descriptor: Descriptor,
        half: bool,
        address: usize,
        offset: usize,
        _storage: Bound<'py, PyAny>,
    }

    fn torch_buffer<'py>(tensor: &Bound<'py, PyAny>) -> PyResult<TorchBuffer<'py>> {
        let torch = tensor.py().import("torch")?;
        let tensor_type = torch.getattr("Tensor")?;
        if !tensor.get_type().is(&tensor_type) {
            return Err(PyValueError::new_err("native Metal exchange requires a base PyTorch tensor"));
        }
        let base = tensor_type.getattr("__base__")?;
        let property = |name| base.getattr(name)?.call_method1("__get__", (tensor,));
        let method = |name| base.getattr(name)?.call1((tensor,));
        if property("device")?.getattr("type")?.extract::<String>()? != "mps"
            || property("requires_grad")?.extract::<bool>()?
            || !method("is_contiguous")?.extract::<bool>()?
            || method("is_neg")?.extract::<bool>()?
        {
            return Err(PyValueError::new_err("Metal exchange requires a contiguous MPS tensor without gradients or negative views"));
        }
        let dtype = property("dtype")?;
        let half = dtype.is(&torch.getattr("float16")?);
        let float = half || dtype.is(&torch.getattr("float32")?);
        if !float && !dtype.is(&torch.getattr("uint8")?) {
            return Err(PyValueError::new_err("Metal exchange requires uint8, float16, or float32 samples"));
        }
        let [height, width, channels]: [u32; 3] =
            property("shape")?.extract().map_err(|_| PyValueError::new_err("Metal exchange requires HWC tensor storage"))?;
        let descriptor = Descriptor { width, height, channels, float };
        let len = descriptor.byte_len().map_err(gpu_value_error)? >> usize::from(half);
        let sample_bytes = if half {
            size_of::<u16>()
        } else if float {
            size_of::<f32>()
        } else {
            1
        };
        let offset = method("storage_offset")?
            .extract::<usize>()?
            .checked_mul(sample_bytes)
            .ok_or_else(|| PyValueError::new_err("Metal tensor offset overflow"))?;
        let storage = method("untyped_storage")?;
        let storage_type = torch.getattr("UntypedStorage")?;
        if !storage.get_type().is(&storage_type) {
            return Err(PyValueError::new_err("native Metal exchange requires native PyTorch storage"));
        }
        let storage_base = storage_type.getattr("__base__")?;
        let storage_device = storage_base.getattr("device")?.call_method1("__get__", (&storage,))?;
        if storage_device.getattr("type")?.extract::<String>()? != "mps" {
            return Err(PyValueError::new_err("native Metal exchange requires MPS storage"));
        }
        let bytes = storage_base.getattr("nbytes")?.call1((&storage,))?.extract::<usize>()?;
        if offset.checked_add(len).is_none_or(|end| end > bytes) {
            return Err(PyValueError::new_err("Metal tensor exceeds storage bounds"));
        }
        torch.getattr("mps")?.call_method0("synchronize")?;
        // Native MPS storage supplies an MTLBuffer address before the tensor's byte offset.
        let address = storage_base.getattr("data_ptr")?.call1((&storage,))?.extract::<usize>()?;
        Ok(TorchBuffer { descriptor, half, address, offset, _storage: storage })
    }
    struct SharedMetalPixels {
        owner: Py<MetalImage>,
        address: usize,
        len: usize,
    }
    impl blanket_core::raster::SharedPixels for SharedMetalPixels {
        fn bytes(&self) -> &[u8] {
            // SAFETY: The owner retains immutable Metal storage; GPU writes completed
            // before publication and CPU mutations detach into a separate Vec.
            unsafe { std::slice::from_raw_parts(self.address as *const u8, self.len) }
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }
    #[pymethods]
    impl MetalImage {
        #[staticmethod]
        fn from_torch(tensor: &Bound<'_, PyAny>) -> PyResult<Self> {
            let TorchBuffer { descriptor, half, address, offset, _storage } = torch_buffer(tensor)?;
            tensor.py().detach(|| {
                let context = context()?;
                // SAFETY: torch_buffer validates MPS storage and drains its producers.
                // The storage owner remains alive until the GPU copy completes.
                let image = unsafe { context.import_typed_buffer(descriptor, half, address, offset) }.map_err(gpu_runtime_error)?;
                Ok(Self { context, image })
            })
        }
        fn copy_to_torch(&self, tensor: &Bound<'_, PyAny>) -> PyResult<()> {
            let TorchBuffer { descriptor, half, address, offset, _storage } = torch_buffer(tensor)?;
            if descriptor != self.image.descriptor() || half != self.image.is_half() {
                return Err(PyValueError::new_err("Metal export tensor does not match image storage"));
            }
            tensor.py().detach(|| {
                // SAFETY: The destination is retained by _storage and its queue is
                // idle. Completion precedes publication to PyTorch consumers.
                unsafe { self.context.export_buffer(&self.image, address, offset) }.map_err(gpu_runtime_error)
            })
        }
        fn cast_float(&self, py: Python<'_>, half: bool) -> PyResult<Self> {
            py.detach(|| {
                let image = self.context.cast_float(&self.image, half).map_err(gpu_runtime_error)?;
                Ok(Self { context: self.context, image })
            })
        }
        fn shared_image(slf: Bound<'_, Self>, mode: &str) -> PyResult<blanket_core::Image> {
            let mode = blanket_core::PixelMode::parse(mode)?;
            let image = slf.borrow();
            let d = image.image.descriptor();
            if image.image.is_half() || mode.channels() != d.channels as usize || mode.is_float() != d.float {
                return Err(PyValueError::new_err("GPU image mode does not match storage"));
            }
            let native: &MetalImage = &image;
            let data = slf.py().detach(|| native.wait_bytes()).map_err(gpu_runtime_error)?;
            let storage = SharedMetalPixels { owner: slf.clone().unbind(), address: data.as_ptr() as usize, len: data.len() };
            blanket_core::Image::from_shared(d.width, d.height, mode, if d.float { 32 } else { 8 }, std::sync::Arc::new(storage))
        }
        #[staticmethod]
        fn shared_resource(py: Python<'_>, image: &blanket_core::Image) -> Option<Py<Self>> {
            image.shared_pixels()?.as_any().downcast_ref::<SharedMetalPixels>().map(|storage| storage.owner.clone_ref(py))
        }
        /// # Safety
        /// CPython must supply a writable Py_buffer and valid buffer-request flags.
        unsafe fn __getbuffer__(slf: Bound<'_, Self>, view: *mut pyo3::ffi::Py_buffer, flags: std::ffi::c_int) -> PyResult<()> {
            let image = slf.borrow();
            let data = image.context.download_bytes(&image.image).map_err(gpu_runtime_error)?;
            // SAFETY: FillInfo retains the exporter. Pixels are immutable and remain out of
            // the allocation pool until the last Python buffer view is released.
            let result = unsafe { pyo3::ffi::PyBuffer_FillInfo(view, slf.as_ptr(), data.as_ptr().cast_mut().cast(), data.len() as isize, 1, flags) };
            if result == -1 {
                return Err(PyErr::fetch(slf.py()));
            }
            Ok(())
        }
        #[staticmethod]
        fn from_unsigned_image(py: Python<'_>, image: &blanket_core::Image) -> PyResult<Self> {
            if !matches!(image.pixel_mode(), blanket_core::PixelMode::L | blanket_core::PixelMode::Rgb | blanket_core::PixelMode::Rgba)
                || !matches!(image.bit_depth(), 10 | 12 | 16)
            {
                return Err(PyValueError::new_err("unsupported unsigned GPU image mode or depth"));
            }
            let descriptor = Descriptor { width: image.width(), height: image.height(), channels: image.pixel_mode().channels() as u32, float: true };
            let data = image.raw_data()?;
            if descriptor.byte_len().map_err(gpu_value_error)? / 2 != data.len() {
                return Err(PyValueError::new_err("incorrect unsigned upload length"));
            }
            py.detach(|| {
                let context = context()?;
                let native =
                    context.upload_with(descriptor, |output| unsigned_transfer(data, output, image.bit_depth(), false)).map_err(gpu_runtime_error)?;
                Ok(Self { context, image: native })
            })
        }
        #[staticmethod]
        fn from_image(py: Python<'_>, image: &blanket_core::Image) -> PyResult<Self> {
            use blanket_core::PixelMode;
            if !matches!(
                image.pixel_mode(),
                PixelMode::L | PixelMode::La | PixelMode::Rgb | PixelMode::Rgba | PixelMode::F | PixelMode::RgbF | PixelMode::RgbaF
            ) || (!image.pixel_mode().is_float() && image.bit_depth() != 8)
            {
                return Err(PyValueError::new_err("unsupported GPU image mode or depth"));
            }
            let descriptor = Descriptor {
                width: image.width(),
                height: image.height(),
                channels: image.pixel_mode().channels() as u32,
                float: image.pixel_mode().is_float(),
            };
            let data = image.raw_data()?;
            py.detach(|| {
                let context = context()?;
                let image = context.upload(descriptor, data).map_err(gpu_value_error)?;
                Ok(Self { context, image })
            })
        }
        fn download_image(&self, py: Python<'_>, mode: &str) -> PyResult<blanket_core::Image> {
            let mode = blanket_core::PixelMode::parse(mode)?;
            let descriptor = self.image.descriptor();
            if self.image.is_half() || mode.channels() != descriptor.channels as usize || mode.is_float() != descriptor.float {
                return Err(PyValueError::new_err("GPU image mode does not match storage"));
            }
            let pixels = py.detach(|| self.wait_download()).map_err(gpu_runtime_error)?;
            if descriptor.float {
                blanket_core::Image::from_color_float_bytes(descriptor.width, descriptor.height, mode, pixels)
            } else {
                blanket_core::Image::from_pixels(descriptor.width, descriptor.height, mode, pixels, None)
            }
        }
        fn download_unsigned_image(&self, py: Python<'_>, mode: &str, depth: u8) -> PyResult<blanket_core::Image> {
            let mode = blanket_core::PixelMode::parse(mode)?;
            let d = self.image.descriptor();
            if !matches!(mode, blanket_core::PixelMode::L | blanket_core::PixelMode::Rgb | blanket_core::PixelMode::Rgba)
                || !matches!(depth, 10 | 12 | 16)
                || mode.channels() != d.channels as usize
                || !d.float
                || self.image.is_half()
            {
                return Err(PyValueError::new_err("unsigned GPU image mode or depth does not match storage"));
            }
            let pixels = py
                .detach(|| {
                    let data = self.wait_bytes()?;
                    let mut pixels = vec![0; data.len() / 2];
                    unsigned_transfer(data, &mut pixels, depth, true);
                    Ok::<_, GpuError>(pixels)
                })
                .map_err(gpu_runtime_error)?;
            blanket_core::Image::from_sample_bytes(d.width, d.height, mode, pixels, depth, None)
        }
        #[new]
        fn new(width: u32, height: u32, channels: u32, float: bool, data: &[u8]) -> PyResult<Self> {
            let context = context()?;
            let image = context.upload(Descriptor { width, height, channels, float }, data).map_err(gpu_value_error)?;
            Ok(Self { context, image })
        }
        fn paste(&self, source: &Self, mask: Option<&Self>, position: [i32; 2]) -> PyResult<Self> {
            let image = self.context.paste(&self.image, &source.image, mask.map(|mask| &mask.image), position).map_err(gpu_value_error)?;
            Ok(Self { context: self.context, image })
        }
        #[pyo3(signature = (target, method, axis, bounds=None))]
        fn resize_axis(&self, py: Python<'_>, target: u32, method: u8, axis: u32, bounds: Option<[u32; 2]>) -> PyResult<Self> {
            let d = self.image.descriptor();
            if axis > VERTICAL {
                return Err(PyValueError::new_err("invalid resize axis"));
            }
            let output = if axis == HORIZONTAL { Descriptor { width: target, ..d } } else { Descriptor { height: target, ..d } };
            output.byte_len().map_err(gpu_value_error)?;
            py.detach(|| {
                let input = if axis == HORIZONTAL { d.width } else { d.height };
                let (kernel, values) =
                    blanket_gpu::resize_weights_in(input, bounds.unwrap_or([0, input]), target, method, d.float).map_err(gpu_value_error)?;
                self.run(self, [d.width, d.height, d.channels, output.width, output.height, operation::RESIZE, kernel, axis], values)
            })
        }
        fn color_lut(&self, py: Python<'_>, size: [u32; 3], channels: u32, table: Vec<f32>, output_format: u32) -> PyResult<Self> {
            let d = self.image.descriptor();
            py.detach(|| {
                let values = blanket_gpu::lut_controls(size, channels, &table, d.float).map_err(gpu_value_error)?;
                self.run(self, [d.width, d.height, d.channels, d.width, d.height, operation::COLOR_LUT, channels, output_format], values)
            })
        }
        fn blur(&self, py: Python<'_>, radii: [f32; 2], gaussian: bool) -> PyResult<Self> {
            py.detach(|| {
                let mut steps = Vec::new();
                for (axis, radius) in radii.into_iter().enumerate() {
                    let kind = if gaussian { BlurKind::Gaussian } else { BlurKind::Box };
                    let (kernel, values) = blanket_gpu::blur_parameters(radius, kind).map_err(gpu_value_error)?;
                    if radius == 0.0 {
                        continue;
                    }
                    for _ in 0..if gaussian { blanket_gpu::protocol::GAUSSIAN_PASSES } else { 1 } {
                        steps.push(blanket_gpu::plan::Step { operation: operation::BOX_BLUR, kernel, axis: axis as u32, values: values.to_vec() });
                    }
                }
                let d = self.image.descriptor();
                if steps.iter().any(|step| step.kernel > i32::MAX as u32 / 2) {
                    // Tiled plans have a stricter kernel limit than individual blur dispatches.
                    let mut result: Option<Self> = None;
                    for step in steps {
                        let source = result.as_ref().unwrap_or(self);
                        result = Some(source.run(
                            source,
                            [d.width, d.height, d.channels, d.width, d.height, step.operation, step.kernel, step.axis],
                            step.values,
                        )?);
                    }
                    return Ok(result.expect("a large blur kernel requires at least one pass"));
                }
                let memory_limit = d.byte_len().map_err(gpu_value_error)? * 2;
                let geometry = blanket_gpu::plan::Plan::new(d, steps, memory_limit).map_err(gpu_value_error)?;
                let plan = self.context.prepare_plan(geometry).map_err(gpu_runtime_error)?;
                let mut images = self.context.execute_plan(&plan, &[&self.image]).map_err(gpu_runtime_error)?;
                let image = images.pop().expect("one blur input produces one output");
                Ok(Self { context: self.context, image })
            })
        }
        fn run(&self, other: &Self, parameters: [u32; PARAMETER_COUNT], values: Vec<f32>) -> PyResult<Self> {
            let d = self.image.descriptor();
            let mut output = Descriptor { width: parameters[parameter::OUTPUT_WIDTH], height: parameters[parameter::OUTPUT_HEIGHT], ..d };
            let source_shape = [parameters[parameter::SOURCE_WIDTH], parameters[parameter::SOURCE_HEIGHT], parameters[parameter::CHANNELS]];
            if source_shape != [d.width, d.height, d.channels] || !std::ptr::eq(self.context, other.context) {
                return Err(PyValueError::new_err("incompatible GPU images"));
            }
            let op = parameters[parameter::OPERATION];
            let k = parameters[parameter::KERNEL_OR_X] as usize;
            if matches!(op, operation::CONVERT | operation::COLOR_LUT) {
                let (channels, float) =
                    format::layout(parameters[if op == operation::CONVERT { parameter::KERNEL_OR_X } else { parameter::AXIS_OR_Y }])
                        .ok_or_else(|| PyValueError::new_err("invalid GPU output format"))?;
                output.channels = channels;
                output.float = float;
            } else if op == operation::CHANNEL {
                output.channels = 1;
            } else if op == operation::LUMINANCE_REDUCE {
                output.channels = COLOR_ALPHA_CHANNELS;
                output.float = true;
            } else if op == operation::STATISTICS {
                output.channels = 1;
                output.float = true;
            } else if op == operation::AUTO {
                (output.channels, output.float) = blanket_gpu::auto::layout(parameters[parameter::KERNEL_OR_X], d);
            }
            let same_size = output.width == d.width && output.height == d.height;
            let valid = match op {
                operation::RESIZE => {
                    let axis = parameters[parameter::AXIS_OR_Y];
                    let count = if axis == HORIZONTAL { output.width } else { output.height };
                    let input = if axis == HORIZONTAL { d.width } else { d.height };
                    axis <= VERTICAL
                        && (if axis == HORIZONTAL { output.height == d.height } else { output.width == d.width })
                        && blanket_gpu::valid_resize_weights(input, count, k, &values)
                }
                operation::CONVOLVE => {
                    matches!(k, SMALL_KERNEL_SIZE | LARGE_KERNEL_SIZE)
                        && values.len() == k * k + CONVOLUTION_HEADER_LEN
                        && values.iter().all(|v| v.is_finite())
                        && output == d
                }
                operation::BLEND => values.len() == 1 && values[0].is_finite() && output == d && other.image.descriptor() == d,
                operation::ALPHA_COMPOSITE => {
                    matches!(d.channels, GRAY_ALPHA_CHANNELS | COLOR_ALPHA_CHANNELS) && output == d && other.image.descriptor() == d
                }
                operation::PREMULTIPLY | operation::UNPREMULTIPLY => matches!(d.channels, GRAY_ALPHA_CHANNELS | COLOR_ALPHA_CHANNELS) && output == d,
                operation::COPY => output == d,
                operation::CROP => true,
                operation::TRANSPOSE => {
                    k <= transpose::TRANSVERSE
                        && if matches!(k, transpose::ROTATE_90 | transpose::ROTATE_270 | transpose::TRANSPOSE | transpose::TRANSVERSE) {
                            output.width == d.height && output.height == d.width
                        } else {
                            output == d
                        }
                }
                operation::OFFSET => output == d && k < d.width as usize && parameters[parameter::AXIS_OR_Y] < d.height,
                operation::BRIGHTNESS => output == d && values.len() == 1 && values[0].is_finite(),
                operation::INVERT => output == d,
                operation::POINT => {
                    output == d
                        && !d.float
                        && values.len() == LUT_ENTRIES * d.channels as usize
                        && values.iter().all(|v| v.is_finite() && (0.0..=f32::from(u8::MAX)).contains(v))
                }
                operation::BINARY => {
                    output == d
                        && other.image.descriptor() == d
                        && k <= BINARY_SUBTRACT
                        && values.len() == BINARY_CONTROL_LEN
                        && values.iter().all(|v| v.is_finite())
                        && values[0] != 0.0
                }
                operation::CONVERT => {
                    same_size
                        && match parameters[parameter::AXIS_OR_Y] {
                            0 => true,
                            1 => {
                                output.float
                                    && output.channels == d.channels
                                    && values.len() == 2 * d.channels as usize
                                    && values.as_chunks::<2>().0.iter().all(|pair| pair[0].is_finite() && pair[1].is_normal() && pair[1] > 0.0)
                            }
                            _ => false,
                        }
                }
                operation::QUANTIZE => output == d && d.float && values.len() == 1 && matches!(values[0], 1023.0 | 4095.0 | 65535.0),
                operation::AUTO => blanket_gpu::auto::valid(d, other.image.descriptor(), output, &parameters, &values),
                operation::STATISTICS => {
                    k <= 1
                        && output.height == d.channels
                        && output.width
                            == if k == 0 { blanket_gpu::protocol::statistics::FIELDS } else { blanket_gpu::protocol::statistics::HISTOGRAM_BINS }
                        && (k == 0 || !d.float)
                }
                operation::MASK => {
                    output == d
                        && d.float
                        && values.len() == 1
                        && matches!(values[0], 1.0 | 255.0)
                        && other.image.descriptor() == Descriptor { channels: 1, ..d }
                }
                operation::WARP => {
                    k <= 2 && values.len() == blanket_gpu::protocol::WARP_COEFFICIENTS + d.channels as usize && values.iter().all(|v| v.is_finite())
                }
                operation::REMAP => {
                    k <= 2
                        && values.len() == blanket_gpu::protocol::WARP_COEFFICIENTS + d.channels as usize
                        && values.iter().all(|v| v.is_finite())
                        && other.image.descriptor() == Descriptor { width: output.width, height: output.height, channels: 3, float: true }
                }
                operation::CHANNEL => same_size && k < d.channels as usize,
                operation::REPLACE_CHANNEL => output == d && k < d.channels as usize && other.image.descriptor() == Descriptor { channels: 1, ..d },
                operation::SET_ALPHA => {
                    output == d && matches!(d.channels, GRAY_ALPHA_CHANNELS | COLOR_ALPHA_CHANNELS) && values.len() == 1 && values[0].is_finite()
                }
                operation::BOX_BLUR => {
                    output == d
                        && parameters[parameter::AXIS_OR_Y] <= VERTICAL
                        && k < i32::MAX as usize
                        && values.len() == 2
                        && values.iter().all(|v| v.is_finite() && (0.0..=blanket_gpu::protocol::BOX_WEIGHT_SCALE as f32).contains(v))
                }
                operation::RANK => output == d && (1..=MAX_RANK_SIZE).contains(&k) && k % 2 == 1 && parameters[parameter::AXIS_OR_Y] < (k * k) as u32,
                operation::UNSHARP => output == d && other.image.descriptor() == d && values.len() == 1 && values[0].is_finite(),
                operation::LUMINANCE_REDUCE => {
                    let valid_input = match k {
                        reduction::BYTE_INPUT => !d.float,
                        reduction::FLOAT_INPUT => d.float,
                        reduction::BYTE_PARTIALS | reduction::FLOAT_PARTIALS => d.float && d.channels == COLOR_ALPHA_CHANNELS,
                        _ => false,
                    };
                    valid_input
                        && output.height == 1
                        && u64::from(output.width) == (u64::from(d.width) * u64::from(d.height)).div_ceil(u64::from(reduction::BLOCK_SIZE))
                }
                operation::ENHANCE => {
                    output == d
                        && k <= enhancement::SHARPNESS
                        && values.len() == 1
                        && values[0].is_finite()
                        && (k != enhancement::CONTRAST
                            || other.image.descriptor() == Descriptor { width: 1, height: 1, channels: COLOR_ALPHA_CHANNELS, float: true })
                        && (k != enhancement::CONTRAST || u64::from(parameters[parameter::AXIS_OR_Y]) == u64::from(d.width) * u64::from(d.height))
                }
                operation::TRANSFER => output == d && d.float && matches!(d.channels, 3 | COLOR_ALPHA_CHANNELS) && k <= 1,
                operation::CLAMP_ALPHA => output == d && d.float && d.channels == COLOR_ALPHA_CHANNELS,
                operation::COLOR_LUT => {
                    let valid_header = values.len() >= lut::HEADER_LEN
                        && values[..3].iter().all(|v| v.is_finite() && v.fract() == 0.0 && (lut::MIN_SIZE as f32..=lut::MAX_SIZE as f32).contains(v));
                    same_size
                        && d.channels >= 3
                        && matches!(k, 3 | 4)
                        && output.float == d.float
                        && output.channels >= k as u32
                        && (output.channels == k as u32 || d.channels >= output.channels)
                        && valid_header
                        && values.len() == lut::HEADER_LEN + k * values[..3].iter().map(|v| *v as usize).product::<usize>()
                        && values[3..lut::HEADER_LEN]
                            .iter()
                            .all(|v| v.is_finite() && (d.float || (0.0..=(1 << lut::POSITION_BITS) as f32).contains(v)))
                        && values[lut::HEADER_LEN..]
                            .iter()
                            .all(|v| v.is_finite() && (d.float || (f32::from(i16::MIN)..=f32::from(i16::MAX)).contains(v)))
                }
                _ => false,
            };
            if !valid {
                return Err(PyValueError::new_err("invalid GPU dispatch"));
            }
            // SAFETY: Validation above checks shader bounds, layouts, and the shared context.
            let image =
                unsafe { self.context.dispatch(&self.image, &other.image, &Dispatch { output, parameters, values }) }.map_err(gpu_runtime_error)?;
            Ok(Self { context: self.context, image })
        }
        fn download<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
            let data = py.detach(|| self.wait_bytes()).map_err(gpu_runtime_error)?;
            Ok(PyBytes::new(py, data))
        }
        fn synchronize(&self, py: Python<'_>) -> PyResult<()> {
            py.detach(|| self.wait_completion()).map_err(gpu_runtime_error)
        }
        fn done(&self) -> bool {
            self.context.is_complete(&self.image)
        }
    }
    #[pyfunction]
    pub(super) fn _gpu_synchronize(py: Python<'_>) -> PyResult<()> {
        py.detach(|| context()?.wait_idle().map_err(gpu_runtime_error))
    }
    #[pyfunction]
    pub(super) fn _gpu_available() -> bool {
        context().is_ok()
    }
    #[pyfunction]
    pub(super) fn _gpu_diagnostic() -> Option<String> {
        CONTEXT.get_or_init(Context::new).as_ref().err().map(ToString::to_string)
    }
    #[pyfunction]
    pub(super) fn _gpu_configure_cache(image_bytes: usize, control_bytes: usize) -> PyResult<()> {
        context()?.configure_cache(image_bytes, control_bytes);
        Ok(())
    }
    #[pyfunction]
    pub(super) fn _gpu_cache_info() -> PyResult<(usize, usize, usize, usize)> {
        Ok(context()?.cache_info())
    }
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "cuda")]
    module.add("_gpu_cuda_fatbin", PyBytes::new(module.py(), blanket_gpu_cuda::FATBIN))?;
    module.add_function(wrap_pyfunction!(_gpu_unsigned_bytes, module)?)?;
    module.add_function(wrap_pyfunction!(_gpu_unsigned_image, module)?)?;
    module.add_function(wrap_pyfunction!(_gpu_weights, module)?)?;
    module.add_function(wrap_pyfunction!(_gpu_prepare_plan, module)?)?;
    module.add_function(wrap_pyfunction!(_gpu_blur_parameters, module)?)?;
    module.add_function(wrap_pyfunction!(_gpu_lut_controls, module)?)?;
    module.add("_gpu_shader_source", blanket_gpu_metal::SHADERS)?;
    #[cfg(target_os = "macos")]
    {
        module.add_class::<native::MetalImage>()?;
        module.add_class::<native::MetalPlan>()?;
        module.add_function(wrap_pyfunction!(native::_gpu_available, module)?)?;
        module.add_function(wrap_pyfunction!(native::_gpu_diagnostic, module)?)?;
        module.add_function(wrap_pyfunction!(native::_gpu_synchronize, module)?)?;
        module.add_function(wrap_pyfunction!(native::_gpu_configure_cache, module)?)?;
        module.add_function(wrap_pyfunction!(native::_gpu_cache_info, module)?)?;
    }
    Ok(())
}
