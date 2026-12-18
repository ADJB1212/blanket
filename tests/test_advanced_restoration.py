"""Public frequency, denoising, lens calibration, and bracket tests."""

import math

import numpy as np
import pytest

from blanket import Image, ImageFilter


@pytest.mark.parametrize("shape", [(1, 1), (5, 9), (6, 8), (11, 1), (16, 32), (17, 31)])
def test_frequency_planes_match_numpy(shape):
    source = np.random.default_rng(10).normal(size=shape).astype(np.float32)
    image = Image.fromarray(source)
    image.info["test"] = [1, 2]
    real, imaginary = ImageFilter.fft2(image)
    expected = np.fft.fft2(source.astype(np.float64))
    np.testing.assert_allclose(real.to_numpy()[..., 0], expected.real, atol=2e-6)
    np.testing.assert_allclose(imaginary.to_numpy()[..., 0], expected.imag, atol=2e-6)
    assert real.info == image.info and real.info["test"] is not image.info["test"]

    actual, residual = ImageFilter.ifft2(real, imaginary)
    np.testing.assert_allclose(actual.to_numpy()[..., 0], source, atol=2e-7)
    np.testing.assert_allclose(residual.to_numpy(), 0, atol=2e-7)
    power = ImageFilter.power_spectrum(real, imaginary)
    np.testing.assert_allclose(power.to_numpy()[..., 0], np.fft.fftshift(np.abs(expected) ** 2 / source.size), atol=2e-6)


@pytest.mark.parametrize("inverse", [False, True])
def test_frequency_planes_serialize_exif_once_and_keep_lists_independent(monkeypatch, inverse):
    image = Image.new("F", (8, 8))
    image.getexif()[305] = "Edited"
    image.info["items"] = [1]
    serialize = Image.Exif.tobytes
    calls = []

    def track(self, *args, **kwargs):
        calls.append(self)
        return serialize(self, *args, **kwargs)

    monkeypatch.setattr(Image.Exif, "tobytes", track)
    first, second = ImageFilter.ifft2(image, image) if inverse else ImageFilter.fft2(image)
    assert len(calls) == 1
    assert first.getexif()[305] == second.getexif()[305] == "Edited"
    first.info["items"].append(2)
    assert second.info["items"] == image.info["items"] == [1]
    assert second.info["items"] is not image.info["items"]


def test_inpaint_self_mask_uses_one_independent_snapshot(monkeypatch):
    image = Image.frombuffer("L", (65, 1), bytearray(65))
    snapshot = type(image)._native
    calls = []

    def read(source):
        calls.append(source)
        return snapshot.__get__(source)

    monkeypatch.setattr(type(image), "_native", property(read))
    result = ImageFilter.inpaint(image, image)
    assert len(calls) == 1
    result.putpixel((64, 0), 42)
    assert image.getpixel((64, 0)) == 0


@pytest.mark.parametrize("operation", [ImageFilter.focus_stack, ImageFilter.exposure_fusion])
def test_repeated_bracket_frame_uses_one_snapshot(operation, monkeypatch):
    frame = Image.frombuffer("L", (16, 8), bytearray(range(128)))
    snapshot = type(frame)._native
    calls = []

    def read(source):
        calls.append(source)
        return snapshot.__get__(source)

    monkeypatch.setattr(type(frame), "_native", property(read))
    result = operation([frame, frame, frame], levels=1)
    assert len(calls) == 1
    assert result.tobytes() == bytes(range(128))


def test_frequency_mask_removes_periodic_noise_and_checks_symmetry():
    x = np.arange(40)[None, :]
    y = np.arange(27)[:, None]
    clean = -0.5 + 0.2 * np.cos(2 * np.pi * y / 27) + np.zeros_like(x)
    source = (clean + 0.4 * np.cos(2 * np.pi * (x * 7 / 40 + y * 4 / 27))).astype(np.float32)
    image = Image.fromarray(source)
    notch = ImageFilter.frequency_mask(image.size, notches=[(7 / 40, 4 / 27, 0.01)])
    assert notch.getpixel((7, 4)) == notch.getpixel((33, 23)) == 0
    np.testing.assert_allclose(ImageFilter.frequency_filter(image, notch).to_numpy()[..., 0], clean, atol=1e-7)
    band = ImageFilter.frequency_mask(image.size, bandpass=(0.02, 0.05))
    np.testing.assert_allclose(ImageFilter.frequency_filter(image, band).to_numpy()[..., 0], clean + 0.5, atol=1e-7)
    unit = ImageFilter.frequency_mask((8, 6))
    assert unit.getextrema() == (1.0, 1.0)
    notch.putpixel((7, 4), 0.5)
    with pytest.raises(ValueError, match="symmetric"):
        ImageFilter.frequency_filter(image, notch)
    with pytest.raises(ValueError, match="finite"):
        ImageFilter.fft2(Image.new("F", (1, 1), math.inf))
    with pytest.raises(ValueError, match="equal-sized"):
        ImageFilter.ifft2(image, unit)


@pytest.mark.parametrize("size", [(1, 17), (4, 4), (17, 7), (32, 18)])
def test_frequency_mask_keeps_inclusive_boundaries_in_vectors_and_tails(size):
    width, height = size
    radius = math.hypot(1 / width, 1 / height)
    other = (0.5, -0.25, 0.25)
    high = math.sqrt(0.5)
    mask = ImageFilter.frequency_mask(size, bandpass=(0.25, high), notches=[(0.0, 0.0, radius), other])

    def frequency(index, length):
        return (index if index <= length // 2 else index - length) / length

    def wrapped(a, b):
        delta = abs(a - b)
        return min(delta, 1 - delta)

    expected = []
    for y, x in np.ndindex(height, width):
        i = min(y * width + x, (-y % height) * width + (-x % width))
        fx, fy = frequency(i % width, width), frequency(i // width, height)
        notch = any(math.hypot(wrapped(fx, nx), wrapped(fy, ny)) <= r for nx, ny, r in ((0.0, 0.0, radius), other, (-other[0], -other[1], other[2])))
        expected.append(float(0.25 <= math.hypot(fx, fy) <= high and not notch))
    assert list(mask.get_flattened_data()) == expected


@pytest.mark.parametrize("operation", [ImageFilter.guided, ImageFilter.domain_transform])
def test_explicit_self_guide_uses_one_snapshot(operation, monkeypatch):
    image = Image.frombuffer("L", (16, 16), bytearray(range(256)))
    expected = operation(image)
    snapshot = type(image)._native
    calls = []

    def read(source):
        calls.append(source)
        return snapshot.__get__(source)

    monkeypatch.setattr(type(image), "_native", property(read))
    assert operation(image, image) == expected
    assert len(calls) == 1


def test_guided_matches_clipped_local_linear_models():
    guide = np.array([[0.5, 0.1, 0.6], [0.9, 0.2, 0.23], [0.1, 0.7, 0.4], [0.25, 0.6, 1]], dtype=np.float64)
    noisy = np.array([[0.2, 0.6, 0.2], [0.6, 0.2, 0.11], [0.9, 0.8, 0.45], [1, 0.11, 0.0]], dtype=np.float64)
    a = np.empty_like(guide)
    b = np.empty_like(guide)
    epsilon = 0.01
    for y, x in np.ndindex(guide.shape):
        region = np.s_[max(y - 1, 0) : y + 2, max(x - 1, 0) : x + 2]
        g, p = guide[region], noisy[region]
        a[y, x] = ((g * p).mean() - g.mean() * p.mean()) / (g.var() + epsilon)
        b[y, x] = p.mean() - a[y, x] * g.mean()
    expected = np.empty_like(guide)
    for y, x in np.ndindex(guide.shape):
        region = np.s_[max(y - 1, 0) : y + 2, max(x - 1, 0) : x + 2]
        expected[y, x] = a[region].mean() * guide[y, x] + b[region].mean()
    result = ImageFilter.guided(Image.fromarray(noisy.astype(np.float32)), Image.fromarray(guide.astype(np.float32)), radius=1, epsilon=epsilon)
    np.testing.assert_allclose(result.to_numpy()[..., 0], expected, atol=1e-7)


def test_joint_upsampling_resolves_an_equal_luma_rgb_edge():
    guide = np.zeros((5, 17, 3), dtype=np.float32)
    guide[:, :8, 0] = 1
    guide[:, 8:, 1] = 0.299 / 0.587
    fraction_left = 8 / (17 / 7) - 3
    low = np.array([0.1, 0.1, 0.1, 0.1 * fraction_left + 0.9 * (1 - fraction_left), 0.9, 0.9, 0.9], dtype=np.float32)
    source = Image.fromarray(low[None, :])
    result = ImageFilter.guided(source, Image.fromarray(guide, mode="RGB;F"), radius=99, epsilon=1e-5)
    assert result.mode == "F" and result.size == (17, 5)
    np.testing.assert_allclose(result.to_numpy()[:, :8], 0.1, atol=1e-4)
    np.testing.assert_allclose(result.to_numpy()[:, 8:], 0.9, atol=1e-4)


def test_guided_alpha_and_domain_transform_preserve_current_samples():
    pixels = np.array([[[30, 0], [80, 75], [30, 255], [202, 1], [227, 204], [202, 250]]], dtype=np.uint8)
    image = Image.fromarray(pixels, mode="LA")
    guide = Image.frombytes("L", image.size, bytes([0, 0, 0, 255, 255, 255]))
    result = ImageFilter.domain_transform(image, guide, spatial_sigma=24, range_sigma=0.02)
    actual = result.to_numpy(normalize=False)
    np.testing.assert_array_equal(actual[..., 1], pixels[..., 1])
    assert np.ptp(actual[0, :3, 0]) <= 3
    assert np.ptp(actual[0, 3:, 0]) <= 3
    assert actual[0, 3, 0] - actual[0, 2, 0] > 130
    enlarged = ImageFilter.guided(image, Image.new("L", (12, 2)), radius=0)
    assert enlarged.size == (12, 2)
    assert enlarged.getpixel((0, 0))[1] == 0
    assert enlarged.getpixel((1, 0))[1] == 19
    assert enlarged.getpixel((11, 1))[1] == 250


@pytest.mark.parametrize("shape", [(1, 17), (7, 1), (5, 4), (7, 9), (11, 17)])
def test_domain_transform_matches_recursive_scalar_sweeps(shape):
    source = np.random.default_rng(30).uniform(0.1, 0.9, (*shape, 3)).astype(np.float32)
    expected = source.astype(np.float64)
    guide = expected.copy()
    spatial, color, iterations = 4.0, 0.37, 3
    normalization = math.sqrt((4**iterations - 1) * 2 / 3)
    for step in range(iterations):
        scale = normalization / 2 ** (iterations - step - 1)
        for axis in (1, 0):
            current = np.moveaxis(expected, axis, 0)
            reference = np.moveaxis(guide, axis, 0)
            distances = np.abs(reference[1:] - reference[:-1]).sum(axis=-1) / color + 1 / spatial
            weights = np.exp(-scale * distances)[..., None]
            for i in range(1, len(current)):
                current[i] += weights[i - 1] * (current[i - 1] - current[i])
            for i in range(len(current) - 1, 0, -1):
                current[i - 1] += weights[i - 1] * (current[i] - current[i - 1])
    image = Image.fromarray(source, mode="RGB;F")
    result = ImageFilter.domain_transform(image, spatial_sigma=spatial, range_sigma=color, iterations=iterations)
    np.testing.assert_allclose(result.to_numpy(), expected, atol=6e-8)


def test_non_local_means_matches_direct_reflected_patch_distances():
    source = np.random.default_rng(31).uniform(0.25, 0.55, (3, 5)).astype(np.float32)
    height, width = source.shape
    strength = 0.1

    def reflect(index, length):
        index %= 2 * length
        return min(index, 2 * length - 1 - index)

    def patch(x, y):
        return [float(source[reflect(y + dy, height), reflect(x + dx, width)]) for dy in range(-2, 3) for dx in range(-2, 3)]

    expected = np.empty_like(source)
    for y, x in np.ndindex(source.shape):
        center = patch(x, y)
        total = value = 0.0
        for ny in range(max(0, y - 2), min(height, y + 3)):
            for nx in range(max(0, x - 2), min(width, x + 3)):
                distance = sum((a - b) ** 2 for a, b in zip(center, patch(nx, ny), strict=True)) / len(center)
                weight = math.exp(-distance / strength**2)
                total += weight
                value += weight * source[ny, nx]
        expected[y, x] = value / total
    actual = ImageFilter.non_local_means(Image.fromarray(source), patch_radius=2, search_radius=2, strength=strength)
    np.testing.assert_allclose(actual.to_numpy()[..., 0], expected, atol=1e-7)


def test_non_local_means_chroma_strength_preserves_luma_depth_and_alpha():
    source = np.tile(np.array([3000, 2000, 2000, 9], dtype=np.uint16), (3, 9, 1))
    source[:, 1::2] = [2413, 2299, 2000, 3001]
    image = Image.fromarray(source, mode="RGBA", bit_depth=12)
    result = ImageFilter.non_local_means(image, strength=0, chroma_strength=0.3)
    actual = result.to_numpy(normalize=False)
    assert result.mode == "RGBA" and result.bit_depth == 12
    np.testing.assert_array_equal(actual[..., 3], source[..., 3])
    np.testing.assert_allclose(actual[..., :3] @ [0.299, 0.587, 0.114], source[..., :3] @ [0.299, 0.587, 0.114], atol=0.5)
    assert np.ptp(actual[..., 0]) < 230
    assert ImageFilter.non_local_means(image, strength=0).tobytes() == image.tobytes()


def test_calibration_fits_and_corrects_chromatic_scale_and_vignetting_together():
    width, height = 31, 23
    center, focal = (14.75, 10.5), (15.0, 11.0)
    y, x = np.indices((height, width), dtype=np.float64) + 0.5
    dx, dy = x - center[0], y - center[1]
    r2 = (dx / focal[0]) ** 2 + (dy / focal[1]) ** 2
    response = 1 - 0.18 * r2 + 0.03 * r2**2
    flat = Image.fromarray((0.8 * response).astype(np.float32))
    vignetting = ImageFilter.estimate_vignetting(flat, center=center, focal=focal)
    assert vignetting == pytest.approx((-0.18, 0.03), abs=2e-8)

    green = np.array([[2.5, 3.5], [5.5, 18.5], [26.5, 19.5], [25.5, 2.5]])
    scales = (1.09, 0.91)
    red, blue = [np.array(center) + (green - center) * scale for scale in scales]
    chromatic = ImageFilter.estimate_chromatic_aberration(flat, list(map(tuple, red)), list(map(tuple, green)), list(map(tuple, blue)), center=center)
    assert chromatic == pytest.approx(scales, abs=1e-12)

    delta = 0.012 * dx + 0.01 * dy
    colors = [(0.55 + delta / scale) * response for scale in (scales[0], 1.0, scales[1])]
    alpha = (x / width).astype(np.float32)
    image = Image.fromarray(np.stack([*colors, alpha], axis=-1).astype(np.float32), mode="RGBA;F")
    result = image.lens_correct(center=center, focal=focal, chromatic=chromatic, vignetting=vignetting, border="clamp", premultiply_alpha=False)
    np.testing.assert_allclose(result.to_numpy()[3:-3, 3:-3, :3], np.repeat((0.55 + delta)[3:-3, 3:-3, None], 3, axis=2), atol=1e-7)
    np.testing.assert_array_equal(result.to_numpy()[..., 3], alpha)
    with pytest.raises(ValueError, match="positive"):
        image.lens_correct(vignetting=(-2, 0))
    with pytest.raises(ValueError, match="three distinct"):
        ImageFilter.estimate_vignetting(Image.new("L", (2, 2), 200))


def test_focus_alignment_uses_the_same_snapshots_as_blending(monkeypatch):
    frames = [Image.frombuffer("L", (16, 16), bytearray(range(256))) for _ in range(3)]
    snapshot = type(frames[0])._native
    calls = []

    def read(source):
        calls.append(id(source))
        return snapshot.__get__(source)

    monkeypatch.setattr(type(frames[0]), "_native", property(read))
    assert ImageFilter.focus_stack(frames).size == (16, 16)
    assert calls == [id(frame) for frame in frames]


def test_focus_stack_blends_complementary_sharp_regions():
    y, x = np.indices((39, 61))
    sharp = (0.25 + 0.5 * ((x // 2 + y // 2) % 2)).astype(np.float32)
    left = np.where(x < 30, sharp, 0.5).astype(np.float32)
    right = np.where(x < 30, 0.5, sharp).astype(np.float32)
    frames = [Image.fromarray(samples) for samples in (left, right)]
    actual = ImageFilter.focus_stack(frames, align=False).to_numpy()[..., 0]
    for interior in (np.s_[6:-6, 6:24], np.s_[6:-6, 37:-6]):
        np.testing.assert_allclose(actual[interior], sharp[interior], atol=0.02)


def test_focus_stack_registers_shifted_frames_and_crops_alpha():
    random = np.random.default_rng(20)
    array = random.uniform(0.1, 0.9, (41, 53, 4)).astype(np.float32)
    first = Image.fromarray(array, mode="RGBA;F")
    first.info["capture"] = "first"
    second = Image.fromarray(np.roll(array, (-4, 5), axis=(0, 1)), mode="RGBA;F")
    result = ImageFilter.focus_stack([first, second])
    assert result.info["capture"] == "first"
    width, height = result.size
    assert width in (47, 48) and height in (36, 37)
    np.testing.assert_array_equal(result.to_numpy()[..., 3], array[41 - height :, :width, 3])
    np.testing.assert_allclose(result.to_numpy()[..., :3], array[41 - height :, :width, :3], atol=0.045)


def test_mertens_weights_and_pyramid_reconstruction():
    a = np.full((7, 9), 0.2, dtype=np.float32)
    b = np.full((7, 9), 0.55, dtype=np.float32)
    b[:, 4:] = 0.95
    frames = [Image.fromarray(samples) for samples in (a, b)]
    wa = np.exp(-((a - 0.5) ** 2) / 0.08)
    wb = np.exp(-((b - 0.5) ** 2) / 0.08)
    result = ImageFilter.exposure_fusion(frames, contrast=0, saturation=0, levels=1)
    np.testing.assert_allclose(result.to_numpy()[..., 0], (wa * a + wb * b) / (wa + wb), atol=1e-7)
    mean = ImageFilter.exposure_fusion(frames, contrast=0, saturation=0, well_exposedness=0)
    np.testing.assert_allclose(mean.to_numpy()[..., 0], (a + b) / 2, atol=1e-7)
    for image in [Image.fromarray(a), Image.fromarray(b[:, :1]), Image.new("RGB", (1, 1), "red")]:
        assert ImageFilter.exposure_fusion([image, image]).tobytes() == image.tobytes()


def test_exposure_fusion_vector_and_scalar_tails_match_rgb_weights():
    source = np.random.default_rng(2).uniform(0.05, 0.95, (3, 9, 19, 3)).astype(np.float32)
    weights = []
    for image in source.astype(np.float64):
        gray = image @ [0.299, 0.587, 0.114]
        padded = np.pad(gray, 1, mode="edge")
        laplacian = 4 * gray - padded[1:-1, :-2] - padded[1:-1, 2:] - padded[:-2, 1:-1] - padded[2:, 1:-1]
        well_exposed = np.exp(-((image - 0.5) ** 2).sum(axis=-1) / (2 * 0.2**2))
        weights.append((np.maximum(np.abs(laplacian), 1e-12) ** 0.75) * image.std(axis=-1) ** 1.5 * well_exposed**3)
    weights = np.asarray(weights)[..., None]
    expected = (source * weights).sum(axis=0) / weights.sum(axis=0)
    frames = [Image.fromarray(samples, mode="RGB;F") for samples in source]
    result = ImageFilter.exposure_fusion(frames, contrast=0.75, saturation=1.5, well_exposedness=3, levels=1)
    np.testing.assert_allclose(result.to_numpy(), expected, atol=6e-8)


def test_restoration_controls_and_incompatible_frames():
    source = Image.new("L", (7, 7), 120)
    with pytest.raises(ValueError, match="epsilon"):
        ImageFilter.guided(source, epsilon=math.nan)
    with pytest.raises(ValueError, match="equal-sized"):
        ImageFilter.domain_transform(source, Image.new("L", (8, 7)))
    with pytest.raises(ValueError, match="search_radius"):
        ImageFilter.non_local_means(source, search_radius=-1)
    with pytest.raises(ValueError, match="same size"):
        ImageFilter.focus_stack([source, Image.new("RGB", (7, 7))])
    with pytest.raises(ValueError, match="exponents"):
        ImageFilter.exposure_fusion([source], saturation=math.inf)


def test_single_frame_brackets_preserve_float_precision():
    image = Image.fromarray(np.array([[1.0, 1e-35, 1.0]], dtype=np.float32))
    assert ImageFilter.focus_stack([image]).tobytes() == image.tobytes()
    assert ImageFilter.exposure_fusion([image]).tobytes() == image.tobytes()
