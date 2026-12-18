from __future__ import annotations

from random import Random

import numpy as np
import pytest

from blanket import Image, ImageDraw, ImageFilter, ImageOps


def test_inpaint_copies_matching_texture_at_native_depth():
    rows, cols = np.indices((21, 30))
    pattern = ((cols % 6) * 750 + (rows % 5) * 37).astype(np.uint16)
    expected = Image.fromarray(pattern, mode="L", bit_depth=16)
    image = expected.copy()
    image.paste(0, (14, 9, 16, 11))
    image.info["source"] = "test"
    mask = Image.new("1", image.size)
    mask.paste(255, (14, 9, 16, 11))
    result = ImageFilter.inpaint(image, mask, patch_radius=2, search_radius=12)
    assert result.bit_depth == 16 and result.info["source"] == "test"
    assert result.tobytes() == expected.tobytes()
    assert image.getpixel((14, 9)) == 0


def test_inpaint_preserves_palette_and_handles_no_valid_donor():
    source = Image.new("P", (7, 7), 1)
    source.putpalette([0, 0, 0, 10, 50, 90])
    mask = Image.new("L", source.size)
    mask.putpixel((0, 0), 1)
    source.putpixel((0, 0), 0)
    result = ImageFilter.inpaint(source, mask, search_radius=6)
    assert result.mode == "P" and result.getpixel((0, 0)) == 1
    assert result.getpalette() == source.getpalette()
    with pytest.raises(ValueError, match="known pixels"):
        ImageFilter.inpaint(source, Image.new("L", source.size, 255))
    with pytest.raises(ValueError, match="same-sized"):
        ImageFilter.inpaint(source, Image.new("1", (8, 8)))


def test_richardson_lucy_sharpens_and_uses_asymmetric_psf_direction():
    image = Image.new("F", (25, 1))
    image.putdata([0.0] * 11 + [0.1, 0.55, 0.35] + [0.0] * 11)
    recovered = ImageFilter.richardson_lucy(image, [[1, 5.5, 3.5]], iterations=35)
    samples = recovered.get_flattened_data()
    assert samples.index(max(samples)) == 12
    assert samples[12] > 0.94
    assert sum(samples) == pytest.approx(1.0, abs=1e-5)
    assert image.getpixel((12, 0)) == pytest.approx(0.55)


@pytest.mark.parametrize("width", [15, 16, 17, 33])
def test_richardson_lucy_matches_independent_planes_with_changing_support(width):
    data = np.random.default_rng(7).random((5, width, 4), dtype=np.float32)
    data[0, 0, 1] = np.nan
    data[-1, -1, 1] = np.inf
    data[0, 1, 3] = -np.inf
    psf = [[1, 2, 3], [0, 4, 5], [0, 1, 0]]
    image = Image.fromarray(data, mode="RGBA;F")
    actual = ImageFilter.richardson_lucy(image, psf, iterations=3).to_numpy()
    for channel in range(3):
        band = Image.fromarray(data[..., channel].copy())
        expected = ImageFilter.richardson_lucy(band, psf, iterations=3).to_numpy()[..., 0]
        np.testing.assert_array_equal(actual[..., channel], expected)
    np.testing.assert_array_equal(actual[..., 3], data[..., 3])
    data[-1, -1, 2] = -1.0
    with pytest.raises(ValueError, match="nonnegative"):
        ImageFilter.richardson_lucy(Image.fromarray(data, mode="RGBA;F"), psf)


def test_richardson_lucy_preserves_nonfinite_samples_and_alpha():
    source = np.array([[[3, np.nan, 7, 0.25], [2, 5, np.inf, 0.5], [1, 4, -np.inf, 0.75]]], dtype=np.float32)
    image = Image.fromarray(source, mode="RGBA;F")
    actual = ImageFilter.richardson_lucy(image, [[2]], iterations=2).to_numpy()
    np.testing.assert_array_equal(actual, source)
    np.testing.assert_array_equal(ImageFilter.richardson_lucy(image, [[1, 2, 1]]).to_numpy()[..., -1], source[..., -1])


@pytest.mark.parametrize(("psf", "iterations"), [([], 2), ([[0]], 1), ([[1, 1]], 1), ([[np.inf]], 1), ([[1]], 101)])
def test_richardson_lucy_rejects_bad_controls(psf, iterations):
    with pytest.raises(ValueError):
        ImageFilter.richardson_lucy(Image.new("F", (3, 3)), psf, iterations=iterations)


@pytest.mark.parametrize("width", [15, 16, 17, 64, 99, 129])
def test_trim_extends_both_edges_of_known_bounds(width):
    image = Image.new("L", (width, 5))
    image.paste(1, (7, 1, width - 7, 4))
    image.putpixel((2, 2), 1)
    image.putpixel((width - 1, 2), 1)
    assert ImageOps.trim_border(image)[0] == (2, 1, width, 4)


def test_trim_border_exact_signed_and_float_samples():
    source = Image.new("I", (8, 8), 2**30)
    source.putpixel((3, 4), 2**30 + 1)
    bounds, cropped = ImageOps.trim_border(source)
    assert bounds == (3, 4, 4, 5) and cropped.getpixel((0, 0)) == 2**30 + 1
    assert ImageOps.trim_border(source, tolerance=1)[1].size == (0, 0)
    float_image = Image.new("F", (4, 4), float("nan"))
    float_image.putpixel((3, 3), 1.0)
    assert ImageOps.trim_border(float_image)[0] == (3, 3, 4, 4)


def test_trim_alpha_depth_palette_and_opaque_inputs():
    pixels = np.zeros((8, 7, 4), dtype=np.uint16)
    pixels[:, :, :3] = 4095
    pixels[2:6, 3:5, 3] = 1300
    source = Image.fromarray(pixels, mode="RGBA", bit_depth=12)
    box, cropped = ImageOps.trim_alpha(source, threshold=1000)
    assert box == (3, 2, 5, 6) and cropped.bit_depth == 12
    assert cropped.getpixel((0, 0)) == (4095, 4095, 4095, 1300)
    palette = Image.new("P", (5, 4), 0)
    palette.putpalette([0, 0, 0, 50, 100, 150])
    palette.info["transparency"] = 0
    palette.putpixel((2, 1), 1)
    bounds, idx = ImageOps.trim_alpha(palette)
    assert bounds == (2, 1, 3, 2) and idx.mode == "P"
    assert idx.info["transparency"] == 0
    assert ImageOps.trim_alpha(Image.new("RGB", (3, 2)))[0] == (0, 0, 3, 2)
    assert ImageOps.trim_alpha(Image.new("RGBA", (3, 2)))[0] is None


def test_trim_vector_blocks_find_interior_extrema_and_keep_fractional_thresholds():
    rgb = np.full((9, 37, 3), 23, dtype=np.uint8)
    rgb[1, 16, 0] = 25
    rgb[4, 2, 1] = 25
    rgb[7, 35, 2] = 25
    rgb[8, 36, 0] = 24
    image = Image.fromarray(rgb)
    assert ImageOps.trim_border(image, tolerance=1.5)[0] == (2, 1, 36, 8)
    rgba = np.zeros((6, 35, 4), dtype=np.float32)
    rgba[0, 0, 3] = np.inf
    rgba[1, 16, 3] = np.nan
    rgba[1, 17, 3] = 0.5
    rgba[2, 15, 3] = 0.75
    rgba[4, 34, 3] = 1.0
    assert ImageOps.trim_alpha(Image.fromarray(rgba, mode="RGBA;F"), threshold=0.5)[0] == (15, 2, 35, 5)


@pytest.mark.parametrize("angle", [-9, 0, 7.5])
def test_deskew_estimates_correction_for_text_rows(angle):
    image = Image.new("L", (180, 120), 255)
    for y in range(15, 108, 16):
        for x in range(14, 162, 19):
            image.paste(0, (x, y, x + 13, y + 5))
    tilted = image.rotate(angle, Image.Resampling.BILINEAR, fillcolor=255)
    correction, restored = ImageOps.deskew(tilted)
    assert correction == pytest.approx(-angle, abs=0.5)
    assert restored.size == tilted.size and restored.mode == "L"
    assert ImageOps.deskew(Image.new("L", (32, 24), 7))[0] == 0


def test_page_detection_uses_first_largest_component_and_ignores_islands():
    image = Image.new("L", (80, 70))
    image.paste(255, (1, 1, 8, 5))
    image.paste(255, (9, 6, 39, 36))
    image.paste(255, (39, 36, 69, 66))
    image.putpixel((9, 60), 255)
    assert ImageOps.document_corners(image) == ((9.5, 6.5), (38.5, 6.5), (38.5, 35.5), (9.5, 35.5))


def test_detect_and_rectify_page():
    image = Image.new("L", (160, 120), 24)
    polygon = [(26, 16), (135, 9), (144, 101), (19, 107)]
    ImageDraw.Draw(image).polygon(polygon, fill=225)
    corners = ImageOps.document_corners(image)
    assert corners is not None
    np.testing.assert_allclose(corners, polygon, atol=2.5)
    page = ImageOps.rectify_document(image, size=(80, 60))
    assert page.size == (80, 60)
    crop = page.crop((3, 3, 77, 57))
    assert crop.getextrema() == (225, 225)
    assert ImageOps.document_corners(Image.new("L", (80, 60))) is None


def test_rectification_identity_preserves_wide_float_and_rejects_crossings():
    values = (np.arange(9 * 11 * 3).reshape(9, 11, 3) / 11).astype(np.float32)
    image = Image.fromarray(values, mode="RGB;F")
    corners = [(0, 0), (11, 0), (11, 9), (0, 9)]
    actual = ImageOps.rectify_document(image, corners, resample=Image.Resampling.NEAREST)
    assert actual.tobytes() == image.tobytes()
    with pytest.raises(ValueError, match="convex"):
        ImageOps.rectify_document(image, [corners[i] for i in (0, 2, 1, 3)])


def test_homography_rejects_outliers_and_recovers_projective_warp():
    rng = Random(11)
    source = [(rng.uniform(0, 500), rng.uniform(0, 360)) for _ in range(32)]

    def project(x, y):
        denominator = 1 + 0.0005 * x - 0.0003 * y
        return (0.97 * x + 0.03 * y + 50) / denominator, (-0.07 * x + 1.02 * y + 13) / denominator

    target = [project(x, y) for x, y in source]
    target[1] = (500, 0)
    target[17] = (10, 700)
    fit = ImageOps.estimate_homography(source, target, threshold=0.01)
    assert fit.inliers == tuple(i for i in range(32) if i not in (1, 17))
    assert fit.rms_error < 1e-9
    np.testing.assert_allclose(fit.transform_points([(125, 170)]), [project(125, 170)], atol=1e-9)
    with pytest.raises(ValueError, match="nondegenerate"):
        ImageOps.estimate_homography([(0, y) for y in range(4)], [(1, y) for y in range(4)])


def test_homography_can_fit_a_zero_final_coefficient():
    source = [(-4, -1), (-2, 2), (2, -2), (4, 1), (-3, 3), (3, -3)]
    target = [(1 / x, y / x) for x, y in source]
    fit = ImageOps.estimate_homography(source, target, threshold=0.001)
    assert fit.rms_error < 1e-10
    np.testing.assert_allclose(fit.transform_points([(2, 1)]), [(0.5, 0.5)], atol=1e-10)


def test_homography_point_batches_preserve_scalar_order_and_errors():
    fit = ImageOps.Homography((1, 0.5, 3, -0.25, 1, 7, 0.05, 0, 1), (), 0.0)
    points = [(i * 1.375, (i % 13) * 3.17) for i in range(71)]
    expected = [fit.transform_points([point])[0] for point in points]
    assert fit.transform_points(iter(points)) == expected
    with pytest.raises(ValueError, match="nonfinite"):
        fit.transform_points([*points, (-20, 0)])


def test_automatic_homography_and_stitch_overlapping_images():
    rng = Random(43)
    scene = Image.new("L", (160, 105), 12)
    for _ in range(180):
        x = rng.randrange(0, 153)
        y = rng.randrange(0, 98)
        scene.paste(rng.randrange(30, 255), (x, y, x + rng.randrange(2, 8), y + rng.randrange(2, 8)))
    first, second = scene.crop((0, 0, 110, 105)), scene.crop((50, 0, 160, 105))
    fit = ImageOps.match_homography(first, second)
    np.testing.assert_allclose(fit.transform_points([(10, 10), (60, 80)]), [(60, 10), (110, 80)], atol=1e-6)
    assert ImageOps.stitch(first, second).tobytes() == scene.tobytes()
    floating = [Image.fromarray(view.to_numpy(layout="HW") * np.float32(8) - np.float32(3)) for view in (first, second)]
    hdr_fit = ImageOps.match_homography(*floating)
    np.testing.assert_allclose(hdr_fit.transform_points([(10, 10)]), [(60, 10)], atol=1e-6)


def test_stitch_feathers_overlap_and_respects_alpha_and_horizon():
    fixed = Image.new("RGBA", (8, 5), (255, 0, 0, 255))
    moving = Image.new("RGBA", (8, 5), (0, 0, 255, 255))
    moving.putpixel((1, 1), (0, 255, 0, 0))
    panorama = ImageOps.stitch(fixed, moving, homography=(1, 0, 4, 0, 1, 0, 0, 0, 1))
    assert panorama.size == (12, 5)
    assert panorama.getpixel((5, 1)) == (255, 0, 0, 255)
    assert panorama.getpixel((4, 2))[0] > panorama.getpixel((7, 2))[0]
    assert panorama.getpixel((9, 2)) == (0, 0, 255, 255)
    with pytest.raises(ValueError, match="horizon"):
        ImageOps.stitch(fixed, moving, homography=(1, 0, 0, 0, 1, 0, -0.5, 0, 1))


def test_stitch_projective_warp_preserves_float_sample_units():
    fixed = Image.new("F", (4, 6), 100.0)
    rows, cols = np.indices((6, 6))
    moving = Image.fromarray((10 * rows + cols).astype(np.float32))
    panorama = ImageOps.stitch(fixed, moving, homography=(1, 0, 5, 0, 1, 0, 0.05, 0, 1), resample=Image.Resampling.NEAREST)
    assert panorama.size == (9, 6) and panorama.mode == "F"
    assert panorama.getpixel((0, 2)) == 100.0
    assert panorama.getpixel((4, 2)) == 0.0
    assert panorama.getpixel((6, 2)) == 22.0


@pytest.mark.parametrize("mode", ["L", "RGB"])
def test_stitch_integer_translation_matches_general_warp_including_tails(mode):
    y, x = np.indices((15, 31))
    a = ((y * 7 + x * 37) % 256).astype(np.uint8)
    b = ((y * 9 + x * 13) % 256).astype(np.uint8)
    if mode == "RGB":
        a = np.stack((a, 255 - a, a // 2), axis=-1)
        b = np.stack((b, b // 3, 255 - b), axis=-1)
    transform = (1, 0, -7, 0, 1, 3, 0, 0, 1)
    actual = ImageOps.stitch(Image.fromarray(a), Image.fromarray(b), homography=transform, feather=3.5)
    wide_mode = "RGB" if mode == "RGB" else "I;16"
    expected = ImageOps.stitch(Image.fromarray(a.astype(np.uint16), mode=wide_mode), Image.fromarray(b.astype(np.uint16), mode=wide_mode), homography=transform, feather=3.5)
    assert actual.size == expected.size == (38, 18)
    assert actual.get_flattened_data() == expected.get_flattened_data()
