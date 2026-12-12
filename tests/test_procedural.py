import math

import pytest

from blanket import ImageProcedural as proc


@pytest.mark.parametrize(("kind", "sample"), [("perlin", 151), ("simplex", 36), ("worley", 87), ("fbm", 152)])
def test_noise(kind, sample):
    image = proc.noise((19, 17), kind, scale=5, seed=73)
    assert image.mode == "L"
    assert image.size == (19, 17)
    assert image.getpixel((3, 4)) == sample
    larger = proc.noise((137, 129), kind, scale=5, seed=73)
    assert larger.crop((0, 0, 19, 17)).tobytes() == image.tobytes()
    assert proc.noise(image.size, kind, seed=74, scale=5).tobytes() != image.tobytes()


def test_octaves():
    base = proc.noise((21, 19), seed=-1)
    assert proc.noise(base.size, "fbm", persistence=0, seed=-1).tobytes() == base.tobytes()
    assert proc.noise(base.size, "fbm").tobytes() == proc.noise(base.size, octaves=6).tobytes()
    assert proc.noise((4, 3), scale=1).tobytes() == bytes([128]) * 12


def test_voronoi_labels():
    image = proc.voronoi((5, 2), [(0, 0), (4, 0), (2, 1)])
    assert image.mode == "L"
    assert image.tobytes() == bytes([0, 0, 2, 1, 1, 0, 2, 2, 2, 1])
    assert proc.voronoi((3, 1), [(0, 0), (2, 0)]).tobytes() == bytes([0, 0, 1])
    assert proc.voronoi((256, 1), [(x, 0) for x in range(256)]).tobytes() == bytes(range(256))


def test_reaction_diffusion():
    size = (31, 27)
    initial = proc.reaction_diffusion(size, steps=0)
    assert initial.mode == "L"
    assert initial.getpixel((15, 13)) == 92
    assert proc.reaction_diffusion(size, steps=1).getpixel((15, 13)) == 107
    evolved = proc.reaction_diffusion(size, steps=50)
    assert evolved.tobytes() == proc.reaction_diffusion(size, steps=50).tobytes()
    assert evolved.tobytes() != proc.reaction_diffusion(size, steps=50, seed=1).tobytes()
    assert evolved.tobytes() != proc.reaction_diffusion(size, steps=50, feed=0.05).tobytes()
    assert proc.reaction_diffusion((1, 1), steps=1).size == (1, 1)


def test_turtle_branch_and_parallel_rewrite():
    image = proc.lsystem((7, 7), "X", {"X": "F[+F]fF", "F": "FF"}, iterations=1, angle=90, step=2)
    assert image.mode == "L"
    expected = {(3, 6), (3, 5), (3, 4), (4, 4), (5, 4), (3, 2), (3, 1), (3, 0)}
    assert {(x, y) for y in range(7) for x in range(7) if image.getpixel((x, y))} == expected


def test_sdf():
    size = (9, 9)
    disk = proc.circle((4, 4), 3)
    box = proc.rectangle((4, 2, 8, 6))
    field = disk.render(size)
    assert field.mode == "F"
    assert field.getpixel((4, 4)) == -3
    assert field.getpixel((1, 4)) == 0
    assert box.render(size).getpixel((3, 1)) == pytest.approx(math.sqrt(2))
    for shape, expected in [(disk | box, [255, 255, 255]), (disk & box, [0, 255, 0]), (disk - box, [255, 0, 0])]:
        mask = shape.render(size, mask=True)
        assert mask.mode == "L"
        assert [mask.getpixel((x, 4)) for x in (1, 5, 8)] == expected
    ring = disk - proc.circle((4, 4), 1)
    assert (ring & box).render(size).getpixel((4, 4)) == 1


@pytest.mark.parametrize(
    "generate",
    [
        lambda: proc.noise((0, 1)),
        lambda: proc.noise((1, 1), "unknown"),
        lambda: proc.noise((1, 1), scale=math.nan),
        lambda: proc.noise((1, 1), octaves=17),
        lambda: proc.noise((1, 1), persistence=-0.1),
        lambda: proc.reaction_diffusion((1, 1), steps=-1),
        lambda: proc.reaction_diffusion((1, 1), kill=math.inf),
        lambda: proc.voronoi((1, 1), []),
        lambda: proc.voronoi((1, 1), [(1, 2)] * 257),
        lambda: proc.voronoi((1, 1), [(math.nan, 0)]),
        lambda: proc.circle((0, 0), -1),
        lambda: proc.rectangle((0, 1, 1, 1)),
        lambda: proc.lsystem((1, 1), "F", {"F": "FFFF"}, iterations=40),
        lambda: proc.lsystem((1, 1), "[F", {}),
        lambda: proc.lsystem((1, 1), "]", {}),
    ],
)
def test_invalid_parameters(generate):
    with pytest.raises(ValueError):
        generate()


@pytest.mark.parametrize("width", [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17])
def test_vector_blocks_and_scalar_tails(width):
    shape = (proc.circle((4.25, 2), 3.75) | proc.rectangle((3, 1, 13, 4))) - proc.circle((5, 3), 1)
    generators = [lambda size: proc.voronoi(size, [(1, 0), (5, 0), (11, 2)]), lambda size: shape.render(size), lambda size: shape.render(size, mask=True)]
    generators.extend(lambda size, kind=kind: proc.noise(size, kind, seed=-2, scale=2.3, octaves=5) for kind in ("perlin", "simplex", "worley"))
    for generate in generators:
        expected = generate((20, 5)).crop((0, 0, width, 5))
        assert generate((width, 5)).tobytes() == expected.tobytes()
