from __future__ import annotations

import struct
import zlib
from io import BytesIO

import pytest
from helpers import encode_image

from blanket import Image, ImageMetadata

TYPE_SUFFIX = bytes.fromhex("00110010800000aa00389b71")
HEIF_UUID = bytes.fromhex("d8fec3d61b0e483c92975828877ec481")
ASSERTION_UUID = b"json" + TYPE_SUFFIX
ASSERTION_PAYLOAD = b'{"actions":[{"action":"c2pa.created"}]}'
HEIF_HEADER = struct.pack(">I4s4sI", 16, b"ftyp", b"heic", 0)


def box(kind, payload, *, extended=False):
    if extended:
        return struct.pack(">I4sQ", 1, kind, len(payload) + 16) + payload
    return struct.pack(">I4s", len(payload) + 8, kind) + payload


def superbox(kind, label, *children, extended=False):
    description = box(b"jumd", kind + TYPE_SUFFIX + b"\x03" + label.encode() + b"\x00")
    return box(b"jumb", description + b"".join(children), extended=extended)


def manifest(label, *, kind=b"c2ma", signature=None):
    if signature is None:
        # Tagged COSE_Sign1 with ES256 and the x5chain header in the protected map.
        signature = b"\xd2\x84\x4e\xa2\x01\x26\x18\x21\x82\x43DER\x43CA!\xa0\xf6\x40"
    assertion = superbox(b"json", "c2pa.actions", box(b"json", ASSERTION_PAYLOAD))
    assertions = superbox(b"c2as", "c2pa.assertions", assertion)
    signature_box = superbox(b"c2cs", "c2pa.signature", box(b"cbor", signature))
    return superbox(kind, label, assertions, signature_box)


def store(*manifests, extended=False):
    return superbox(b"c2pa", "c2pa", *manifests, extended=extended)


def jpeg_packet(part, sequence, instance=1):
    return struct.pack(">BBH2sHI", 0xFF, 0xEB, len(part) + 10, b"JP", instance, sequence) + part


def png_chunk(kind, payload):
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))


def heif_store(data, purpose=b"manifest", *, extended=False):
    prefix = HEIF_UUID + bytes(4) + purpose + b"\x00"
    if purpose in (b"original", b"manifest"):
        prefix += bytes(8)
    return box(b"uuid", prefix + data, extended=extended)


def embed(format, credentials):
    if format == "HEIF":
        return HEIF_HEADER + heif_store(credentials, extended=True)
    if format == "AVIF":
        return HEIF_HEADER.replace(b"heic", b"avif") + heif_store(credentials)
    data = encode_image(Image.new("RGB", (2, 2)), format)
    if format == "JPEG":
        return data[:2] + jpeg_packet(credentials, 1) + data[2:]
    if format == "PNG":
        return data[:33] + png_chunk(b"caBX", credentials) + data[33:]
    chunk = b"C2PA" + struct.pack("<I", len(credentials)) + credentials + bytes(len(credentials) % 2)
    return data[:4] + struct.pack("<I", len(data) - 8 + len(chunk)) + data[8:] + chunk


@pytest.mark.parametrize("format", ["JPEG", "PNG", "WEBP", "HEIF", "AVIF"])
def test_inspect_embedded_credentials(format, tmp_path):
    data = embed(format, store(manifest("parent"), manifest("active", kind=b"c2um")))
    file = tmp_path / "signed"
    file.write_bytes(data)
    report = ImageMetadata.get_c2pa(file)
    assert file.read_bytes() == data
    fp = BytesIO(data)
    fp.seek(11)
    assert ImageMetadata.get_c2pa(fp) == report
    assert fp.tell() == 11
    assert fp.getvalue() == data
    assert report.active_manifest == "active"
    assert [(item.label, item.kind) for item in report.manifests] == [("parent", "standard"), ("active", "update")]
    active = report.manifests[-1]
    assert active.signer == ImageMetadata.C2PASigner(-7, (b"DER", b"CA!"))
    assert active.assertions == (ImageMetadata.C2PAAssertion("c2pa.actions", ASSERTION_UUID, ((b"json", ASSERTION_PAYLOAD),)),)


@pytest.mark.parametrize("extended", [False, True])
def test_jpeg_reassembles_only_matching_packets(extended):
    credentials = store(manifest("active"), extended=extended)
    header_size = 16 if extended else 8
    split = 65
    first = jpeg_packet(credentials[:split], 1)
    second = jpeg_packet(credentials[:header_size] + credentials[split:], 2)
    unrelated = jpeg_packet(superbox(b"json", "other", box(b"json", b"{}")), 1, instance=2)
    jpeg = encode_image(Image.new("RGB", (2, 2)), "JPEG")
    assert ImageMetadata.get_c2pa(BytesIO(jpeg[:2] + first + unrelated + second + jpeg[2:])).active_manifest == "active"
    with pytest.raises(ValueError, match="incomplete JPEG C2PA store"):
        ImageMetadata.get_c2pa(BytesIO(jpeg[:2] + first + jpeg[2:]))
    with pytest.raises(ValueError, match="invalid JPEG C2PA continuation"):
        ImageMetadata.get_c2pa(BytesIO(jpeg[:2] + first + jpeg_packet(credentials[:header_size] + credentials[split:], 3) + jpeg[2:]))


def test_heif_original_and_update_stores():
    original = heif_store(store(manifest("original")) + bytes(4), b"original")
    aux = heif_store(b"auxiliary", b"merkle")
    update = heif_store(store(manifest("updated", kind=b"c2um")), b"update")
    report = ImageMetadata.get_c2pa(BytesIO(HEIF_HEADER + original + aux + update))
    assert report.active_manifest == "updated"
    assert [item.label for item in report.manifests] == ["original", "updated"]


def test_legacy_unprotected_signer_and_compressed_manifest():
    legacy = b"\x84\x43\xa1\x01\x26\xa1\x67x5chain\x43DER\xf6\x40"
    compressed = superbox(b"c2cm", "compressed", box(b"brob", b"\x12\x34"))
    data = embed("PNG", store(manifest("legacy", signature=legacy), compressed))
    report = ImageMetadata.get_c2pa(BytesIO(data))
    assert report.active_manifest == "compressed"
    assert report.manifests[0].signer == ImageMetadata.C2PASigner(-7, (b"DER",))
    assert report.manifests[1] == ImageMetadata.C2PAManifest("compressed", "compressed", None, (), b"\x12\x34")


@pytest.mark.parametrize("format", ["JPEG", "PNG", "WEBP"])
def test_absent_credentials(format):
    data = encode_image(Image.new("RGB", (2, 2)), format)
    assert ImageMetadata.get_c2pa(BytesIO(data)) is None


@pytest.mark.parametrize(
    ("data", "error"),
    [
        (HEIF_HEADER + heif_store(b"auxiliary", b"merkle"), None),
        (HEIF_HEADER + heif_store(store(manifest("active"))) * 2, "duplicate C2PA store"),
        (HEIF_HEADER + heif_store(store(manifest("active"))[:-1]), "truncated metadata box"),
        (HEIF_HEADER + heif_store(store(manifest("active", signature=b"\xd2\x84"))), "invalid C2PA COSE"),
    ],
)
def test_heif_absence_and_malformed_credentials(data, error):
    fp = BytesIO(data)
    fp.seek(5)
    if error is None:
        assert ImageMetadata.get_c2pa(fp) is None
    else:
        with pytest.raises(ValueError, match=error):
            ImageMetadata.get_c2pa(fp)
    assert fp.tell() == 5
