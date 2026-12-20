"""Geometry fingerprints for Roblox meshes.

Roblox re-processes v7 meshes before caching them (new LOD chain, different
face layout and byte length), so a downloaded mesh and its cached copy share
no bytes worth comparing. They do share their vertices: the vertex count and
the bounding box survive processing. ``mesh_signature`` reduces a mesh to that
pair so the cached copy of an asset can be found by shape.
"""

from __future__ import annotations

import logging
import struct

log = logging.getLogger(__name__)

# Bounding-box tolerance in studs when comparing two signatures
EXTENT_TOLERANCE = 0.01

type MeshSignature = tuple[int, tuple[float, float, float]]


def _extent(points) -> tuple[float, float, float]:
    xs = points[0::3]
    ys = points[1::3]
    zs = points[2::3]
    return (
        round(max(xs) - min(xs), 4),
        round(max(ys) - min(ys), 4),
        round(max(zs) - min(zs), 4),
    )


def _draco_signature(data: bytes) -> MeshSignature | None:
    start = data.find(b'DRACO')
    if start < 0:
        return None
    try:
        import DracoPy  # pyright: ignore[reportMissingTypeStubs]

        mesh = DracoPy.decode(data[start:])
    except Exception as exc:  # Corrupt or unsupported Draco stream
        log.debug('Draco decode failed: %s', exc)
        return None
    points = mesh.points
    count = len(points)
    if not count:
        return None
    flat = [float(v) for row in points for v in row]
    return count, _extent(flat)


def _raw_signature(data: bytes, count: int, stride: int, offset: int) -> MeshSignature | None:
    end = offset + count * stride
    if count <= 0 or end > len(data):
        return None
    flat: list[float] = []
    for index in range(count):
        flat.extend(struct.unpack_from('<3f', data, offset + index * stride))
    return count, _extent(flat)


def mesh_signature(body: bytes) -> MeshSignature | None:
    """Return (vertex count, bounding-box extent) for a Roblox mesh, or None."""
    if not body.startswith(b'version '):
        return None
    try:
        newline = body.index(b'\n')
        version = body[8:newline].strip()
        if version[:1] in (b'5', b'6', b'7'):
            pos = newline + 1
            while pos + 16 <= len(body):
                name = body[pos : pos + 8]
                chunk_version, size = struct.unpack_from('<II', body, pos + 8)
                data = body[pos + 16 : pos + 16 + size]
                pos += 16 + size
                if name != b'COREMESH':
                    continue
                if chunk_version == 2:
                    return _draco_signature(data)
                count = struct.unpack_from('<I', data, 0)[0]
                return _raw_signature(data, count, 40, 4)
            return None
        if version[:1] in (b'2', b'3', b'4'):
            head = newline + 1
            if version[:1] == b'4':
                count = struct.unpack_from('<I', body, head + 4)[0]
                header_size = struct.unpack_from('<H', body, head)[0]
                return _raw_signature(body, count, 40, head + header_size)
            header_size, vertex_size, _face_size, count = struct.unpack_from('<HBBI', body, head)
            return _raw_signature(body, count, vertex_size, head + header_size)
    except (ValueError, struct.error) as exc:
        log.debug('Mesh header parse failed: %s', exc)
    return None


def signatures_match(a: MeshSignature, b: MeshSignature) -> bool:
    """True when two signatures describe the same vertex set."""
    if a[0] != b[0]:
        return False
    return all(abs(x - y) <= EXTENT_TOLERANCE for x, y in zip(a[1], b[1], strict=True))
