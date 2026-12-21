"""Work out the ``rbx-storage`` row Roblox caches a CDN download under.

Roblox names each row of its cache after the request that filled it, not after
the bytes it holds:

    BLAKE3( md5_hex(url + asset type name) + salt )[:16]

``url`` is the CDN address in its canonical form, ``https://cN.rbxcdn.com/<hash>``,
whichever host actually served it, and N follows from the hash. The salt is a
constant of the client, so a row has the same id on every PC and can be filled
in before the game ever asks for it.
"""

from __future__ import annotations

import hashlib
import re
import struct

TEXTURE_PACK_TYPE_ID = 63

_KEY_SALT = b'Roblox-2004-2021'
_CDN_SHARDS = 8
_CDN_HASH_RE = re.compile(r'[0-9a-f]{32}')

# How the client spells the ``roblox-assettypeid`` values in its keys. Only types
# checked against a real cache are listed
_TYPE_NAMES = {
    1: 'Image',
    3: 'Audio',
    4: 'Mesh',
    24: 'Animation',
    39: 'SolidModel',
    TEXTURE_PACK_TYPE_ID: 'TexturePack',
}


# --------------------------------------------------------------------------- #
# BLAKE3 of one block (keys are 48 bytes; avoids a native dependency).         #
# --------------------------------------------------------------------------- #

_IV = (
    0x6A09E667,
    0xBB67AE85,
    0x3C6EF372,
    0xA54FF53A,
    0x510E527F,
    0x9B05688C,
    0x1F83D9AB,
    0x5BE0CD19,
)
_PERMUTATION = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
_MIXES = (
    (0, 4, 8, 12),
    (1, 5, 9, 13),
    (2, 6, 10, 14),
    (3, 7, 11, 15),
    (0, 5, 10, 15),
    (1, 6, 11, 12),
    (2, 7, 8, 13),
    (3, 4, 9, 14),
)
_BLOCK_BYTES = 64
_ROUNDS = 7
# CHUNK_START | CHUNK_END | ROOT: the block is the whole message
_SINGLE_BLOCK_FLAGS = 1 | 2 | 8
_MASK = 0xFFFFFFFF


def _rotr(value: int, count: int) -> int:
    return ((value >> count) | (value << (32 - count))) & _MASK


def blake3_block(data: bytes) -> bytes:
    """Return the 32-byte BLAKE3 digest of at most 64 bytes."""
    if len(data) > _BLOCK_BYTES:
        message = f'BLAKE3 input of {len(data)} bytes does not fit one block'
        raise ValueError(message)
    words = list(struct.unpack('<16I', data.ljust(_BLOCK_BYTES, b'\x00')))
    state = [*_IV, *_IV[:4], 0, 0, len(data), _SINGLE_BLOCK_FLAGS]
    for _ in range(_ROUNDS):
        for index, (a, b, c, d) in enumerate(_MIXES):
            state[a] = (state[a] + state[b] + words[2 * index]) & _MASK
            state[d] = _rotr(state[d] ^ state[a], 16)
            state[c] = (state[c] + state[d]) & _MASK
            state[b] = _rotr(state[b] ^ state[c], 12)
            state[a] = (state[a] + state[b] + words[2 * index + 1]) & _MASK
            state[d] = _rotr(state[d] ^ state[a], 8)
            state[c] = (state[c] + state[d]) & _MASK
            state[b] = _rotr(state[b] ^ state[c], 7)
        words = [words[source] for source in _PERMUTATION]
    return struct.pack('<8I', *(state[i] ^ state[i + 8] for i in range(8)))


# --------------------------------------------------------------------------- #
# Keys.                                                                        #
# --------------------------------------------------------------------------- #


def _cdn_shard(cdn_hash: str) -> int:
    """Return which of Roblox's CDN hosts serves a content hash."""
    shard = 31
    for char in cdn_hash:
        shard ^= ord(char)
    return shard % _CDN_SHARDS


def content_entry_id(cdn_hash: str, asset_type_id: int) -> str | None:
    """Return the cache row id of one CDN download.

    Parameters
    ----------
    cdn_hash:
        Last path segment of the CDN URL asset-delivery redirects to.
    asset_type_id:
        The ``roblox-assettypeid`` sent with that redirect.

    Returns
    -------
    str | None
        The row id in hex, or None when the hash or type is not one Fleasion
        knows the key of.
    """
    name = _TYPE_NAMES.get(asset_type_id)
    cdn_hash = cdn_hash.lower()
    if name is None or _CDN_HASH_RE.fullmatch(cdn_hash) is None:
        return None
    request = f'https://c{_cdn_shard(cdn_hash)}.rbxcdn.com/{cdn_hash}{name}'
    digest = hashlib.md5(request.encode('ascii')).hexdigest()
    return blake3_block(digest.encode('ascii') + _KEY_SALT)[:16].hex()
