"""Encryption at rest with the cipher zorvex.json's ``encryption.path`` names: a LangGraph ``CipherProtocol``.

It seals the checkpointer's data, through LangGraph's ``EncryptedSerializer``, and the server's
own copies of run input and thread state, through ``Sealed`` columns. Data written before a
cipher was set stays readable. ``aes_gcm`` is the built-in cipher.
"""

import base64
import json
import os
from typing import Any, Protocol, runtime_checkable

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from zorvex_api.core.serializers import to_jsonable
from zorvex_api.settings import settings

# The envelope a sealed JSON value is stored in: the cipher's name, and the base64 of its ciphertext.
_SEALED = "$sealed"


@runtime_checkable
class Cipher(Protocol):
    """LangGraph's ``CipherProtocol``: what seals data at rest."""

    def encrypt(self, plaintext: bytes) -> tuple[str, bytes]: ...

    def decrypt(self, ciphername: str, ciphertext: bytes) -> bytes: ...


_cipher: Cipher | None = None


def cipher() -> Cipher | None:
    """The cipher data is sealed with; None while encryption is off."""
    return _cipher


def use(value: Cipher | None) -> None:
    """Seal data with *value* from now on; None turns encryption off."""
    global _cipher
    _cipher = value


def seal(value: Any) -> Any:
    """*value* as the JSON envelope that stores it sealed; as it is while encryption is off."""
    if _cipher is None or value is None:
        return value
    name, ciphertext = _cipher.encrypt(json.dumps(value, default=to_jsonable).encode())
    return {_SEALED: name, "data": base64.b64encode(ciphertext).decode()}


def unseal(value: Any) -> Any:
    """The JSON value a sealed envelope holds; anything else as it is."""
    if not (isinstance(value, dict) and _SEALED in value):
        return value
    if _cipher is None:
        raise RuntimeError("Found data sealed at rest, but zorvex.json sets no encryption")
    return json.loads(_cipher.decrypt(value[_SEALED], base64.b64decode(value["data"])))


class AesGcm:
    """AES-GCM under rotating keys: each ciphertext names the key that sealed it, and the first key seals."""

    def __init__(self, keys: dict[str, bytes]) -> None:
        if not keys:
            raise ValueError("AES-GCM needs at least one key")
        self._keys = {key_id: AESGCM(key) for key_id, key in keys.items()}
        self._current = next(iter(keys))

    def encrypt(self, plaintext: bytes) -> tuple[str, bytes]:
        nonce = os.urandom(12)
        return f"aesgcm:{self._current}", nonce + self._keys[self._current].encrypt(nonce, plaintext, None)

    def decrypt(self, ciphername: str, ciphertext: bytes) -> bytes:
        name, _, key_id = ciphername.partition(":")
        if name != "aesgcm" or key_id not in self._keys:
            raise ValueError(f"No key in ZORVEX_ENCRYPTION_KEYS opens {ciphername!r}")
        return self._keys[key_id].decrypt(ciphertext[:12], ciphertext[12:], None)


def aes_gcm() -> AesGcm:
    """The built-in cipher: AES-GCM under ZORVEX_ENCRYPTION_KEYS.

    The keys are ``id:base64-key`` pairs, comma-separated, each 16, 24 or 32 bytes;
    the first seals new data. A retired key stays listed until nothing it sealed remains.
    """
    secret = settings.encryption.ZORVEX_ENCRYPTION_KEYS
    keys: dict[str, bytes] = {}
    for item in (part.strip() for part in (secret.get_secret_value() if secret else "").split(",")):
        if not item:
            continue
        key_id, sep, key = item.partition(":")
        if not sep or not key_id:
            raise ValueError("ZORVEX_ENCRYPTION_KEYS entries are 'id:base64-key'")
        keys[key_id] = base64.b64decode(key)
    return AesGcm(keys)
