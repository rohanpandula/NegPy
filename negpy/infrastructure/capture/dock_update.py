"""Safe, manifest-driven Lento Dock firmware updater.

This module is the policy layer above :mod:`negpy.infrastructure.capture.stm32_boot`:

* fetch a signed-ish release manifest over HTTPS (opener injectable);
* select the image for the Dock model (``035`` or ``120``);
* compare semantic versions and refuse downgrades unless forced;
* cap downloads and verify SHA-256 (and optionally an Ed25519/minisign
  signature) *before* touching flash;
* orchestrate enter-bootloader -> chip check -> erase -> write+verify -> GO,
  and always try to return the Dock to its application on failure.

The live manifest stores model images under the short aliases ``35``/``120``;
the parser also accepts ``035``, direct ``url_035`` style fields, URL strings,
and per-model mappings.  Only ``sha256`` is mandatory per image, matching the
current manifest.  Pinning a public key makes a manifest signature mandatory;
without a pinned key SHA-256 remains the integrity check.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from contextlib import closing
from dataclasses import dataclass, field
from typing import Any

from negpy.infrastructure.capture.stm32_boot import (
    FLASH_BASE,
    Stm32BootConfig,
    Stm32Bootloader,
)

USER_AGENT = "NegPy-Dock-Updater/1"
DEFAULT_MANIFEST_URL = "https://dl.lento.fun/releases.json"
DEFAULT_MAX_MANIFEST_BYTES = 1 * 1024 * 1024
DEFAULT_MAX_IMAGE_BYTES = 4 * 1024 * 1024
DEFAULT_MAX_SIGNATURE_BYTES = 16 * 1024
DEFAULT_TIMEOUT = 30.0
DEFAULT_CHIP_IDS = (0x0431, 0x04)  # STM32F411xC/E product id
# Tauri minisign update key embedded by Dock Connect; used when a manifest signature is present.
LENTO_UPDATE_PUBLIC_KEY = "RWS1Oh2axbAyO4l4Tr1AF8y+Fk/YBXIGeFhmQ18RV7zymUg9qgK+/z0u"
MODEL_ALIASES: dict[str, tuple[str, ...]] = {
    "035": ("035", "35", "0.35", "35mm"),
    "120": ("120", "120mm"),
}

_SEMVER_RE = re.compile(r"^[vV]?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+([0-9A-Za-z.-]+))?$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_MODEL_KEYS = ("images", "builds", "models", "files", "links")
_ED25519_Q = 2**255 - 19
_ED25519_L = 2**252 + 27742317777372353535851937790883648493
_ED25519_D = (-121665 * pow(121666, _ED25519_Q - 2, _ED25519_Q)) % _ED25519_Q
_ED25519_IDENTITY = (0, 1, 1, 0)


class FirmwareUpdateError(Exception):
    """Base class for updater failures."""


class ManifestError(FirmwareUpdateError):
    """The manifest is missing, malformed, or lacks this model."""


class VersionError(FirmwareUpdateError):
    """A version string is not semantic versioning."""


class DownloadError(FirmwareUpdateError):
    """A manifest, image, or signature download failed or exceeded its cap."""


class IntegrityError(FirmwareUpdateError):
    """SHA-256, size, or signature verification failed."""


class SignatureError(IntegrityError):
    """A public-key signature is malformed or does not verify."""


class ChipMismatchError(FirmwareUpdateError):
    """The attached MCU is not one this updater is willing to flash."""


class DockUpdateError(FirmwareUpdateError):
    """Flashing failed.  ``restored`` says whether recovery was attempted."""

    def __init__(self, message: str, *, restored: bool = False) -> None:
        super().__init__(message)
        self.restored = restored


@dataclass(frozen=True)
class PublicKey:
    """A pinned Ed25519 key, optionally with a minisign key id."""

    key: bytes
    key_id: bytes = b""
    algorithm: bytes = b"Ed"

    def __post_init__(self) -> None:
        if len(self.key) != 32:
            raise ValueError("an Ed25519 public key is exactly 32 bytes")
        if len(self.key_id) not in (0, 8):
            raise ValueError("key id must be empty or 8 bytes")


@dataclass(frozen=True)
class FirmwareImage:
    """One model-specific firmware release."""

    version: str
    model: str
    url: str
    sha256: str
    size: int | None = None
    date: str = ""
    notes: str = ""
    mcu: str = ""
    signature: str = ""
    signature_url: str = ""

    @property
    def has_signature(self) -> bool:
        return bool(self.signature or self.signature_url)


@dataclass(frozen=True)
class UpdatePlan:
    """Result of checking without flashing."""

    current_version: str
    image: FirmwareImage
    update_available: bool
    reason: str
    warnings: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class PreparedFirmware:
    """A downloaded image that has passed size and integrity checks."""

    image: FirmwareImage
    payload: bytes
    signature: str = ""


@dataclass(frozen=True)
class UpdateResult:
    """Outcome of :meth:`DockUpdater.update`."""

    status: str
    plan: UpdatePlan | None = None
    bytes_written: int = 0
    restored: bool = False


ProgressCallback = Callable[[str, int, int], None]
Opener = Callable[..., Any]


# --------------------------------------------------------------------- versions
def parse_version(value: str) -> tuple[int, int, int, tuple[str, ...]]:
    """Parse a semver string into a comparable tuple."""

    match = _SEMVER_RE.match(value.strip())
    if not match:
        raise VersionError(f"not a semantic version: {value!r}")
    core = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
    prerelease = tuple(part for part in (match.group(4) or "").split(".") if part)
    return (*core, prerelease)


def compare_versions(left: str, right: str) -> int:
    """Return -1/0/1 using SemVer 2.0 precedence (build metadata ignored)."""

    a = parse_version(left)
    b = parse_version(right)
    if a[:3] != b[:3]:
        return -1 if a[:3] < b[:3] else 1
    apre, bpre = a[3], b[3]
    if not apre and not bpre:
        return 0
    if not apre:
        return 1
    if not bpre:
        return -1
    for a_part, b_part in zip(apre, bpre):
        if a_part == b_part:
            continue
        a_num, b_num = a_part.isdigit(), b_part.isdigit()
        if a_num and b_num:
            return -1 if int(a_part) < int(b_part) else 1
        if a_num != b_num:
            return -1 if a_num else 1
        return -1 if a_part < b_part else 1
    if len(apre) == len(bpre):
        return 0
    return -1 if len(apre) < len(bpre) else 1


def is_newer(candidate: str, current: str) -> bool:
    return compare_versions(candidate, current) > 0


# ----------------------------------------------------------------------- models
def normalize_model(value: Any) -> str:
    text = str(value).strip().lower()
    if text.endswith("mm"):
        text = text[:-2]
    text = text.strip()
    if text in {"35", "035", "0.35"}:
        return "035"
    if text in {"120", "120mm"}:
        return "120"
    return text


def _model_aliases(model: str) -> tuple[str, ...]:
    aliases = MODEL_ALIASES.get(model, ())
    return aliases or (model,)


def _lookup_model(mapping: Mapping[str, Any], model: str) -> tuple[Any, str] | None:
    for key, value in mapping.items():
        if normalize_model(key) == model:
            return value, str(key)
    aliases = {alias.casefold() for alias in _model_aliases(model)}
    for key, value in mapping.items():
        if str(key).strip().casefold() in aliases:
            return value, str(key)
    return None


def _field_for_model(entry: Mapping[str, Any], prefix: str, model: str) -> Any:
    for key in (f"{prefix}_{model}", f"{prefix}{model}"):
        if key in entry:
            return entry[key]
    for alias in _model_aliases(model):
        for key in (f"{prefix}_{alias}", f"{prefix}{alias}"):
            if key in entry:
                return entry[key]
    for field_name in (f"{prefix}s", f"{prefix}_by_model"):
        mapping = entry.get(field_name)
        if isinstance(mapping, Mapping):
            found = _lookup_model(mapping, model)
            if found is not None:
                return found[0]
    return None


# ----------------------------------------------------------------- manifset I/O
def _validate_url(url: Any, *, allow_http: bool) -> str:
    if not isinstance(url, str) or not url.strip():
        raise ManifestError("image URL is missing")
    value = url.strip()
    scheme = urllib.parse.urlsplit(value).scheme.lower()
    allowed = {"https"} | ({"http"} if allow_http else set())
    if scheme not in allowed:
        raise ManifestError(f"unsupported URL scheme {scheme or '(none)'!r}: {value}")
    return value


def _validate_sha256(value: Any) -> str:
    if not isinstance(value, str) or not _SHA256_RE.match(value.strip()):
        raise ManifestError("sha256 must be 64 hexadecimal characters")
    return value.strip().lower()


def _as_str(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _image_from_value(
    value: Any,
    *,
    parent: Mapping[str, Any],
    model: str,
    default_version: str,
    allow_http: bool,
) -> FirmwareImage:
    """Build an image from a URL string or a per-model mapping."""

    if isinstance(value, str):
        entry: Mapping[str, Any] = {"url": value}
    elif isinstance(value, Mapping):
        entry = value
    else:
        raise ManifestError(f"image entry for model {model} is not an object or URL")

    url = _field_for_model(entry, "url", model)
    if url is None:
        url = entry.get("url")
    sha = _field_for_model(entry, "sha256", model)
    if sha is None:
        sha = entry.get("sha256")
    if sha is None:
        sha = _field_for_model(parent, "sha256", model)
    if sha is None:
        sha = parent.get("sha256")
    size = _field_for_model(entry, "size", model)
    if size is None:
        size = entry.get("size")
    if size is None:
        size = _field_for_model(parent, "size", model)
    if size is None:
        size = parent.get("size")

    signature = entry.get("signature", entry.get("sig", ""))
    signature_url = entry.get("signature_url", entry.get("sig_url", ""))
    if not signature:
        signature = parent.get("signature", parent.get("sig", ""))
    if not signature_url:
        signature_url = parent.get("signature_url", parent.get("sig_url", ""))

    if size is not None:
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ManifestError(f"invalid image size: {size!r}")

    version = _as_str(entry.get("version")) or default_version
    if not version:
        raise ManifestError("image has no version")
    parse_version(version)

    return FirmwareImage(
        version=version.lstrip("vV") if version[:1].lower() == "v" else version,
        model=model,
        url=_validate_url(url, allow_http=allow_http),
        sha256=_validate_sha256(sha),
        size=size,
        date=_as_str(entry.get("date", parent.get("date", ""))),
        notes=_as_str(entry.get("notes", parent.get("notes", ""))),
        mcu=_as_str(entry.get("mcu", parent.get("mcu", ""))),
        signature=_as_str(signature),
        signature_url=_validate_url(signature_url, allow_http=allow_http) if signature_url else "",
    )


def parse_manifest(
    payload: bytes | str | Mapping[str, Any],
    model: str,
    *,
    channel: str = "stable",
    allow_http: bool = False,
) -> FirmwareImage:
    """Select and validate a firmware image from a release manifest.

    The current live shape is ``firmware.stable.images["35"|"120"]`` with
    ``url``/``sha256``.  Aliases, direct per-model fields, and URL strings are
    accepted so minor server-side reshapes do not brick the updater.
    """

    canonical = normalize_model(model)
    if not canonical:
        raise ManifestError("model is required")
    if isinstance(payload, Mapping):
        document: Any = payload
    else:
        try:
            document = json.loads(payload)
        except (ValueError, TypeError) as exc:
            raise ManifestError(f"manifest is not valid JSON: {exc}") from exc
    if not isinstance(document, Mapping):
        raise ManifestError("manifest root must be an object")

    firmware = document.get("firmware")
    if not isinstance(firmware, Mapping):
        raise ManifestError("manifest has no firmware section")
    release = firmware.get(channel)
    if not isinstance(release, Mapping):
        raise ManifestError(f"manifest has no firmware.{channel} release")
    default_version = _as_str(release.get("version"))
    if not default_version:
        raise ManifestError("release has no version")
    parse_version(default_version)

    found: tuple[Any, str] | None = None
    for key in _MODEL_KEYS:
        mapping = release.get(key)
        if isinstance(mapping, Mapping):
            found = _lookup_model(mapping, canonical)
            if found is not None:
                break
        elif isinstance(mapping, list):
            for item in mapping:
                if isinstance(item, Mapping) and normalize_model(item.get("model", "")) == canonical:
                    found = (item, canonical)
                    break
            if found is not None:
                break

    if found is None:
        direct = release.get(canonical)
        if direct is None:
            for alias in _model_aliases(canonical):
                if alias in release:
                    direct = release[alias]
                    break
        if direct is not None:
            found = (direct, canonical)

    if found is None:
        url = _field_for_model(release, "url", canonical)
        sha = _field_for_model(release, "sha256", canonical)
        if url is not None or sha is not None:
            merged = dict(release)
            merged.update({"url": url, "sha256": sha})
            size = _field_for_model(release, "size", canonical)
            if size is not None:
                merged["size"] = size
            found = (merged, canonical)

    if found is None:
        available: list[str] = []
        for key in _MODEL_KEYS:
            mapping = release.get(key)
            if isinstance(mapping, Mapping):
                available.extend(str(item) for item in mapping)
        raise ManifestError(
            f"release {default_version} has no image for model {canonical}"
            + (f" (available: {', '.join(sorted(set(available)))})" if available else "")
        )

    value, _ = found
    return _image_from_value(
        value,
        parent=release,
        model=canonical,
        default_version=default_version,
        allow_http=allow_http,
    )


# ------------------------------------------------------------ signature checking
def _b64decode(value: str, what: str) -> bytes:
    try:
        return base64.b64decode(value.strip(), validate=True)
    except (ValueError, TypeError) as exc:
        raise SignatureError(f"invalid base64 {what}") from exc


def parse_public_key(value: str | bytes | PublicKey) -> PublicKey:
    """Parse a pinned key from raw bytes/hex/base64 or minisign public-key text."""

    if isinstance(value, PublicKey):
        return value
    if isinstance(value, bytes):
        if len(value) == 32:
            return PublicKey(key=value)
        try:
            value = value.decode("ascii")
        except UnicodeDecodeError as exc:
            raise SignatureError("public key is not text or 32 raw bytes") from exc
    text = value.strip()
    if "untrusted comment:" in text:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        try:
            blob = _b64decode(lines[lines.index(next(line for line in lines if line.startswith("untrusted comment:"))) + 1], "public key")
        except (IndexError, StopIteration) as exc:
            raise SignatureError("malformed minisign public key") from exc
        if len(blob) != 42 or blob[:2] not in (b"Ed", b"ED"):
            raise SignatureError("malformed minisign public key")
        return PublicKey(key=blob[10:], key_id=blob[2:10], algorithm=blob[:2])
    if re.fullmatch(r"[0-9a-fA-F]{64}", text):
        return PublicKey(key=bytes.fromhex(text))
    raw = _b64decode(text, "public key")
    if len(raw) == 32:
        return PublicKey(key=raw)
    if len(raw) == 42 and raw[:2] in (b"Ed", b"ED"):
        return PublicKey(key=raw[10:], key_id=raw[2:10], algorithm=raw[:2])
    raise SignatureError("public key must be 32 bytes, hex, base64, or a minisign key")


def _parse_signature(value: str, key: PublicKey) -> tuple[bytes, bytes, str]:
    """Return (signature, key id, trusted comment) from raw or minisign text."""

    text = value.strip()
    signature: bytes | None = None
    key_id = b""
    comment = ""
    if "untrusted comment:" in text:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        try:
            start = next(index for index, line in enumerate(lines) if line.startswith("untrusted comment:"))
            blob = _b64decode(lines[start + 1], "signature")
        except (IndexError, StopIteration) as exc:
            raise SignatureError("malformed minisign signature") from exc
        if len(blob) != 74 or blob[:2] not in (b"Ed", b"ED"):
            raise SignatureError("malformed minisign signature")
        if key.algorithm and blob[:2] != key.algorithm:
            raise SignatureError("signature algorithm does not match the pinned key")
        signature, key_id = blob[10:], blob[2:10]
        if key.key_id and key_id != key.key_id:
            raise SignatureError("signature key id does not match the pinned key")
        for index in range(start + 2, len(lines)):
            if lines[index].startswith("trusted comment:"):
                comment = lines[index][len("trusted comment:") :].strip()
                if index + 1 < len(lines):
                    global_sig = _b64decode(lines[index + 1], "global signature")
                    if len(global_sig) != 64:
                        raise SignatureError("malformed minisign global signature")
                    _verify_ed25519(key.key, global_sig, signature + comment.encode())
                break
    elif re.fullmatch(r"[0-9a-fA-F]{128}", text):
        signature = bytes.fromhex(text)
    else:
        signature = _b64decode(text, "signature")
    if len(signature) != 64:
        raise SignatureError("signature must be 64 bytes")
    return signature, key_id, comment


# ---- minimal RFC 8032 Ed25519 verification (avoids a hard cryptography dep) --
def _ed_add(p: tuple[int, int, int, int], q: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x1, y1, z1, t1 = p
    x2, y2, z2, t2 = q
    a = (y1 - x1) * (y2 - x2) % _ED25519_Q
    b = (y1 + x1) * (y2 + x2) % _ED25519_Q
    c = t1 * 2 * _ED25519_D * t2 % _ED25519_Q
    d = z1 * 2 * z2 % _ED25519_Q
    e, f, g, h = b - a, d - c, d + c, b + a
    return (e * f % _ED25519_Q, g * h % _ED25519_Q, f * g % _ED25519_Q, e * h % _ED25519_Q)


def _ed_double(p: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x, y, z, _ = p
    a = x * x % _ED25519_Q
    b = y * y % _ED25519_Q
    c = 2 * z * z % _ED25519_Q
    h = -a - b
    e = (x + y) * (x + y) - a - b
    g = b - a
    f = g - c
    return (e * f % _ED25519_Q, g * h % _ED25519_Q, f * g % _ED25519_Q, e * h % _ED25519_Q)


def _ed_scalar_mult(point: tuple[int, int, int, int], scalar: int) -> tuple[int, int, int, int]:
    result = _ED25519_IDENTITY
    while scalar:
        if scalar & 1:
            result = _ed_add(result, point)
        point = _ed_double(point)
        scalar >>= 1
    return result


def _ed_decode(raw: bytes) -> tuple[int, int, int, int] | None:
    if len(raw) != 32:
        return None
    y = int.from_bytes(raw, "little") & ((1 << 255) - 1)
    sign = raw[31] >> 7
    u = (y * y - 1) % _ED25519_Q
    v = (_ED25519_D * y * y + 1) % _ED25519_Q
    x2 = u * pow(v, _ED25519_Q - 2, _ED25519_Q) % _ED25519_Q
    x = pow(x2, (_ED25519_Q + 3) // 8, _ED25519_Q)
    if (x * x - x2) % _ED25519_Q:
        x = x * pow(2, (_ED25519_Q - 1) // 4, _ED25519_Q) % _ED25519_Q
    if (x * x - x2) % _ED25519_Q:
        return None
    if (x & 1) != sign:
        x = _ED25519_Q - x
    return (x, y, 1, x * y % _ED25519_Q)


def _ed_encode(point: tuple[int, int, int, int]) -> bytes:
    x, y, z, _ = point
    inverse = pow(z, _ED25519_Q - 2, _ED25519_Q)
    x, y = x * inverse % _ED25519_Q, y * inverse % _ED25519_Q
    return (y | ((x & 1) << 255)).to_bytes(32, "little")


def _verify_ed25519(public_key: bytes, signature: bytes, message: bytes) -> None:
    if len(public_key) != 32 or len(signature) != 64:
        raise SignatureError("Ed25519 key or signature has the wrong length")
    public = _ed_decode(public_key)
    r_point = _ed_decode(signature[:32])
    if public is None or r_point is None:
        raise SignatureError("invalid Ed25519 point")
    s = int.from_bytes(signature[32:], "little")
    if s >= _ED25519_L:
        raise SignatureError("Ed25519 signature scalar is out of range")
    h = int.from_bytes(hashlib.sha512(signature[:32] + public_key + message).digest(), "little") % _ED25519_L
    base = _ed_decode(bytes.fromhex("58" + "66" * 31))
    assert base is not None
    left = _ed_scalar_mult(base, s)
    right = _ed_add(r_point, _ed_scalar_mult(public, h))
    if _ed_encode(left) != _ed_encode(right):
        raise SignatureError("Ed25519 signature does not verify")


def verify_signature(public_key: PublicKey | str | bytes, payload: bytes, signature_text: str) -> None:
    """Verify a raw Ed25519 or minisign signature over ``payload``.

    A minisign ``Ed`` signature is verified against BLAKE2b-512(payload), and
    its trusted comment/global signature is checked as well.
    """

    key = parse_public_key(public_key)
    signature, _, _ = _parse_signature(signature_text, key)
    text = signature_text.strip()
    if "untrusted comment:" in text:
        blob = _b64decode([line.strip() for line in text.splitlines() if line.strip()][1], "signature")
        message = hashlib.blake2b(payload, digest_size=64).digest() if blob[:2] == b"Ed" else payload
    else:
        message = payload  # raw RFC 8032 signature over the payload itself
    _verify_ed25519(key.key, signature, message)


# ------------------------------------------------------------------------ updater
class DockUpdater:
    """Check, verify, and flash Dock firmware through an injected serial factory.

    ``current_version`` is the version reported by the running Dock (the
    caller's ``VER`` query).  ``model`` is the Dock model (``035``/``120``).
    The serial factory is only invoked after the manifest, download, SHA-256,
    and (when pinned) signature checks have passed.
    """

    def __init__(
        self,
        serial_factory: Callable[[], Any],
        *,
        model: str,
        current_version: str,
        manifest_url: str = DEFAULT_MANIFEST_URL,
        channel: str = "stable",
        opener: Opener = urllib.request.urlopen,
        public_key: PublicKey | str | bytes | None = None,
        require_signature: bool | None = None,
        max_manifest_bytes: int = DEFAULT_MAX_MANIFEST_BYTES,
        max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
        max_signature_bytes: int = DEFAULT_MAX_SIGNATURE_BYTES,
        timeout: float = DEFAULT_TIMEOUT,
        boot_config: Stm32BootConfig | None = None,
        flash_base: int = FLASH_BASE,
        allowed_chip_ids: Iterable[int] | None = DEFAULT_CHIP_IDS,
        progress: ProgressCallback | None = None,
        allow_http: bool = False,
    ) -> None:
        normalized = normalize_model(model)
        if normalized not in MODEL_ALIASES:
            raise ValueError(f"unsupported Dock model: {model!r}")
        parse_version(current_version)
        if max_manifest_bytes < 1 or max_image_bytes < 1 or max_signature_bytes < 1:
            raise ValueError("download caps must be positive")
        self.serial_factory = serial_factory
        self.model = normalized
        self.current_version = current_version
        self.manifest_url = _validate_url(manifest_url, allow_http=allow_http)
        self.channel = channel
        self.opener = opener
        self.public_key = parse_public_key(public_key) if public_key is not None else None
        self.require_signature = self.public_key is not None if require_signature is None else require_signature
        self.max_manifest_bytes = max_manifest_bytes
        self.max_image_bytes = max_image_bytes
        self.max_signature_bytes = max_signature_bytes
        self.timeout = timeout
        self.boot_config = boot_config or Stm32BootConfig()
        self.flash_base = flash_base
        self.allowed_chip_ids = tuple(allowed_chip_ids) if allowed_chip_ids is not None else None
        self.progress = progress
        self.allow_http = allow_http

    # ---------------------------------------------------------------- downloads
    def _open(self, url: str) -> Any:
        target: Any = url
        if self.opener is urllib.request.urlopen:
            target = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            return self.opener(target, timeout=self.timeout)
        except TypeError:
            return self.opener(target)

    def _fetch(self, url: str, cap: int, what: str) -> bytes:
        try:
            with closing(self._open(url)) as response:
                headers = getattr(response, "headers", None)
                declared = headers.get("Content-Length") if headers is not None else None
                if declared is not None:
                    try:
                        if int(declared) > cap:
                            raise DownloadError(f"{what} is {declared} bytes, over the {cap}-byte cap")
                    except (TypeError, ValueError):
                        pass
                chunks: list[bytes] = []
                total = 0
                while True:
                    chunk = response.read(64 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > cap:
                        raise DownloadError(f"{what} exceeds the {cap}-byte cap")
                    chunks.append(chunk)
                return b"".join(chunks)
        except DownloadError:
            raise
        except Exception as exc:
            raise DownloadError(f"could not download {what} from {url}: {exc}") from exc

    def _progress(self, stage: str, done: int, total: int) -> None:
        if self.progress is None:
            return
        try:
            self.progress(stage, done, total)
        except Exception:
            pass

    # ------------------------------------------------------------------- checks
    def check(self, *, force: bool = False) -> UpdatePlan:
        """Fetch the manifest and decide whether this Dock should be updated."""

        manifest = self._fetch(self.manifest_url, self.max_manifest_bytes, "release manifest")
        image = parse_manifest(manifest, self.model, channel=self.channel, allow_http=self.allow_http)
        if image.size is not None and image.size > self.max_image_bytes:
            raise ManifestError(f"image size {image.size} exceeds the {self.max_image_bytes}-byte cap")
        if self.require_signature and not image.has_signature:
            raise ManifestError("a pinned public key requires a manifest signature")
        warnings: list[str] = []
        if image.has_signature and self.public_key is None:
            warnings.append("manifest has a signature but no public key is pinned; SHA-256 only")
        if image.mcu and "stm32f411" not in image.mcu.lower():
            warnings.append(f"manifest MCU {image.mcu!r} is not STM32F411")
        if force:
            available, reason = True, "forced"
        elif is_newer(image.version, self.current_version):
            available, reason = True, "newer"
        else:
            available, reason = False, "current version is up to date"
        return UpdatePlan(
            current_version=self.current_version,
            image=image,
            update_available=available,
            reason=reason,
            warnings=tuple(warnings),
        )

    def prepare(self, image: FirmwareImage) -> PreparedFirmware:
        """Download and fully verify ``image`` before any flash access."""

        signature = image.signature
        if image.signature_url:
            signature = self._fetch(image.signature_url, self.max_signature_bytes, "firmware signature").decode("ascii", "strict")
        payload = self._fetch(image.url, self.max_image_bytes, "firmware image")
        if image.size is not None and len(payload) != image.size:
            raise IntegrityError(f"image size mismatch: manifest {image.size}, downloaded {len(payload)}")
        digest = hashlib.sha256(payload).hexdigest()
        if not hmac.compare_digest(digest, image.sha256):
            raise IntegrityError(f"SHA-256 mismatch: expected {image.sha256}, got {digest}")
        if self.public_key is not None:
            if not signature:
                raise IntegrityError("firmware signature is missing")
            try:
                verify_signature(self.public_key, payload, signature)
            except SignatureError:
                raise
            except Exception as exc:
                raise SignatureError(f"signature verification failed: {exc}") from exc
        self._progress("verify", len(payload), len(payload))
        return PreparedFirmware(image=image, payload=payload, signature=signature)

    # ------------------------------------------------------------------ flashing
    def _validate_chip(self, bootloader: Stm32Bootloader) -> int:
        chip = bootloader.get_id()
        if self.allowed_chip_ids is not None and chip.pid not in self.allowed_chip_ids:
            allowed = ", ".join(f"{value:#06x}" for value in self.allowed_chip_ids)
            raise ChipMismatchError(f"unexpected chip id {chip.pid:#06x} (allowed: {allowed})")
        return chip.pid

    def _restore(self, bootloader: Stm32Bootloader, entered: bool) -> bool:
        """Best-effort GO and reset pulse; never mask the original failure."""

        restored = False
        if entered:
            try:
                bootloader.enter_bootloader()
                bootloader.go(self.flash_base)
                restored = True
            except Exception:
                pass
        try:
            bootloader.reboot()
            restored = True
        except Exception:
            pass
        return restored

    def update(self, *, force: bool = False, dry_run: bool = False) -> UpdateResult:
        """Run a complete update, or verify only when ``dry_run`` is set.

        Every failure after the serial is opened triggers a GO/reset recovery
        attempt and raises :class:`DockUpdateError` with ``restored`` set.
        """

        plan = self.check(force=force)
        if not plan.update_available:
            return UpdateResult(status="up-to-date", plan=plan)
        prepared = self.prepare(plan.image)
        if dry_run:
            return UpdateResult(status="verified", plan=plan, bytes_written=len(prepared.payload))

        serial = self.serial_factory()
        bootloader = Stm32Bootloader(serial, self.boot_config)
        entered = False
        try:
            self._progress("enter", 0, 1)
            bootloader.enter_bootloader()
            entered = True
            self._validate_chip(bootloader)

            self._progress("erase", 0, 1)
            bootloader.erase_all()
            self._progress("erase", 1, 1)

            bootloader.write_firmware(
                self.flash_base,
                prepared.payload,
                progress=lambda done, total: self._progress("write", done, total),
            )
            self._progress("go", 0, 1)
            bootloader.go(self.flash_base)
            self._progress("go", 1, 1)
            return UpdateResult(status="updated", plan=plan, bytes_written=len(prepared.payload))
        except BaseException as exc:
            restored = self._restore(bootloader, entered)
            if isinstance(exc, Exception):
                raise DockUpdateError(f"firmware update failed: {exc}", restored=restored) from exc
            raise
        finally:
            close = getattr(serial, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
