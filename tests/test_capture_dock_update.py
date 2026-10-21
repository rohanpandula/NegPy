"""Manifest, integrity, and orchestration tests for the Dock firmware updater."""

from __future__ import annotations

import base64
import hashlib
import json

import pytest

from negpy.infrastructure.capture.dock_update import (
    DEFAULT_CHIP_IDS,
    ChipMismatchError,
    DockUpdater,
    DockUpdateError,
    DownloadError,
    IntegrityError,
    ManifestError,
    SignatureError,
    VersionError,
    compare_versions,
    is_newer,
    normalize_model,
    parse_manifest,
    parse_version,
    parse_public_key,
    verify_signature,
)
from negpy.infrastructure.capture.stm32_boot import CMD_GO, CMD_WRITE_MEMORY, Stm32BootConfig
from tests.test_capture_stm32_boot import FakeBootloaderSerial

IMAGE_URL = "https://dl.lento.fun/fw/dock-035.bin"
SIG_URL = "https://dl.lento.fun/fw/dock-035.bin.sig"
MANIFEST_URL = "https://dl.lento.fun/releases.json"
RFC_PUBLIC_KEY = "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
RFC_SIGNATURE = bytes.fromhex(
    "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
)
EMPTY_SHA = hashlib.sha256(b"").hexdigest()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_manifest(
    payload: bytes = b"firmware",
    *,
    model_key: str = "35",
    version: str = "1.0.225",
    **image_fields,
) -> dict:
    image = {"url": IMAGE_URL, "sha256": sha(payload), "size": len(payload), **image_fields}
    return {
        "schema": 1,
        "firmware": {
            "stable": {
                "version": version,
                "date": "2026-10-20",
                "notes": "test release",
                "images": {model_key: image, "120": {"url": "https://dl.lento.fun/fw/120.bin", "sha256": "0" * 64}},
            }
        },
    }


class FakeResponse:
    def __init__(self, data: bytes, headers: dict[str, str] | None = None) -> None:
        self.data = memoryview(data)
        self.headers = {"Content-Length": str(len(data))} if headers is None else headers

    def read(self, size: int) -> bytes:
        chunk = bytes(self.data[:size])
        self.data = self.data[size:]
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def close(self) -> None:
        pass


class FakeOpener:
    def __init__(self, routes: dict[str, bytes], headers: dict[str, dict[str, str]] | None = None) -> None:
        self.routes = routes
        self.headers = headers or {}
        self.calls: list[str] = []

    def __call__(self, url: str, timeout: float | None = None):
        self.calls.append(url)
        if url not in self.routes:
            raise OSError(f"no route for {url}")
        return FakeResponse(self.routes[url], self.headers.get(url))


class UpdateSerial(FakeBootloaderSerial):
    def __init__(self) -> None:
        super().__init__()
        self.closed = False

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def serial() -> UpdateSerial:
    return UpdateSerial()


@pytest.fixture
def fast_boot_config() -> Stm32BootConfig:
    return Stm32BootConfig(
        read_timeout=0.05,
        sync_timeout=0.05,
        erase_timeout=0.1,
        retry_delay=0,
        settle_delay=0,
        enter_delay=0,
        command_retries=2,
        sync_attempts=2,
    )


def make_updater(serial, opener, boot_config, **overrides) -> DockUpdater:
    options = {
        "model": "035",
        "current_version": "1.0.224",
        "manifest_url": MANIFEST_URL,
        "opener": opener,
        "boot_config": boot_config,
        "progress": None,
    }
    options.update(overrides)
    return DockUpdater(lambda: serial, **options)


# ------------------------------------------------------------------- versions
@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ("1.2.3", "1.2.4", -1),
        ("1.10.0", "1.9.9", 1),
        ("v1.2.3", "1.2.3", 0),
        ("1.2.3", "1.2.3+build.4", 0),
        ("1.2.3-alpha", "1.2.3", -1),
        ("1.2.3-alpha.2", "1.2.3-alpha.10", -1),
        ("1.2.3-alpha", "1.2.3-alpha.1", -1),
        ("1.2.3-rc.1", "1.2.3-beta.2", 1),
    ],
)
def test_semver_precedence(left, right, expected) -> None:
    assert compare_versions(left, right) == expected


def test_is_newer_and_parse_version() -> None:
    assert is_newer("1.0.225", "1.0.224")
    assert not is_newer("1.0.224", "1.0.224")
    assert parse_version("1.2.3-rc.1") == (1, 2, 3, ("rc", "1"))


@pytest.mark.parametrize("value", ["", "1.2", "release-1", "1.2.3.4", "1.2.x"])
def test_invalid_version(value) -> None:
    with pytest.raises(VersionError):
        parse_version(value)


def test_normalize_model_aliases() -> None:
    assert normalize_model("35") == "035"
    assert normalize_model("035") == "035"
    assert normalize_model("35mm") == "035"
    assert normalize_model("120mm") == "120"


# ------------------------------------------------------------------- manifests
def test_parse_live_shape_short_model_alias() -> None:
    image = parse_manifest(make_manifest(), "035")
    assert image.model == "035"
    assert image.url == IMAGE_URL
    assert image.version == "1.0.225"
    assert image.date == "2026-10-20"
    assert image.notes == "test release"


def test_parse_120_model() -> None:
    image = parse_manifest(make_manifest(), "120mm")
    assert image.model == "120"
    assert image.url == "https://dl.lento.fun/fw/120.bin"


def test_parse_url_string_entry() -> None:
    manifest = make_manifest()
    manifest["firmware"]["stable"]["sha256s"] = {"35": sha(b"firmware")}
    manifest["firmware"]["stable"]["images"]["35"] = IMAGE_URL
    image = parse_manifest(manifest, "035")
    assert image.url == IMAGE_URL
    assert image.sha256 == sha(b"firmware")


def test_parse_direct_per_model_fields() -> None:
    manifest = {
        "firmware": {
            "stable": {
                "version": "2.0.0",
                "url_035": IMAGE_URL,
                "sha256_035": "1" * 64,
                "size_035": 4,
            }
        }
    }
    image = parse_manifest(manifest, "035")
    assert image.url == IMAGE_URL
    assert image.sha256 == "1" * 64
    assert image.size == 4


def test_parse_inherits_signature_and_version() -> None:
    manifest = make_manifest(signature="not-used-here")
    manifest["firmware"]["stable"]["images"]["35"].pop("version", None)
    image = parse_manifest(manifest, "35")
    assert image.version == "1.0.225"
    assert image.signature == "not-used-here"


def test_parse_missing_model_lists_available() -> None:
    manifest = make_manifest()
    del manifest["firmware"]["stable"]["images"]["120"]
    with pytest.raises(ManifestError, match="available: 35"):
        parse_manifest(manifest, "120")


@pytest.mark.parametrize("model", ["", "999"])
def test_parse_unknown_or_empty_model(model) -> None:
    with pytest.raises(ManifestError):
        parse_manifest(make_manifest(), model)


def test_parse_rejects_bad_sha_and_size() -> None:
    bad_sha = make_manifest()
    bad_sha["firmware"]["stable"]["images"]["35"]["sha256"] = "xyz"
    with pytest.raises(ManifestError, match="sha256"):
        parse_manifest(bad_sha, "035")
    bad_size = make_manifest()
    bad_size["firmware"]["stable"]["images"]["35"]["size"] = -1
    with pytest.raises(ManifestError, match="size"):
        parse_manifest(bad_size, "035")


def test_parse_requires_https_by_default() -> None:
    manifest = make_manifest(url="http://dl.lento.fun/fw.bin")
    with pytest.raises(ManifestError, match="scheme"):
        parse_manifest(manifest, "035")
    assert parse_manifest(manifest, "035", allow_http=True).url.startswith("http://")


def test_parse_invalid_json() -> None:
    with pytest.raises(ManifestError, match="JSON"):
        parse_manifest(b"{", "035")


# -------------------------------------------------------------------- signatures
def test_verify_rfc8032_vector() -> None:
    signature = base64.b64encode(RFC_SIGNATURE).decode()
    verify_signature(RFC_PUBLIC_KEY, b"", signature)


def test_verify_minisign_legacy_signature() -> None:
    key_id = b"12345678"
    public = base64.b64encode(b"ED" + key_id + bytes.fromhex(RFC_PUBLIC_KEY)).decode()
    signature = "\n".join(
        [
            "untrusted comment: test",
            base64.b64encode(b"ED" + key_id + RFC_SIGNATURE).decode(),
        ]
    )
    verify_signature(public, b"", signature)


def test_verify_minisign_prehashed_signature() -> None:
    key_id = b"12345678"
    public = base64.b64encode(b"Ed" + key_id + bytes.fromhex(RFC_PUBLIC_KEY)).decode()
    prehashed = bytes.fromhex(
        "c58e6d3e56301507af2026f1a09dbafce3db7e1d0b1f2d46034eed11b507f11e902dc1c4df4914efd8636970437f3c9ba1cce8239c77a6e28f5b68d62f326f0f"
    )
    signature = "\n".join(["untrusted comment: prehashed", base64.b64encode(b"Ed" + key_id + prehashed).decode()])
    verify_signature(public, b"", signature)


def test_verify_rejects_tampered_payload_and_wrong_key_id() -> None:
    signature = base64.b64encode(RFC_SIGNATURE).decode()
    with pytest.raises(SignatureError):
        verify_signature(RFC_PUBLIC_KEY, b"tampered", signature)
    key_id = b"12345678"
    public = base64.b64encode(b"Ed" + key_id + bytes.fromhex(RFC_PUBLIC_KEY)).decode()
    minisign = "\n".join(["untrusted comment: test", base64.b64encode(b"Ed" + b"87654321" + RFC_SIGNATURE).decode()])
    with pytest.raises(SignatureError, match="key id"):
        verify_signature(public, b"", minisign)


@pytest.mark.parametrize("value", ["", "not base64!", "00" * 31])
def test_parse_public_key_rejects_bad_values(value) -> None:
    with pytest.raises(SignatureError):
        parse_public_key(value)


# ----------------------------------------------------------------------- checks
def test_check_offers_newer_release(serial, fast_boot_config) -> None:
    payload = b"firmware"
    opener = FakeOpener({MANIFEST_URL: json.dumps(make_manifest(payload)).encode()})
    plan = make_updater(serial, opener, fast_boot_config).check()
    assert plan.update_available
    assert plan.image.version == "1.0.225"
    assert plan.reason == "newer"


def test_check_same_version_is_up_to_date(serial, fast_boot_config) -> None:
    opener = FakeOpener({MANIFEST_URL: json.dumps(make_manifest(version="1.0.224")).encode()})
    plan = make_updater(serial, opener, fast_boot_config).check()
    assert not plan.update_available
    assert plan.reason == "current version is up to date"


def test_check_force_allows_same_version(serial, fast_boot_config) -> None:
    opener = FakeOpener({MANIFEST_URL: json.dumps(make_manifest(version="1.0.224")).encode()})
    plan = make_updater(serial, opener, fast_boot_config).check(force=True)
    assert plan.update_available
    assert plan.reason == "forced"


def test_check_refuses_downgrade_without_force(serial, fast_boot_config) -> None:
    opener = FakeOpener({MANIFEST_URL: json.dumps(make_manifest(version="1.0.1")).encode()})
    assert not make_updater(serial, opener, fast_boot_config).check().update_available


def test_check_requires_signature_when_key_pinned(serial, fast_boot_config) -> None:
    opener = FakeOpener({MANIFEST_URL: json.dumps(make_manifest()).encode()})
    updater = make_updater(serial, opener, fast_boot_config, public_key=RFC_PUBLIC_KEY)
    with pytest.raises(ManifestError, match="requires a manifest signature"):
        updater.check()


# -------------------------------------------------------------------- preparing
def test_prepare_verifies_and_does_not_touch_serial(serial, fast_boot_config) -> None:
    payload = b"firmware"
    opener = FakeOpener({MANIFEST_URL: json.dumps(make_manifest(payload)).encode(), IMAGE_URL: payload})
    updater = make_updater(serial, opener, fast_boot_config)
    result = updater.update(dry_run=True)
    assert result.status == "verified"
    assert result.bytes_written == len(payload)
    assert serial.commands == []
    assert opener.calls == [MANIFEST_URL, IMAGE_URL]


def test_prepare_rejects_sha_mismatch_before_serial(serial, fast_boot_config) -> None:
    manifest = make_manifest(b"firmware")
    manifest["firmware"]["stable"]["images"]["35"]["sha256"] = "0" * 64
    opener = FakeOpener({MANIFEST_URL: json.dumps(manifest).encode(), IMAGE_URL: b"firmware"})
    with pytest.raises(IntegrityError, match="SHA-256 mismatch"):
        make_updater(serial, opener, fast_boot_config).update()
    assert serial.commands == []


def test_prepare_rejects_size_mismatch(serial, fast_boot_config) -> None:
    manifest = make_manifest(b"firmware")
    manifest["firmware"]["stable"]["images"]["35"]["size"] = 999
    opener = FakeOpener({MANIFEST_URL: json.dumps(manifest).encode(), IMAGE_URL: b"firmware"})
    with pytest.raises(IntegrityError, match="size mismatch"):
        make_updater(serial, opener, fast_boot_config).update()


def test_download_cap_from_content_length(serial, fast_boot_config) -> None:
    opener = FakeOpener({MANIFEST_URL: b"{}"}, headers={MANIFEST_URL: {"Content-Length": "5000"}})
    with pytest.raises(DownloadError, match="over the 100-byte cap"):
        make_updater(serial, opener, fast_boot_config, max_manifest_bytes=100).check()


def test_download_cap_while_streaming(serial, fast_boot_config) -> None:
    opener = FakeOpener({MANIFEST_URL: b"x" * 200}, headers={MANIFEST_URL: {}})
    with pytest.raises(DownloadError, match="exceeds the 100-byte cap"):
        make_updater(serial, opener, fast_boot_config, max_manifest_bytes=100).check()


def test_prepare_accepts_valid_signature(serial, fast_boot_config) -> None:
    manifest = make_manifest(b"", signature=base64.b64encode(RFC_SIGNATURE).decode())
    opener = FakeOpener({MANIFEST_URL: json.dumps(manifest).encode(), IMAGE_URL: b""})
    updater = make_updater(serial, opener, fast_boot_config, public_key=RFC_PUBLIC_KEY)
    assert updater.update(dry_run=True).status == "verified"


def test_prepare_rejects_bad_signature(serial, fast_boot_config) -> None:
    manifest = make_manifest(b"firmware", signature=base64.b64encode(b"\x00" * 64).decode())
    opener = FakeOpener({MANIFEST_URL: json.dumps(manifest).encode(), IMAGE_URL: b"firmware"})
    updater = make_updater(serial, opener, fast_boot_config, public_key=RFC_PUBLIC_KEY)
    with pytest.raises(SignatureError):
        updater.update(dry_run=True)


def test_prepare_downloads_signature_url(serial, fast_boot_config) -> None:
    manifest = make_manifest(b"", signature_url=SIG_URL)
    opener = FakeOpener(
        {
            MANIFEST_URL: json.dumps(manifest).encode(),
            IMAGE_URL: b"",
            SIG_URL: base64.b64encode(RFC_SIGNATURE),
        }
    )
    updater = make_updater(serial, opener, fast_boot_config, public_key=RFC_PUBLIC_KEY)
    assert updater.prepare(updater.check().image).signature


# ---------------------------------------------------------------------- flashing
def test_successful_update_erases_writes_and_goes(serial, fast_boot_config) -> None:
    payload = b"new firmware"
    manifest = make_manifest(payload, mcu="STM32F411")
    opener = FakeOpener({MANIFEST_URL: json.dumps(manifest).encode(), IMAGE_URL: payload})
    stages: list[str] = []
    updater = make_updater(
        serial,
        opener,
        fast_boot_config,
        progress=lambda stage, _done, _total: stages.append(stage),
    )
    result = updater.update()
    assert result.status == "updated"
    assert result.bytes_written == len(payload)
    assert bytes(serial.memory[: len(payload)]) == payload
    assert serial.erase_frames
    assert serial.go_addresses[-1] == 0x08000000
    assert serial.closed
    assert set(stages) >= {"enter", "erase", "write", "go", "verify"}


def test_failure_after_write_restores_go_and_reboots(serial, fast_boot_config) -> None:
    payload = b"new firmware"
    opener = FakeOpener({MANIFEST_URL: json.dumps(make_manifest(payload)).encode(), IMAGE_URL: payload})
    updater = make_updater(serial, opener, fast_boot_config)
    serial.nack_commands[CMD_WRITE_MEMORY] = 99
    with pytest.raises(DockUpdateError) as caught:
        updater.update()
    assert caught.value.restored
    assert serial.go_addresses == [0x08000000]
    assert len(serial.line_events) >= 4  # enter pulse then recovery pulse
    assert serial.closed


def test_restore_survives_go_failure(serial, fast_boot_config) -> None:
    payload = b"new firmware"
    opener = FakeOpener({MANIFEST_URL: json.dumps(make_manifest(payload)).encode(), IMAGE_URL: payload})
    updater = make_updater(serial, opener, fast_boot_config)
    serial.nack_commands[CMD_WRITE_MEMORY] = 99
    serial.nack_commands[CMD_GO] = 99
    with pytest.raises(DockUpdateError) as caught:
        updater.update()
    assert caught.value.restored  # reboot pulse still counts as recovery
    assert serial.line_events[-1] == (True, False)
    assert serial.closed


def test_chip_mismatch_aborts_before_erase(serial, fast_boot_config) -> None:
    payload = b"new firmware"
    opener = FakeOpener({MANIFEST_URL: json.dumps(make_manifest(payload)).encode(), IMAGE_URL: payload})
    updater = make_updater(serial, opener, fast_boot_config, allowed_chip_ids=(0x9999,))
    with pytest.raises(DockUpdateError) as caught:
        updater.update()
    assert isinstance(caught.value.__cause__, ChipMismatchError)
    assert caught.value.restored
    assert serial.erase_frames == []


def test_enter_failure_still_reboots_and_closes(serial, fast_boot_config) -> None:
    payload = b"new firmware"
    opener = FakeOpener({MANIFEST_URL: json.dumps(make_manifest(payload)).encode(), IMAGE_URL: payload})
    updater = make_updater(serial, opener, fast_boot_config)
    serial.silent = True
    with pytest.raises(DockUpdateError) as caught:
        updater.update()
    assert caught.value.restored
    assert serial.closed


def test_up_to_date_does_not_open_serial(serial, fast_boot_config) -> None:
    opener = FakeOpener({MANIFEST_URL: json.dumps(make_manifest(version="1.0.224")).encode()})
    result = make_updater(serial, opener, fast_boot_config).update()
    assert result.status == "up-to-date"
    assert serial.commands == []


def test_default_chip_ids_cover_f411_and_f4_category() -> None:
    assert DEFAULT_CHIP_IDS == (0x0431, 0x04)
