import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def release(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("publish_release", ROOT / "scripts/publish_release.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dmg = tmp_path / "NegPy.dmg"
    dmg.write_bytes(b"dmg")
    dmg.with_name("SHA256SUMS").write_text("abc  NegPy.dmg\n")
    monkeypatch.setenv("RELEASE_API", "http://127.0.0.1:3001/api/v1/repos/roflix/negpy")
    monkeypatch.setenv("RELEASE_TAG", "v0.65.0+dock.1")
    monkeypatch.setenv("RELEASE_DMG", str(dmg))
    monkeypatch.setenv("RELEASE_SIGNING_STATUS", "Not notarized")
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, "username=user\npassword=secret\n"))
    monkeypatch.setattr(module.subprocess, "check_output", lambda *a, **k: "commit\n")
    return module


def connection_stub(monkeypatch, release, fail_upload=False, published=False):
    calls = []

    class Connection:
        def __init__(self, *args, **kwargs):
            self.data = b""

        def request(self, method, path, body, headers):
            self.method, self.path = method, path
            calls.append((method, path, json.loads(body) if body else None))

        def putrequest(self, method, path):
            self.method, self.path = method, path
            calls.append((method, path, None))

        def putheader(self, *args):
            pass

        def endheaders(self):
            pass

        def send(self, data):
            self.data += data

        def getresponse(self):
            status, body = 200, {}
            if "/tags/" in self.path:
                status, body = (200, {"id": 1, "draft": False}) if published else (404, {})
            elif self.method == "POST" and self.path.endswith("/releases"):
                status, body = 201, {"id": 1, "draft": True}
            elif self.method == "GET":
                body = []
            elif self.method == "POST":
                status = 500 if fail_upload else 201
                payload = self.data.split(b"\r\n\r\n", 1)[1].rsplit(b"\r\n--", 1)[0]
                body = {"size": len(payload)}
            elif self.method == "PATCH":
                body = {"html_url": "https://git.roflix.club/roflix/negpy/releases/tag/test"}
            return type("Response", (), {"status": status, "read": lambda self: json.dumps(body).encode()})()

        def close(self):
            pass

    monkeypatch.setattr(release.http.client, "HTTPConnection", Connection)
    return calls


def test_publishes_only_after_both_assets_uploaded(monkeypatch, release):
    calls = connection_stub(monkeypatch, release)
    release.main()
    assert calls[1][2]["draft"] is True
    assert calls[1][2]["target_commitish"] == "commit"
    assert "Not notarized" in calls[1][2]["body"]
    assert [call[0] for call in calls] == ["GET", "POST", "GET", "POST", "POST", "PATCH"]
    assert calls[-1][2] == {"draft": False}


def test_failed_upload_leaves_release_draft(monkeypatch, release):
    calls = connection_stub(monkeypatch, release, fail_upload=True)
    with pytest.raises(RuntimeError, match="HTTP 500"):
        release.main()
    assert not any(method == "PATCH" for method, _, _ in calls)


def test_published_release_cannot_be_overwritten(monkeypatch, release):
    calls = connection_stub(monkeypatch, release, published=True)
    with pytest.raises(ValueError, match="already published"):
        release.main()
    assert len(calls) == 1


def test_rejects_remote_credentials_destination(monkeypatch, release):
    monkeypatch.setenv("RELEASE_API", "http://untrusted.example/api/v1/repos/roflix/negpy")
    monkeypatch.setattr(release.subprocess, "run", lambda *a, **k: pytest.fail("Credentials must not be read"))
    with pytest.raises(ValueError, match="SSH tunnel"):
        release.main()


@pytest.mark.parametrize("identity", ["-", "Developer ID Application: Test"])
def test_bundle_signing_uses_hardened_runtime_only_for_developer_id(monkeypatch, tmp_path, identity):
    import ast
    import os
    import plistlib

    tree = ast.parse((ROOT / "build.py").read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "codesign_macos_app")
    calls = []
    monkeypatch.chdir(tmp_path)
    metadata = Path("dist/NegPy.app/Contents/Info.plist")
    metadata.parent.mkdir(parents=True)
    metadata.write_bytes(plistlib.dumps({"CFBundleIdentifier": "club.roflix.negpy"}))
    monkeypatch.setenv("NEGPY_CODESIGN_IDENTITY", identity)
    namespace = {
        "os": os,
        "plistlib": plistlib,
        "VERSION": "0.65.0+dock.1",
        "APP_NAME": "NegPy",
        "subprocess": type("Commands", (), {"run": lambda *a, **k: calls.append((a, k))}),
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), "build.py", "exec"), namespace)
    namespace["codesign_macos_app"]()
    command = calls[0][0][0]
    assert command[-1] == os.path.join("dist", "NegPy.app")
    assert calls[0][1]["check"] is True
    assert ("runtime" in command) == (identity != "-")
    assert ("--entitlements" in command) == (identity != "-")
    assert plistlib.loads(metadata.read_bytes())["CFBundleShortVersionString"] == "0.65.0"
