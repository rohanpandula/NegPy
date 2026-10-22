"""Attach a built DMG and checksum to a draft release, then publish it."""

import base64
import http.client
import json
import os
import subprocess
import uuid
from pathlib import Path
from urllib.parse import quote, urlsplit


def main():
    api = urlsplit(os.environ["RELEASE_API"])
    # The SSH tunnel is required: don't send stored credentials to arbitrary hosts.
    if api.scheme != "http" or api.hostname != "127.0.0.1" or api.path != "/api/v1/repos/roflix/negpy":
        raise ValueError("RELEASE_API must point to the local Forgejo SSH tunnel")
    tag = os.environ["RELEASE_TAG"]
    dmg = Path(os.environ["RELEASE_DMG"])
    checksum = dmg.with_name("SHA256SUMS")
    if not dmg.is_file() or not checksum.is_file():
        raise ValueError("Build the DMG and SHA256SUMS first")
    credentials = subprocess.run(
        ["git", "credential", "fill"], input="protocol=https\nhost=git.roflix.club\n\n", text=True, capture_output=True, check=True
    )
    fields = dict(line.split("=", 1) for line in credentials.stdout.splitlines() if "=" in line)
    auth = base64.b64encode(f"{fields['username']}:{fields['password']}".encode()).decode()

    def request(method, path, payload=None, asset=None, missing_ok=False):
        connection = http.client.HTTPConnection(api.hostname, api.port, timeout=300)
        headers = {"Authorization": f"Basic {auth}"}
        if asset:
            boundary = uuid.uuid4().hex
            prefix = (
                f'--{boundary}\r\nContent-Disposition: form-data; name="attachment"; filename="{asset.name}"\r\n'
                "Content-Type: application/octet-stream\r\n\r\n"
            ).encode()
            suffix = f"\r\n--{boundary}--\r\n".encode()
            headers.update(
                {
                    "Content-Type": f"multipart/form-data; boundary={boundary}",
                    "Content-Length": str(len(prefix) + asset.stat().st_size + len(suffix)),
                }
            )
            connection.putrequest(method, api.path + path)
            for name, value in headers.items():
                connection.putheader(name, value)
            connection.endheaders()
            connection.send(prefix)
            with asset.open("rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    connection.send(chunk)
            connection.send(suffix)
        else:
            headers["Content-Type"] = "application/json"
            connection.request(method, api.path + path, json.dumps(payload).encode() if payload is not None else None, headers)
        response = connection.getresponse()
        body = response.read()
        connection.close()
        if response.status == 404 and missing_ok:
            return None
        if not 200 <= response.status < 300:
            raise RuntimeError(f"Forgejo {method} {path}: HTTP {response.status}")
        return json.loads(body) if body else None

    release = request("GET", f"/releases/tags/{quote(tag, safe='')}", missing_ok=True)
    if release and not release["draft"]:
        raise ValueError("Release is already published; use a new version")
    if release is None:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        release = request(
            "POST",
            "/releases",
            {
                "tag_name": tag,
                "target_commitish": commit,
                "name": f"NegPy {tag.removeprefix('v')} · Lento Dock",
                "draft": True,
                "prerelease": True,
                "body": f"macOS Apple silicon (arm64). {os.environ['RELEASE_SIGNING_STATUS']}\n\n"
                "Open the DMG and drag NegPy to Applications. Quit an older NegPy before opening this build.\n\n"
                "Includes Auto Roll, frame-by-frame crop and alignment, tail detection, Lab Scan/Correct, "
                "live-view controls, and calibrated shutter control. Firmware updates are not included.\n\n"
                f"[Changes and verification](https://git.roflix.club/roflix/negpy/src/tag/{quote(tag, safe='')}/docs/CHANGELOG_FORK.md). "
                "Dock-timed RGB is experimental. Physical Pause and complete contact-sheet export were not rechecked.\n\n"
                f"SHA-256: `{checksum.read_text().split()[0]}`",
            },
        )
    path = f"/releases/{release['id']}"
    assets = request("GET", path + "/assets")
    for asset in (dmg, checksum):
        if any(item["name"] == asset.name for item in assets):
            raise ValueError(f"Draft already contains {asset.name}; inspect it before retrying")
        result = request("POST", path + f"/assets?name={quote(asset.name, safe='')}", asset=asset)
        if result["size"] != asset.stat().st_size:
            raise RuntimeError(f"Uploaded size does not match {asset.name}; release left as draft")
        print(f"Uploaded {asset.name} ({result['size']} bytes)", flush=True)
    published = request("PATCH", path, {"draft": False})
    print(published["html_url"])


if __name__ == "__main__":
    main()
