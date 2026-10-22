#!/usr/bin/env bash
# Build and publish from a clean, tagged checkout. See docs/RELEASING.md.
set -euo pipefail
cd "$(dirname "$0")/.."
TAG="${1:?usage: scripts/release_macos.sh <tag>}"
VERSION=$(cat VERSION)
[ "$TAG" = "v$VERSION" ] || { echo "Tag must be v$VERSION (from VERSION)."; exit 1; }
[ "$(git rev-parse "$TAG^{commit}")" = "$(git rev-parse HEAD)" ] || { echo "Check out the release tag first."; exit 1; }
[ -z "$(git status --porcelain)" ] || { echo "Commit or stash changes before releasing."; exit 1; }
IDENTITY="${NEGPY_CODESIGN_IDENTITY:-Developer ID Application: Rohan Pandula (L95G5TS6AK)}"
NOTARY_PROFILE="${NOTARY_PROFILE:-}"
ARCH=$(uname -m)
DMG="dist/NegPy-${VERSION}-macOS-${ARCH}.dmg"

if [ -n "$NOTARY_PROFILE" ]; then
  xcrun notarytool history --keychain-profile "$NOTARY_PROFILE" >/dev/null
fi
CFLAGS="-I$(brew --prefix)/include" LDFLAGS="-L$(brew --prefix)/lib" uv sync --all-groups
NEGPY_CODESIGN_IDENTITY="$IDENTITY" uv run python build.py
codesign --verify --deep --strict dist/NegPy.app
codesign --force --timestamp -s "$IDENTITY" "$DMG"
STATUS="Developer ID signed; not notarized. macOS may require approval in System Settings → Privacy & Security."
if [ -n "$NOTARY_PROFILE" ]; then
  xcrun notarytool submit "$DMG" --keychain-profile "$NOTARY_PROFILE" --wait --output-format json > dist/notarization.json
  python3 -c 'import json; assert json.load(open("dist/notarization.json"))["status"] == "Accepted", "Notarization failed"'
  xcrun stapler staple "$DMG"
  spctl -a -t open --context context:primary-signature -vv "$DMG"
  STATUS="Developer ID signed and notarized."
fi
(cd dist && shasum -a 256 "$(basename "$DMG")" > SHA256SUMS)

# Cloudflare caps uploads at 100 MB. Forward only localhost to the existing Forgejo service.
SSH_HOST="${FORGEJO_SSH_HOST:-root@tower}"
ip=$(ssh -o BatchMode=yes "$SSH_HOST" 'docker inspect -f "{{(index .NetworkSettings.Networks \"roflix-git-proxy\").IPAddress}}" forgejo')
tmp=$(mktemp -d)
trap 'ssh -S "$tmp/socket" -O exit "$SSH_HOST" 2>/dev/null || true; rm -r "$tmp"' EXIT
port=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -fN -M -S "$tmp/socket" -L "127.0.0.1:${port}:${ip}:3000" "$SSH_HOST"
export RELEASE_API="http://127.0.0.1:${port}/api/v1/repos/roflix/negpy"
export RELEASE_TAG="$TAG" RELEASE_DMG="$DMG" RELEASE_SIGNING_STATUS="$STATUS"
python3 scripts/publish_release.py
