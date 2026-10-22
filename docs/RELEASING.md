# macOS releases

Fork installers live on the private [Releases page](https://git.roflix.club/roflix/negpy/releases).
Sign in to download the DMG and `SHA256SUMS`. Open the DMG and drag NegPy into Applications.
Quit any older NegPy instance before launching the new one.

The release notes state the signing status. Developer ID signing identifies the publisher;
notarization is a separate Apple check. When a build is not notarized, macOS may require
approval in System Settings → Privacy & Security after the first launch attempt.

## Publish from the release Mac

1. Update `VERSION`, the fork changelog and README as needed. Run the relevant tests and commit.
2. Tag that commit with `v` followed by the exact `VERSION`, then push the branch and tag:

   ```sh
   git tag v0.65.0+dock.1
   git push fork HEAD:lento-dock v0.65.0+dock.1
   make release TAG=v0.65.0+dock.1
   ```

The command requires a clean checkout at the tag, `uv`, Homebrew scanner dependencies,
the Developer ID Application certificate in the login keychain, Git credentials for
`git.roflix.club`, and SSH access to `root@tower`. Set `NEGPY_CODESIGN_IDENTITY` or
`FORGEJO_SSH_HOST` to use another configured identity or SSH destination.

It builds the host architecture with all camera/scanner extras, signs the app and DMG,
checks the app signature, and generates `SHA256SUMS`. It uploads both assets to a draft
release, then publishes only after both uploads succeed. The release is marked experimental
because Dock-timed RGB still needs calibration. Existing published releases are never replaced.
If an upload fails, inspect the draft and remove partial assets before retrying the publisher.

Uploads use a temporary localhost-only SSH tunnel to the existing Forgejo container on
`tower`, avoiding Cloudflare's 100 MB upload limit. No installer is sent to a public file host.

## Optional notarization

Store Apple's app-specific credentials locally:

```sh
xcrun notarytool store-credentials negpy --apple-id YOUR_APPLE_ID --team-id YOUR_TEAM_ID
NOTARY_PROFILE=negpy make release TAG=v0.65.0+dock.1
```

With `NOTARY_PROFILE` set, release creation stops if notarization fails. A successful
submission is stapled to the DMG and checked with Gatekeeper. The app inside uses Apple's
online ticket; offline first launch is not covered by a separately stapled app ticket.
Without the profile, the release is explicitly labelled signed but not notarized.

Check a download against its checksum:

```sh
shasum -a 256 -c SHA256SUMS
```

The upstream `.github/workflows/release.yml` still targets GitHub. This fork currently
publishes from the release Mac with `make release`; no hosted macOS runner is assumed.
