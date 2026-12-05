# NegPy: Lento Dock fork

A private fork of [marcinz606/NegPy](https://github.com/marcinz606/NegPy) for camera scanning with the Lento Dock.

This branch, `lento-dock-upstream-0.71`, is the fork on upstream **0.71.1** (version `0.71.1+dock.1`). The `lento-dock` branch holds the earlier line.

This page summarizes the fork's changes. The [fork changelog](docs/CHANGELOG_FORK.md) records the implementation details and verification. The [upstream changelog](docs/CHANGELOG.md) covers the base application.

## Changes from upstream

### Added

- **Lento Dock support:** automatic discovery, insert/eject, frame stepping, fine positioning, reference light, film-base metering and diagnostics.
- **Auto Roll:** scan successive frames with CV alignment, clear-film detection, stop handling and automatic tail clearing.
- **Lab Scan View:** separate Scan and Correct stages for the current roll. Correct remains usable while new scans arrive.
- **Keyboard correction:** density and cyan, magenta and yellow adjustments. Edits stay on one frame; Copy to next and Apply to roll are explicit actions.
- **Live-view controls:** preview rotation, mirroring and optional CV focus peaking. Camera peaking remains the default.
- **Dock S button:** a tap starts a scan. A hold stays with the Dock.
- **Correction exports:** stock-styled contact sheets and direct access to finished-photo, flat-master and linear-data export settings.

### Changed

- **Framing:** full-frame 35 mm scans default to 3:2. Each capture gets its own automatic crop with a small outside margin.
- **Crop guide:** the yellow outline follows fresh frames after movement. Auto Roll uses an outline; manual framing also shades the discarded area.
- **Camera control:** scanning restores and verifies the film preset's calibrated shutter. The camera session stays open between RGB exposures.
- **Background imports:** incoming scans get their own processing settings and cropped thumbnails without taking selection from the image being edited.
- **Transport recovery:** moves use the reported pitch and speed. Lost telemetry disarms capture, and Stop cancels queued movement.
- **Unattended scans:** an S button scan and Auto Roll do not open the exposure dialog.

### Upstream Dock support

Upstream 0.71 has its own Lento Dock driver (`lento_dock.py`), with a Film row, Whole Strip and a strip Flat Field. This fork keeps its own driver (`lento_transport.py`) for camera centering, Auto Roll and fixed-pitch moves. The upstream Dock controls stay hidden while the fork driver is in use.

### Removed

- **Firmware updating and flashing.** NegPy can display the installed Dock firmware version but does not update it.

## Verification and limits

The 0.71.1 merge passed **12,677 tests**, with 3,263 skipped and 14 deselected. This branch has no hardware scan record yet. The earlier line was checked with a Dock 35 and Fujifilm GFX100 II; see the [fork changelog](docs/CHANGELOG_FORK.md#final-continuation-verification).

### Dock firmware

- **1.0.238 and later:** the S button sends no scan request while an app is connected. NegPy polls the button (`BTN?`).
- **1.0.253 and later (Host API 1):** a Dock 35 on 1.0.264 answers `ERR HOST` to `FILMCFG`, `BTNMODE` and `FRAMEPROF?` from this app. NegPy cannot turn the Dock's own alignment off on that firmware, so the Dock can move the film during an RGB triplet. NegPy logs each refused setting.

### Other limits

- Dock-timed RGB remains experimental. Upstream Blend and Bulb capture are not checked with the fork driver.
- Sony tethering through gphoto2 is included and is not checked on a camera body.
- NegPy does not restore the Dock's saved settings when it closes.
- Nearly featureless frames can require manual capture.

## Use this fork

Download the **macOS Apple silicon DMG** from this fork's [Releases](https://git.roflix.club/roflix/negpy/releases). Open it and drag NegPy to Applications. This branch has no published release yet; build it from source. Releases include a SHA-256 checksum and state whether the build is notarized; a signed but unnotarized build may need approval in System Settings → Privacy & Security.

Run the source checkout with `make run`. Build the app and DMG with `make build`; the result is ad-hoc signed and goes to `dist/`. Camera scanning needs libgphoto2 before `uv sync --all-groups --all-extras`. See [CONTRIBUTING.md](CONTRIBUTING.md) for dependencies and [Releasing](docs/RELEASING.md) to publish a DMG. Upstream release downloads do not include this fork's additions.

- [User guide](docs/USER_GUIDE.md)
- [Camera scanning](docs/CAMERA_SCANNING.md)
- [Keyboard controls](docs/KEYBOARD.md)
- [Processing pipeline](docs/PIPELINE.md)

NegPy is created by the upstream contributors and distributed under [GPL-3.0](LICENSE).
