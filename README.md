# NegPy: Lento Dock fork

A private fork of [marcinz606/NegPy](https://github.com/marcinz606/NegPy) for camera scanning with the Lento Dock.

This page summarizes the fork's changes. The [fork changelog](docs/CHANGELOG_FORK.md) records the implementation details and verification. The [upstream changelog](docs/CHANGELOG.md) covers the base application.

## Changes from upstream

### Added

- **Lento Dock support:** automatic discovery, insert/eject, frame stepping, fine positioning, reference light, film-base metering and diagnostics.
- **Auto Roll:** scan successive frames with CV alignment, clear-film detection, stop handling and automatic tail clearing.
- **Lab Scan View:** separate Scan and Correct stages for the current roll. Correct remains usable while new scans arrive.
- **Keyboard correction:** density and cyan, magenta and yellow adjustments. Edits stay on one frame; Copy to next and Apply to roll are explicit actions.
- **Live-view controls:** preview rotation, mirroring and optional CV focus peaking. Camera peaking remains the default.
- **Correction exports:** stock-styled contact sheets and direct access to finished-photo, flat-master and linear-data export settings.

### Changed

- **Framing:** full-frame 35 mm scans default to 3:2. Each capture gets its own automatic crop with a small outside margin.
- **Crop guide:** the yellow outline follows fresh frames after movement. Auto Roll uses an outline; manual framing also shades the discarded area.
- **Camera control:** scanning restores and verifies the film preset's calibrated shutter. The camera session stays open between RGB exposures.
- **Background imports:** incoming scans get their own processing settings and cropped thumbnails without taking selection from the image being edited.
- **Transport recovery:** moves use the reported pitch and speed. Lost telemetry disarms capture, and Stop cancels queued movement.

### Removed

- **Firmware updating and flashing.** NegPy can display the installed Dock firmware version but does not update it.

## Verification and limits

The latest integration passed **9,808 tests**, with 51 skipped and 14 deselected. Alignment, live framing, concurrent correction, clear-film detection and empty-gate ejection were checked with a Dock 35 and Fujifilm GFX100 II.

Dock-timed RGB remains experimental. Physical Pause and a complete contact-sheet export were not rechecked in the final integration pass. Nearly featureless frames can require manual capture.

See the [fork changelog](docs/CHANGELOG_FORK.md#final-continuation-verification) for the verification record.

## Use this fork

Download the **macOS Apple silicon DMG** from this fork's [Releases](https://git.roflix.club/roflix/negpy/releases). Open it and drag NegPy to Applications. Releases include a SHA-256 checksum and state whether the build is notarized; a signed but unnotarized build may need approval in System Settings → Privacy & Security.

Run the source checkout with `make run`. See [CONTRIBUTING.md](CONTRIBUTING.md) for dependencies and [Releasing](docs/RELEASING.md) to publish a DMG. Upstream release downloads do not include this fork's additions.

- [User guide](docs/USER_GUIDE.md)
- [Camera scanning](docs/CAMERA_SCANNING.md)
- [Keyboard controls](docs/KEYBOARD.md)
- [Processing pipeline](docs/PIPELINE.md)

NegPy is created by the upstream contributors and distributed under [GPL-3.0](LICENSE).
