# Handoff — Lento Dock and Lab Scan View

## Checkouts

- Main checkout: `/Users/rohan/Projects/negpy`, branch `lento-dock`.
- Implementation worktree: `/Users/rohan/Projects/negpy-lento-fixes`, branch
  `codex/lento-fixes`, based on `f98de20d` plus baseline test record `9878cd49`.
- The user explicitly excludes firmware updates from NegPy. The updater,
  bootloader implementation, UI and tests have been removed. Installed firmware
  identification remains in diagnostics.

## Implemented

- Stop bypasses pending serial reads; cancelled work cannot start a tail clear.
  Motion uses confirmed speed/pitch and waits for completion. `WINCLEAR LIMIT`
  means an incomplete clear, never success.
- Lost telemetry, reset or an unresponsive link disarms capture. Explicit
  reconnect reads settings and disarms Dock automation before enabling motion.
- Dock controls show labelled roll options, confirmed state, model-specific
  formats and busy/recovery states. Insert preserves the selected pitch.
- Successful captures preserve the upstream end-light setting. Failed/stopped
  Dock captures do not trigger an automatic relight.
- Live crop preview refreshes after manual nudges and advances. It is outline-only
  with Auto Roll enabled and shaded otherwise. Stale guides disappear during
  transport; fresh preview frames recalculate them. ROI coordinates now use the
  detector's actual `(y1, y2, x1, x2)` return order and displayed image bounds.
- Live View has remembered preview-only rotation/mirroring and Reset view.
  Crop, clipping and focus-click coordinates follow the transform.
- Camera peaking remains the default. Optional CV peaking highlights edges in
  magenta; it is not calibrated critical-focus confirmation. Camera peaking is
  baked into its JPEG, so disable it on the body for a clean comparison.
- Lab Scan View has two stages: Scan, then Correct for the loaded roll/session.
  It reuses the existing live view, rendered canvas and filmstrip.
  Scan: arrows nudge 0.1 mm, Shift+arrows 1 mm, Alt+arrows move one frame,
  Space scans, Escape stops. Correct: Q/A density, W/S cyan, E/D magenta,
  R/F yellow; arrows select saved frames. Keys are rebindable.
- Lab edits stay on the selected frame. Copy to next / Apply to roll copy only
  CMY and density, preserving crops and other processing. Roll scope follows
  the existing visible-frame filter. Existing undo/history machinery is reused.
- Dock-timed RGB remains experimental, with temporary timing settings, explicit
  shutters and overrun rejection. Its USB margin still needs camera calibration.

## Crop and export follow-ups

- Full-frame 35mm Dock captures and the live guide default to **3:2** (half-frame
  uses 4:3). New captures arm their own crop at import, independently of the
  previous frame's saved rectangle or ratio. Retakes preserve existing edits.
- Live preview uses the camera JPEG's transmission polarity and the shared image
  crop pipeline. Matching clear-base strips detect inner picture edges even with
  a neighboring frame visible. The contrast threshold includes faint rebates.
- Image auto-crop fits the chosen ratio outward and retains 1.5% of the short
  dimension on each side. Explicit Crop Offset still applies. Existing frozen
  crops are not silently rewritten.
- A real failing bright frame is now a regression fixture at
  `tests/fixtures/crop/dock-bright-frame.png`, tested at 320 and 640 pixels.
- Correct has stock-styled Contact Sheet export and purpose-based entries for
  finished photos, flat grading masters, linear scan data, presets and soft proof.
  These route to the existing export panels and rendering pipeline.
- Dock discovery runs before the Pico-only probe, which raises when no Pico is
  connected. Readback accepts the observed 2700-step/s speed and 3800-unit/38mm pitch.

## Validation

- Baseline: **9787 passed, 51 skipped, 14 deselected, 99 subtests passed**,
  original job `bash-9b52a5536e6047ca`, independently reproduced in
  `/tmp/negpy-handoff-baseline-tests.log`.
- Integration full suite: **9766 passed, 51 skipped, 14 deselected, 99 subtests
  passed** in 330.69s, `/tmp/negpy-conservative-full-suite.log`. It started before
  the final faint-rebate threshold/margin adjustment; the 377-test targeted run
  below covers those final changes. The final resolution/real-frame cases also
  passed separately after their last assertion/comment adjustment (3 passed).
- Final geometry/autocrop/batch checks: **377 passed** in 8.08s,
  `/tmp/negpy-bright-border-tests.log`. Earlier crop/import/sidebar run: 601 passed.
- Discovery, transport reliability and deterministic timing test: 23 passed.
- Ruff check, format check (992 files), and diff whitespace check passed.
- Translation validation previously passed: 3311 messages/catalog, zero errors.
- The prior full run's only failure was a timing test expecting a sub-millisecond
  operation to be logged, although the logger deliberately omits it. The test now
  uses a deterministic clock, consistent with the other timing tests.

## Physical checks and remaining gates

- Host-timed RGB captured complete triplets 047/048 on the earlier build and
  049/050 on the conservative-crop build. 38mm advances were confirmed by readback.
- Preview rotation/mirror and CV peaking were exercised with the actual camera.
  Lab keyboard nudges, CMY adjustments and export-menu routing were exercised.
  Contact Sheet dialog opened, but its 49-frame render/export was cancelled;
  do not claim a completed contact-sheet file.
- The initial crop fix was too loose on bright frame 050. The final correction
  was checked against its RAW JPEG thumbnail and the live camera view after
  manual recentering. Screenshots:
  `/tmp/negpy-recentered-crop.png` (outline with Auto Roll on),
  `/tmp/negpy-shaded-fixed-guide.png` (Auto Roll off).
- **Not ready to claim unattended Auto Roll or merge the hardware changes.**
  Auto-align can lock onto the holder when a picture edge is outside the view;
  on frame 050 it reported 0.68–0.87mm residual error and needed manual nudges.
  The live crop also cannot identify a complete frame when its edge is clipped.
- After frame 050, the gate showed blank film. No ROLLEND/WINCLEAR OK was observed;
  WINFILL remained `need=? (no home)`. A subsequent capture failed to claim USB.
  The roll was stopped, moved back one frame, and manually recentered. Physical
  tail clear and the physical Scan/Pause button paths remain unverified.
- The upstream end-light path was reviewed: successful capture uses the requested
  framing light, failed/stopped Dock capture does not auto-relight, pause gates
  the channel loop, and manual align uses the idle/framing light. Physical Pause
  and experimental Dock-timed RGB still need camera-specific validation.

## Current app and hardware

- Source app PID **17243**, exec session **10094**, running this worktree.
  Log `/tmp/negpy_dock_bright_border_live.log`, protocol
  `/tmp/negpy-dock-protocol.log`; main window ID **21775**.
- Dock `/dev/cu.usbserial-310`, model 35, firmware 1.0.224; Fuji GFX100 II.
- Lab Scan stage is open on frame 050 with live preview. Kodak Pro Image 100,
  R116/G205/B70, ISO80, shutter1/6, channel delay845ms. Auto Roll is **off**.
  Clear tail and Auto-align remain selected. Capture output:
  `/Users/rohan/Desktop/negpyscan` (51 session entries, including initial loose RAW).
- Preserve captures. About 6.8GB remain after the test run; each RGB frame is roughly 350MB.
- Repeated restarts are disruptive. Only reload for a required code change, and
  verify the previous process has exited before launching another.
- User authorized alternate native UI automation. `/tmp/axd`, `/tmp/winlist`,
  `/tmp/negpy-axpress`, `/tmp/negpy-key` and `/tmp/negpy-singleclick` are available.
  `/tmp/oneclick` double-clicks; use the single-click helper for menus. AX press
  searches the first window, so a Working dialog can temporarily hide controls.
- macOS ptpcamerad can reclaim USB when gphoto reopens after live view. Temporary
  SIGSTOP was used during capture checks; those daemon PIDs have exited. Current
  ptpcamerad and icdd are running normally, **no daemon is left suspended**.
  No launchctl/service configuration was changed. The contention is unresolved.

## Git handoff

- Implementation commit: `e93ccfa3` (followed by this validation record).
- All implementation is in `/Users/rohan/Projects/negpy-lento-fixes`, branch
  `codex/lento-fixes`, based on `9878cd49`. Main `lento-dock` remains unchanged.
- Do not merge until the remaining physical gates above are resolved. No push or
  PR has been requested. Preserve the worktree and the user's captures.
