# Lento Dock integration — 2026-10-21

Status: integration branch `lento-dock`, through `9b0a6510` plus the change set
released with this note. All entries below are implemented.

## Integration cleanup

- Removed firmware update controls, update checks and the bootloader/flashing
  implementation. Diagnostics only displays the installed firmware version.
- Cancelling a capture abandons a pending automatic tail clear.
- Inserting film preserves the selected frame pitch.
- Auto-align and Dock-timed RGB settings reach the capture worker and service.
- Preview stop and capture queue on the same worker without a two-second UI sleep.
- Stop bypasses pending serial reads and cancels queued roll work. Motion and tail
  clear wait for completion; a travel-limit reply is reported as an incomplete clear.
- Telemetry loss or a Dock reset disarms capture until an explicit reconnect reads
  back its state. Movement uses the Dock's reported speed and pitch.
- Dock controls appear when detected, show labelled roll options and connection
  status, and lock conflicting actions during capture or movement. Diagnostics
  reports confirmed settings and offers a Stop button.
- Dock-timed RGB is labelled experimental, uses temporary exposure settings, and
  rejects captures that exceed its exposure window. Its USB timing margin still
  needs per-camera calibration; ordinary host-timed RGB remains the default.
- The upstream end-light setting is preserved after successful capture. A stopped
  or failed Dock capture no longer relights automatically.
- Live View enables its crop preview for a connected Dock, clears stale outlines
  during movement, and recalculates from fresh frames after a nudge or advance.
  The outline now follows the displayed image's bounds, including letterboxing.
- Preview-only rotation, horizontal mirroring, and reset controls preserve crop,
  clipping and focus-click coordinates. Orientation is remembered between sessions.
- Optional CV focus peaking adds magenta edge highlights; the camera's own preview
  stays the default. It is an aid alongside the focus meter, not a calibrated focus
  guarantee or a replacement for the camera's peaking.
- **Lab Scan View** is a two-stage workspace: keyboard film positioning and capture,
  followed by correction of the current roll/session using the existing canvas and
  filmstrip. CMY/density edits stay on one frame; explicit Copy to next / Apply to
  roll actions copy only those four values. All lab keys can be rebound.
- Correct exposes the existing stock-based Contact Sheet preview/export, plus
  purpose-based export entries for finished photos, flat grading masters and
  linear scan data. Format, ICC profile, size, scope, presets and soft proof reuse
  the existing export panel.
- Full-frame 35mm Dock scans default to 3:2 in both the live guide and imported
  captures. Each capture arms its own crop during import, so an old frame's 4:3
  edit or delayed crop callback cannot determine the next frame's geometry.
- The live guide uses the picture-crop pipeline without reversing the camera
  JPEG's polarity. Matching clear-base strips remove neighboring-frame slivers
  that confused the previous edge walk.
- Image auto-crop retains a 1.5% short-side margin at each edge and fits the chosen
  aspect ratio outward to preserve the picture. Preview and new saved auto-crops
  share this rule; existing manual/saved crop rectangles remain unchanged.
- Automatic light discovery checks for the Dock before the Scanlight-only probe,
  which raises when no Pico Scanlight is attached.
- Hardware readback accepts the observed 2700-step/s move/eject speed and converts
  fixed-feed pitch from hundredths of a millimetre.

## Added

- **Serial transport** — jog, single-frame, multi-frame and eject controls for
  the motorised carriage, with stop, and with the same actions available from
  the Scan panel and keyboard.
- **Dock calibration** — guided light calibration that walks the aperture/ISO
  down until the LEDs can expose the film base without clipping, then stores
  the result as the working exposure.
- **Live-view recovery** — the preview is re-armed automatically after each
  still and after a scan, including after a failed or cancelled capture.
- **CV auto-align** — the frame is measured and centred before the first
  exposure; a low-confidence measurement is reported rather than silently
  accepted.
- **Manual align** — a crosshair nudge control for frames the CV pass cannot
  measure, using the same verification path as auto-align.
- **Dock event reader** — a dedicated reader thread classifies firmware lines
  (`BORDER`, `FILMBORDER`, `ROLLEND`, `PAUSED`, `RESUMED`, key presses) into
  named events, so a new firmware line cannot break the transport parser.
- **Physical Scan/Pause** — the Dock's Scan button starts a scan or resumes a
  paused Auto Roll; its Pause button pauses Auto Roll without losing the roll
  position.
- **Auto Roll** — advances and scans frame after frame, honouring the physical
  pause control and stopping at the end of the roll.
- **Clear tail** — when the firmware reports the end of the roll, the
  remaining tail is run out under the work light so the film can be removed.
- **Reference light** — stores the current LED mix on the Dock and restores it
  later, so a known-good framing light survives app restarts.
- **Dock-timed RGB** — the Dock, rather than the host, times the R/G/B
  exposures and holds the sequence together, removing host-side settle sleeps
  between channels.
- **Window planner** — reads the remaining window travel and computes how many
  frames of a given pitch fit before the tail; also available from the
  diagnostics panel.
- **Motion safety** — moves are issued as relative distances and verified
  against the reported carriage position; the driver waits for motor start and
  stop, flags a missing film, and raises a stall instead of grinding.
- **Diagnostics panel** — live stats, motion setup and window
  planning in one service-desk dialog.
- **Speeds, sleep and work light** — jog speed (60–250), move/eject speed
  (300–2700), idle-to-sleep timing and an idle work light are configurable.
- **Fixed pitch** — an exact 4–120 mm Dock feed for cut strips and mounted
  slides, with a planner warning before it runs off the film.
- **Base metering** — one-click film-base metering under all three LEDs, which
  returns the exposure that placed the clear base at the target density.

## Fixed

- **Live view did not resume** after a still, leaving a black preview until the
  camera was reconnected. Live view is now restored after every still and
  after a scan.
- **Second-frame drift** — counting `FRAME` units accumulated error, so the
  second and later frames crept out of registration. Moves now use the measured
  pitch as a relative distance.
- **Green cast and null look** — the 50 ms LED settle was too short after a
  channel switch and contaminated the next exposure; it is now 300 ms. A
  preset with no stored look also no longer aborts the capture.
- **Stale paper profile** — a scan reused the profile from the previous frame
  or roll; each frame now carries the preset's own sensor profile.
- **Edge-confidence false negatives** — auto-align rejected usable frames when
  one border was clipped. Confidence is now weighted across both edges and a
  single clipped border is tolerated.
- **Frozen settings restore** — after a cancelled or failed settings read the
  Scan panel stayed disabled and kept edited values; the previous settings are
  now restored and the controls re-enabled.
- **Event loss on serial resets** — queued input is drained before each command
  so a stale reply cannot be read as the current one, and events that arrive
  while a command is in flight are dispatched instead of discarded.
- **Reader death** — an exception in the reader thread used to kill it and
  leave the Dock connected but mute. The reader now reports `reader_stalled`
  and keeps polling instead of dying.
- **Busy interlock** — transport commands and scans could collide and fail with
  `BUSY`; retries back off, scans wait for the carriage to settle, and cancel
  stops motion before returning.

## Safety notes

- Auto Roll keeps the operator in the loop: Pause gates the channel loop and
  Stop cancels queued capture and carriage work. Files already written are kept.
- Motion is relative and position-verified, so a lost step is detected rather
  than compounded. A missing film and a stalled carriage both raise a visible
  event instead of spinning the motor.
- The reference light and work light are current-limited; the exposure is
  calibrated against the film base, not against paper white.
- Base metering and calibration both expect the film to be stationary and the
  aperture closed down as directed.

## Known caveats

- **Dock-timed RGB is experimental.** It removes host jitter but is slower per
  frame on current firmware, and a mid-sequence Dock reset loses the whole
  triplet. Use host-timed RGB for production work until it has more mileage.
- **Unhomed roll-end detection remains unverified.** This Dock reports
  `WINFILL need=? (no home)` and did not report a confirmed roll end during the
  current hardware check. Do not rely on unattended tail clearing yet.
- Auto-align can mistake the holder for a picture edge when the picture is
  partly outside the camera view; check the live guide and nudge manually.
- **Firmware autoalign must stay off** when using the Dock; the two alignment
  paths otherwise fight over the carriage.
- The diagnostics panel is imported lazily; an older checkout fails only when
  the panel is opened.
- Clearing the tail runs the film out under the work light; with the light
  disabled in preferences the tail is advanced dark.

- **Auto Roll completion** — each frame advances exactly one configured pitch,
  checks the reported position against it (±3 mm) and only runs a border search
  on a mismatch; the next scan is requested by the worker rather than inferred
  from a firmware border event. A request that lands mid-capture is retried, and
  the roll continues even when the Scanlight sidebar is swapped out of the
  panel. A roll now only ends on a readable empty-window reading.
- **Automatic scan crop** — every captured frame is cropped to the detected
  gate after it loads, removing the rebate from the preview and histogram.
- **Crop guide in live view** — a toolbar toggle outlines the gate Auto Crop
  would keep and shades what it would discard, recomputed from a 320 px copy
  every two frames during a roll and every sixth otherwise. Auto Roll turns the
  guide on and uses an outline-only form so the moving frame stays readable.
- **Capture claim recovery** — the Scanlight live-view claim is always released
  before a capture opens the body, the open retries claims for eight seconds,
  clears a stale handle and one `ptpcamerad` instance, and gphoto gets a 5 s USB
  timeout so a wedged body retries instead of blocking forever.
- **Upstream merge** — `origin/main` merged through `7d683daa` (Light On
  toggle, Dock-timed end light, GPU readback timing, retry lease and translation
  updates), with the Dock Auto Roll, physical Scan/Pause and manual-align paths
  kept on top.

## Earlier integration verification

- Full suite: **9697 passed, 51 skipped, 14 deselected, 99 subtests passed**
  (`/tmp/negpy_suite2.log`). Two runs of the feature suite alone were green
  before the final metadata fixes.
- Capture-only suite: **563 passed**; Dock feature suite: **346 passed**.
- Localization/copy suite: **45 passed**; translation validator reports no
  errors.
- Real hardware: alignment 5.87 mm -> 0.19 mm (UI 0.18 mm); reference light
  saved/restored; Auto Roll, Clear tail and Dock-timed RGB exercised on the
  Dock; jog 120, move 600, eject 900, sleep 600, idle off applied and read back.
- Diagnostics dialog opened against hardware: Stats, Controls and Window planner
  tabs render, and the stats timer refreshes.
- Base metering is unit-tested end to end (single capture, bracketing,
  calibration fallback, dark frame in `finally`) and its controller signal was
  fixed after a live smoke test. A full live meter run was blocked by macOS
  `ptpcamerad` reclaiming the GFX; the same claim affected no other feature.
- Real Auto Roll on the GFX100 II: consecutive frames 045 -> 046 -> 047
  captured and advanced automatically with a verified 38.00 mm pitch, CV
  auto-align active and the scan crop applied to each frame.
- Not covered: a complete Auto Roll to the physical tail in one run (the tail
  clear is exercised separately), a real window-planner move beyond the tested
  single gap.

