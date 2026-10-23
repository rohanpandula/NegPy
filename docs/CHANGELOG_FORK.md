# Fork changelog

Changes added by this fork of [NegPy](https://github.com/marcinz606/NegPy).
Upstream release history remains in [CHANGELOG.md](CHANGELOG.md).

## Unreleased (ships with the NegPy Lab release)

- Live view resumes on its own after every scan. The sidebar no longer stops the
  preview before a capture; the camera parks the stream for each still and brings
  it back, so the window does not need a reopen (issue #1).
- Auto Roll respects an expected frame count. A new "Expected frames" field beside
  Auto Roll (0 = unknown) stops the roll from ending before the last frame of a
  short strip: a roll-end or no-film reading below the count is logged and the
  next frame is attempted; a second no-film reading at the next capture ends the
  roll; after the last expected frame the roll ends without a border search (issue #2).
- New scans start turned and mirrored like the live view. Rotate and Mirror used
  to change only the preview; each capture now arrives with the same rotation and
  mirror, so Auto Crop finds the frame on the turned picture.
- Auto Align no longer overshoots on a misread preview. It skips the first preview
  after a move, keeps the response it measured on earlier frames when a new probe
  disagrees, and Auto Roll stops with "Frame N could not be centered" instead of
  scanning a frame off-center.
- Auto Roll learns the strip's real frame spacing. Once three gaps between frames
  Align centered agree within 0.25 mm, each advance moves by their median instead
  of the format's pitch. Gaps more than 1 mm off are left out as likely misreads,
  and learning starts over at Insert, Eject, roll end, a reconnect or a pitch
  change. On a real roll the spacing was 37.5 mm, not 38; replayed, Align's median
  correction falls from about 0.45 mm to 0.17 mm.
- The Dock row tells a strip resting in the slot from a loaded one. When film sits
  on the entrance sensor but was never taken in, the row says to pull the strip out,
  press Insert, then feed it in, instead of "Dock ready".
- Auto Crop marks crops it is unsure of: an amber mark on the thumbnail and a hint
  in the Crop section, cleared with Looks Right. Until a capture roll has four
  agreeing frames, a weak crop borrows the nearest confident frame's crop.
- Auto Crop treats a capture roll as one roll. Once four frames agree, a crop of
  the wrong size takes the roll's size and keeps its own position when that is
  close; a weak or edgeless frame is placed by the roll. The amber mark now goes
  only on frames whose position came from the roll. Crop All Frames does the same,
  places frames it used to skip, and lets crops you drew set the roll's size. On a
  real 78-frame roll it gave 23 frames the roll's size, including every crop that
  had been visibly wrong, and marked 8 for review. Frames in a setup with fewer
  than four frames, such as after a rotation change mid-roll, are left as they are.
- Rotate and Flip keep the crop. It turns or mirrors with the picture instead of
  being detected again on the turned frame, where it could land somewhere else.
- A new scan takes the live view's orientation exactly. A vertical flip left in the
  sticky settings no longer stacks on the view's turn and mirror; under a 180°,
  mirrored view it had cancelled the turn and scans came in unturned.
- One crop size per roll, in any orientation. Once a roll's crops agree, every frame
  takes the roll's size exactly, and turned, mirrored and portrait frames share it.
- Frames open faster. A triplet's three exposures decode together (6.3 s to 2.7 s on
  a GFX100 II triplet), and the neighbor prefetch, which never ran for RAW files,
  now warms the merged frame one exposure at a time; the next frame then opens at once.
- A frame opened before reopens in about 16 ms, even after a restart: its linear
  preview is stored losslessly (float16, zstd) in the cache folder, about 14 MB a
  frame, capped at 4 GB.
- Keep and Size decide what each scanned frame leaves on disk. Keep: RAW files, TIFF
  negative, TIFF negative + JPEG, or JPEG only. Size: Full, 50, 25 or 12 MP, never
  above the sensor. Conversion runs in the background, one frame at a time, and the
  RAW files go to the Trash only after the TIFF verifies and the JPEG reads back.
  Keep and Size carry over to a new roll.
- A frame softer than the rest of its roll gets an amber mark, "Softer than the rest
  of the roll. Check focus.", with Focus Is Fine. On a real roll, sharp frames scored
  at least 0.86 of the roll median and soft ones at most 0.50.
- Needs You shows only the frames that need a look, with a count in the Roll row and
  Alt+Left and Alt+Right to step between them.
- Auto Roll frames are faster: live view stays parked across R, G and B and several
  fixed waits shrink, about 19.8 s to 17.7 s a frame on the owner's rig. A body that
  refuses a still with live view held gets the old pause and one more try, and the
  session goes back to the old way. Each frame logs where its seconds went.
- Each scanned exposure is checked for clipped highlights in its own color, from the
  raw photosites. A clipped frame gets a mark, "Clipped: red.", with Looks Right.
- A frame Keep could not convert gets a mark, "Conversion failed: {reason}. The RAW
  files stay.", with Try Again and Dismiss.
- Walk-away alerts (Preferences, off by default): a Mac notification and an optional
  https phone push (ntfy) when a roll is done or Auto Roll stops and needs you. A
  Stop you pressed posts nothing.
- Insert starts the next roll after a roll end or an eject: the name goes up by one,
  with its own folder, and frames count from 1.
- Rescan winds the Dock back to a frame of the roll and shoots it again, keeping its
  edit; with the strip out, it asks for the strip first. A re-shot frame's previous
  files go to the Trash, so a rescan of the wrong frame can be undone.
- Checks: full suite 10,571 passed; Ruff and the translation check clean; speed and
  Crop All Frames measured offline on real roll files.

## 0.65.0+dock.1 — 2026-10-22

- First DMG release of the verified Dock/Lab Scan integration on the private
  [Releases page](https://git.roflix.club/roflix/negpy/releases).
- Added `make release TAG=v<version>` for a clean, tagged macOS build. It signs
  the app and DMG, generates SHA-256 checksums, and attaches both to a release.
- Release publishing uses a local SSH tunnel to avoid the server's upload proxy
  limit. Failed uploads leave a draft; published releases cannot be overwritten.
- Optional Apple notarization uses a local keychain profile. Release notes state
  whether notarization was performed; this release is signed but not notarized.
- Packaging/publishing regression checks: 8 tests passed; Ruff checks passed.
- The DMG and app signatures verified, the image checksum verified, and the app
  launched from the mounted image with Metal rendering in an isolated test profile.

# Lento Dock integration — 2026-10-21

Status: integration branch `lento-dock`. The latest worktree fixes cover alignment,
clear-film handling, live crop previews, and concurrent correction while scanning.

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
- Image auto-crop retains a 0.75% short-side margin at each edge and fits the chosen
  aspect ratio outward to preserve the picture. Preview and new saved auto-crops
  share this rule; existing manual/saved crop rectangles remain unchanged.
- Automatic light discovery checks for the Dock before the Scanlight-only probe,
  which raises when no Pico Scanlight is attached.
- Hardware readback accepts the observed 2700-step/s move/eject speed and converts
  fixed-feed pitch from hundredths of a millimetre.
- Alignment compares opposite-polarity edges supported across most rows, chooses
  the picture inside the holder, and remeasures each bounded correction. A probe
  that finds no motion response returns to its starting position.
- Auto Roll uses fresh `STATE.film` telemetry, with `FILMIN` only for older
  consoles. It checks before alignment and exposure as well as after advancing,
  so an unhomed `WINFILL` or an uncalibrated legacy threshold cannot keep scanning
  past the film end. Finishing without an exposure preserves the end-of-roll UI.
- Live-view captures retain the camera's PTP session while its driver exits
  preview mode. This prevents macOS from taking the released USB device between
  trichrome exposures.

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
- Tail detection and empty-gate ejection were physically verified on Dock35.
  This unhomed unit cannot use WINCLEAR; an empty gate uses EJECT instead, with
  completion and film-presence readback. Ambiguous images can require manual positioning.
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
  picture using its own import settings. Background arrivals queue rendered
  thumbnails without taking selection from the frame being corrected.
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


- Correct can run alongside Auto Roll: completed scans append without replacing
  the frame being edited, background imports do not raise a progress dialog, and
  Stop remains available in the Lab header.
- The crop guide consumes the fresh alignment preview before capture, so it
  returns without waiting for a paused camera stream. Matching side rebates also
  validate the top picture edge when the bottom border is outside the view.

- Calibrated shutter is verified before alignment and each exposure; a refused
  setting stops scanning instead of capturing at the camera's current speed.
- Clear leader is advanced without exposures until an image returns or fresh
  film-presence telemetry reports the end. A bounded eight-step limit stops a
  persistent ambiguous/clear run for inspection. Dark and clipped previews do
  not qualify as clear leader. Intentionally featureless images can be captured
  with Auto Roll off.
- An unhomed, already-empty gate uses the Dock's normal EJECT command for the
  tail, because WINCLEAR requires a home reference. Occupied gates and actual
  travel-limit failures never count as a successful clear.

## Final continuation verification

- Full suite: **9808 passed, 51 skipped, 14 deselected, 99 subtests** (313.76 s). Ruff and whitespace checks pass.
- Physical alignment recovered from both directions and stayed within 0.113 mm over consecutive later frames. The live guide returned during capture.
- Correct retained selection while new frames arrived. The real background renderer produced a 3:2 crop for an unopened capture.
- Clear leader advanced without an exposure, then fresh telemetry ended the roll. The unhomed empty-gate recovery physically returned EJECTED and idle with film=0; WINCLEAR itself requires a home reference and was not reported as successful.
- Physical Scan/Pause and experimental Dock-timed RGB were not rechecked in this continuation.
