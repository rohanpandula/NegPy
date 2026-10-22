# Handoff — Lento Dock Auto Roll, crop guide and upstream merge

## State

- Repo `/Users/rohan/Projects/negpy`, branch `lento-dock`.
- Head `d778f8d0`; merge `9da21b28` brings `origin/main` through `7d683daa`.
- Working tree clean at handoff. App running as PID 82355, log
  `/tmp/negpy_dock_autoroll34.log`.
- Full suite: rerun was in flight when the handoff was requested. Last complete
  targeted runs: capture worker 46, Scanlight sidebar 192, Dock 7, i18n 42, all
  passing; `ruff check .` clean. **Confirm the full suite result before merging.**

## What is done and physically verified

- Auto Roll advances exactly one pitch (38.00 mm), checks the reported `POS`
  delta within ±3 mm, and only does a correction border search on a mismatch.
- Consecutive frames 045 → 046 → 047 captured and advanced fully automatically.
  A roll continues when the sidebar is swapped out, retries a request that lands
  mid-capture, and only ends on a readable `WINFILL <= 2`.
- Capture camera keeps preview on so `_align_frame` can actually centre; it
  always releases the live-view claim before opening the body.
- gphoto has a 5 s USB timeout; the open path retries claims for 8 s, clears a
  stale handle and one `ptpcamerad`.
- Every scanned frame is auto-cropped to the detected gate (`apply_auto_crop`
  after load).
- Live view has a crop-guide toggle (`fa5s.crop-alt`). Auto Roll turns it on and
  draws an outline-only guide every two frames; outside a roll the guide redraws
  every sixth frame and shades the rebate.
- Changelog entries are in `docs/CHANGELOG_DOCK.md`, including the upstream
  merge and real-hardware verification.

## Immediate next steps

1. Get the full-suite result for job `bash-92968cda351344b8` (or rerun
   `uv run pytest -q`); fix anything it reports before merging.
2. Restart once so the live crop guide build is loaded, then check the crop
   toggle on real live view: outline should track the moving frame during a roll
   without dimming it, and the shaded form should appear when Auto Roll is off.
3. Run a roll to the physical tail and confirm the tail clear plus roll end.
4. Review the merged upstream behaviour, especially the new end-light plumbing
   in `services/capture/service.py` and `capture_worker.py`, against the Dock’s
   physical Scan/Pause and manual-align paths.

## Getting around this machine

- Launch: `NEGPY_DOCK_PORT=/dev/cu.usbserial-310 make run > /tmp/negpy_dock.log 2>&1`
- Force the scan panel before launch:
  `sqlite3 ~/Documents/NegPy/settings.db "update global_settings set value_json='\"scan\"' where key='right_panel_group';"`
- Preset picker: activate app, open “Select preset”, run `/tmp/finditem <pid>` and
  click the returned coordinates with `/tmp/oneclick X Y`. The item sits directly
  under the combo, not in the OCR-looking position.
- Close the live window with `/tmp/closewin <pid> 'Scanlight — Live View'`.
- Camera recovery: replug USB, `pkill -9 ptpcamerad; pkill -9 icdd`, wait 3 s,
  Scan. Restart the app only when code changed; it homes the Dock on start.

## Known traps

- Restarting homes the Dock to about `2.89 mm`, so alignment does not survive a
  restart. Prefer one restart per code change and realign once afterwards.
- Photos or PhotosPicker can steal the camera; `ptpcamerad`/`icdd` respawn after
  being killed and may need a second kill.
- Do not reintroduce `want_preview=False` on the capture camera: auto-align then
  silently reports live view unavailable.
- `_on_dock_scan` must keep working while `_scanning` and while the sidebar is
  not visible; both paths are covered by tests but easy to “tidy” away.
- Only a readable empty-window value ends a roll; `None` continues.
