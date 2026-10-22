# Handoff — Lento Dock and Lab Scan View

## Checkouts and scope

- Main: `/Users/rohan/Projects/negpy`, `lento-dock`, originally at `9878cd49`.
- Worktree: `/Users/rohan/Projects/negpy-lento-fixes`, `codex/lento-fixes`.
- Earlier implementation commits: `e93ccfa3`, `5295efb2`. Final fixes are included with this validation record.
- User explicitly requires testing before merge, work in the worktree, and no firmware updating/flashing. No push requested. Retain the worktree and user captures.

## Implemented behavior

- Dock stop bypasses pending reads, cancels queued work and prevents a cancelled tail clear. Lost telemetry disarms capture; recovery reads back settings.
- Motion uses the confirmed speed and 38 mm full-frame pitch. Firmware alignment is disabled so it cannot compete with CV alignment.
- CV alignment uses signed edges supported across most rows, separates picture borders from the holder and closes the loop with bounded corrections. An unresponsive probe returns to its starting position.
- Auto Roll checks fresh `STATE.film` before alignment/exposure and after advances. Legacy `FILMIN` is only a fallback: this Dock can report YES there while STATE says empty.
- A calibrated, settled preview detects bright, almost uniform clear film. Auto Roll advances through it without exposing, looking for another picture or the film sensor becoming empty. Eight clear advances is the bounded limit; uncertainty then stops with an error. A dark or fully clipped preview is not classified as clear film. A cut film edge is not mistaken for a picture.
- Tail clear waits for actual completion. Homed units use `WINCLEAR`; generic OK is insufficient and a real LIMIT remains an error. An unhomed unit with an already-empty image gate uses EJECT and verifies the gate remains empty. An occupied gate cannot enter that fallback.
- Each new Dock capture gets its own 35 mm 3:2 image crop (4:3 for half frame). Image crop expands outward with a 0.75% short-side allowance. Matching side rebates can corroborate the top picture edge when the bottom rebate is clipped.
- The yellow guide uses the same crop pipeline, tracks new alignment preview frames, is outline-only during Auto Roll and shaded otherwise. It does not depend on the camera writing another live JPEG after an exposure.
- Camera peaking remains the default; optional CV peaking adds magenta edges. Rotation/mirroring are preview-only and transform the overlays and focus coordinates too.
- Calibrated shutter is verified before alignment and each exposure. A camera that refuses the shutter stops the capture. The Fuji uses the driver's live-view exit without closing/reopening the PTP session between shots.
- Lab Scan View has Scan and Correct stages. Correct stays usable while capture continues; arrivals append without replacing the selected frame. The header keeps Stop available. Import settings are persisted before thumbnails, and new imports queue the existing background rendered-thumbnail worker.
- Scan shortcuts: arrows 0.1 mm, Shift+arrows 1 mm, Alt+arrows one frame, Space capture, Escape stop. Correct: Q/A density, W/S cyan, E/D magenta, R/F yellow. Keys are rebindable.
- Corrections stay on one frame. Copy to next / Apply to roll explicitly copy only CMY and density, preserving geometry and other processing.
- Correct exposes stock-styled Contact Sheet and purpose-based export entries using the existing export pipeline.

## Real hardware evidence (2026-10-21)

Dock 35, firmware 1.0.224, `/dev/cu.usbserial-310`; Fuji GFX100 II; Kodak Pro Image 100, R116/G205/B70, ISO80, shutter1/6. User restored the camera to software shutter control.

- Alignment: -5.726 mm -> 0.028 mm; +2.183 mm -> 0.084 mm. Consecutive later captures settled between 0.000 and 0.113 mm. A very large offset once needed a second Align invocation; manual alignment remains available.
- Real consecutive RGB frames captured on one camera session. The latest run captured 009–017, then stopped when clear film was seen during 018. Partial cancelled 018 exposures were removed by the existing capture cleanup.
- Yellow guide visible during R/G/B exposure and returned on subsequent frames. Evidence `/tmp/negpy-final-guide.png`, `/tmp/negpy-final-guide2.png`.
- Correct kept frame012 selected while the session grew to15 frames; an earlier run verified an edit remained on frame001 as new scans arrived. Evidence `/tmp/negpy-correct-arrivals.png`.
- That check exposed raw initial thumbnails on background arrivals. They now queue the existing rendered-thumbnail worker; regression covers import settings plus dispatch. The real worker rendered unopened frame013 as 1353x900 (3:2): `/tmp/negpy-background-render-result.log`.
- Clear-film check physically skipped clear leader without an exposure. A test guard refused any unexpected camera exposure, preventing another blank tail file. Trace `/tmp/negpy-real-tail-confirmation.log` shows sensor transition to film=0 and empty completion.
- The actual Dock has `home=0`. WINCLEAR returned `LIMIT steps=0 (no home)`; it must not be reported as success. The final empty-gate fallback was physically tested: EJECT entered busy state, returned `EJECTED`, then `st=IDLE film=0 busy=0`. Trace `/tmp/negpy-direct-clear-result.log`.
- Thus the physical tail checks were completed in stages, not one final uninterrupted GUI run. No `WINCLEAR OK` was observed on this unhomed unit; the verified path is EJECT after confirmed empty gate.
- Three earlier uncropped imports006–008 were re-armed for 3:2 without changing an existing crop. Original edit DB backup: `/tmp/negpy-edits-before-crop-repair.sqlite3`. Raw photographs were not deleted or rewritten by this repair.

## Validation

- Baseline full suite:9787 passed,51 skipped,14 deselected,99 subtests; historical job `bash-9b52a5536e6047ca` independently reproduced.
- Latest completed broad suite before clear-film/thumbnail-refresh additions:9798 passed,51 skipped,14 deselected,99 subtests,317.41s; `/tmp/negpy-final-head-suite.log`.
- Controller/capture/align focused run:553 passed,2 subtests,45.31s; `/tmp/negpy-final-clear-film-tests.log`.
- Settled-preview worker/align run:87 passed,25.09s; `/tmp/negpy-settled-clear-check.log`.
- Tail/clear protocol regressions:17 passed,96 deselected; final unhomed branch tests:7 passed,19 deselected. **Final-source full suite:9808 passed,51 skipped,14 deselected,99 subtests,313.76s**; `/tmp/negpy-final-verified-suite.log`.
- Ruff check/format and git diff whitespace pass. No dependencies added.

## Current state

- Code, final-source full suite, and the physical alignment/tail checks above are complete. The merge target is main checkout branch `lento-dock`; no push is requested.
- Worktree app is open in Correct on the existing17-frame session. PID43170, window22897, log `/tmp/negpy_final_ui.log`. No scan is running and the film tail has been cleared.
- Recalculated the session's eligible automatic crops through Crop All Frames, preserving manual crops. Refreshed the existing thumbnails through the normal background renderer; all17 current files have saved crops and the refreshed previews no longer show the film rebate. Evidence: `/tmp/negpy-final-refreshed.png`.
- Avoid restarting simply to show the merge: the open app already runs the tested worktree source.

## Remaining limits

- Physical Scan/Pause and experimental Dock-timed RGB were not exercised in this final continuation. Ordinary host-timed RGB was exercised.
- Contact Sheet dialog/export routing tested; a full rendered contact-sheet export was not saved in this continuation.
- CV clear-film detection is a conservative image heuristic; single-frame capture/Auto Roll off remains available for intentionally featureless frames. Ambiguous frames can require manual alignment.
- Firmware repeatedly reports EEP_SAVE/ LIGHT_SAVE failures while runtime settings read back correctly. No firmware or sensor calibration was changed.
- Native UI tooling cannot attach directly to this unbundled Python process. User authorized Swift AX helpers; use their sources with the current PID, not old hardcoded binaries. `/tmp/axd.swift`, `/tmp/axpress.swift`, `/tmp/getval.swift`, `/tmp/finditem.swift`, `/tmp/negpy-singleclick.swift` are available.
