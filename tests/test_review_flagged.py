"""Review only what needs you: the frames that carry a flag (marks.FRAME_BADGES, whichever flags that holds) can be shown alone,
stepped through with a key or two arrows, counted, and handed on from as each flag is cleared."""

import gc
import re
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from negpy.desktop.controller import AppController
from negpy.desktop.session import DesktopSessionManager, needs_a_look
from negpy.desktop.view.keyboard_shortcuts import ShortcutManager
from negpy.desktop.view.shortcut_registry import REGISTRY, default_bindings, display_key, set_current_bindings, shortcut_ids_in
from negpy.desktop.view.sidebar.files import FileBrowser
from negpy.desktop.view.widgets import marks
from negpy.domain.models import WorkspaceConfig
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.services.rendering.preview_manager import PreviewManager
from negpy.services.rendering.sharpness import SCORE_VERSION

NAMES = [f"f{i}.tif" for i in range(1, 7)]


@pytest.fixture
def repo(tmp_path):
    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
    return repo


@pytest.fixture
def session(tmp_path, repo):
    manager = DesktopSessionManager(repo)
    manager.state.uploaded_files = [{"name": n, "path": str(tmp_path / n), "hash": f"h{i}"} for i, n in enumerate(NAMES, 1)]
    manager.asset_model.refresh()
    return manager


def shown(session) -> list[str]:
    """The names the strip lists, in its order."""
    model = session.asset_model
    return [session.state.uploaded_files[model.display_to_actual(row)]["name"] for row in range(model.rowCount())]


def flag(session, **by_name) -> None:
    """Put flags straight on assets: f2={"soft"} flags the second frame. The stored path is tested apart."""
    for name, keys in by_name.items():
        asset = session.state.uploaded_files[int(name[1:]) - 1]
        asset.update({key: True for key in keys})
    session.asset_model.refresh()


# --- what counts as needing a look --------------------------------------------------------------------------------


def test_a_frame_needs_a_look_while_it_carries_any_flag_and_not_for_a_mark():
    assert needs_a_look({"crop_uncertain": True}) and needs_a_look({"soft": True})
    assert not needs_a_look({"keeper": True, "excluded": False, "soft": False}) and not needs_a_look({})


def test_a_flag_registered_later_in_the_badges_is_picked_up_with_no_other_change(session, monkeypatch):
    monkeypatch.setattr(marks, "FRAME_BADGES", (*marks.FRAME_BADGES, ("later_flag", marks.draw_soft_badge)))
    flag(session, f3={"later_flag"})
    model = session.asset_model

    assert needs_a_look(session.state.uploaded_files[2]) and not needs_a_look(session.state.uploaded_files[1])
    model.set_sheet_filter("needs_you")
    assert shown(session) == ["f3.tif"]
    model.set_sheet_filter("all")
    assert session.flagged_neighbor(0, 1) == 2 and session.step_flagged(1)
    assert session.state.selected_file_idx == 2


# --- the filter -------------------------------------------------------------------------------------------------


def test_needs_you_shows_exactly_the_flagged_frames_in_the_usual_order(session):
    flag(session, f2={"crop_uncertain"}, f5={"soft"}, f6={"keeper"})
    model = session.asset_model

    model.set_sheet_filter("needs_you")
    assert shown(session) == ["f2.tif", "f5.tif"], "a keeper mark is not a flag"

    model.set_sort_descending(True)
    assert shown(session) == ["f5.tif", "f2.tif"]
    assert model.visible_actual_indices() == {1, 4}


def test_needs_you_with_nothing_flagged_shows_no_frame(session):
    session.asset_model.set_sheet_filter("needs_you")

    assert shown(session) == []


def test_a_flag_that_moves_tells_the_session_and_moves_the_row_under_needs_you(session, repo):
    heard = []
    session.frame_flags_changed.connect(lambda: heard.append(1))
    session.asset_model.set_sheet_filter("needs_you")
    repo.save_sharpness("h2", 0.1, SCORE_VERSION)

    repo.set_soft(["h2"], {"h2"})
    session.sync_frame_flags()
    assert (len(heard), shown(session)) == (1, ["f2.tif"])

    session.sync_frame_flags()
    assert len(heard) == 1, "nothing moved"

    repo.dismiss_soft("h2")  # Focus Is Fine
    session.sync_frame_flags(["h2"])
    assert (len(heard), shown(session)) == (2, [])


def test_a_frame_added_while_needs_you_is_on_shows_once_its_flag_is_read(session, repo):
    repo.save_file_settings("h2", replace(WorkspaceConfig(), geometry=replace(WorkspaceConfig().geometry, crop_uncertain=True)))
    session.asset_model.set_sheet_filter("needs_you")

    session.files_changed.emit()  # a roll opens

    assert shown(session) == ["f2.tif"]


# --- stepping ---------------------------------------------------------------------------------------------------


def test_next_and_previous_skip_the_frames_that_need_nothing_and_wrap_round(session):
    flag(session, f2={"soft"}, f4={"crop_uncertain"}, f5={"soft"})
    session.select_file(0)
    seen = []
    for _ in range(4):
        assert session.step_flagged(1)
        seen.append(session.state.selected_file_idx)
    for _ in range(3):
        assert session.step_flagged(-1)
        seen.append(session.state.selected_file_idx)

    assert seen == [1, 3, 4, 1, 4, 3, 1]


def test_a_step_from_a_frame_that_is_not_shown_starts_at_the_nearer_end(session):
    flag(session, f2={"soft"}, f5={"soft"})
    session.state.selected_file_idx = -1

    assert session.flagged_neighbor(-1, 1) == 1
    assert session.flagged_neighbor(-1, -1) == 4


def test_with_no_other_frame_that_needs_a_look_a_step_stays_put(session):
    session.select_file(2)
    assert not session.step_flagged(1) and not session.step_flagged(-1)

    flag(session, f3={"soft"})  # only the open frame
    assert not session.step_flagged(1) and session.state.selected_file_idx == 2


def test_a_step_follows_the_strips_order_and_skips_a_frame_another_filter_hides(session):
    flag(session, f2={"soft"}, f4={"soft"}, f5={"soft"})
    session.state.uploaded_files[3]["excluded"] = True
    session.asset_model.set_sheet_filter("unrejected")
    session.select_file(1)

    assert session.flagged_neighbor(1, 1) == 4
    session.asset_model.set_sort_descending(True)
    assert session.flagged_neighbor(1, 1) == 4 and session.flagged_neighbor(4, 1) == 1


# --- the strip: count, filter, keys, empty state ----------------------------------------------------------------


@pytest.fixture
def review(qapp, tmp_path, repo, session):
    """A real controller and Film Strip over a real session of six frames; f1 to f6 carry no flag yet."""
    with (
        patch("negpy.desktop.controller.RenderWorker") as render_worker,
        patch("negpy.desktop.controller.PreviewManager") as preview_manager,
    ):
        render_worker.return_value = MagicMock()
        preview_manager.side_effect = lambda: MagicMock(spec=PreviewManager)
        controller = AppController(session)
    controller.request_render = MagicMock()
    controller.set_status = MagicMock()
    browser = FileBrowser(controller)
    browser.resize(900, 400)
    browser.show()
    qapp.processEvents()

    def soften(*numbers: int, crop: tuple = ()) -> None:
        """Store flags the way the app does: a soft verdict for each of *numbers*, a weak crop for each of *crop*."""
        for n in numbers:
            repo.save_sharpness(f"h{n}", 0.1, SCORE_VERSION)
        repo.set_soft([f"h{n}" for n in range(1, 7)], {f"h{n}" for n in numbers})
        weak = replace(WorkspaceConfig(), geometry=replace(WorkspaceConfig().geometry, crop_uncertain=True))
        for n in crop:
            repo.save_file_settings(f"h{n}", weak, file_path=str(tmp_path / f"f{n}.tif"))
        session.sync_frame_flags()

    yield SimpleNamespace(controller=controller, session=session, browser=browser, state=session.state, repo=repo, soften=soften)

    for thread in (
        controller.render_thread,
        controller.export_thread,
        controller.thumb_thread,
        controller.norm_thread,
        controller.discovery_thread,
        controller.preview_load_thread,
        controller.prefetch_load_thread,
        controller.scan_thread,
    ):
        if thread is not None and thread.isRunning():
            thread.quit()
            thread.wait()
    del controller, browser
    gc.collect()


def text(label) -> str:
    return re.sub(r"<[^>]+>", "", label.text())


def test_the_count_shows_only_while_a_frame_needs_a_look_and_reads_in_plain_words(review):
    browser = review.browser
    assert browser.review_btn.isHidden() and browser.review_prev_btn.isHidden() and browser.review_next_btn.isHidden()

    review.soften(2, 4, 5)
    assert not browser.review_btn.isHidden() and not browser.review_next_btn.isHidden() and not browser.review_prev_btn.isHidden()
    assert browser.review_btn.text() == "3 frames need a look"

    review.soften(2)
    assert browser.review_btn.text() == "1 frame needs a look"


def test_the_count_follows_a_flag_the_moment_it_is_cleared(review):
    review.soften(2, 4)
    review.session.select_file(0)
    assert review.browser.review_btn.text() == "2 frames need a look"

    review.repo.dismiss_soft("h2")
    review.session.sync_frame_flags(["h2"])
    assert review.browser.review_btn.text() == "1 frame needs a look"

    review.repo.dismiss_soft("h4")
    review.session.sync_frame_flags(["h4"])
    assert review.browser.review_btn.isHidden() and review.browser.review_next_btn.isHidden()


def test_the_count_comes_from_the_badges_so_a_flag_registered_later_counts(review, monkeypatch):
    monkeypatch.setattr(marks, "FRAME_BADGES", (*marks.FRAME_BADGES, ("later_flag", marks.draw_soft_badge)))
    review.state.uploaded_files[3]["later_flag"] = True

    review.browser.sync_ui()

    assert review.browser.review_btn.text() == "1 frame needs a look"


def test_the_count_switches_needs_you_on_and_off_and_the_sheet_button_shows_it(review):
    review.soften(2, 5)
    browser, model = review.browser, review.session.asset_model

    browser.review_btn.click()
    assert model.sheet_filter == "needs_you" and browser.review_btn.isChecked() and browser.act_sheet_needs_you.isChecked()
    assert browser.sheet_btn.property("filtering") is True
    assert shown(review.session) == ["f2.tif", "f5.tif"] and browser.tally_label.text() == "2 of 6 frames"

    browser.review_btn.click()
    assert model.sheet_filter == "all" and not browser.review_btn.isChecked() and browser.act_sheet_all.isChecked()
    assert shown(review.session) == NAMES


def test_the_filter_key_toggles_needs_you_and_a_bound_key_shows_on_the_count(review):
    review.soften(2)
    browser, model = review.browser, review.session.asset_model
    try:
        assert shortcut_ids_in(browser.review_btn.toolTip()) == [], "no key bound by default"

        set_current_bindings({**default_bindings(), "toggle_needs_you": "Ctrl+J"})
        browser.apply_shortcut_tooltips()
        assert shortcut_ids_in(browser.review_btn.toolTip()) == ["toggle_needs_you"]
    finally:
        set_current_bindings(default_bindings())

    browser.toggle_needs_you()
    assert model.sheet_filter == "needs_you" and browser.review_btn.isChecked()
    browser.toggle_needs_you()
    assert model.sheet_filter == "all" and not browser.review_btn.isChecked()


def test_needs_you_is_in_the_sheet_filter_menu_and_is_a_review_not_a_saved_choice(review):
    review.soften(2)
    browser = review.browser

    browser._apply_sheet_filter("keepers")
    browser.act_sheet_needs_you.trigger()

    assert review.session.asset_model.sheet_filter == "needs_you"
    assert review.repo.get_global_setting("sheet_filter") == "keepers", "the next launch opens on the filter saved before it"


def test_turning_needs_you_on_opens_the_first_frame_that_needs_a_look_unless_one_is_open(review):
    review.soften(3, 5)
    review.session.select_file(0)

    review.browser._apply_sheet_filter("needs_you", save=False)
    assert review.state.selected_file_idx == 2

    review.browser._apply_sheet_filter("all", save=False)
    review.session.select_file(4)
    review.browser._apply_sheet_filter("needs_you", save=False)
    assert review.state.selected_file_idx == 4, "a frame that needs a look stays open"


def test_with_nothing_flagged_needs_you_says_so_and_the_link_brings_every_frame_back(review):
    browser = review.browser

    browser._apply_sheet_filter("needs_you", save=False)

    assert not browser.empty_label.isHidden() and browser.list_view.isHidden()
    assert text(browser.empty_label) == "Nothing needs you. Turn off Needs You to see every frame."
    assert not browser.review_btn.isHidden() and browser.review_btn.text() == "Needs You" and browser.review_prev_btn.isHidden()

    browser._clear_frame_filters()
    assert browser.empty_label.isHidden() and not browser.list_view.isHidden()
    assert shown(review.session) == NAMES and browser.review_btn.isHidden()


def test_clearing_the_last_flag_under_needs_you_empties_the_strip_with_that_message(review):
    review.soften(3)
    review.browser._apply_sheet_filter("needs_you", save=False)
    assert shown(review.session) == ["f3.tif"] and review.browser.empty_label.isHidden()

    review.controller.focus_is_fine()

    assert shown(review.session) == [] and text(review.browser.empty_label).startswith("Nothing needs you.")


def test_the_empty_message_does_not_blame_needs_you_when_a_search_hides_the_flagged_frames(review):
    review.soften(3)
    browser = review.browser
    browser._apply_sheet_filter("needs_you", save=False)
    browser.search_input.setText("f5")
    browser._apply_filter()

    assert text(browser.empty_label).startswith("No frames match the search and Needs You filter.")


def test_the_arrows_carry_their_keys_and_follow_a_rebind(review):
    browser = review.browser
    prev, nxt = browser.review_prev_btn, browser.review_next_btn
    try:
        assert (prev.text(), nxt.text()) == (display_key("Alt+Left"), display_key("Alt+Right"))
        assert shortcut_ids_in(nxt.toolTip()) == ["next_flagged_file"] and "Next frame that needs a look" in nxt.toolTip()

        set_current_bindings({**default_bindings(), "next_flagged_file": "Ctrl+J"})
        browser.apply_shortcut_tooltips()
        assert nxt.text() == display_key("Ctrl+J") and display_key("Ctrl+J") in nxt.toolTip()
    finally:
        set_current_bindings(default_bindings())


def test_the_arrows_step_to_the_next_and_previous_frame_that_needs_a_look(review):
    review.soften(2, 4, 6)
    review.session.select_file(0)

    review.browser.review_next_btn.click()
    assert review.state.selected_file_idx == 1
    review.browser.review_next_btn.click()
    review.browser.review_next_btn.click()
    review.browser.review_next_btn.click()
    assert review.state.selected_file_idx == 1, "wrapped past the last"
    review.browser.review_prev_btn.click()
    assert review.state.selected_file_idx == 5


def test_a_step_brings_the_open_frame_into_view_on_the_light_table(review, monkeypatch):
    review.soften(5)
    review.session.select_file(0)
    scrolled = []
    monkeypatch.setattr(review.browser.light_table_view, "scrollTo", lambda index, *hint: scrolled.append(index.row()))
    review.browser.light_table_view.show()
    try:
        review.browser.step_flagged(1)
    finally:
        review.browser.light_table_view.hide()

    assert scrolled == [4]


def test_a_step_with_nowhere_to_go_says_so_quietly(review):
    browser, say = review.browser, review.controller.set_status
    review.session.select_file(0)

    browser.step_flagged(1)
    say.assert_called_once_with("Nothing needs you.", 2000)

    say.reset_mock()
    review.soften(1)
    browser.step_flagged(-1)
    say.assert_called_once_with("No other frame needs a look.", 2000)
    assert review.state.selected_file_idx == 0


# --- the keys ---------------------------------------------------------------------------------------------------


def test_the_actions_are_in_the_registry_and_the_key_handlers_reach_the_strip():
    assert REGISTRY["prev_flagged_file"].default_key == "Alt+Left" and REGISTRY["next_flagged_file"].default_key == "Alt+Right"
    assert REGISTRY["toggle_needs_you"].default_key == "", "the filter has no key until the owner picks one"
    assert {REGISTRY[a].category for a in ("prev_flagged_file", "next_flagged_file", "toggle_needs_you")} == {"Navigation"}

    manager = ShortcutManager.__new__(ShortcutManager)
    manager.window = MagicMock()
    actions = manager._build_actions()
    actions["next_flagged_file"]()
    actions["prev_flagged_file"]()
    actions["toggle_needs_you"]()

    browser = manager.window.file_browser
    assert [c.args for c in browser.step_flagged.call_args_list] == [(1,), (-1,)]
    browser.toggle_needs_you.assert_called_once_with()


# --- clearing a flag moves on -----------------------------------------------------------------------------------


def test_focus_is_fine_opens_the_next_frame_that_needs_a_look_and_the_last_one_says_so(review):
    review.soften(2, 4, 6)
    review.session.select_file(1)

    review.controller.focus_is_fine()
    assert review.state.selected_file_idx == 3 and review.browser.review_btn.text() == "2 frames need a look"
    review.controller.focus_is_fine()
    assert review.state.selected_file_idx == 5 and review.browser.review_btn.text() == "1 frame needs a look"
    review.controller.set_status.assert_not_called()

    review.controller.focus_is_fine()
    assert review.state.selected_file_idx == 5 and review.browser.review_btn.isHidden()
    review.controller.set_status.assert_called_once_with("Nothing needs you.", 2500)


def test_clearing_the_last_frame_of_the_strip_wraps_to_one_before_it(review):
    review.soften(2, 6)
    review.session.select_file(5)

    review.controller.focus_is_fine()

    assert review.state.selected_file_idx == 1


def test_a_frame_that_still_carries_another_flag_stays_open(review):
    review.soften(3, 5, crop=(3,))
    review.session.select_file(2)

    review.controller.focus_is_fine()  # the focus is fine; its crop is still a guess

    assert review.state.selected_file_idx == 2 and review.browser.review_btn.text() == "2 frames need a look"


def test_looks_right_clears_the_crop_flag_and_opens_the_next_frame_that_needs_a_look(review):
    review.soften(5, crop=(2,))
    review.session.select_file(1)
    assert review.state.config.geometry.crop_uncertain

    review.controller.crop_looks_right()

    assert not review.state.uploaded_files[1]["crop_uncertain"]
    assert review.state.selected_file_idx == 4 and review.browser.review_btn.text() == "1 frame needs a look"


def test_under_needs_you_a_cleared_frame_leaves_the_strip_and_the_next_one_opens(review):
    review.soften(2, 4, 6)
    review.browser._apply_sheet_filter("needs_you", save=False)
    assert review.state.selected_file_idx == 1

    review.controller.focus_is_fine()
    assert shown(review.session) == ["f4.tif", "f6.tif"] and review.state.selected_file_idx == 3
    assert review.browser.review_btn.isChecked() and review.browser.review_btn.text() == "2 frames need a look"

    review.controller.focus_is_fine()
    review.controller.focus_is_fine()
    assert shown(review.session) == [] and not review.browser.empty_label.isHidden()
    review.controller.set_status.assert_called_once_with("Nothing needs you.", 2500)


def test_under_needs_you_looks_right_hands_over_too(review):
    review.soften(4, crop=(2,))
    review.session.select_file(1)
    review.browser._apply_sheet_filter("needs_you", save=False)
    assert shown(review.session) == ["f2.tif", "f4.tif"]

    review.controller.crop_looks_right()

    assert shown(review.session) == ["f4.tif"] and review.state.selected_file_idx == 3
    assert review.browser.review_btn.isChecked() and review.browser.review_btn.text() == "1 frame needs a look"


def test_a_flag_cleared_off_the_review_path_moves_nothing(review):
    """Re-detecting a crop clears its flag too; only Looks Right and Focus Is Fine hand over."""
    review.soften(2, 4)
    review.session.select_file(1)

    review.repo.dismiss_soft("h2")
    review.session.sync_frame_flags(["h2"])

    assert review.state.selected_file_idx == 1
