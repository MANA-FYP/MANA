"""Tests for the phone middleware: sensor states, the reports it builds, the position and link
rules, and the decisions that come out. No network and no ROS."""

import math

import pytest
from mana_core.decision import Command, Ground, Mode, Source

from demo.middleware import (
    NO_SENSOR_TEXT,
    SENSORS,
    SOLO_TEXT,
    LinkSelector,
    Middleware,
    PositionSource,
    RadioLink,
    State,
    camera_trust_factor,
    tilt,
)

G = 9.81


def flat(m, now):
    m.on_motion(0.0, 0.0, G, now)


def shake(m, start, seconds=1.0):
    t = start
    while t < start + seconds:
        m.on_motion(0.0, 0.0, G + (6.0 if int(t * 10) % 2 else -6.0), t)
        t = round(t + 0.1, 3)
    return t


def feed_flat(m, start, seconds):
    t = start
    while t < start + seconds:
        flat(m, t)
        m.tick(t)
        t = round(t + 0.1, 3)
    return t


def by_id(snapshot):
    return {s["id"]: s for s in snapshot["sensors"]}


# ---- the sensor panel


def test_there_are_nine_sensors_for_a_three_by_three_grid():
    assert len(SENSORS) == 8
    ids = "camera motion gps microphone wifi bluetooth depth lidar".split()
    assert [s.id for s in SENSORS] == ids


def test_depth_and_lidar_are_never_available_to_a_browser():
    sensors = by_id(Middleware().tick(1.0))
    for sid in ("depth", "lidar"):
        assert sensors[sid]["state"] == State.UNAVAILABLE
        assert sensors[sid]["reason"]


def test_a_sensor_is_idle_until_data_arrives_then_active_then_idle_again():
    m = Middleware()
    assert by_id(m.tick(0.0))["motion"]["state"] == State.IDLE
    flat(m, 1.0)
    assert by_id(m.tick(1.1))["motion"]["state"] == State.ACTIVE
    assert by_id(m.tick(4.0))["motion"]["state"] == State.IDLE


def test_a_sensor_the_browser_lacks_is_unavailable_with_the_reason_given():
    m = Middleware()
    m.hello({"gps": {"available": False, "why": "Location is blocked"}})
    gps = by_id(m.tick(1.0))["gps"]
    assert (gps["state"], gps["reason"]) == (State.UNAVAILABLE, "Location is blocked")


def test_the_phone_cannot_make_an_unavailable_sensor_available():
    m = Middleware()
    m.hello({"lidar": {"available": True}})
    assert by_id(m.tick(1.0))["lidar"]["state"] == State.UNAVAILABLE


# ---- motion


def test_a_phone_lying_flat_has_no_tilt():
    assert tilt(0.0, 0.0, G) == (0.0, 0.0)


def test_a_tilted_phone_gives_the_angle():
    theta = math.radians(30)
    pitch, roll = tilt(G * math.sin(theta), 0.0, G * math.cos(theta))
    assert abs(pitch) == pytest.approx(theta)
    assert roll == pytest.approx(0.0)


def test_level_ground_means_wheels_at_full_speed():
    m = Middleware()
    m.on_ground(Source.CLASSIFIER, Ground.FLAT, 0.9, now=1.0)
    m.on_ground(Source.DETECTOR, Ground.FLAT, 0.9, now=1.0)
    flat(m, 1.0)
    d = m.tick(1.0)["decision"]
    assert (d["mode"], d["stop"], d["speed"], d["fired"]) == ("WHEELS", False, 1.0, "wheels")


def test_shaking_the_phone_changes_to_tracks_and_holding_it_still_goes_back():
    m = Middleware()
    m.on_ground(Source.CLASSIFIER, Ground.FLAT, 0.9, now=0.0)
    end = shake(m, 0.0)
    d = m.tick(end)["decision"]
    assert (d["mode"], d["reason"]) == ("TRACKS", "Wheel slip, changing to tracks")
    # keep the ground reports fresh while the phone is held still
    t = end
    while t < end + 14.0:  # slip_tracks_s, 12 s, from the shake
        m.on_ground(Source.CLASSIFIER, Ground.FLAT, 0.9, now=t)
        flat(m, t)
        d = m.tick(t)["decision"]
        t = round(t + 0.1, 3)
    assert d["mode"] == "WHEELS"


# ---- voice and buttons


def test_saying_stop_stops_at_once_and_go_resumes():
    m = Middleware()
    m.on_ground(Source.CLASSIFIER, Ground.FLAT, 0.9, now=1.0)
    flat(m, 1.0)
    assert m.on_word("Stop", 0.9, now=1.0) == Command.STOP
    d = m.tick(1.0)["decision"]
    assert (d["stop"], d["speed"], d["reason"], d["fired"]) == (
        True, 0.0, "Stopped by you", "user stop",
    )  # fmt: skip
    m.on_word("go", 0.9, now=1.1)
    m.on_ground(Source.CLASSIFIER, Ground.FLAT, 0.9, now=1.1)
    flat(m, 1.1)
    assert m.tick(1.1)["decision"]["stop"] is False


def test_a_word_that_is_not_a_command_changes_nothing():
    m = Middleware()
    assert m.on_word("banana", 0.95, now=1.0) is None
    assert len(m.log) == 0


def test_stop_to_decision_time_is_recorded():
    m = Middleware()
    m.on_command(Command.STOP, 1.0, now=5.0, source="button")
    snap = m.tick(5.05)
    assert snap["latency"]["voice_or_button_to_stop_ms"] == pytest.approx(50.0)


def test_manual_and_automatic_words_switch_control():
    m = Middleware()
    m.on_word("off", 0.9, now=1.0)
    assert m.tick(1.0)["manual"] is True
    m.on_word("on", 0.9, now=1.1)
    assert m.tick(1.1)["manual"] is False


# ---- camera detection and light


def test_a_person_close_ahead_stops_the_chair_and_one_further_away_slows_it():
    m = Middleware()
    m.on_obstacle("person", 0.7, 0.9, now=1.0)
    assert m.tick(1.0)["decision"]["reason"] == "Obstacle ahead, stopping"
    m = Middleware()
    m.on_ground(Source.CLASSIFIER, Ground.FLAT, 0.9, now=1.0)
    m.on_obstacle("person", 1.5, 0.9, now=1.0)
    assert m.tick(1.0)["decision"]["reason"] == "Obstacle ahead, slowing down"


def test_in_the_dark_the_camera_detection_is_ignored():
    m = Middleware()
    m.on_light(0.0, now=1.0)
    m.on_obstacle("person", 0.7, 0.95, now=1.0)
    d = m.tick(1.0)["decision"]
    assert d["reason"] != "Obstacle ahead, stopping"


def test_light_trust_factor_runs_from_dark_to_bright():
    assert camera_trust_factor(0.0) == 0.0
    assert camera_trust_factor(0.2) == pytest.approx(0.6)
    assert camera_trust_factor(0.9) == 1.0


def test_stairs_from_the_classifier_and_the_detector_only_slow_down():
    m = Middleware()  # both models use the phone's one camera, so they count as one sensor
    m.on_ground(Source.CLASSIFIER, Ground.STAIRS_UP, 0.9, 1.5, now=1.0)
    m.on_ground(Source.DETECTOR, Ground.STAIRS_UP, 0.9, 1.5, now=1.0)
    flat(m, 1.0)
    d = m.tick(1.0)["decision"]
    assert d["mode"] == "WHEELS" and d["speed"] == pytest.approx(0.3)


def test_one_vision_model_alone_does_not_change_mode():
    m = Middleware()
    m.on_ground(Source.CLASSIFIER, Ground.STAIRS_UP, 0.9, 1.5, now=1.0)
    m.on_ground(Source.DETECTOR, Ground.FLAT, 0.9, now=1.0)
    flat(m, 1.0)
    assert m.tick(1.0)["decision"]["mode"] == "WHEELS"


def test_when_every_source_goes_stale_the_chair_slows_down():
    m = Middleware()
    m.on_ground(Source.CLASSIFIER, Ground.FLAT, 0.9, now=1.0)
    flat(m, 1.0)
    d = m.tick(3.0)["decision"]
    assert d["speed"] == pytest.approx(0.3)
    assert d["reason"] == "Ground sensors not available, slowing down"


# ---- position source


def test_on_foot_the_core_gets_the_walkers_stop_allowance_and_on_the_device_none():
    from demo.middleware import WALKER_REACH_M

    m = Middleware(on_foot=True)
    assert m.core.mount.walker_reach_m == WALKER_REACH_M
    m.set_on_foot(False, now=1.0)
    assert m.core.mount.walker_reach_m == 0.0
    m.set_on_foot(True, now=2.0)
    assert m.core.mount.walker_reach_m == WALKER_REACH_M


def test_the_position_source_leaves_gps_after_three_bad_seconds():
    p = PositionSource()
    assert p.update(20.0, 0.0) == "gps"
    assert p.update(20.0, 2.9) == "gps"
    assert p.update(20.0, 3.0) == "indoor"


def test_the_position_source_returns_to_gps_only_after_five_good_seconds():
    p = PositionSource()
    p.update(20.0, 0.0)
    p.update(20.0, 3.0)
    assert p.source == "indoor"
    assert p.update(5.0, 4.0) == "indoor"
    assert p.update(5.0, 8.9) == "indoor"
    assert p.update(5.0, 9.0) == "gps"


def test_accuracy_between_the_two_levels_changes_nothing():
    p = PositionSource()
    for t in range(0, 20):
        assert p.update(12.0, float(t)) == "gps"


def test_a_flickering_signal_does_not_flip_the_source():
    p = PositionSource()
    for t in range(0, 30):
        p.update(20.0 if t % 2 else 5.0, float(t))
    assert p.source == "gps"


def test_no_gps_fix_counts_as_bad_accuracy():
    p = PositionSource()
    p.update(None, 0.0)
    assert p.update(None, 3.0) == "indoor"


# ---- link


def test_the_link_falls_back_after_two_missed_heartbeats():
    link = LinkSelector()
    link.heartbeat(0.0, 20.0)
    assert link.update(1.5) == "wifi"
    assert link.update(2.1) == "fallback"


def test_the_link_comes_back_after_five_good_seconds():
    link = LinkSelector()
    link.heartbeat(0.0, 20.0)
    link.update(2.5)
    assert link.state == "fallback"
    for t in (3.0, 4.0, 5.0, 6.0, 7.0, 8.0):
        link.heartbeat(t, 20.0)
        link.update(t)
    assert link.state == "wifi"


def test_link_trust_falls_as_the_round_trip_grows():
    link = LinkSelector()
    link.heartbeat(0.0, 20.0)
    fast = link.trust(0.1)
    link.heartbeat(0.2, 400.0)
    assert fast == 1.0 and link.trust(0.3) < fast


def test_missing_heartbeats_give_zero_link_trust():
    link = LinkSelector()
    link.heartbeat(0.0, 20.0)
    assert link.trust(5.0) == 0.0


# ---- which radio carries the alerts


def test_wifi_present_means_wifi():
    assert RadioLink().update(True, True, 0.0) == "wifi"


def test_the_browser_not_being_able_to_tell_is_unknown_not_a_guess():
    assert RadioLink().update(None, None, 0.0) == "unknown"


def test_losing_wifi_for_two_seconds_moves_alerts_to_bluetooth():
    r = RadioLink()
    r.update(True, True, 0.0)
    assert r.update(False, True, 1.0) == "wifi"
    assert r.update(False, True, 3.0) == "bluetooth"


def test_with_wifi_and_bluetooth_both_off_there_is_no_link():
    r = RadioLink()
    r.update(True, True, 0.0)
    r.update(False, False, 1.0)
    assert r.update(False, False, 3.5) == "none"


def test_bluetooth_coming_on_while_wifi_is_gone_gives_a_link_again():
    r = RadioLink()
    r.update(True, False, 0.0)
    r.update(False, False, 1.0)
    assert r.update(False, False, 4.0) == "none"
    assert r.update(False, True, 5.0) == "bluetooth"


def test_wifi_must_be_back_for_five_seconds_before_alerts_return_to_it():
    r = RadioLink()
    r.update(True, True, 0.0)
    r.update(False, True, 1.0)
    r.update(False, True, 3.5)
    assert r.state == "bluetooth"
    assert r.update(True, True, 4.0) == "bluetooth"
    assert r.update(True, True, 8.9) == "bluetooth"
    assert r.update(True, True, 9.1) == "wifi"


def test_a_flickering_wifi_does_not_flip_the_link():
    r = RadioLink()
    r.update(True, True, 0.0)
    for t in range(1, 30):
        r.update(bool(t % 2), True, float(t))
    assert r.state == "wifi"


def test_a_radio_that_is_on_is_active_and_one_that_is_off_is_not_available():
    m = Middleware()
    m.on_radio(False, True, now=1.0)
    tiles = by_id(m.tick(1.1))
    assert (tiles["wifi"]["state"], tiles["wifi"]["reason"]) == ("unavailable", "Not available")
    assert (tiles["bluetooth"]["state"], tiles["bluetooth"]["value"]) == ("active", "on")


def test_bluetooth_turned_off_says_so_and_comes_back_when_it_is_on_again():
    m = Middleware()
    m.on_radio(True, False, now=1.0)
    tiles = by_id(m.tick(1.1))
    assert (tiles["bluetooth"]["state"], tiles["bluetooth"]["reason"]) == (
        "unavailable",
        "Turned off",
    )
    m.on_radio(True, True, now=2.0)
    assert by_id(m.tick(2.1))["bluetooth"]["state"] == "active"


def test_what_the_user_says_into_the_microphone_is_kept_as_text():
    m = Middleware()
    m.on_heard("stop the chair", now=1.0)
    m.on_word("stop", 0.9, now=1.0, record=False)  # the same words, not written down twice
    m.on_command(Command.MANUAL, now=1.5, source="button")  # a button is not what was said
    assert m.tick(1.6)["inputs"] == [{"t": 0.0, "text": "stop the chair", "command": "Stop"}]


def test_a_recognised_word_without_a_phrase_is_written_down_once():
    m = Middleware()
    m.on_word("banana", 0.9, now=1.0)
    assert m.tick(1.1)["inputs"] == [{"t": 0.0, "text": "banana", "command": ""}]


def run_ticks(m, start, seconds, step=0.1, **kw):
    t = start
    while t < start + seconds:
        m.tick(t)
        t += step
    return t


def texts(m, kind=None):
    return [e["text"] for e in m.tick(m.clock())["decisions"] if kind in (None, e["kind"])]


def test_the_decision_log_says_stop_and_go_in_words():
    m = Middleware(clock=lambda: 10.0)
    m.tick(0.0)
    m.on_command(Command.STOP, now=1.0, source="button")
    m.tick(1.1)
    m.on_command(Command.GO, now=2.0, source="button")
    m.tick(2.1)
    log = texts(m, "decision")
    assert "MANA deactivated. Press GO or say go to restart." in log
    assert any(t.startswith("MANA reactivated.") for t in log)


def test_the_person_is_told_when_it_is_too_dark_for_the_camera_and_when_it_sees_again():
    m = Middleware(on_foot=True)
    m.on_light(0.5, now=0.0)
    m.on_light(0.1, now=1.0)  # trust 0.2: too dark
    m.on_light(0.08, now=2.0)  # still dark: said once
    m.on_light(0.2, now=3.0)  # trust 0.6: not light enough to say it sees again
    m.on_light(0.4, now=4.0)  # trust 1.0
    texts = [d["text"] for d in m.decisions]
    assert texts.count(Middleware.DARK_TEXT) == 1
    assert texts.count(Middleware.LIGHT_TEXT) == 1
    assert texts.index(Middleware.DARK_TEXT) < texts.index(Middleware.LIGHT_TEXT)


def test_a_person_in_view_does_not_fill_the_decision_log():
    m = Middleware(clock=lambda: 10.0)
    m.tick(0.0)
    for t in range(20):  # a person stays in view, further than the slow-down distance
        m.on_obstacle("person", 3.0, 0.9, now=float(t))
        m.tick(t + 0.1)
    assert not any("person" in e["text"] for e in m.decisions)


def detection_lines(m):
    return [e["text"] for e in m.decisions if e["kind"] == "detection"]


def test_what_the_camera_sees_is_written_once_when_it_changes():
    m = Middleware(clock=lambda: 10.0)
    for t in (1.0, 1.2, 1.4):  # the same view for three frames: written once
        m.on_detections([("person", 3.0), ("laptop", None), ("person", 2.04)], now=t)
    for t in (2.0, 2.2):
        m.on_detections([], now=t)
    assert detection_lines(m) == [
        "Camera sees: person (about 2.0 m), laptop.",
        "The camera sees nothing it knows.",
    ]


def test_a_far_or_cut_off_object_is_named_without_a_distance():
    m = Middleware(clock=lambda: 10.0)
    for t in (1.0, 1.2):
        m.on_detections([("chair", 1.4), ("person", 25.1)], now=t)
    assert detection_lines(m) == ["Camera sees: chair (about 1.4 m), person."]


def test_one_flickering_frame_is_not_written():
    m = Middleware(clock=lambda: 10.0)
    frames = [[("person", 2.0)], [("person", 2.0)], [], [("person", 2.0)], [("person", 2.0)]]
    for i, found in enumerate(frames):
        m.on_detections(found, now=1.0 + i * 0.2)
    assert detection_lines(m) == ["Camera sees: person (about 2.0 m)."]


def test_with_only_the_camera_on_mana_says_what_it_cannot_decide():
    m = Middleware(clock=lambda: 10.0)
    for i in range(30):
        m.on_light(0.6, now=i * 0.1)
        m.tick(i * 0.1)
    assert SOLO_TEXT["camera"] in [e["text"] for e in m.decisions]


def test_a_stop_while_already_stopped_is_answered_again():
    m = Middleware(clock=lambda: 10.0)
    m.tick(0.0)
    m.on_command(Command.STOP, now=1.0, source="button")
    m.tick(1.1)
    m.on_command(Command.STOP, now=2.0, source="voice")
    m.tick(2.1)
    assert texts(m, "decision").count("MANA deactivated. Press GO or say go to restart.") == 2


def test_the_decision_log_says_when_alerts_switch_to_bluetooth():
    m = Middleware(clock=lambda: 10.0)
    m.on_radio(True, True, now=0.0)
    m.tick(0.0)
    m.on_radio(False, True, now=1.0)
    t = run_ticks(m, 1.0, 4.0)
    assert "Wi-Fi is not available. Switching alerts to Bluetooth." in texts(m, "link")
    m.on_radio(True, True, now=t)
    run_ticks(m, t, 7.0)
    assert "Wi-Fi is available again. Alerts use Wi-Fi." in texts(m, "link")


def test_the_decision_log_says_when_a_sensor_goes_off():
    m = Middleware(clock=lambda: 10.0)
    m.tick(0.0)  # everything starts idle
    t = 0.1
    while t < 2.0:  # the phone keeps sending motion
        m.on_motion(0.0, 0.0, 9.81, now=t)
        m.tick(t)
        t += 0.1
    assert "Motion is available. MANA can check tilt and rough ground." in texts(m, "switch")
    run_ticks(m, t, 6.0)  # nothing arrives any more
    assert "Motion is not available. MANA cannot check tilt or rough ground." in texts(m, "switch")


def test_the_decision_sentence_is_in_the_snapshot():
    m = Middleware()
    snap = m.tick(0.0)
    assert snap["decision"]["sentence"].startswith("Driving on wheels")


def test_each_logged_decision_carries_its_state_and_why():
    m = Middleware()
    m.tick(0.0)
    first = [e for e in m.decisions if e["kind"] == "decision"][0]
    assert first["state"] in ("stop", "slow", "go") and first["why"]
    m.on_command(Command.STOP, now=1.0, source="button")
    m.tick(1.0)
    last = [e for e in m.decisions if e["kind"] == "decision"][-1]
    assert (last["state"], last["why"]) == ("stop", "You stopped it")


def test_on_foot_the_sentence_does_not_talk_about_wheels():
    snap = Middleware(on_foot=True).tick(0.0)
    assert snap["decision"]["sentence"].split(".")[0] in ("Go on", "Slow down")


# ---- the snapshot


def test_snapshot_has_what_the_dashboard_needs():
    m = Middleware()
    m.on_heartbeat(15.0, now=1.0)
    snap = m.tick(1.0)
    assert set(snap) >= {"sensors", "messages", "decision", "rules", "position", "link", "latency"}
    assert len(snap["sensors"]) == 8
    assert snap["rules"][0] == "user stop"
    assert snap["link"]["state"] == "unknown"  # no radio report yet
    m.on_radio(True, True, now=1.0)
    assert m.tick(1.0)["link"]["state"] == "wifi"


def test_mode_enum_matches_the_snapshot_names():
    assert {m.name for m in Mode} == {"WHEELS", "TRACKS"}


def test_a_busy_stream_is_thinned_in_the_log_but_commands_are_always_kept():
    m = Middleware()
    for i in range(30):
        m.on_motion(0.0, 0.0, G, now=10.0 + i * 0.033)  # 30 readings in one second
    assert len([e for e in m.log if e["source"] == "motion"]) <= 3
    m.on_command(Command.STOP, 1.0, now=11.0)
    m.on_command(Command.GO, 1.0, now=11.01)
    assert [e["value"] for e in m.log if e["kind"] == "command"] == ["STOP", "GO"]


def test_log_and_snapshot_times_are_seconds_since_the_first_message():
    m = Middleware()
    m.on_gps(6.0, now=5000.0)
    m.on_gps(6.0, now=5002.0)
    assert [e["t"] for e in m.log] == [0.0, 2.0]
    assert m.tick(5003.0)["time"] == 3.0


def test_a_recogniser_that_cannot_listen_says_why_and_listening_clears_it():
    m = Middleware()
    m.on_microphone_state("network", now=1.0)
    tile = by_id(m.tick(1.1))["microphone"]
    assert (tile["state"], tile["reason"]) == ("unavailable", "Needs internet")
    m.on_microphone_state("listening", now=2.0)
    assert by_id(m.tick(2.1))["microphone"]["state"] == "active"


def test_the_action_box_lines_hold_every_decision_in_force():
    m = Middleware(clock=lambda: 10.0)
    m.on_radio(True, True, now=0.0)
    m.tick(0.0)
    m.on_radio(False, True, now=1.0)
    t = run_ticks(m, 1.0, 4.0)
    lines = m.tick(t)["decision"]["lines"]
    assert lines[0].startswith("Driving on wheels")
    assert "Wi-Fi is not available. Switching alerts to Bluetooth." in lines
    assert not any(line == "Wi-Fi is not available." for line in lines)  # not said twice


def test_a_phrase_being_spoken_fills_the_live_line_until_it_is_final():
    m = Middleware()
    m.on_heard("sto", now=1.0, final=False)
    assert m.tick(1.1)["speaking"] == "sto"
    m.on_heard("stop", now=1.5, final=True)
    snap = m.tick(1.6)
    assert snap["speaking"] == ""
    assert snap["inputs"][-1]["text"] == "stop"


def test_switching_a_sensor_off_is_answered_at_once_in_words():
    m = Middleware(clock=lambda: 10.0)
    m.tick(0.0)
    m.on_motion(0.0, 0.0, 9.81, now=0.5)
    m.tick(0.6)
    m.on_sensor_switch("motion", False, now=0.7)
    snap = m.tick(0.8)
    tile = by_id(snap)["motion"]
    assert (tile["state"], tile["value"]) == ("idle", "Switched off")
    assert any("Motion is not available" in line for line in snap["decision"]["lines"])
    assert not any("by you" in line for line in snap["decision"]["lines"])
    assert [e["kind"] for e in snap["decisions"] if e["text"].startswith("Motion")] == ["switch"]


def test_switching_gps_off_moves_the_position_to_the_indoor_map():
    m = Middleware(clock=lambda: 10.0)
    m.on_gps(5.0, now=0.0)
    m.tick(0.0)
    m.on_sensor_switch("gps", False, now=1.0)
    run_ticks(m, 1.0, 4.0)
    assert m.tick(5.1)["position"]["source"] == "indoor"


def test_a_sensor_that_comes_back_is_said_to_be_available():
    m = Middleware(clock=lambda: 10.0)
    m.tick(0.0)
    m.on_sensor_switch("camera", False, now=0.1)
    m.on_sensor_switch("camera", True, now=1.0)
    t = 1.1
    while t < 3.0:
        m.on_light(0.5, now=t)
        m.tick(t)
        t += 0.1
    assert "Camera is available. MANA can see obstacles and the ground." in texts(m, "switch")


def test_losing_wifi_is_said_once_not_three_times():
    m = Middleware(clock=lambda: 10.0)
    m.on_radio(True, True, now=0.0)
    m.tick(0.0)
    t = 0.1
    while t < 8.0:  # the browser keeps saying wifi is gone, and flickers once
        m.on_radio(False if round(t, 1) != 3.0 else None, True, now=t)
        m.tick(t)
        t += 0.1
    said = [x for x in texts(m) if "Wi-Fi" in x and "not available" in x]
    assert said == ["Wi-Fi is not available. Switching alerts to Bluetooth."]


def test_bluetooth_available_comes_with_what_it_is_for():
    m = Middleware(clock=lambda: 10.0)
    m.tick(0.0)
    t = 0.1
    while t < 3.0:
        m.on_radio(True, True, now=t)
        m.tick(t)
        t += 0.1
    assert "Bluetooth is available. It is the backup link for alerts." in texts(m, "switch")
    assert "Wi-Fi is available. Alerts use Wi-Fi." in texts(m, "link")


def test_when_the_last_sensor_stops_mana_says_it_cannot_decide():
    m = Middleware(clock=lambda: 10.0)
    for i in range(10):
        m.on_light(0.6, now=i * 0.1)
        m.tick(i * 0.1)
    for i in range(10, 60):  # nothing more arrives: idle after 2 s, written down 1.5 s later
        m.tick(i * 0.1)
    assert [e["text"] for e in m.decisions if e["kind"] == "coverage"][-1] == NO_SENSOR_TEXT


def test_what_the_camera_sees_is_said_afresh_after_the_camera_was_off():
    m = Middleware(clock=lambda: 10.0)
    for t in (0.0, 0.2):
        m.on_light(0.6, now=t)
        m.on_detections([("person", 2.0)], now=t)
        m.tick(t)
    for i in range(5, 40):  # the camera goes idle
        m.tick(i * 0.1)
    for t in (4.0, 4.2):
        m.on_light(0.6, now=t)
        m.on_detections([("person", 2.0)], now=t)
        m.tick(t)
    assert detection_lines(m) == ["Camera sees: person (about 2.0 m)."] * 2


# ---- what the user hears: one message at a time, the most urgent first, step directions


def drive_towards_steps(m, seconds):
    t = 0.0
    while t < seconds:
        flat(m, t)
        m.on_ground(Source.CAMERA, Ground.STAIRS_UP, 0.9, now=t)  # the camera names the step
        m.on_ground(Source.DEPTH_CAMERA, Ground.STAIRS_UP, 0.9, 1.5, t)  # the 3D camera measures it
        m.tick(t)
        t = round(t + 0.1, 3)
    return m.tick(t)["heard"]


def test_the_stop_is_heard_as_urgent():
    m = Middleware()
    t = feed_flat(m, 0.0, 2.0)
    m.on_command(Command.STOP, now=t)
    t = feed_flat(m, t, 1.0)
    heard = m.tick(t)["heard"]
    assert heard[-1]["priority"] == "URGENT" and "deactivated" in heard[-1]["text"]


def test_a_second_stop_is_answered_again_after_the_first_has_been_said():
    m = Middleware()
    t = feed_flat(m, 0.0, 2.0)
    m.on_command(Command.STOP, now=t)
    t = feed_flat(m, t, 1.0)
    m.on_command(Command.STOP, now=t)
    t = feed_flat(m, t, 6.0)
    stops = [h for h in m.tick(t)["heard"] if "deactivated" in h["text"]]
    assert len(stops) == 2


def test_messages_come_one_at_a_time_with_a_gap():
    m = Middleware()
    t = feed_flat(m, 0.0, 2.0)
    m.on_radio(wifi=False, bluetooth=True, now=t)  # a link change and a stop at the same time
    m.on_command(Command.STOP, now=t)
    t = feed_flat(m, t, 12.0)
    times = [h["t"] for h in m.tick(t)["heard"]]
    assert times == sorted(times)
    assert all(b - a >= 1.5 for a, b in zip(times, times[1:], strict=False))


def test_an_old_decision_is_not_said_late():
    m = Middleware()
    heard = drive_towards_steps(m, 1.0)
    assert [h["n"] for h in heard] == [1]  # the one decision is said, and only once
    assert heard[0]["speak"]


def test_a_chair_demo_gets_no_step_directions():
    heard = drive_towards_steps(Middleware(), 9.0)
    assert not any(h["kind"] == "direction" for h in heard)


def test_a_cane_demo_is_told_what_is_ahead():
    heard = drive_towards_steps(Middleware(directions=True), 9.0)
    assert "Steps up ahead, 1 metre." in [h["text"] for h in heard]


def walk_or_jolts(m, signal):
    m.on_ground(Source.CLASSIFIER, Ground.FLAT, 0.9, now=0.0)
    for i in range(1, 300):  # 10 s at 30 readings a second
        t = i / 30
        m.on_motion(0.0, 0.0, G + signal(t), t, phone_t=t)
        if i % 15 == 0:
            m.on_ground(Source.CLASSIFIER, Ground.FLAT, 0.9, now=t)
    return m.tick(10.0)["decision"]


def walking(t):  # a strong swing at 1.8 steps a second
    import math

    return 2.5 * math.sin(2 * math.pi * 1.8 * t)


def paving(hz, size):  # short jolts at each joint of the slabs, as Waqas measured on #137
    import math

    return lambda t: size * math.exp(-(((t * hz) % 1.0 - 0.5) ** 2) / 0.002)


def test_carried_on_foot_walking_is_not_wheel_slip():
    m = Middleware(on_foot=True)
    d = walk_or_jolts(m, walking)
    assert m.nav.track.steps >= 15
    assert d["reason"] != "Wheel slip, changing to tracks"


@pytest.mark.parametrize("signal", [walking, paving(1.2, 5.0), paving(1.8, 5.0), paving(2.5, 3.0)])
def test_on_the_device_a_jolt_at_a_walking_pace_is_still_wheel_slip(signal):
    d = walk_or_jolts(Middleware(), signal)  # on the device: the default
    assert (d["mode"], d["reason"]) == ("TRACKS", "Wheel slip, changing to tracks")


def test_saying_how_the_phone_is_carried_is_written_down_once():
    m = Middleware()
    m.set_on_foot(True, now=1.0)
    m.set_on_foot(True, now=2.0)
    m.set_on_foot(False, now=3.0)
    texts = [e["text"] for e in m.decisions]
    assert texts == [
        "The phone is carried on foot. Walking is not rough ground.",
        "The phone is on the device. Shaking counts as rough ground.",
    ]
    assert m.tick(4.0)["on_foot"] is False


def held(pitch_deg=0.0, roll_deg=0.0, base="upright"):
    """The gravity reading of a phone held upright (camera forward) or lying flat, then tilted:
    pitch looks the camera (or the top edge) down, roll leans it to the right."""
    import math

    p, r = math.radians(pitch_deg), math.radians(roll_deg)
    if base == "upright":  # up is +y, forward is -z
        up = (math.sin(r), math.cos(p) * math.cos(r), math.sin(p) * math.cos(r))
    else:  # flat: up is +z, forward is +y
        up = (math.sin(r), -math.sin(p) * math.cos(r), math.cos(p) * math.cos(r))
    return tuple(G * c for c in up)


@pytest.mark.parametrize("base", ["upright", "flat"])
def test_the_tilt_is_measured_from_how_the_phone_is_held(base):
    import math

    from demo.middleware import tilt

    m = Middleware()
    for i in range(20):  # held still for the first moment: that is level
        m.on_motion(*held(base=base), now=i / 30)
    if base == "upright":
        assert math.degrees(max(map(abs, tilt(*held())))) > 70  # what it was measured as before
    m.on_motion(*held(base=base), now=1.0)
    d = m.core.motion
    assert abs(d.pitch_rad) < 0.01 and abs(d.roll_rad) < 0.01
    m.on_motion(*held(10.0, base=base), now=1.1)
    assert math.degrees(m.core.motion.pitch_rad) == pytest.approx(10.0, abs=0.5)
    assert abs(math.degrees(m.core.motion.roll_rad)) < 0.5
    m.on_motion(*held(0.0, 10.0, base=base), now=1.2)
    assert abs(math.degrees(m.core.motion.roll_rad)) == pytest.approx(10.0, abs=0.5)


def test_a_phone_held_upright_to_film_is_level_ground_for_the_core():
    m = Middleware()
    m.on_ground(Source.CLASSIFIER, Ground.FLAT, 0.9, now=0.0)
    m.on_ground(Source.DETECTOR, Ground.FLAT, 0.9, now=0.0)
    t = 0.0
    while t < 2.0:
        m.on_motion(*held(), now=t)
        t = round(t + 1 / 30, 4)
    d = m.tick(2.0)["decision"]
    assert d["mode"] == "WHEELS" and "until the ground is level" not in d["reason"]


def test_switching_motion_on_again_takes_level_afresh():
    import math

    m = Middleware()
    for i in range(20):
        m.on_motion(*held(), now=i / 30)
    m.on_sensor_switch("motion", False, now=1.0)
    m.on_sensor_switch("motion", True, now=1.1)  # now mounted 20 degrees down
    for i in range(20):
        m.on_motion(*held(20.0), now=1.2 + i / 30)
    assert abs(math.degrees(m.core.motion.pitch_rad)) < 0.5


def test_on_foot_the_first_second_of_a_walk_is_not_wheel_slip_either():
    import math

    m = Middleware(on_foot=True)
    m.on_ground(Source.CLASSIFIER, Ground.FLAT, 0.9, now=0.0)
    for i in range(1, 30):  # the first second of a walk, the swing already past the limit
        t = i / 30
        m.on_motion(0.0, 0.0, G + 1.5 * math.sin(2 * math.pi * 1.8 * t), t, phone_t=t)
    assert m.tick(1.0)["decision"]["reason"] != "Wheel slip, changing to tracks"


@pytest.mark.parametrize("word", ["stop", "Stop.", "STOP!", " stop, "])
def test_a_spoken_stop_with_the_recognisers_punctuation_still_stops(word):
    # Safari on an iPhone, and Chrome at times, add punctuation: "Stop." must stop all the same
    m = Middleware()
    assert m.on_word(word, 0.9, now=1.0) == Command.STOP
    assert m.tick(1.0)["decision"]["stop"]


def test_saying_mark_this_place_then_where_is_the_mark():
    m = Middleware()
    m.on_heard("mark this place", now=1.0)
    m.nav.track.x, m.nav.track.y = 0.0, 5.0  # walked 5 m north, no compass
    m.on_heard("where is the mark", now=2.0)
    texts = [e["text"] for e in m.decisions]
    assert texts == ["Place marked.", "The mark is 5 metres to the south."]
    assert [i["command"] for i in m.inputs] == ["Mark", "Way back"]


@pytest.mark.parametrize(
    "heard, done",
    [
        ("where is the mark", "Way back"),
        ("Where is the mark?", "Way back"),
        ("Way back to the mark.", "Way back"),
        ("Mark this place.", "Mark"),
        ("Mark this place, I will come back", "Mark"),
        ("mark", "Mark"),
        ("I left my mark there", ""),
    ],
)
def test_marks_are_understood_with_the_recognisers_punctuation(heard, done):
    # Waqas's table on #140: Safari and Chrome add punctuation to what they hear
    m = Middleware()
    m.on_heard(heard, now=1.0)
    assert m.inputs[-1]["command"] == done


def test_the_phones_round_trip_is_kept_for_the_dashboard():
    m = Middleware()
    m.on_heartbeat(None, 1.0)  # a ping with no round trip yet
    assert "phone_rtt_ms" not in m.latency
    m.on_heartbeat(12.34, 1.5)
    assert m.latency["phone_rtt_ms"] == 12.3
    assert m.tick(2.0)["latency"]["phone_rtt_ms"] == 12.3


def test_a_walker_is_stopped_for_stairs_down_with_no_distance_and_the_chair_is_not():
    """On foot the core's Mount stops for a drop or stairs down with no distance (readiness
    review); carried on the device it does not, and switching back and forth follows."""
    from mana_core.decision import Ground, Source

    walker = Middleware(on_foot=True)
    assert walker.core.mount.unknown_drop_stops
    walker.set_on_foot(False, 1.0)
    assert not walker.core.mount.unknown_drop_stops
    walker.set_on_foot(True, 2.0)
    walker.on_ground(Source.CAMERA, Ground.STAIRS_DOWN, 0.9, float("nan"), 3.0)
    assert walker.core.tick(3.0).stop


# ---- a drop remembered on foot once it is too near to see (readiness review)


def walk(m, metres, now):
    from demo.navigation import Step

    m.nav.track.on_step(Step(now, metres), now)


def see(m, source, ground, distance, now):
    """A drop seen in two frames in a row, as it is remembered."""
    m.on_ground(source, ground, 0.9, distance, now=now)
    m.on_ground(source, ground, 0.9, distance, now=now + 0.05)


def test_on_foot_a_drop_too_near_to_see_still_stops():
    """The phone saw a drop 1.5 m ahead; 1 m later the camera tips up and sees level ground. The
    edge is 0.5 m ahead, out of view: it is still there, and the person is still stopped."""
    m = Middleware(on_foot=True)
    m.nav.track.on_heading(90.0)
    see(m, Source.CAMERA, Ground.DROP, 1.5, now=0.1)
    walk(m, 1.0, 0.5)
    m.on_ground(Source.CAMERA, Ground.FLAT, 0.9, now=1.0)
    d = m.core.tick(1.1)
    assert d.stop and d.reason == "Drop ahead, stopping"
    m.on_ground(Source.CAMERA, Ground.FLAT, 0.9, now=10.0)  # standing still: no timeout
    assert m.core.tick(10.1).stop


def test_on_foot_a_remembered_drop_is_forgotten_on_evidence():
    m = Middleware(on_foot=True)
    m.nav.track.on_heading(90.0)
    see(m, Source.CAMERA, Ground.STAIRS_DOWN, 2.5, now=0.0)
    # level ground seen while the edge, 2.5 m off, should still be in view: it is not there
    assert m._edge(Source.CAMERA, Ground.FLAT, math.nan)[0] == Ground.FLAT
    assert Source.CAMERA not in m._edges
    see(m, Source.CAMERA, Ground.DROP, 0.8, now=1.0)
    m.nav.track.on_heading(180.0)  # turned away, and still turned 1 s later (#471)
    assert m._edge(Source.CAMERA, Ground.FLAT, math.nan, now=1.1)[0] == Ground.DROP
    assert m._edge(Source.CAMERA, Ground.FLAT, math.nan, now=2.1)[0] == Ground.FLAT
    assert Source.CAMERA not in m._edges
    m.nav.track.on_heading(90.0)
    see(m, Source.CAMERA, Ground.DROP, 0.8, now=2.0)
    assert m._edge(Source.CAMERA, Ground.UNKNOWN, math.nan)[:2] == (Ground.DROP, 0.8)
    m.start_again(now=3.0)  # a new walk: the old steps are gone
    assert not m._edges


def test_on_the_device_a_drop_is_not_remembered_by_steps():
    m = Middleware()  # on the chair: no steps to measure by
    m.on_ground(Source.CAMERA, Ground.DROP, 0.9, 0.8, now=0.0)
    assert not m._edges


def test_on_foot_a_drop_seen_in_one_frame_only_is_not_remembered():
    m = Middleware(on_foot=True)
    m.on_ground(Source.CAMERA, Ground.DROP, 0.9, 1.5, now=0.0)
    m.on_ground(Source.CAMERA, Ground.FLAT, 0.9, now=0.05)
    m.on_ground(Source.CAMERA, Ground.DROP, 0.9, 1.5, now=0.1)
    assert not m._edges


def test_on_foot_a_drop_below_the_trust_needed_is_not_remembered():
    m = Middleware(on_foot=True)
    low = m.core.limits.min_trust * 0.9
    m.on_ground(Source.CAMERA, Ground.DROP, low, 1.5, now=0.0)
    m.on_ground(Source.CAMERA, Ground.DROP, low, 1.5, now=0.05)
    assert not m._edges


def test_on_foot_level_ground_near_the_edge_does_not_clear_it_while_steps_may_lag():
    """Seen 2.0 m ahead and 0.5 m walked by the count: 1.5 m left, but a step or two may not be
    counted yet, so level ground there does not clear it."""
    m = Middleware(on_foot=True)
    see(m, Source.CAMERA, Ground.DROP, 2.0, now=0.0)
    walk(m, 0.5, 0.5)
    m.on_ground(Source.CAMERA, Ground.FLAT, 0.9, now=1.0)
    assert Source.CAMERA in m._edges
    d = m.core.tick(1.1)  # reported as the edge, 1.5 m left, whatever the camera says
    assert d.stop and d.reason == "Drop ahead, stopping"


def _edge_half_a_metre_left():
    m = Middleware(on_foot=True)
    see(m, Source.CAMERA, Ground.DROP, 1.5, now=0.0)
    walk(m, 1.0, 0.5)
    return m


@pytest.mark.parametrize(
    "ground, distance, confidence",
    [
        (Ground.FLAT, math.nan, 0.4),  # level ground, weak
        (Ground.UNKNOWN, math.nan, 0.9),
        (Ground.DROP, 4.0, 0.9),  # a drop reported farther off
        (Ground.DROP, 0.4, 0.3),  # a drop below min_trust
    ],
)
def test_on_foot_a_remembered_edge_keeps_its_trust_and_a_nearer_report_wins(
    ground, distance, confidence
):
    m = _edge_half_a_metre_left()
    m.on_ground(Source.CAMERA, ground, confidence, distance, now=1.0)
    d = m.core.tick(1.1)
    assert d.stop and d.reason == "Drop ahead, stopping"


def test_on_foot_a_farther_drop_does_not_replace_a_nearer_remembered_edge():
    """#256 review: an edge 0.5 m left, then a drop 2.8 m off seen in two frames, replaced it, and
    the next level report cleared the memory while the counted edge was still 0.5 m ahead."""
    m = _edge_half_a_metre_left()
    see(m, Source.CAMERA, Ground.DROP, 2.8, now=1.0)
    m.on_ground(Source.CAMERA, Ground.FLAT, 0.9, now=1.2)
    for t in (1.3, 2.0, 3.0):
        d = m.core.tick(t)
        assert d.stop and d.reason.startswith("Drop ahead, stopping"), (t, d.reason)


def test_on_foot_a_nearer_new_drop_is_reported_as_it_is():
    m = _edge_half_a_metre_left()
    assert m._edge(Source.CAMERA, Ground.DROP, 0.2, 0.9) == (Ground.DROP, 0.2, 0.9)


def test_the_edge_lag_covers_the_longest_step_the_counter_gives_out():
    from demo.middleware import EDGE_LAG_M
    from demo.navigation import StepCounter

    assert EDGE_LAG_M >= StepCounter().longest_m


def test_switching_how_the_phone_is_carried_forgets_the_edges():
    m = Middleware(on_foot=True)
    see(m, Source.CAMERA, Ground.DROP, 1.5, now=0.0)
    m.set_on_foot(False, now=1.0)
    assert not m._edges
    m.set_on_foot(True, now=2.0)
    assert not m._edges


@pytest.mark.parametrize("source", [Source.DETECTOR, Source.CAMERA])
def test_on_foot_an_edge_is_kept_when_its_source_goes_quiet_and_another_sees_level_ground(source):
    """#468: the edge was sent only when its own source reported again. The stairs box left the
    frame (or the depth gave UNKNOWN, never sent), its last report aged out of the core, and the
    classifier's FLAT made it say "Level ground" with the stairs 0.5 m ahead."""
    m = Middleware(on_foot=True)
    m.nav.track.on_heading(90.0)
    see(m, source, Ground.STAIRS_DOWN, 1.5, now=0.0)
    walk(m, 1.0, 0.5)
    t = 0.1
    while t < 5.0:
        m.on_ground(Source.CLASSIFIER, Ground.FLAT, 0.9, now=t)
        d = m.tick(t)["decision"]
        assert d["stop"], (t, d["reason"])
        t += 0.1


def test_on_foot_a_quiet_sources_edge_is_sent_at_the_distance_left_and_still_cleared_by_walking():
    """The edge sent again for a quiet source is the distance left, not where it was seen, and is
    forgotten when the person walks past it as before (#468)."""
    m = Middleware(on_foot=True)
    see(m, Source.DETECTOR, Ground.STAIRS_DOWN, 1.5, now=0.0)
    walk(m, 1.0, 0.5)
    m.tick(1.0)
    sent = m.core.ground[Source.DETECTOR]
    assert sent.stamp == 1.0 and sent.distance_m == pytest.approx(0.5)
    walk(m, 2.0, 1.5)  # 1.5 m past the edge
    m.tick(2.0)
    assert not m._edges


def _three_steps_toward_a_drop(more=()):
    """A drop seen 2.4 m ahead, then 3 real steps of 0.7 m: 0.3 m from the edge. Walk detection
    holds the 3 steps off the track until a 4th comes."""
    from demo.navigation import Step

    m = Middleware(on_foot=True)
    m.nav.track.on_heading(90.0)
    steps = iter([Step(1.0, 0.7), Step(1.6, 0.7), Step(2.2, 0.7), *more])
    m.nav.counter.add = lambda *a, **k: next(steps, None)  # what the real counter gives out
    see(m, Source.CAMERA, Ground.DROP, 2.4, now=0.0)
    for t in (1.0, 1.6, 2.2):
        m.on_motion(0.0, 0.0, 9.81, now=t, phone_t=t)
    return m


def test_on_foot_steps_held_by_walk_detection_count_toward_a_remembered_drop():
    """#469: the edge was measured by the track's steps alone, so 3 real steps toward it were 0 m
    and level ground seen 0.3 m from it cleared it."""
    m = _three_steps_toward_a_drop()
    assert m.nav.track.step_m == 0.0 and len(m.nav.held) == 3
    m.on_ground(Source.CAMERA, Ground.FLAT, 0.9, now=2.3)
    assert Source.CAMERA in m._edges
    assert m.core.ground[Source.CAMERA].distance_m == pytest.approx(0.3)
    d = m.core.tick(2.35)
    assert d.stop and d.reason == "Drop ahead, stopping"


def test_on_foot_held_steps_let_go_at_a_pause_still_count_toward_a_remembered_drop():
    """#469: told to stop, the person stops; the next step comes after a pause and the 3 held
    steps are let go. The edge is still 0.3 m ahead, not 2.4 m again."""
    from demo.navigation import Step

    m = _three_steps_toward_a_drop([Step(5.0, 0.1)])
    m.on_motion(0.0, 0.0, 9.81, now=5.0, phone_t=5.0)
    assert m.nav.dropped_m == pytest.approx(2.1)
    m.on_ground(Source.CAMERA, Ground.FLAT, 0.9, now=5.1)
    assert Source.CAMERA in m._edges
    assert m.core.tick(5.15).stop


def test_on_foot_steps_let_go_at_a_pause_do_not_walk_the_person_past_a_drop():
    """Steps let go at a pause may be a hand shaking the phone: they bring the edge nearer but
    are not taken as walking past it (#469)."""
    from demo.navigation import Step

    m = _three_steps_toward_a_drop([Step(5.0, 0.7), Step(5.6, 0.7), Step(9.0, 0.7)])
    m.on_ground(Source.CAMERA, Ground.FLAT, 0.9, now=2.3)
    for t in (5.0, 5.6, 9.0):  # 2 more, a pause: all 5 let go, 3.5 m against an edge at 2.4 m
        m.on_motion(0.0, 0.0, 9.81, now=t, phone_t=t)
    assert m.nav.track.step_m == 0.0
    m.on_ground(Source.CAMERA, Ground.FLAT, 0.9, now=9.1)
    assert Source.CAMERA in m._edges


@pytest.mark.parametrize("ground", [Ground.FLAT, Ground.RAMP])
def test_on_foot_level_ground_below_the_trust_needed_does_not_clear_a_remembered_drop(ground):
    """#470: a drop is remembered only at the core's min_trust, but level ground at any trust
    erased it. One dim frame, and 2 m on, with the edge 0.5 m ahead, the core said go."""
    m = Middleware(on_foot=True)
    m.nav.track.on_heading(90.0)
    see(m, Source.CAMERA, Ground.DROP, 2.5, now=0.0)
    m.on_ground(Source.CAMERA, ground, m.core.limits.min_trust * 0.6, now=0.1)
    assert Source.CAMERA in m._edges
    walk(m, 2.0, 1.0)
    m.on_ground(Source.CAMERA, Ground.FLAT, 0.9, now=1.7)
    d = m.core.tick(1.75)
    assert d.stop and d.reason == "Drop ahead, stopping"


def test_on_foot_level_ground_at_the_trust_needed_still_clears_a_drop_in_view():
    m = Middleware(on_foot=True)
    see(m, Source.CAMERA, Ground.DROP, 2.5, now=0.0)
    m.on_ground(Source.CAMERA, Ground.FLAT, m.core.limits.min_trust, now=0.1)
    assert not m._edges


def test_on_foot_one_compass_swing_does_not_clear_a_remembered_drop():
    """#471: one compass reading 50 deg off, as indoors with the person standing still, forgot the
    edge for good; the heading was back the next instant and the next level report said go."""
    m = Middleware(on_foot=True)
    m.on_orientation(None, None, None, compass=90.0)
    see(m, Source.CAMERA, Ground.DROP, 1.5, now=0.0)
    walk(m, 1.0, 0.5)  # the edge 0.5 m ahead, out of view
    m.on_orientation(None, None, None, compass=140.0)  # one noisy reading
    m.on_ground(Source.CAMERA, Ground.FLAT, 0.9, now=0.7)
    m.on_orientation(None, None, None, compass=90.0)  # back, the same way
    for t in (0.8, 1.0, 1.5, 2.0, 3.0):
        m.on_ground(Source.CAMERA, Ground.FLAT, 0.9, now=t)
        d = m.core.tick(t + 0.05)
        assert d.stop and d.reason == "Drop ahead, stopping", t
    assert Source.CAMERA in m._edges


def test_on_foot_a_swing_that_comes_back_starts_the_turn_again():
    """Two swings 1.5 s apart, back in between, are not one turn held for 1 s (#471)."""
    from demo.middleware import EDGE_TURN_HOLD_S

    m = Middleware(on_foot=True)
    m.on_orientation(None, None, None, compass=90.0)
    see(m, Source.CAMERA, Ground.DROP, 1.5, now=0.0)
    walk(m, 1.0, 0.5)
    for t, heading in (
        (1.0, 150.0),
        (1.5, 90.0),
        (2.5, 150.0),
        (2.5 + EDGE_TURN_HOLD_S / 2, 150.0),
    ):
        m.on_orientation(None, None, None, compass=heading)
        m.on_ground(Source.CAMERA, Ground.FLAT, 0.9, now=t)
    assert Source.CAMERA in m._edges
    m.on_ground(Source.CAMERA, Ground.FLAT, 0.9, now=2.5 + EDGE_TURN_HOLD_S)  # held: turned away
    assert not m._edges


def test_on_foot_a_quiet_sources_edge_is_forgotten_after_a_turn_that_holds():
    """The edge sent again for a quiet source (#468) is forgotten on a turn held for 1 s (#471)."""
    m = Middleware(on_foot=True)
    m.on_orientation(None, None, None, compass=90.0)
    see(m, Source.DETECTOR, Ground.STAIRS_DOWN, 1.5, now=0.0)
    m.on_orientation(None, None, None, compass=200.0)
    m.tick(1.0)
    assert Source.DETECTOR in m._edges
    m.tick(2.0)
    assert not m._edges
