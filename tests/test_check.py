"""The conformance check: the same assertions against the fake or a real station."""

from __future__ import annotations

import itertools
import json
import re
import sys
from types import SimpleNamespace

import pytest

from fugleramme import check, fake
from fugleramme.check import run
from fugleramme.settings import SettingsStore
from fugleramme.source import BIRDNET_GO, BIRDWEATHER, CAMERA


def test_a_healthy_detector_answers_everything(detector, tmp_path, capsys):
    url, _httpd = detector()
    assert run(url, "", "", tmp_path) == 0
    assert "FAIL" not in capsys.readouterr().out


def test_a_detector_that_is_gone_fails_every_query(detector, tmp_path, capsys):
    url, httpd = detector()
    httpd.shutdown()
    httpd.server_close()

    assert run(url, "", "", tmp_path) == 1
    out = capsys.readouterr().out
    assert "FAIL reachable" in out and "failed" in out


def test_a_private_detector_fails_without_credentials(detector, tmp_path):
    url, _httpd = detector(password="hunter2")
    assert run(url, "", "", tmp_path) == 1
    assert run(url, "birdnet", "hunter2", tmp_path) == 0


def test_a_detector_that_only_gates_the_names_fails_the_language_check(detector, tmp_path, capsys):
    """Every detection answers, so the check would otherwise report a station
    the frame cannot get a single common name out of as all good (#45)."""
    url, _httpd = detector(password="hunter2", private=False)

    assert run(url, "", "", tmp_path) == 1
    out = capsys.readouterr().out
    assert "ok   species, 24 hours" in out
    assert "FAIL name languages" in out and "needs a password" in out

    assert run(url, "", "hunter2", tmp_path) == 0


def test_a_birdweather_station_answers_everything(detector, tmp_path, capsys):
    url, _httpd = detector(birdweather=True)
    assert run(f"{url}/stations/{fake.STATION_ID}", "", "", tmp_path, BIRDWEATHER) == 0
    out = capsys.readouterr().out
    assert f"ok   station {fake.STATION_ID}              {fake.STATION_NAME}" in out


def test_several_stations_are_a_line_each(detector, tmp_path, capsys):
    url, _httpd = detector(birdweather=True)
    stations = f"{url}/stations/{fake.STATION_ID}, {url}/stations/404"
    assert run(stations, "", "", tmp_path, BIRDWEATHER) == 1  # the missing one fails
    out = capsys.readouterr().out
    assert f"ok   station {fake.STATION_ID}              {fake.STATION_NAME}" in out
    assert "FAIL station 404            no such station" in out
    assert "ok   species, all time" in out  # the other station still answers


def test_a_station_birdweather_does_not_have_is_named_as_such(detector, tmp_path, capsys):
    url, _httpd = detector(birdweather=True)
    assert run(f"{url}/stations/404", "", "", tmp_path, BIRDWEATHER) == 1
    assert "FAIL station 404            no such station" in capsys.readouterr().out


def test_a_camera_log_answers_everything(tmp_path, capsys):
    log = tmp_path / "detections.log"
    log.write_text(
        "2026-10-21 20:17:57  driveway__2026-10-21t23-26-26-00-00  cricetidae family"
        "  best=0.96  frames=1/10\n"
    )
    assert run(str(log), "", "", tmp_path, CAMERA) == 0
    out = capsys.readouterr().out
    assert "ok   reachable              1 detections" in out
    assert "ok   name languages         en, sci" in out  # English from its animals file


def test_a_camera_log_that_is_not_there_fails(tmp_path, capsys):
    assert run(str(tmp_path / "detections.log"), "", "", tmp_path, CAMERA) == 1
    assert "FAIL reachable" in capsys.readouterr().out


def test_another_detector_is_read_as_what_its_address_says(tmp_path, monkeypatch):
    """A station's page, or its ID, is BirdWeather's whatever is saved, and a
    path a camera's log; with no address given the saved type and its own
    address stand."""
    config = tmp_path / "settings.json"
    station = "https://app.birdweather.com/stations/1"
    SettingsStore(config).update(detector_kind=BIRDWEATHER, detector_station=station)
    ran = []
    monkeypatch.setattr(check, "run", lambda url, _u, _p, _dir, kind: ran.append((url, kind)) or 0)

    for argv in (
        ["31086"],
        ["31086,15982"],
        ["http://pi.local:8090"],
        ["pi.local:8090"],
        ["~/critter-cam/results/detections.log"],
        ["./detections.log"],
        [],
    ):
        detector = ["--detector", *argv] if argv else []
        monkeypatch.setattr(sys, "argv", ["fugleramme-check", "--config", str(config), *detector])
        try:
            check.main()
        except SystemExit:
            pass

    assert ran == [
        ("https://app.birdweather.com/stations/31086", BIRDWEATHER),
        (
            "https://app.birdweather.com/stations/31086, https://app.birdweather.com/stations/15982",
            BIRDWEATHER,
        ),
        ("http://pi.local:8090", BIRDNET_GO),
        ("http://pi.local:8090", BIRDNET_GO),  # no scheme is plain HTTP
        ("~/critter-cam/results/detections.log", CAMERA),
        ("./detections.log", CAMERA),
        (station, BIRDWEATHER),
    ]


def test_no_station_saved_is_said_without_asking(tmp_path, monkeypatch):
    config = tmp_path / "settings.json"
    SettingsStore(config).update(detector_kind=BIRDWEATHER)
    monkeypatch.setattr(check, "run", lambda *args: pytest.fail("asked BirdWeather"))
    monkeypatch.setattr(sys, "argv", ["fugleramme-check", "--config", str(config)])
    with pytest.raises(SystemExit, match="No BirdWeather station is saved"):
        check.main()

    SettingsStore(config).update(detector_kind=CAMERA)
    with pytest.raises(SystemExit, match="No camera log is saved"):
        check.main()


# --- --json ---

LOG_LINE = (
    "2026-10-21 20:17:57  driveway__2026-10-21t23-26-26-00-00  cricetidae family"
    "  best=0.96  frames=1/10\n"
)
NAMES = [
    "reachable",
    "species, 6 hours",
    "species, 24 hours",
    "species, all time",
    "latest detection",
    "life list",
    "name languages",
]


def _clock(monkeypatch):
    ticks = itertools.count()
    # only what check.py sees: other threads and modules keep the real clock
    monkeypatch.setattr(check, "time", SimpleNamespace(monotonic=lambda: next(ticks) * 0.25))


def _json(capsys):
    return json.loads(capsys.readouterr().out)


def test_text_output_is_unchanged_for_a_healthy_camera_log(tmp_path, capsys, monkeypatch):
    _clock(monkeypatch)
    log = tmp_path / "detections.log"
    log.write_text(LOG_LINE)
    assert run(str(log), "", "", tmp_path, CAMERA) == 0
    assert capsys.readouterr().out == (
        f"{log}\n\n"
        "ok   reachable              1 detections (0.2s)\n"
        "ok   species, 6 hours       0 species (0.2s)\n"
        "ok   species, 24 hours      0 species (0.2s)\n"
        "ok   species, all time      1 species (0.2s)\n"
        "ok   latest detection       cricetidae family at 2026-10-21 19:26:26-04:00 (0.2s)\n"
        "ok   life list              1 species, earliest 2026-10-21 (0.2s)\n"
        "ok   name languages         en, sci (0.2s)\n"
        "\nall good\n"
    )


def test_text_output_is_unchanged_for_a_missing_camera_log(tmp_path, capsys, monkeypatch):
    _clock(monkeypatch)
    log = tmp_path / "gone.log"
    assert run(str(log), "", "", tmp_path, CAMERA) == 1
    why = f"{log} unreadable: [Errno 2] No such file or directory: '{log}'"
    assert capsys.readouterr().out == (
        f"{log}\n\n"
        f"FAIL reachable              {why} (0.2s)\n"
        f"FAIL species, 6 hours       {why} (0.2s)\n"
        f"FAIL species, 24 hours      {why} (0.2s)\n"
        f"FAIL species, all time      {why} (0.2s)\n"
        f"FAIL latest detection       {why} (0.2s)\n"
        f"FAIL life list              {why} (0.2s)\n"
        "ok   name languages         en, sci (0.2s)\n"
        "\n6 failed\n"
    )


def _assert_golden(out, header, lines, footer):
    """The whole stdout, byte for byte. A detail is a regex: literal where the fake
    is deterministic, a pinned shape where it varies with the clock or the data
    (counts, timestamps), `.+` only for OS-dependent error texts."""
    expected = (
        re.escape(header + "\n\n")
        + "".join(
            re.escape(f"{mark} {label:<22} ") + detail + re.escape(f" ({secs}s)\n")
            for mark, label, detail, secs in lines
        )
        + re.escape(f"\n{footer}\n")
    )
    assert re.fullmatch(expected, out), out


_SPECIES = r"\d+ species"
_DETAILS = {
    "reachable": "answered",
    "species, 6 hours": _SPECIES,
    "species, 24 hours": _SPECIES,
    "species, all time": _SPECIES,
    "latest detection": r"\S.* at .+",  # the timestamp varies
    "life list": r"\d+ species, earliest \d{4}-\d\d-\d\d",
    "name languages": r"(?:\w[\w-]*, )*sci(?:, \w[\w-]*)*",
}


def test_text_output_is_unchanged_for_a_healthy_birdnet_go(detector, tmp_path, capsys, monkeypatch):
    url, _httpd = detector()
    _clock(monkeypatch)
    assert run(url, "", "", tmp_path) == 0
    lines = [("ok  ", name, _DETAILS[name], "0.2") for name in NAMES]
    _assert_golden(capsys.readouterr().out, url, lines, "all good")


def test_text_output_is_unchanged_for_a_gone_birdnet_go(detector, tmp_path, capsys, monkeypatch):
    url, httpd = detector()
    httpd.shutdown()
    httpd.server_close()
    _clock(monkeypatch)
    assert run(url, "", "", tmp_path) == 1
    out = capsys.readouterr().out
    # the name list needs no detector, so whether it passes is not what this pins
    lines = [("FAIL", name, ".+", "0.2") for name in NAMES[:-1]]  # OS-dependent error text
    failed = out.count("FAIL ")
    lines.append(("ok  " if failed == 6 else "FAIL", "name languages", ".+", "0.2"))
    _assert_golden(out, url, lines, f"{failed} failed")


def test_text_output_is_unchanged_for_two_stations(detector, tmp_path, capsys, monkeypatch):
    url, _httpd = detector(birdweather=True)
    _clock(monkeypatch)
    stations = f"{url}/stations/{fake.STATION_ID}, {url}/stations/404"
    assert run(stations, "", "", tmp_path, BIRDWEATHER) == 1
    lines = [
        ("ok  ", f"station {fake.STATION_ID}", re.escape(fake.STATION_NAME), "0.2"),
        ("FAIL", "station 404", "no such station", "0.5"),
        *[("ok  ", name, _DETAILS[name], "0.2") for name in NAMES[1:]],
    ]
    _assert_golden(capsys.readouterr().out, stations, lines, "1 failed")


def test_json_for_a_healthy_birdnet_go(detector, tmp_path, capsys):
    url, _httpd = detector()
    assert run(url, "", "", tmp_path, as_json=True) == 0
    document = _json(capsys)
    assert set(document) == {"detector", "checks", "failed"}
    assert document["failed"] == 0
    assert document["detector"] == {"address": url, "kind": "birdnet-go"}
    assert [c["name"] for c in document["checks"]] == NAMES
    for entry in document["checks"]:
        assert isinstance(entry["name"], str) and isinstance(entry["detail"], str)
        assert entry["passed"] is True
        assert entry["seconds"] >= 0 and round(entry["seconds"], 3) == entry["seconds"]


def test_json_matches_the_text_lines(detector, tmp_path, capsys, monkeypatch):
    url, _httpd = detector(password="hunter2", private=False)
    _clock(monkeypatch)
    assert run(url, "", "", tmp_path, as_json=True) == 1
    entries = _json(capsys)["checks"]
    _clock(monkeypatch)
    assert run(url, "", "", tmp_path) == 1
    lines = capsys.readouterr().out.splitlines()[2:-2]
    assert len(lines) == len(entries)
    for line, e in zip(lines, entries, strict=True):
        mark = "ok  " if e["passed"] else "FAIL"
        # JSON rounds the raw clock to 3 decimals, text to 1
        assert line == f"{mark} {e['name']:<22} {e['detail']} ({e['seconds']:.1f}s)"


def test_json_kinds_are_pinned(tmp_path, capsys):
    assert (BIRDNET_GO, BIRDWEATHER, CAMERA) == ("birdnet-go", "birdweather", "camera")
    log = tmp_path / "detections.log"
    log.write_text(LOG_LINE)
    assert run(str(log), "", "", tmp_path, CAMERA, as_json=True) == 0
    document = _json(capsys)
    assert document["detector"] == {"address": str(log), "kind": "camera"}


def test_json_birdweather_stations(detector, tmp_path, capsys):
    url, _httpd = detector(birdweather=True)
    stations = f"{url}/stations/{fake.STATION_ID}, {url}/stations/404"
    assert run(stations, "", "", tmp_path, BIRDWEATHER, as_json=True) == 1
    document = _json(capsys)
    assert document["detector"] == {"address": stations, "kind": "birdweather"}
    first, second = document["checks"][:2]
    assert (first["name"], first["passed"], first["detail"]) == (
        f"station {fake.STATION_ID}",
        True,
        fake.STATION_NAME,
    )
    assert (second["name"], second["passed"], second["detail"]) == (
        "station 404",
        False,
        "no such station",
    )
    assert len(document["checks"]) == 8


def test_json_failed_count_matches_the_text(detector, tmp_path, capsys):
    url, httpd = detector()
    httpd.shutdown()
    httpd.server_close()
    assert run(url, "", "", tmp_path, as_json=True) == 1
    document = _json(capsys)
    failed = sum(not c["passed"] for c in document["checks"])
    assert document["failed"] == failed > 0
    assert run(url, "", "", tmp_path) == 1
    assert f"\n{failed} failed\n" in capsys.readouterr().out


def test_json_names_gated_by_a_password_fail(detector, tmp_path, capsys):
    url, _httpd = detector(password="hunter2", private=False)
    assert run(url, "", "", tmp_path, as_json=True) == 1
    entry = _json(capsys)["checks"][-1]
    assert entry["name"] == "name languages" and entry["passed"] is False
    assert "needs a password" in entry["detail"]
    assert run(url, "", "hunter2", tmp_path, as_json=True) == 0


def test_json_for_camera_logs(tmp_path, capsys):
    assert run(str(tmp_path / "detections.log"), "", "", tmp_path, CAMERA, as_json=True) == 1
    document = _json(capsys)
    assert document["checks"][0]["name"] == "reachable"
    assert document["checks"][0]["passed"] is False

    log = tmp_path / "ok.log"
    log.write_text(LOG_LINE)
    assert run(str(log), "", "", tmp_path, CAMERA, as_json=True) == 0
    assert _json(capsys)["failed"] == 0


def test_json_stdout_holds_only_json_through_main(detector, tmp_path, capsys, monkeypatch):
    url, _httpd = detector()
    monkeypatch.setenv("FUGLERAMME_LOG_LEVEL", "DEBUG")
    config = tmp_path / "settings.json"
    monkeypatch.setattr(
        sys, "argv", ["fugleramme-check", "--config", str(config), "--detector", url, "--json"]
    )
    with pytest.raises(SystemExit) as exit_:
        check.main()
    assert exit_.value.code == 0
    out = capsys.readouterr().out
    assert json.loads(out)["failed"] == 0
    assert out.endswith("}\n") and "all good" not in out


def test_main_passes_as_json_only_when_asked(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(check, "run", lambda *args, **kwargs: calls.append((args, kwargs)) or 0)
    config = tmp_path / "settings.json"
    for flag in ([], ["--json"]):
        argv = ["fugleramme-check", "--config", str(config), "--detector", "pi.local", *flag]
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit):
            check.main()
    assert calls[0][1] == {} and len(calls[0][0]) == 5
    assert calls[1][1] == {"as_json": True} and len(calls[1][0]) == 5


def test_json_with_nothing_saved_exits_with_the_message(tmp_path, monkeypatch, capsys):
    config = tmp_path / "settings.json"
    SettingsStore(config).update(detector_kind=CAMERA)
    monkeypatch.setattr(check, "run", lambda *args, **kwargs: pytest.fail("ran"))
    monkeypatch.setattr(sys, "argv", ["fugleramme-check", "--config", str(config), "--json"])
    with pytest.raises(SystemExit, match="No camera log is saved"):
        check.main()
    assert capsys.readouterr().out == ""


def test_json_crash_leaves_stdout_empty(tmp_path, monkeypatch, capsys):
    def boom(*_args):
        raise RuntimeError("no source")

    monkeypatch.setattr(check, "_source", boom)
    with pytest.raises(RuntimeError):
        run("x", "", "", tmp_path, as_json=True)
    assert capsys.readouterr().out == ""


def test_json_is_ascii_and_round_trips_non_ascii_details(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(check, "_latest", lambda _source: "Sj\u00f8orre")
    log = tmp_path / "detections.log"
    log.write_text(LOG_LINE)
    assert run(str(log), "", "", tmp_path, CAMERA, as_json=True) == 0
    out = capsys.readouterr().out
    assert out.isascii()
    latest = next(c for c in json.loads(out)["checks"] if c["name"] == "latest detection")
    assert latest["detail"] == "Sj\u00f8orre"
