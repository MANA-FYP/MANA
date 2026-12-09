"""The score table of docs/plan-traceability.md is counted from its rows.

The rule is the document's own: done counts 1, partly 0.5, in review and not started 0, and the
rows that are not ours are left out. A row whose status is none of the five is an error: it would
be counted as nothing without anyone seeing it (IV.15 read "merged (#282), run in Gazebo 1 Dec").
"""

import re
from pathlib import Path

import pytest

DOC = Path(__file__).resolve().parents[1] / "docs" / "plan-traceability.md"
STATUSES = ("done", "partly", "in review", "not started", "not ours")
SUMMARY = {  # the summary table's first cell: the section it counts
    "I.": "Phase I.",
    "III.": "Phase III.",
    "IV.": "Phase IV.",
    "V.": "Phase V.",
    "VI.": "Phase VI.",
    "VII.": "Phase VII.",
    "VIII.": "Phase VIII.",
    "Final": "Final deliverables",
}


def rows(text: str) -> dict[str, list[str]]:
    """Each section's statuses, from its rows (| I.1 | item | status | ...)."""
    out: dict[str, list[str]] = {}
    section = None
    for line in text.splitlines():
        if line.startswith("## "):
            section = line[3:]
        m = re.match(r"^\| ([IVXL]+\.\d+) \| .*? \| (.*?) \|", line)
        if m and section:
            out.setdefault(section, []).append(m.group(2).strip())
    return out


def kind(status: str) -> str | None:
    return next((s for s in STATUSES if status.startswith(s)), None)


def score(statuses: list[str]) -> tuple[int, int, int, int, int, int]:
    """(ours, done, partly, in review, not started, percent), the percent half up."""
    k = [kind(s) for s in statuses if kind(s) != "not ours"]
    n = {s: k.count(s) for s in STATUSES}
    ours = len(k)
    pct = int((n["done"] + n["partly"] / 2) * 100 / ours + 0.5) if ours else 0
    return ours, n["done"], n["partly"], n["in review"], n["not started"], pct


def summary(text: str) -> dict[str, list[str]]:
    """The summary table's rows: first cell -> the other cells."""
    out = {}
    part = text.split("## Summary by phase", 1)[1].split("\n## ", 1)[0]
    for line in part.splitlines():
        cells = [c.strip().strip("*") for c in line.strip("|").split("|")]
        if len(cells) == 7 and cells[0] not in ("Phase", "---"):
            out[cells[0]] = cells[1:]
    return out


TEXT = DOC.read_text(encoding="utf-8")


def test_every_row_has_one_of_the_statuses_the_table_counts():
    bad = [(sec, s) for sec, ss in rows(TEXT).items() for s in ss if kind(s) is None]
    assert not bad, bad


@pytest.mark.parametrize("prefix", SUMMARY)
def test_each_phase_s_score_is_counted_from_its_rows(prefix):
    sec = next(s for s in rows(TEXT) if s.startswith(SUMMARY[prefix]))
    ours, done, partly, review, todo, pct = score(rows(TEXT)[sec])
    line = next(v for k, v in summary(TEXT).items() if k.startswith(prefix + " ") or k == prefix)
    assert line == [str(ours), str(done), str(partly), str(review), str(todo), f"{pct}%"], sec


def test_the_all_row_and_the_reasons_given_agree_with_the_rows():
    every = [s for sec, ss in rows(TEXT).items() if sec != "How to read it" for s in ss]
    ours, done, partly, review, todo, pct = score(every)
    assert summary(TEXT)["All"] == [str(ours), str(done), str(partly), str(review), str(todo),
                                    f"{pct}%"]  # fmt: skip
    for prefix, start in SUMMARY.items():
        if prefix == "Final":
            continue
        sec = next(s for s in rows(TEXT) if s.startswith(start))
        said = re.search(rf"- \*\*{re.escape(prefix[:-1])} \((\d+)%\)", TEXT)
        if said:
            assert int(said.group(1)) == score(rows(TEXT)[sec])[5], prefix
    said = re.search(r"- \*\*Final \((\d+)%\)", TEXT)
    sec = next(s for s in rows(TEXT) if s.startswith("Final"))
    assert said and int(said.group(1)) == score(rows(TEXT)[sec])[5]
