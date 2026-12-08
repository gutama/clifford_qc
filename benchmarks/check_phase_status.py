"""Validate the machine-readable research-phase ledger and its doc summaries.

``PHASE_STATUS.json`` is the single source for implementation progress.  This
gate validates its vocabulary, 0--19 denominator, score arithmetic and evidence
paths, then requires ``PLAN.md`` to carry the generated summary block.
Both documents are checked for stale status phrases.  The detailed PLAN rows for Phases 15--19 must also agree with
the ledger, including exact or whole-percent progress and Phase 19's completed
lever-1 scope; unrelated historical prose is not treated as a status row.
``PLAN.md`` is an index page whose sections live under ``docs/plan/``: the
section files are checked for the same stale phrases. The section map, the
files' relative links and every ``PLAN.md §N`` citation in tracked files must
resolve.

    python benchmarks/check_phase_status.py

Exits nonzero on any drift.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "PHASE_STATUS.json"
DOCS = (ROOT / "PLAN.md", ROOT / "README.md")
START = "<!-- PHASE-STATUS-SUMMARY:START -->"
END = "<!-- PHASE-STATUS-SUMMARY:END -->"
EXPECTED_IDS = tuple(str(i) for i in range(20))
DETAILED_PHASE_IDS = ("15", "16", "17", "18", "19")
DETAILED_HEADER = "| phase | subject | status |"
DETAILED_STATUS = re.compile(
    r"(partially implemented|partial|complete|done|open|proposed)"
    r"(?: \((\d+(?:\.\d+)?)%(?:; rounded to (\d+)% above)?\))?"
)
NUMBERED_STATUSES = {"complete", "partial", "open", "proposed"}
ADJUNCT_STATUSES = NUMBERED_STATUSES | {
    "retired",
    "closed_negative",
    "not_authorized",
}


def load_ledger() -> dict:
    return json.loads(LEDGER.read_text())


def check_evidence_path(owner: str, evidence: object, problems: list[str]) -> None:
    if not isinstance(evidence, str) or not evidence:
        problems.append(f"{owner}: evidence path must be a nonempty string")
        return
    relative = Path(evidence)
    if relative.is_absolute():
        problems.append(f"{owner}: evidence path must be repository-relative: {evidence}")
        return
    root = ROOT.resolve()
    resolved = (root / relative).resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        problems.append(f"{owner}: evidence path escapes the repository: {evidence}")
        return
    if not resolved.is_file():
        problems.append(f"{owner}: missing evidence path {evidence}")


def validate(data: dict) -> list[str]:
    problems: list[str] = []
    if data.get("schema") != "clifford_qc.phase_status.v1":
        problems.append("unexpected phase-ledger schema")

    phases = data.get("numbered_phases")
    if not isinstance(phases, list):
        return problems + ["numbered_phases must be a list"]

    ids = tuple(row.get("id") for row in phases)
    if ids != EXPECTED_IDS:
        problems.append(f"numbered phase ids must be 0..19 in order, got {ids}")
    declared_ids = tuple(data.get("score_scope", {}).get("phase_ids", ()))
    if declared_ids != EXPECTED_IDS:
        problems.append("score_scope.phase_ids must be exactly 0..19 in order")

    seen: set[str] = set()
    fractions: list[float] = []
    for row in phases:
        phase_id = row.get("id")
        if phase_id in seen:
            problems.append(f"duplicate numbered phase id {phase_id!r}")
        seen.add(phase_id)
        status = row.get("status")
        if status not in NUMBERED_STATUSES:
            problems.append(f"phase {phase_id}: invalid numbered status {status!r}")
        fraction = row.get("implementation_fraction")
        if not isinstance(fraction, (int, float)) or isinstance(fraction, bool):
            problems.append(f"phase {phase_id}: implementation_fraction is not numeric")
            continue
        fraction = float(fraction)
        fractions.append(fraction)
        if not 0.0 <= fraction <= 1.0:
            problems.append(f"phase {phase_id}: implementation_fraction outside [0,1]")
        if status == "complete" and fraction != 1.0:
            problems.append(f"phase {phase_id}: complete requires fraction 1")
        if status in {"open", "proposed"} and fraction != 0.0:
            problems.append(f"phase {phase_id}: {status} requires fraction 0")
        if status == "partial" and not 0.0 < fraction < 1.0:
            problems.append(f"phase {phase_id}: partial requires a fraction inside (0,1)")
        for evidence in row.get("evidence", ()):
            check_evidence_path(f"phase {phase_id}", evidence, problems)
        # A decision record is a committed result that read a phase's go/no-go
        # without shipping its deliverable, so it cites a file like evidence
        # does but never moves implementation_fraction.
        for record in row.get("decision_records", ()):
            check_evidence_path(f"phase {phase_id} decision record", record, problems)

    adjunct_ids: set[str] = set()
    for row in data.get("adjunct_programs", ()):
        phase_id = row.get("id")
        if phase_id in adjunct_ids:
            problems.append(f"duplicate adjunct phase id {phase_id!r}")
        adjunct_ids.add(phase_id)
        status = row.get("status")
        if status not in ADJUNCT_STATUSES:
            problems.append(f"adjunct {phase_id}: invalid status {status!r}")
        for evidence in row.get("evidence", ()):
            check_evidence_path(f"adjunct {phase_id}", evidence, problems)

    summary = data.get("summary", {})
    complete = sum(value == 1.0 for value in fractions)
    points = sum(fractions)
    expected = {
        "numbered_phase_count": len(EXPECTED_IDS),
        "complete_phase_count": complete,
        "strict_complete_fraction": complete / len(EXPECTED_IDS),
        "progress_weighted_points": points,
        "progress_weighted_fraction": points / len(EXPECTED_IDS),
    }
    for key, value in expected.items():
        actual = summary.get(key)
        equal = actual == value
        if isinstance(value, float):
            equal = (
                isinstance(actual, (int, float))
                and not isinstance(actual, bool)
                and math.isclose(float(actual), value, rel_tol=1e-12, abs_tol=1e-12)
            )
        if not equal:
            problems.append(
                f"summary.{key} is {actual!r}; computed value is {value!r}"
            )
    return problems


def format_points(value: float) -> str:
    return str(int(value)) if value.is_integer() else f"{value:.2f}"


def render_summary(data: dict) -> str:
    phases = {row["id"]: row for row in data["numbered_phases"]}
    summary = data["summary"]
    core = [phases[str(i)] for i in range(15)]
    core_points = sum(float(row["implementation_fraction"]) for row in core)
    if all(row["status"] == "complete" for row in core):
        core_status = "complete"
    elif core_points == 0.0:
        core_status = "open"
    else:
        core_status = "partial"
    rows = [
        START,
        "| numbered phase scope | lifecycle | implementation |",
        "|---|---|---:|",
        (
            f"| Phases 0--14 | {core_status} | "
            f"{format_points(core_points)} / {len(core)} |"
        ),
    ]
    for phase_id in DETAILED_PHASE_IDS:
        row = phases[phase_id]
        percent = 100.0 * row["implementation_fraction"]
        rows.append(
            f"| Phase {phase_id}: {row['title']} | {row['status']} | {percent:.0f}% |"
        )
    rows.extend(
        [
            "",
            (
                "Strict complete-phase score: "
                f"**{summary['complete_phase_count']} / "
                f"{summary['numbered_phase_count']} = "
                f"{100 * summary['strict_complete_fraction']:.2f}%**."
            ),
            (
                "Progress-weighted score: "
                f"**{summary['progress_weighted_points']:.2f} / "
                f"{summary['numbered_phase_count']} = "
                f"{100 * summary['progress_weighted_fraction']:.2f}%**."
            ),
            (
                "Retired and conditional adjunct phases are tracked separately and do not "
                "change this denominator. Source: `PHASE_STATUS.json`; validate with "
                "`python benchmarks/check_phase_status.py`."
            ),
            END,
        ]
    )
    return "\n".join(rows)


def summary_block(text: str) -> str | None:
    if text.count(START) != 1 or text.count(END) != 1:
        return None
    start = text.index(START)
    end = text.index(END, start) + len(END)
    return text[start:end]


def check_detailed_rows(text: str, data: dict) -> list[str]:
    """Validate the current narrative table, not percentages elsewhere in PLAN.

    The first bold span is the implementation heading. Scientific outcomes and
    conditional adjuncts follow it and are not additional progress declarations.
    Whole-percent displays use the same rounding as the generated summary.
    """
    lines = text.splitlines()
    headers = [index for index, line in enumerate(lines) if line.strip() == DETAILED_HEADER]
    if len(headers) != 1:
        return ["PLAN.md: missing or duplicate detailed phase table"]
    rows: dict[str, list[str]] = {phase_id: [] for phase_id in DETAILED_PHASE_IDS}
    for line in lines[headers[0] + 1:]:
        if not line.strip().startswith("|"):
            break
        cells = line.strip().strip("|").split("|", 2)
        if len(cells) == 3 and cells[0].strip() in rows:
            rows[cells[0].strip()].append(cells[2].strip())

    phases = {row["id"]: row for row in data["numbered_phases"]}
    problems: list[str] = []
    for phase_id, entries in rows.items():
        owner = f"PLAN.md: detailed phase {phase_id}"
        if len(entries) != 1:
            problems.append(f"{owner}: expected one row, found {len(entries)}")
            continue
        heading = re.match(r"\*\*(.*?)\*\*", entries[0])
        progress = DETAILED_STATUS.fullmatch(heading[1]) if heading else None
        if progress is None:
            problems.append(f"{owner}: missing or malformed implementation heading")
            continue
        label, displayed, rounded = progress.groups()
        lifecycle = {"partially implemented": "partial", "done": "complete"}.get(label, label)
        expected = phases[phase_id]
        if lifecycle != expected["status"]:
            problems.append(
                f"{owner}: lifecycle {lifecycle!r} differs from ledger {expected['status']!r}"
            )
        if displayed is None:
            if lifecycle == "partial":
                problems.append(f"{owner}: partial implementation requires a percentage")
                continue
            displayed = "100" if lifecycle == "complete" else "0"
        percent = 100.0 * expected["implementation_fraction"]
        rounded_percent = float(f"{percent:.0f}")
        decimals = len(displayed.partition(".")[2])
        displayed_rounding = float(f"{percent:.{decimals}f}")
        if not any(math.isclose(float(displayed), value, rel_tol=0.0, abs_tol=1e-12)
                   for value in (percent, displayed_rounding)):
            problems.append(
                f"{owner}: implementation {displayed}% differs from ledger {percent:g}%"
            )
        if rounded is not None and float(rounded) != rounded_percent:
            problems.append(f"{owner}: rounding annotation differs from {rounded_percent:g}%")

        if phase_id == "19" and expected["status"] == "complete":
            # Completion belongs to lever 1. A later lever-2 statement may
            # legitimately say it has no producer/result, so stop at that scope.
            lever1 = re.split(r"\blever[ -]*2\b", entries[0], maxsplit=1,
                              flags=re.IGNORECASE)[0].casefold()
            for phrase in (
                "no sampled comparison, producer or record ships yet",
                "no sampled comparison ships yet",
                "no sampled result ships yet",
                "no sampled record ships yet",
                "preregistered, not run",
            ):
                if phrase in lever1:
                    problems.append(f"{owner}: stale completed-scope phrase: {phrase!r}")
    return problems


def check_docs(data: dict) -> list[str]:
    problems: list[str] = []
    expected = render_summary(data)
    forbidden = {
        "README.md": (
            "13--18 open",
            "13–18 open",
            "15–16 and 19 open",
            "Q1--Q13",
            "Q1–Q13",
            "fifteen-paper",
        ),
        "PLAN.md": (
            "Phases 0–18 of §5",
            "Preregistered, not run.",
            "Still abstaining at the accuracy-matched tier.",
            "preregistered but carries no result",
        ),
    }
    for path in DOCS:
        text = path.read_text()
        if path.name == "PLAN.md":
            actual = summary_block(text)
            if actual is None:
                problems.append(f"{path.name}: missing or duplicate phase-status summary markers")
            elif actual != expected:
                problems.append(f"{path.name}: generated phase-status summary drifted")
            problems.extend(check_detailed_rows(text, data))
        for phrase in forbidden[path.name]:
            if phrase in text:
                problems.append(f"{path.name}: stale status phrase remains: {phrase!r}")
    for path in sorted(PLAN_DIR.glob("*.md")):
        text = path.read_text()
        for phrase in forbidden["PLAN.md"]:
            if phrase in text:
                problems.append(
                    f"{path.relative_to(ROOT)}: stale status phrase remains: {phrase!r}")
    return problems


# The plan is an index page plus one file per section under docs/plan/.  Section
# numbers are global, so ``PLAN.md §N`` citations anywhere in the repository,
# frozen records included, resolve through the index page's section map.
PLAN_DIR = ROOT / "docs" / "plan"
PART_MARKER = "> Part of the [`clifford_qc` research plan](../../PLAN.md)."
MAP_HEADING = "## Section map"
MAP_ROW = re.compile(r"^\| (?:§(\d+)|—) \| \[[^\]]+\]\(docs/plan/([^)#\s]+)\) \|")
CITATION = re.compile(r"PLAN(?:\.md)?`{0,2},?\s+(?:§|section\s+)(\d+(?:\.\d+)*)")
LINK = re.compile(r"\]\(([^)\s]+)\)")
ANCHORED = re.compile(r"PLAN\.md#([\w-]+)")
SCAN_SUFFIXES = {".md", ".py", ".tex", ".json", ".txt"}
SCAN_SKIP = {"provenance"}


def github_slug(heading: str) -> str:
    """GitHub's heading anchor: lower case, punctuation dropped, spaces to hyphens."""
    import unicodedata

    kept = "".join(
        char for char in heading.strip().lower()
        if char in " -_" or unicodedata.category(char)[0] in "LN"
    )
    return kept.replace(" ", "-")


def heading_slugs(text: str) -> set[str]:
    slugs: set[str] = set()
    fenced = False
    for line in text.splitlines():
        if line.startswith("```"):
            fenced = not fenced
        elif not fenced and re.match(r"#{1,6} ", line):
            base = github_slug(line.lstrip("#"))
            slug, suffix = base, 1
            while slug in slugs:
                slug, suffix = f"{base}-{suffix}", suffix + 1
            slugs.add(slug)
    return slugs


def check_links(path: Path) -> list[str]:
    """Every relative link in one plan document names a file and heading that exist."""
    problems: list[str] = []
    text = path.read_text()
    for target in LINK.findall(text):
        if re.match(r"(https?:|mailto:)", target):
            continue
        file_part, _, anchor = target.partition("#")
        destination = (path.parent / file_part).resolve() if file_part else path
        owner = f"{path.relative_to(ROOT)}: link {target!r}"
        if not destination.exists():
            problems.append(f"{owner} names a missing path")
        elif anchor and destination.suffix == ".md" and \
                anchor not in heading_slugs(destination.read_text()):
            problems.append(f"{owner} names a missing heading")
    return problems


def check_plan(plan: Path | None = None, plan_dir: Path | None = None,
               scan_root: Path | None = None) -> list[str]:
    """Section map, plan files, their links, and citations in tracked files."""
    plan = plan or ROOT / "PLAN.md"
    plan_dir = plan_dir or PLAN_DIR
    scan_root = scan_root or ROOT
    problems: list[str] = []
    lines = plan.read_text().splitlines()
    if lines.count(MAP_HEADING) != 1:
        return ["PLAN.md: missing or duplicate section map"]
    sections: dict[str, list[Path]] = {}
    listed: list[str] = []
    for line in lines[lines.index(MAP_HEADING) + 1:]:
        if line.strip() and not line.startswith("|"):
            break
        row = MAP_ROW.match(line)
        if row is None:
            continue
        number, name = row.groups()
        listed.append(name)
        path = plan_dir / name
        if not path.exists():
            problems.append(f"PLAN.md: section map names a missing file {name}")
            continue
        if number is not None:
            if not re.search(rf"^## {number}\. ", path.read_text(), re.M):
                problems.append(f"PLAN.md: {name} has no '## {number}.' heading")
            sections.setdefault(number, []).append(path)
    for path in sorted(plan_dir.glob("*.md")):
        if listed.count(path.name) != 1:
            problems.append(f"PLAN.md: section map lists {path.name} {listed.count(path.name)} times")
        if not path.read_text().startswith(PART_MARKER):
            problems.append(f"{path.name}: missing the plan-part marker line")
    for number in (str(n) for n in range(1, 15)):
        if number not in sections:
            problems.append(f"PLAN.md: section map has no §{number}")
    for path in [plan, *sorted(plan_dir.glob("*.md"))]:
        try:
            problems.extend(check_links(path))
        except ValueError:  # a temporary copy outside the repository
            continue

    plan_slugs = heading_slugs("\n".join(lines))
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=scan_root)
    for entry in sorted(set(tracked.split(b"\0")) - {b""}):
        relative = Path(os.fsdecode(entry))
        path = scan_root / relative
        if relative.suffix not in SCAN_SUFFIXES or SCAN_SKIP & set(relative.parts):
            continue
        if not path.is_file() or path.is_symlink():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for anchor in ANCHORED.findall(text):
            if anchor not in plan_slugs:
                problems.append(
                    f"{relative}: link PLAN.md#{anchor} names a missing heading")
        for match in CITATION.finditer(text):
            number = match.group(1)
            top = number.split(".")[0]
            owner = f"{relative}: citation {match.group(0)!r}"
            if top not in sections:
                problems.append(f"{owner} names no mapped section")
            elif "." in number and not any(
                re.search(rf"^#{{2,6}} {re.escape(number)}[ .]", part.read_text(), re.M)
                for part in sections[top]
            ):
                problems.append(f"{owner} names no heading in §{top}'s files")
    return problems


def main() -> int:
    try:
        data = load_ledger()
    except (OSError, json.JSONDecodeError) as exc:
        print(f"phase status check failed: {exc}", file=sys.stderr)
        return 1
    problems = validate(data)
    if not problems:
        problems.extend(check_docs(data))
        problems.extend(check_plan())
    if problems:
        print("Phase status drift:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    summary = data["summary"]
    print(
        "OK: phase ledger and documentation agree; "
        f"strict={100 * summary['strict_complete_fraction']:.2f}%, "
        f"weighted={100 * summary['progress_weighted_fraction']:.2f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
