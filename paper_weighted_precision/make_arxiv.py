"""Assemble and verify the arXiv submission package for this manuscript.

arXiv does not run BibTeX, it decides between the DVI and PDF toolchains by
scanning the first few lines of the source, and it extracts the upload into a
single working directory rather than the repository the paper was written in.
Each of those is a way a manuscript that builds here fails to build there, and
none of them is visible in a local ``pdflatex`` run.  This script closes all
three by building the submission the way arXiv will:

  1.  it refuses to package a manuscript that fails its own gate
      (``check_manuscript.py``), so every shipped table, macro and figure is
      the one regenerated from the frozen Commit 2 record;
  2.  it stages only the files the manuscript actually reads -- the source, the
      ``.bbl``, the generated fragments it reads through ``\\input`` and
      ``\\tableinput`` and the figures it includes -- so nothing unreferenced is
      published by accident and nothing referenced is left behind;
  3.  it rebuilds that staging tree with ``pdflatex`` alone, with no
      ``references.bib`` in reach, and compares the page count against the full
      local build, so a submission that compiles but drops its bibliography is
      still a failure;
  4.  it builds the staging tree once more under arXiv's file lookup, where
      files are found through LaTeX's ``\\input@path`` and not the engine's
      search path.  A raw primitive ``\\input`` of a relative path passes every
      ordinary local build and is rejected there ("I can't find file"), so
      this build must also match the plain one.

It also writes the plain-text abstract for the submission form.  This abstract
is assembled from generated ``\\wp...`` number macros; the web form takes text,
not LaTeX, so the macros are expanded from ``tables/numbers.tex`` here and
anything still carrying a backslash is reported rather than posted literally.

    python paper_weighted_precision/make_arxiv.py            # build and verify
    python paper_weighted_precision/make_arxiv.py --check    # structure only

``--check`` needs no TeX installation.  Exits nonzero on any problem.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TEX = HERE / "manuscript.tex"
BIB = HERE / "references.bib"
NUMBERS = HERE / "tables" / "numbers.tex"
STEM = TEX.stem
DEFAULT_OUT = HERE / "arxiv"

# arXiv rejects an abstract longer than this many characters on the form.
ABSTRACT_LIMIT = 1920

# The ordinary upload ceiling; a guard against a stray raster or build product.
PACKAGE_LIMIT_BYTES = 50 * 1024 * 1024

# arXiv reads only the opening lines to choose a toolchain.
PDFOUTPUT_WINDOW = 5

FIGURE_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg"}

# Type 3 glyphs are unsearchable drawing procedures; make_figures.py sets
# TrueType (pdf.fonttype 42), and this catches an asset that predates it.
TYPE3_MARKER = re.compile(rb"/Subtype\s*/Type3")


def _strip_comments(text: str) -> str:
    text = re.sub(r"(?m)^\s*%.*$", "", text)
    return re.sub(r"(?<!\\)%.*", "", text)


def referenced_inputs(text: str) -> list[str]:
    """Every ``\\input`` and ``\\tableinput`` target, as a relative path."""
    found = []
    for match in re.finditer(r"\\(?:input|tableinput)\{([^}]+)\}",
                             _strip_comments(text)):
        target = match.group(1)
        found.append(target if Path(target).suffix else target + ".tex")
    return sorted(dict.fromkeys(found))


def referenced_figures(text: str) -> list[str]:
    """Every ``\\includegraphics`` target, as written."""
    found = re.findall(
        r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", _strip_comments(text))
    return sorted(dict.fromkeys(found))


def number_macros() -> dict[str, str]:
    """The generated ``\\wp...`` macros and their literal values."""
    if not NUMBERS.exists():
        return {}
    return dict(re.findall(r"\\newcommand\{\\(wp[A-Za-z]+)\}\{([^{}]*)\}",
                           NUMBERS.read_text(encoding="utf-8")))


def plain_abstract(text: str) -> str:
    """The abstract as the submission form wants it: text, not LaTeX.

    Generated number macros are expanded from ``tables/numbers.tex``; inline
    math ``\\( ... \\)`` becomes ``$ ... $``, which arXiv renders.  Only the
    markup this abstract uses is handled; anything else is left visible so
    ``structural_problems`` reports it.
    """
    match = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", text, re.S)
    if not match:
        raise ValueError("the manuscript has no abstract environment")
    body = _strip_comments(match.group(1))
    macros = number_macros()

    def expand(found: re.Match) -> str:
        return macros.get(found.group(1), found.group(0))

    body = re.sub(r"\\(wp[A-Za-z]+)(?:\{\})?", expand, body)
    body = body.replace(r"\pkg{}", "clifford_qc").replace(r"\pkg", "clifford_qc")
    body = re.sub(r"\\(?:emph|texttt|textit|textbf|text)\{([^{}]*)\}", r"\1", body)
    body = re.sub(r"\\cite\{[^}]*\}", "", body)
    body = re.sub(r"\\\((.*?)\\\)", r"$\1$", body, flags=re.S)
    body = body.replace(r"\_", "_").replace(r"\&", "&").replace(r"\%", "%")
    body = body.replace(r"\-", "").replace("~", " ")
    body = body.replace("---", "\u2014").replace("--", "\u2013")
    return " ".join(body.split())


def _wrap(paragraph: str, width: int = 78) -> str:
    lines, current = [], ""
    for word in paragraph.split():
        if current and len(current) + 1 + len(word) > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return "\n".join(lines)


def _staged_paths(text: str) -> list[Path]:
    """Paper-relative paths the package ships, the .bbl aside."""
    return [Path(TEX.name)] + [
        Path(relative) for relative in referenced_inputs(text)
    ] + [Path(relative) for relative in referenced_figures(text)]


def bibliography_problems() -> list[str]:
    """What BibTeX will refuse, checked without running BibTeX.

    BibTeX starts an entry at an at-sign wherever it finds one, including inside
    a comment, so such a comment silently truncates the entry that follows.
    """
    if not BIB.exists():
        return [f"missing {BIB.name}, so no .bbl can be produced"]
    problems: list[str] = []
    for number, line in enumerate(
            BIB.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.lstrip()
        if stripped.startswith("%") and "@" in stripped:
            problems.append(
                f"{BIB.name} line {number} is a comment containing an "
                "at-sign; BibTeX reads it as the start of an entry")
    return problems


def structural_problems(text: str) -> list[str]:
    """Everything about the package that can be decided without a TeX run."""
    problems: list[str] = []

    head = text.splitlines()[:PDFOUTPUT_WINDOW]
    if not any(re.match(r"\s*\\pdfoutput\s*=\s*1", line) for line in head):
        problems.append(
            f"\\pdfoutput=1 is not in the first {PDFOUTPUT_WINDOW} lines: arXiv "
            "decides the toolchain from the opening of the file")

    for relative in referenced_inputs(text) + referenced_figures(text):
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            problems.append(
                f"{relative} reaches outside the paper directory; arXiv "
                "extracts the upload into one tree and cannot follow it")
            continue
        if not (HERE / path).exists():
            problems.append(f"missing package input: {relative}")

    for relative in referenced_figures(text):
        figure = HERE / relative
        suffix = Path(relative).suffix.lower()
        if suffix and suffix not in FIGURE_SUFFIXES:
            problems.append(
                f"{relative} is not a format pdflatex embeds "
                f"({', '.join(sorted(FIGURE_SUFFIXES))})")
        elif (suffix == ".pdf" and figure.exists()
                and TYPE3_MARKER.search(figure.read_bytes())):
            problems.append(f"{relative} embeds Type 3 fonts")

    if r"\bibliography{" not in _strip_comments(text):
        problems.append("no \\bibliography, so there is no .bbl to stage")

    for local in sorted(HERE.glob("*.sty")) + sorted(HERE.glob("*.cls")):
        if local.name not in {path.name for path in _staged_paths(text)}:
            problems.append(
                f"{local.name} is a local class or style file and is not staged")

    problems.extend(bibliography_problems())

    try:
        abstract = plain_abstract(text)
    except ValueError as failure:
        problems.append(str(failure))
    else:
        if len(abstract) > ABSTRACT_LIMIT:
            problems.append(
                f"the plain-text abstract is {len(abstract)} characters "
                f"against arXiv's {ABSTRACT_LIMIT}-character form limit")
        leaked = sorted(set(re.findall(r"\\[A-Za-z]+", abstract)))
        if leaked:
            problems.append(
                "LaTeX survives into the plain-text abstract and would be "
                f"posted literally: {', '.join(leaked)}")

    total = sum((HERE / path).stat().st_size
                for path in _staged_paths(text) if (HERE / path).exists())
    if total > PACKAGE_LIMIT_BYTES:
        problems.append(
            f"the staged files total {total} bytes, over the "
            f"{PACKAGE_LIMIT_BYTES}-byte upload limit")

    return problems


def manuscript_gate_problems() -> list[str]:
    """The paper's own gate: structure plus byte-exact artifact freshness."""
    from paper_weighted_precision import check_manuscript

    errors = check_manuscript.check_tex_text(
        TEX.read_text(encoding="utf-8"), BIB.read_text(encoding="utf-8"))
    errors.extend(check_manuscript.check_artifacts())
    return [f"manuscript gate: {error}" for error in errors]


def _run(command: list[str], cwd: Path,
         env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(command, cwd=cwd, capture_output=True, text=True,
                          env=env)


def _pages(log: str) -> int | None:
    # TeX wraps long output paths across lines, so let the name span them.
    match = re.search(r"Output written on .*? \((\d+) pages?", log, re.S)
    return int(match.group(1)) if match else None


def _restricted_lookup_env() -> dict[str, str]:
    """TeX's search path without the working directory.

    arXiv's compiler finds the upload's files through LaTeX's ``\\input@path``
    rather than through the engine's own search path: a file read by LaTeX's
    ``\\input`` is found there, while the same relative name handed to the
    primitive ``\\input`` is not ("I can't find file"). Dropping ``.`` from
    TEXINPUTS, setting ``\\input@path`` to ``./`` and writing auxiliary files
    to a separate ``-output-directory`` (which pdflatex searches first, so the
    kernel can still re-read its own ``.aux``) reproduces that rejection
    character for character, so the package is also built that way.
    """
    import os

    value = _run(["kpsewhich", "-var-value=TEXINPUTS"], HERE).stdout.strip()
    kept = [entry for entry in value.split(os.pathsep) if entry not in {".", ""}]
    env = dict(os.environ)
    env["TEXINPUTS"] = os.pathsep.join(kept)
    return env


def _output_dir(directory: Path, restricted_lookup: bool) -> Path:
    """Where pdflatex writes: the build tree, or its ``out`` subdirectory."""
    return directory / "out" if restricted_lookup else directory


def _typeset(directory: Path, *, bibtex: bool,
             restricted_lookup: bool = False) -> tuple[int | None, str]:
    """pdflatex three times (aux, bibliography and references, floats)."""
    log = ""
    env = _restricted_lookup_env() if restricted_lookup else None
    source = (["-output-directory", str(_output_dir(directory, restricted_lookup)),
               "-jobname", STEM,
               r"\makeatletter\def\input@path{{./}}\makeatother"
               rf"\input{{./{STEM}.tex}}"]
              if restricted_lookup else [f"{STEM}.tex"])
    _output_dir(directory, restricted_lookup).mkdir(exist_ok=True)
    for index in range(3):
        done = _run(["pdflatex", "-interaction=nonstopmode",
                     "-halt-on-error", *source], directory, env)
        log = done.stdout + done.stderr
        if done.returncode != 0:
            raise SystemExit(f"pdflatex failed in {directory}:\n" + log[-4000:])
        if bibtex and index == 0:
            done = _run(["bibtex", STEM], directory)
            if done.returncode != 0:
                raise SystemExit("bibtex failed:\n" + done.stdout + done.stderr)
    return _pages(log), log


def build(out: Path, *, keep_scratch: bool = False) -> int:
    """Stage, archive and verify the submission.  Returns a process status."""
    text = TEX.read_text(encoding="utf-8")
    problems = structural_problems(text) + manuscript_gate_problems()
    if problems:
        for problem in problems:
            print(f"FAIL: {problem}")
        return 1

    if shutil.which("pdflatex") is None or shutil.which("bibtex") is None:
        raise SystemExit(
            "pdflatex and bibtex are needed to build the package; run with "
            "--check for the structural checks alone")

    with tempfile.TemporaryDirectory() as scratch:
        reference = Path(scratch) / "reference"
        shutil.copytree(HERE, reference, ignore=shutil.ignore_patterns(
            "arxiv", "__pycache__", "*.pyc"))
        reference_pages, _ = _typeset(reference, bibtex=True)
        bbl = reference / f"{STEM}.bbl"
        if not bbl.exists():
            raise SystemExit("bibtex produced no .bbl")

        # Stage exactly what the manuscript reads, plus the .bbl. The .bib is
        # deliberately absent so the verification build cannot fall back on it.
        staged = Path(scratch) / "package"
        staged.mkdir()
        shipped: list[Path] = []
        for relative in _staged_paths(text):
            destination = staged / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(HERE / relative, destination)
            shipped.append(relative)
        shutil.copy2(bbl, staged / bbl.name)
        shipped.append(Path(bbl.name))

        # The build arXiv itself performs: pdflatex only, no .bib in reach.
        verify = Path(scratch) / "verify"
        shutil.copytree(staged, verify)
        pages, log = _typeset(verify, bibtex=False)
        if re.search(r"Citation\s+.*undefined", log):
            raise SystemExit("the pdflatex-only build has undefined citations")
        if re.search(r"Reference\s+.*undefined", log):
            raise SystemExit("the pdflatex-only build has unresolved references")
        if pages != reference_pages:
            raise SystemExit(
                f"the staged package typesets {pages} pages against "
                f"{reference_pages} for the full local build")

        # The same build under arXiv's file lookup (see _restricted_lookup_env):
        # every file must be reachable through LaTeX's search, not only the
        # engine's, and the result must match the plain build page for page.
        restricted = Path(scratch) / "restricted"
        shutil.copytree(staged, restricted)
        restricted_pages, restricted_log = _typeset(
            restricted, bibtex=False, restricted_lookup=True)
        if re.search(r"(Citation|Reference)\s+.*undefined", restricted_log):
            raise SystemExit(
                "the build under arXiv's file lookup leaves a citation or "
                "cross-reference undefined")
        if restricted_pages != pages:
            raise SystemExit(
                f"the build under arXiv's file lookup typesets "
                f"{restricted_pages} pages against {pages}")
        if shutil.which("pdftotext"):
            texts = [_run(["pdftotext", str(pdf), "-"], HERE).stdout
                     for pdf in (_output_dir(restricted, True) / f"{STEM}.pdf",
                                 verify / f"{STEM}.pdf")]
            if texts[0] != texts[1]:
                raise SystemExit(
                    "the build under arXiv's file lookup differs in text from "
                    "the plain pdflatex-only build")

        out.mkdir(parents=True, exist_ok=True)
        archive = out / f"{STEM}-arxiv.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for relative in sorted(shipped, key=str):
                tar.add(staged / relative, arcname=str(relative))

        abstract = plain_abstract(text)
        (out / "abstract.txt").write_text(_wrap(abstract) + "\n", encoding="utf-8")
        manifest = [
            f"{hashlib.sha256((staged / relative).read_bytes()).hexdigest()}  "
            f"{relative}" for relative in sorted(shipped, key=str)
        ]
        (out / "MANIFEST.txt").write_text("\n".join(manifest) + "\n", encoding="utf-8")
        shutil.copy2(verify / f"{STEM}.pdf", out / f"{STEM}.pdf")
        if keep_scratch:
            shutil.copytree(staged, out / "package", dirs_exist_ok=True)

    print(f"{archive} ({archive.stat().st_size} bytes)")
    print(f"  {len(shipped)} files, {pages} pages from pdflatex alone, "
          "identical under arXiv's file lookup")
    print(f"  abstract {len(abstract)} of {ABSTRACT_LIMIT} characters")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check", action="store_true",
        help="run the structural checks only; needs no TeX installation")
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUT,
        help="directory for the archive, the abstract and the manifest")
    parser.add_argument(
        "--keep-package", action="store_true",
        help="also leave the unpacked staging tree beside the archive")
    args = parser.parse_args(argv)

    text = TEX.read_text(encoding="utf-8")
    if args.check:
        problems = structural_problems(text)
        for problem in problems:
            print(f"FAIL: {problem}")
        if problems:
            print(f"{len(problems)} problem(s)")
            return 1
        print(f"arxiv package checks passed "
              f"({len(_staged_paths(text)) + 1} files including the .bbl, "
              f"abstract {len(plain_abstract(text))} of "
              f"{ABSTRACT_LIMIT} characters)")
        return 0
    return build(args.out, keep_scratch=args.keep_package)


if __name__ == "__main__":
    raise SystemExit(main())
