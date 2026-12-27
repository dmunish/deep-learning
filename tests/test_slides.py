"""The slide deck (paper/slides.typ) follows the same rules as the paper: no typed numbers, only known keys, it compiles,
and no text on a slide is smaller than 18pt."""

import json
import re
from pathlib import Path

import pytest

from polarity.paper_numbers import lint_typst

ROOT = Path(__file__).resolve().parents[1]
SLIDES = ROOT / "paper" / "slides.typ"
LIB = ROOT / "paper" / "slides_lib.typ"
MIN_PT = 18


def test_slides_have_no_typed_numbers_and_only_known_keys():
    numbers = json.loads((ROOT / "paper" / "numbers.json").read_text(encoding="utf-8"))
    problems = lint_typst(SLIDES.read_text(encoding="utf-8"), numbers["values"], numbers["tables"], numbers.get("charts", {}))
    assert problems == []


def test_no_text_below_the_minimum_size():
    small = []
    for path in (SLIDES, LIB):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.lstrip().startswith("//"):
                continue
            for m in re.finditer(r"size:\s*(\d+(?:\.\d+)?)pt", line):
                if float(m.group(1)) < MIN_PT:
                    small.append(f"{path.name}:{n}: {m.group(0)}")
    assert small == [], "text smaller than 18pt on a slide: " + "; ".join(small)


def test_slides_compile_to_the_expected_number_of_pages():
    typst = pytest.importorskip("typst")
    pages = typst.compile(str(SLIDES), root=str(ROOT), format="png", ppi=8)
    titles = len(re.findall(r"^= ", SLIDES.read_text(encoding="utf-8"), flags=re.M))
    # one page per title plus the title page: a slide that overflows would add pages
    assert len(pages) == titles + 1
