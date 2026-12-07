"""The phrasing set (#142): the reader reads every phrasing as written, and the scorer counts misses and over-reads."""

import runpy

import pytest

from food_concierge.config import REPO_ROOT
from food_concierge.evaluation.phrasings import (
    Phrasing,
    in_split,
    load_phrasings,
    render,
    score_phrasings,
    split_of,
)
from food_concierge.ingestion.taxonomy import Allergen, Diet

A = Allergen
DATASET = REPO_ROOT / "eval" / "datasets" / "query_constraints.yaml"
HELD_OUT = REPO_ROOT / "eval" / "datasets" / "query_constraints_held_out.yaml"


def test_every_phrasing_reads_as_written() -> None:
    phrasings = load_phrasings(DATASET).phrasings
    report = score_phrasings(phrasings)

    assert len(phrasings) >= 150
    assert len({p.text.lower() for p in phrasings}) == len(phrasings)
    assert sum(not (p.allergens or p.diet or p.unsupported) for p in phrasings) >= 30  # wishes that must add nothing
    assert (report.recall, report.missed, report.over_read) == (1.0, (), ())


@pytest.mark.parametrize(
    ("phrasing", "missed", "over"),
    [
        (Phrasing(text="no peanuts", allergens=frozenset({A.PEANUTS})), False, False),
        (Phrasing(text="peanut chikki", allergens=frozenset({A.PEANUTS})), True, False),
        (Phrasing(text="no meat", diet=Diet.VEGAN), True, True),
        (Phrasing(text="no onion"), False, True),
        (Phrasing(text="hello", unsupported=("onion",)), True, False),
        (Phrasing(text="no milk"), False, True),
        (Phrasing(text="vegan curry"), False, True),
        (Phrasing(text="under 150 rupees", max_price_inr=150), False, False),
        (Phrasing(text="something cheap", max_price_inr=150), True, False),
        (Phrasing(text="under 500 kcal"), False, True),
        (Phrasing(text="under 400 kcal", max_kcal=500), True, True),
    ],
)
def test_misses_and_over_reads_are_counted(phrasing: Phrasing, missed: bool, over: bool) -> None:
    report = score_phrasings([phrasing])

    assert (bool(report.missed), bool(report.over_read)) == (missed, over)


def test_recall_counts_implied_allergens_and_the_report_lists_each_phrasing() -> None:
    report = score_phrasings(
        [Phrasing(text="wheat-free roti", allergens=frozenset({A.WHEAT})), Phrasing(text="peanut chikki")]
    )

    assert (report.expected_allergens, report.read_allergens, report.recall) == (2, 2, 1.0)
    assert score_phrasings([]).recall == 1.0
    page = render(score_phrasings([Phrasing(text="no milk", allergens=frozenset({A.EGGS}))]))
    assert "missed: no milk\nover-read: no milk\n" in page
    assert page.startswith("1 phrasings; allergen recall 0/1 (0.000); 1 with something missed, 1 over-read")


def test_the_held_out_set_is_new_wording_split_by_its_text() -> None:
    held_out = load_phrasings(HELD_OUT).phrasings
    in_sample = {p.text.lower() for p in load_phrasings(DATASET).phrasings}
    dev, test = in_split(held_out, "dev"), in_split(held_out, "test")

    assert len(held_out) >= 80
    assert len({p.text.lower() for p in held_out}) == len(held_out)
    assert not in_sample & {p.text.lower() for p in held_out}
    assert len(dev) + len(test) == len(held_out)
    assert min(len(dev), len(test)) >= 30
    assert split_of("No Anda") == split_of("no anda")


@pytest.mark.parametrize(("argv", "splits"), [([], ["Held-out dev"]), (["--test"], ["Held-out dev", "Held-out test"])])
def test_the_report_script_gates_in_sample_and_reports_held_out(
    argv: list[str], splits: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.argv", ["phrasing_report.py", *argv])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(REPO_ROOT / "scripts" / "eval" / "phrasing_report.py"), run_name="__main__")

    out = capsys.readouterr().out
    assert exit_info.value.code == 0  # held-out misses are findings, not failures
    in_sample = out.split("\n\n")[0]
    assert in_sample.startswith("In-sample\n")
    assert "0 with something missed, 0 over-read" in in_sample
    assert [line for line in out.splitlines() if line.startswith("Held-out")] == splits
