"""The one loader every pipeline reads through, and the rule for what counts as a label."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

from twin_fixture import CAUSES, HEADER, QUESTIONS, rows, write_codebook, write_data_file
from va.ingest import UNDETERMINED, IngestError, load_dataset
from va.labels import get_label_space

SPACE = get_label_space("rakai_study34")
ROOT = Path(__file__).resolve().parents[1]


def _find(node, key):
    if isinstance(node, dict):
        if key in node:
            return node[key]
        for value in node.values():
            found = _find(value, key)
            if found is not None:
                return found
    return None


def _with(index: int, **changes: str) -> list[dict]:
    records = rows()
    records[index] = {**records[index], **changes}
    return records


@pytest.fixture
def data_file(tmp_path):
    return write_data_file(tmp_path / "data.csv")


def test_the_study_label_space_is_table_3_in_order():
    """The label space is the 34 causes of Table 3, which the format twin writes, in the table's
    order. Undetermined is not one of them (HARNESS.md §8)."""
    shape = yaml.safe_load((ROOT / "src/va/synth/study_shape.yaml").read_text(encoding="utf-8"))
    table3 = [row["cause"] for row in _find(shape, "causes_percent")]
    assert list(SPACE.causes) == table3
    assert len(SPACE) == 34
    assert UNDETERMINED not in SPACE.causes


def test_labels_are_the_physician_causes_of_reviewed_determinate_records(data_file):
    dataset = load_dataset(data_file, SPACE)
    assert len(dataset) == 70
    assert len(dataset.labelled_ids) == 60
    assert len(dataset.undetermined_ids) == 4
    assert len(dataset.unreviewed_ids) == 6
    assert set(dataset.truth) == set(dataset.labelled_ids)
    assert set(dataset.truth.values()) == set(CAUSES)
    unlabelled = set(dataset.undetermined_ids) | set(dataset.unreviewed_ids)
    assert not set(dataset.labelled_ids) & unlabelled


@pytest.mark.parametrize(
    "records, message",
    [
        (_with(0, physician_cause="Heart attack"), "not in label space"),
        (_with(0, physician_reviewed="0"), "was not reviewed but has physician cause"),
        (_with(0, physician_cause=""), "was reviewed but has no physician cause"),
        (_with(0, physician_reviewed="yes"), "physician_reviewed must be 0 or 1"),
        (_with(0, **{QUESTIONS[0]: "maybe"}), "not WHO 2012 export coding"),
        (_with(1, sid="RAK-00001"), "duplicate record id"),
    ],
    ids=[
        "a cause outside the label space",
        "a cause on an unreviewed record",
        "a reviewed record without a cause",
        "a review flag that is not 0 or 1",
        "an answer outside the export coding",
        "a repeated record id",
    ],
)
def test_the_loader_refuses_records_it_cannot_trust(tmp_path, records, message):
    path = write_data_file(tmp_path / "data.csv", records)
    with pytest.raises(IngestError, match=message):
        load_dataset(path, SPACE)


@pytest.mark.parametrize(
    "header, message",
    [
        ((*HEADER, "latent_cause"), "generator"),
        (tuple(c for c in HEADER if c != "physician_cause"), "lacks column"),
        ((*HEADER, QUESTIONS[0]), "repeats column"),
    ],
    ids=["generator truth", "no label column", "a repeated column"],
)
def test_the_loader_refuses_a_header_it_cannot_trust(tmp_path, header, message):
    path = write_data_file(tmp_path / "data.csv", header=header)
    with pytest.raises(IngestError, match=message):
        load_dataset(path, SPACE)


def test_a_row_with_the_wrong_number_of_cells_is_refused(data_file):
    with data_file.open("a", encoding="utf-8") as fh:
        fh.write("RAK-99999,format-twin\n")
    with pytest.raises(IngestError, match="cells for"):
        load_dataset(data_file, SPACE)


def test_the_codebook_must_list_the_columns_in_order(tmp_path, data_file):
    matching = write_codebook(tmp_path / "codebook.csv")
    assert len(load_dataset(data_file, SPACE, codebook=matching)) == 70
    reordered = (*HEADER[:9], *reversed(QUESTIONS), "narrative")
    wrong = write_codebook(tmp_path / "wrong.csv", reordered)
    with pytest.raises(IngestError, match="codebook"):
        load_dataset(data_file, SPACE, codebook=wrong)


def test_records_outside_the_study_population_are_excluded_and_counted(tmp_path):
    records = rows()
    records[0] = {**records[0], "age_years": "12"}
    records[1] = {**records[1], "age_years": ""}
    dataset = load_dataset(write_data_file(tmp_path / "data.csv", records), SPACE)
    assert dataset.out_of_scope == 2
    assert len(dataset) == 68
    assert records[0]["sid"] not in dataset.record_ids
    assert len(dataset.labelled_ids) == 58


def test_subset_keeps_the_requested_order_and_refuses_unknown_or_repeated_ids(data_file):
    dataset = load_dataset(data_file, SPACE)
    ids = dataset.record_ids
    assert dataset.subset([ids[5], ids[2]]).record_ids == (ids[5], ids[2])
    with pytest.raises(IngestError, match="not in the dataset"):
        dataset.subset(["RAK-99999"])
    with pytest.raises(IngestError, match="twice"):
        dataset.subset([ids[0], ids[0]])


def test_answers_and_narratives_are_read_per_record(data_file):
    dataset = load_dataset(data_file, SPACE)
    assert dataset.questions == QUESTIONS
    answers = dataset.answers()
    assert answers.shape == (70, 3)
    assert set(answers.ravel()) == {"yes", "no"}
    narratives = dataset.narratives()
    assert narratives[6] is None  # RAK-00007 has no narrative
    assert narratives[0] == "narrative for record 1"


def test_the_format_twin_loads_with_the_study_label_space():
    """Runs where a built format twin exists: set VA_FORMAT_TWIN to its folder."""
    folder = os.environ.get("VA_FORMAT_TWIN")
    if not folder:
        pytest.skip("set VA_FORMAT_TWIN to a built format twin folder to run this")
    folder = Path(folder)
    dataset = load_dataset(
        folder / "format_twin_who2012.csv",
        SPACE,
        codebook=folder / "format_twin_who2012_codebook.csv",
    )
    counts = (
        len(dataset),
        len(dataset.labelled_ids),
        len(dataset.undetermined_ids),
        len(dataset.unreviewed_ids),
    )
    assert counts == (1564, 640, 236, 688)
    assert len(dataset.questions) == 248
    # 156 of the 1,564 records have no narrative (generator 2.1.0 makes that an exact share);
    # 61 of them are labelled.
    assert sum(n is None for n in dataset.subset(dataset.labelled_ids).narratives()) == 61
