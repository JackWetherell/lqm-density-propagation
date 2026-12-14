"""Tests of the report page layout: wrapping inside the margins and the single-sheet rule."""

import pytest

import pages


@pytest.fixture
def document(tmp_path):
    doc = pages.Document(tmp_path / "layout.pdf", footer="layout test")
    doc.new_page()
    yield doc
    doc.close()


def _width_inches(doc, line, fontsize, weight="normal"):
    words = line.split()
    space = doc._word_width(" ", fontsize, weight)
    return sum(doc._word_width(word, fontsize, weight) for word in words) + space * (len(words) - 1)


@pytest.mark.parametrize("fontsize, weight", [(7.5, "normal"), (8.5, "normal"), (11.5, "bold")])
def test_wrapped_lines_stay_inside_the_requested_width(document, fontsize, weight):
    text = "Worst D against the independent route, number drift and minimum density. " * 12
    width = 0.5  # of the page width
    lines = document.wrap(text, width, fontsize, weight)
    assert len(lines) > 3
    limit = width * pages.A4_INCHES[0]
    assert all(_width_inches(document, line, fontsize, weight) <= limit for line in lines)
    # Nothing is lost or reordered by wrapping.
    assert " ".join(lines).split() == text.split()


def test_a_word_wider_than_the_column_is_split_to_fit(document):
    lines = document.wrap("a " + "W" * 80 + " b", 0.2, 8.5)
    limit = 0.2 * pages.A4_INCHES[0]
    assert len(lines) > 3 and "".join(lines).replace(" ", "") == "a" + "W" * 80 + "b"
    assert all(_width_inches(document, line, 8.5) <= limit for line in lines)


def test_an_identifier_is_cut_after_a_dot_or_underscore(document):
    lines = document.wrap("independent.reference.inputs", 0.12, 7.5, "bold")
    assert lines == ["independent.", "reference.inputs"]
    assert document.wrap("admission.min_signed_amplitude", 0.13, 7.5, "bold") == [
        "admission.min_", "signed_amplitude"]


def test_explicit_line_breaks_are_kept(document):
    assert document.wrap("first\nsecond", 0.8, 8.5) == ["first", "second"]


def test_a_long_table_flows_onto_further_pages(tmp_path):
    doc = pages.Document(tmp_path / "long.pdf")
    doc.new_page()
    doc.table(["Check", "Status"], [[f"check.{i}", "PASS"] for i in range(150)], [3, 1])
    assert doc.close() >= 3
    assert (tmp_path / "long.pdf").stat().st_size > 0


def test_a_single_sheet_page_refuses_to_overflow(tmp_path):
    doc = pages.Document(tmp_path / "one.pdf")
    doc.new_page(single_sheet=True)
    with pytest.raises(pages.Overflow):
        doc.table(["Check"], [["row"]] * 150, [1])
    doc.close()


def test_the_cursor_moves_down_by_the_height_of_what_was_added(document):
    start = document.cursor
    document.paragraph("One short line.")
    after_one = document.cursor
    document.paragraph("One short line.\n\nAnd a second paragraph.")
    assert start > after_one > document.cursor
    assert (after_one - document.cursor) == pytest.approx(2 * (start - after_one), rel=1e-9)


def test_an_indented_block_keeps_its_lines(document):
    start = document.cursor
    document.paragraph("    first command\n    second command")
    listing = start - document.cursor
    start = document.cursor
    document.paragraph("first command second command")
    # Two lines of a listing take more height than the same words flowed into one line.
    assert listing > start - document.cursor
    texts = [artist.get_text() for artist in document.figure.texts]
    assert "first command" in texts and "second command" in texts


def test_dollar_signs_are_drawn_literally(tmp_path):
    doc = pages.Document(tmp_path / "shell.pdf")
    doc.new_page()
    doc.paragraph('    "$PY" "$E/run.py" --stage a --run-dir "$A"')
    doc.paragraph("A price of $5 and $6 is not a formula.")
    doc.table(["Command"], [['"$PY" -m pytest "$E"']], [1])
    assert doc.close() == 1
