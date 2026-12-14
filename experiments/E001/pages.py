"""A small page layout for the E001 lab report PDF, on Matplotlib alone.

The brief asks for report.pdf from the existing stack. Each A4 page is a Matplotlib figure
filled from the top down with headings, wrapped paragraphs, tables and images, and saved
through PdfPages. Text is wrapped by measuring the rendered width of each line, so a table
cell or paragraph never runs off the sheet. A block that does not fit starts a new page,
unless the page is declared single-sheet, in which case overflowing is an error: page 1 of
the report has to fit on one sheet.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402

A4_INCHES = (8.27, 11.69)
MARGIN = 0.07  # of the page width and height
INK, INK_SECONDARY, RULE, BAND = "#191919", "#666666", "#c2c2c2", "#f4f4f4"
FONT = "DejaVu Sans"
POINT = 1 / 72  # inches


_ADVANCES: dict[tuple[str, str], float] = {}
_REFERENCE_SIZE = 100.0


def _advance(character: str, weight: str) -> float:
    """Return the advance width of one character, in points per point of font size.

    A glyph's outline is narrower than its advance, and a space has no outline at all. So the
    character is measured between two fixed glyphs and the pair's own width is taken off.
    """
    key = (character, weight)
    if key not in _ADVANCES:
        properties = FontProperties(family=FONT, weight=weight)

        def width(sample: str) -> float:
            return TextPath((0, 0), sample, size=_REFERENCE_SIZE, prop=properties).get_extents().width

        _ADVANCES[key] = (width(f"n{character}n") - width("nn")) / _REFERENCE_SIZE
    return _ADVANCES[key]


class Overflow(RuntimeError):
    """Raised when a single-sheet page is asked to hold more than fits."""


class Document:
    """A PDF document built page by page.

    Use `new_page`, then add blocks. Vertical positions are in figure fractions, measured from
    the top margin downwards by an internal cursor.
    """

    def __init__(self, path: Path, footer: str = "") -> None:
        self.path = path
        self.footer = footer
        self.pdf = PdfPages(path)
        self.figure = None
        self.cursor = 0.0
        self.page_number = 0
        self.single_sheet = False

    # ------------------------------------------------------------------ pages
    def new_page(self, *, single_sheet: bool = False) -> None:
        """Finish the current page and start another."""
        self._finish_page()
        self.figure = plt.figure(figsize=A4_INCHES)
        self.cursor = 1 - MARGIN
        self.page_number += 1
        self.single_sheet = single_sheet
        self._text(MARGIN, 0.03, self.footer, fontsize=7, color=INK_SECONDARY,
                         family=FONT, va="bottom")
        self._text(1 - MARGIN, 0.03, f"{self.page_number}", fontsize=7,
                         color=INK_SECONDARY, family=FONT, va="bottom", ha="right")

    def close(self) -> int:
        """Write the last page and close the file. Returns the number of pages."""
        self._finish_page()
        self.pdf.close()
        return self.page_number

    def _finish_page(self) -> None:
        if self.figure is not None:
            self.pdf.savefig(self.figure)
            plt.close(self.figure)
            self.figure = None

    def _text(self, x: float, y: float, text: str, **style) -> None:
        """Draw text literally. A dollar sign in a shell command is not the start of a formula."""
        self.figure.text(x, y, text, parse_math=False, **style)

    def _need(self, height: float) -> None:
        """Make room for a block of the given height, in figure fractions."""
        if self.cursor - height >= MARGIN:
            return
        if self.single_sheet:
            raise Overflow(f"Page {self.page_number} must fit on one sheet and does not")
        single = self.single_sheet
        self.new_page(single_sheet=single)

    # ------------------------------------------------------------------ text
    def _word_width(self, word: str, fontsize: float, weight: str) -> float:
        """Return the width of one word in inches, as the sum of its characters' advances.

        The advances come from the glyph outlines, which is what the PDF draws. The screen
        renderer hints small text and reports it a few per cent narrower than it prints.
        Kerning is ignored. It only ever tightens a pair in this face, so the sum errs on the
        wide side. Each character is measured once and kept for the life of the process: a
        report repeats the same few dozen characters thousands of times.
        """
        return fontsize * POINT * sum(_advance(character, weight) for character in word)

    def wrap(self, text: str, width: float, fontsize: float, weight: str = "normal") -> list[str]:
        """Break text into lines no wider than `width`, a fraction of the page width.

        A line's width is taken as the sum of its words and spaces, which ignores kerning
        between words and so errs slightly on the wide side.
        """
        limit = width * A4_INCHES[0]
        space = self._word_width(" ", fontsize, weight)
        lines = []
        for paragraph in str(text).split("\n"):
            line, used = [], 0.0
            words = [piece for word in paragraph.split()
                     for piece in self._pieces(word, limit, fontsize, weight)]
            for word in words:
                word_width = self._word_width(word, fontsize, weight)
                if line and used + space + word_width > limit:
                    lines.append(" ".join(line))
                    line, used = [word], word_width
                else:
                    used += (space if line else 0.0) + word_width
                    line.append(word)
            lines.append(" ".join(line))
        return lines

    def _pieces(self, word: str, limit: float, fontsize: float, weight: str) -> list[str]:
        """Split a word that is wider than its column into pieces that fit.

        An identifier such as `independent.reference.inputs` is cut after a dot or an
        underscore where it can be, and anywhere otherwise, so it never runs into the next
        column.
        """
        if self._word_width(word, fontsize, weight) <= limit:
            return [word]
        pieces, current = [], ""
        for token in re.findall(r"[^._]*[._]?", word):
            if not token:
                continue
            if current and self._word_width(current + token, fontsize, weight) > limit:
                pieces.append(current)
                current = ""
            current += token
            while self._word_width(current, fontsize, weight) > limit and len(current) > 1:
                cut = len(current) - 1
                while cut > 1 and self._word_width(current[:cut], fontsize, weight) > limit:
                    cut -= 1
                pieces.append(current[:cut])
                current = current[cut:]
        return pieces + ([current] if current else [])

    def _line_height(self, fontsize: float, leading: float = 1.32) -> float:
        return leading * fontsize * POINT / A4_INCHES[1]

    def _lines(self, lines: list[str], x: float, fontsize: float, *, weight: str = "normal",
               color: str = INK) -> None:
        step = self._line_height(fontsize)
        for line in lines:
            self._text(x, self.cursor, line, fontsize=fontsize, family=FONT, weight=weight,
                             color=color, va="top")
            self.cursor -= step

    def space(self, points: float) -> None:
        """Move the cursor down by a gap, in points."""
        self.cursor -= points * POINT / A4_INCHES[1]

    def heading(self, text: str, level: int = 2) -> None:
        """Add a heading. Level 1 is the document title."""
        fontsize = {1: 15, 2: 11.5, 3: 9.5}[level]
        lines = self.wrap(text, 1 - 2 * MARGIN, fontsize, "bold")
        # Keep a heading with the first lines of what follows it.
        self._need((len(lines) + 3) * self._line_height(fontsize))
        self.space(6 if level > 1 else 0)
        self._lines(lines, MARGIN, fontsize, weight="bold")
        self.space(2)

    def paragraph(self, text: str, *, fontsize: float = 8.5, color: str = INK,
                  weight: str = "normal") -> None:
        """Add wrapped running text. Blank lines in `text` separate paragraphs.

        A paragraph whose lines are all indented by four spaces is a listing, such as shell
        commands: each of its lines stays a line of its own, in a monospaced face.
        """
        for block in str(text).split("\n\n"):
            rows = [row for row in block.split("\n") if row.strip()]
            if rows and all(row.startswith("    ") for row in rows):
                for row in rows:
                    self._need(self._line_height(7.5))
                    self._text(MARGIN + 0.015, self.cursor, row.strip(), fontsize=7.5,
                                     family="DejaVu Sans Mono", color=color, va="top")
                    self.cursor -= self._line_height(7.5)
                self.space(3)
                continue
            for line in self.wrap(block.replace("\n", " "), 1 - 2 * MARGIN, fontsize, weight):
                self._need(self._line_height(fontsize))
                self._lines([line], MARGIN, fontsize, weight=weight, color=color)
            self.space(3)

    # ------------------------------------------------------------------ tables
    def table(self, header: list[str], rows: list[list[str]], widths: list[float], *,
              fontsize: float = 7.5, bold_first_column: bool = False) -> None:
        """Add a table. `widths` are relative column widths. Cells wrap inside their column."""
        total = sum(widths)
        usable = 1 - 2 * MARGIN
        fractions = [usable * width / total for width in widths]
        lefts = [MARGIN + sum(fractions[:index]) for index in range(len(fractions))]
        pad = 0.006
        step = self._line_height(fontsize)

        def draw(cells: list[str], weights: list[str], band: bool) -> None:
            wrapped = [self.wrap(cell, fraction - 2 * pad, fontsize, weight)
                       for cell, fraction, weight in zip(cells, fractions, weights)]
            height = max(len(lines) for lines in wrapped) * step + 0.5 * step
            self._need(height)
            top = self.cursor
            if band:
                self.figure.add_artist(Rectangle((MARGIN, top - height), usable, height,
                                                 transform=self.figure.transFigure, color=BAND,
                                                 linewidth=0, zorder=0))
            for lines, left, weight in zip(wrapped, lefts, weights):
                for index, line in enumerate(lines):
                    self._text(left + pad, top - 0.25 * step - index * step, line,
                                     fontsize=fontsize, family=FONT, weight=weight, color=INK,
                                     va="top")
            self.cursor = top - height
            self.figure.add_artist(plt.Line2D([MARGIN, MARGIN + usable], [self.cursor] * 2,
                                              transform=self.figure.transFigure, color=RULE,
                                              linewidth=0.4))

        draw(header, ["bold"] * len(header), True)
        for row in rows:
            weights = ["bold" if bold_first_column and index == 0 else "normal"
                       for index in range(len(row))]
            draw([str(cell) for cell in row], weights, False)
        self.space(6)

    # ------------------------------------------------------------------ images
    def image(self, path: Path, caption: str = "", *, width: float = 1.0,
              max_height: float | None = None) -> None:
        """Add a PNG scaled to a fraction of the text width, with its caption below."""
        picture = mpimg.imread(path)
        rows, columns = picture.shape[:2]
        width_fraction = width * (1 - 2 * MARGIN)
        height_fraction = width_fraction * A4_INCHES[0] / A4_INCHES[1] * rows / columns
        if max_height is not None and height_fraction > max_height:
            width_fraction *= max_height / height_fraction
            height_fraction = max_height
        caption_lines = self.wrap(caption, 1 - 2 * MARGIN, 7.5) if caption else []
        self._need(height_fraction + (len(caption_lines) + 1) * self._line_height(7.5))
        left = MARGIN + 0.5 * ((1 - 2 * MARGIN) - width_fraction)
        axes = self.figure.add_axes((left, self.cursor - height_fraction, width_fraction,
                                     height_fraction))
        axes.imshow(picture, interpolation="lanczos")
        axes.axis("off")
        self.cursor -= height_fraction
        self.space(3)
        self._lines(caption_lines, MARGIN, 7.5, color=INK_SECONDARY)
        self.space(6)

    def remaining(self) -> float:
        """Return the height still free on the page, in figure fractions."""
        return self.cursor - MARGIN
