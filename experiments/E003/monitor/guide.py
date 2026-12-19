"""A PDF guide to the monitor's input → model → output section, built from a screenshot of it.

Step 1 drives headless Chrome over its DevTools protocol: it loads the running monitor, stops the
page's timers, draws one frame of the film, reads the box of every part from the page's layout
and captures the section at twice the screen resolution. Step 2 lays out the PDF on Matplotlib
with the E001 page helper: the whole section with numbered arrows, then each part beside what it
shows, its matrices, its shape and an analogy with a language model.

    .venv/bin/python experiments/E003/monitor/guide.py --monitor http://127.0.0.1:8766 \
        --run e003-lr1e-3-s46 --frame 45 --out vizualisation/E003-monitor-guide.pdf

Needs Google Chrome and a monitor server with a run that has a pool of films (pool/), with
view C at the epoch shown if part 7 is to show it. Uses websocket-client, already in the locked environment.
"""
from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

PARTS = {   # part: CSS selectors whose boxes are joined
    "section": ["#example"],
    "input": [".io3 > .panel:nth-child(1) .maps3"],
    "newest": [".io3 > .panel:nth-child(1) .rowcap", ".rowstrip", "#s-row"],
    "overlay": [".panel.middle .maps3", "#s-att"],
    "blocks": ["#contrib"],
    "rates": ["figure:has(#o-zn)", "figure:has(#o-zj)"],
    "state": ["figure:has(#o-n)", "figure:has(#o-j)"],
    "sensitivity": ["#sens", "#s-sens"],
}


def shoot(monitor: str, run: str, frame: int, chrome: str, member: str | None = None, port: int = 9333) -> tuple[bytes, dict]:
    """Screenshot of the section (PNG bytes, 2x) and each part's box in CSS pixels from the section's corner."""
    import websocket

    profile = Path(tempfile.mkdtemp(prefix="guide-chrome-"))
    browser = subprocess.Popen([chrome, "--headless=new", "--disable-gpu", "--no-first-run", "--hide-scrollbars",
                                f"--remote-debugging-port={port}", f"--user-data-dir={profile}", "about:blank"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                targets = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=1))
                page = next(t for t in targets if t["type"] == "page")
                break
            except (OSError, StopIteration):
                time.sleep(0.1)
        else:
            raise RuntimeError("Chrome did not open its DevTools port")
        socket = websocket.create_connection(page["webSocketDebuggerUrl"], suppress_origin=True)
        counter = iter(range(1, 10**6))

        def call(method: str, **params):
            ident = next(counter)
            socket.send(json.dumps({"id": ident, "method": method, "params": params}))
            while True:
                reply = json.loads(socket.recv())
                if reply.get("id") == ident:
                    if "error" in reply:
                        raise RuntimeError(f"{method}: {reply['error']}")
                    return reply["result"]

        def evaluate(expression: str):
            result = call("Runtime.evaluate", expression=expression, returnByValue=True, awaitPromise=True)
            if "exceptionDetails" in result:
                raise RuntimeError(result["exceptionDetails"])
            return result["result"].get("value")

        call("Emulation.setDeviceMetricsOverride", width=1700, height=1800, deviceScaleFactor=2, mobile=False)
        call("Page.navigate", url=monitor)
        for _ in range(100):
            time.sleep(0.2)
            if evaluate("typeof state !== 'undefined' && !!(state.pool && state.film)"):
                break
        else:
            raise RuntimeError("the page never loaded a pool film")
        evaluate(f"""(async () => {{
            state.pinned = true;
            if (state.run !== {json.dumps(run)}) {{ await loadRun({json.dumps(run)}); await poll(); }}
            for (let i = 1; i < 100000; i++) clearInterval(i);   // stop the film, the cursor and the polling
            await selectPoolFiles();
            const wanted = {json.dumps(member)}, members = state.pool.members;
            const index = wanted === null ? 0 : members.findIndex((m) => m.label === wanted);
            if (index < 0) throw new Error("no pool member " + wanted + "; the pool has " + members.map((m) => m.label).join(", "));
            state.member = index; drawLive(poolMember(index), index, {frame});
        }})()""")
        shown = evaluate("document.getElementById('example').textContent")
        if f"interval k = {frame} " not in shown or run not in evaluate("state.run"):
            raise RuntimeError(f"the page shows {shown!r}")
        boxes = evaluate("""(() => {
            const box = (e) => { const r = e.getBoundingClientRect(); return [r.left + scrollX, r.top + scrollY, r.right + scrollX, r.bottom + scrollY]; };
            const join = (selectors) => selectors.map((s) => box(document.querySelector(s)))
                .reduce((a, b) => [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[2], b[2]), Math.max(a[3], b[3])]);
            const out = {};
            for (const [name, selectors] of Object.entries(PARTS)) out[name] = join(selectors);
            out.section = box(document.getElementById('example').closest('section'));
            return out;
        })()""".replace("PARTS", json.dumps(PARTS)))
        x0, y0, x1, y1 = boxes["section"]
        picture = call("Page.captureScreenshot", format="png", captureBeyondViewport=True,
                       clip={"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0, "scale": 1})
        socket.close()
    finally:
        browser.terminate()
        browser.wait(timeout=10)
        shutil.rmtree(profile, ignore_errors=True)
    relative = {name: [b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0] for name, b in boxes.items()}
    return base64.b64decode(picture["data"]), {"boxes": relative, "shown": shown}


# ---- the PDF

ACCENT = "#d6336c"      # arrows and badges: visible on the white page and on the dark screenshot

# number, short label for page 1 (title, body), and the detail entries for the later pages
PARTS_TEXT = [
    ("input", "Input rows X: the context",
     "L × 383 per frame: n 128 | j 127 | v₀ + u 128. LLM: the prompt, one token per row.",
     [("What it shows", "The rows the model reads, one per time, running down: density n, current j and total "
       "potential v₀ + u. Row 0 is the preparation [n₀, 0, v₀]; row k + 1 holds the state at frame k and the drive "
       "over interval k. Rows 0 … k + 1 are lit; the rest are dark, because the forecast made on row k + 1 cannot "
       "see them. In this film every row is the solver's exact state."),
      ("In matrices", "X is L × 383. Inside the model each field is divided by its training RMS, X̃ = X / σ, then "
       "every row is embedded by the same matrix: H⁰ = X̃ W_E + b_E with W_E of 383 × 256, plus a learned marker "
       "on row 0 only. H⁰ is L × 256, one 256-vector per row: the start of the residual stream."),
      ("Shape", "L × 383 with L = 101 rows (the preparation and 100 intervals). The three maps are 101 × 128, "
       "101 × 127 and 101 × 128."),
      ("LLM analogy", "The prompt, one token per row, with W_E as the token embedding. The difference: a token "
       "here is 383 real numbers, so the embedding is a linear map rather than a table lookup.")]),
    ("newest", "Newest row: the query",
     "1 × 383, row k + 1. LLM: the last token, where the next-token prediction is read.",
     [("What it shows", "Row k + 1 = [n_k, j_k, v₀ + u_k] on its own: the current state, and the only row that "
       "holds the drive for the step being forecast."),
      ("In matrices", "After block 4, its hidden vector h_{k+1} (256 numbers) is the only one the readout reads. "
       "Anything the forecast uses from earlier rows has to be moved into this one vector by attention, which is "
       "what B shows."),
      ("Shape", "1 × 383 (128 | 127 | 128)."),
      ("LLM analogy", "The last token of the prompt, whose final hidden state gives the next-token logits.")]),
    ("overlay", "B for the newest row, over the input",
     "One value per row, length L. LLM: prompt words lit by how much they fed the last token.",
     [("What it shows", "The input maps again, dimmed. Each row r is lit by how much it changes the newest row's "
       "vector inside the model, added over the four blocks (or only the block clicked). Log scale, 10⁻⁴ dark to "
       "1 white."),
      ("In matrices", "The newest row of the block matrices of part 4, added over blocks: Σ_b B_b[k+1, r]. Each "
       "value is the length of the piece c(k+1 ← r) that attention moves from row r into the newest row, over the "
       "length of the newest row's vector entering that block."),
      ("Shape", "A vector of length L, one value per row, painted across that row's 383 columns."),
      ("LLM analogy", "Highlighting the words of a prompt by how much each one fed the last token's "
       "representation, with the layers added."),
      ("Read with care", "This is size, not need: later layers can cancel or ignore a large piece, and C measures "
       "what reaches the output. Pieces from different rows can point opposite ways, so their sizes add up to more "
       "than the net change. Only attention moves information between rows; the MLPs act on each row alone.")]),
    ("blocks", "B per block: who updates whom",
     "4 matrices, each L × L. LLM: a value-weighted attention map per layer.",
     [("What it shows", "One square matrix per block. Down: the row being updated; across: the row it reads, "
       "from the preparation row on the left to itself on the diagonal. Only the lower triangle can light up, since "
       "no row reads a later one. The lowest lit row is the newest; rows above it never change as the film plays, "
       "because of the mask. The number under a block is how much its attention changes the newest row in total."),
      ("In matrices", "In block b, LayerNorm(H) gives Q, K and V, each L × 256 as four heads of 64; rotary "
       "positions turn Q and K; A_h = softmax(Q_h K_hᵀ / √64 + mask) is L × L for each head. The attention update "
       "of row i splits exactly into one piece per source row: ΔH_i = Σ_r c(i ← r) + b_O, with "
       "c(i ← r) = Σ_h A_h[i, r] v_{h,r} W_{O,h}, a 256-vector. B_b[i, r] = ‖c(i ← r)‖ / ‖H_i‖, and the number under "
       "the block is ‖ΔH_{k+1}‖ / ‖H_{k+1}‖."),
      ("Shape", "L × L per block (101 × 101), four blocks, from a tensor c of L × L × 256 per block."),
      ("LLM analogy", "A value-weighted attention map per layer, with the heads added (Kobayashi et al., EMNLP "
       "2020). Plain attention weights A say where heads look; B adds how much they move.")]),
    ("rates", "Output rates z_n and z_j",
     "255 numbers: row k + 1 of Z (L × 255). LLM: the next-token logits.",
     [("What it shows", "The two rates the model predicts on the newest row (orange, dashed) against the "
       "solver's (white): the density rate over 128 sites and the current rate over 127 links, each in units of "
       "its training RMS."),
      ("In matrices", "Z = LayerNorm(H⁴) W_R + b_R with W_R of 256 × 255, so Z is L × 255; only row k + 1 is "
       "shown, z = [z_n | z_j]. The readout starts at zero, so an untrained model predicts no change."),
      ("Shape", "128 + 127 = 255 values, out of L × 255."),
      ("LLM analogy", "The logits at the last position, except that these are deterministic rates, not a "
       "probability distribution over a vocabulary.")]),
    ("state", "Next state n_{k+1} and j_{k+1}",
     "128 + 127: state + h·s·z. LLM: the appended token (here the solver's).",
     [("What it shows", "The density and current that the rates give one step later, "
       "n_{k+1} = n_k + h s_n z_n and j_{k+1} = j_k + h s_j z_j with h = 0.1 a.u., solver against model, with the "
       "one-step errors underneath."),
      ("In matrices", "The update sits outside the network: a skip connection in physical units, in float64. "
       "The network predicts only the change."),
      ("Shape", "128 + 127."),
      ("LLM analogy", "Appending the next token. Here the next row [n_{k+1}, j_{k+1}, v₀ + u_{k+1}] is half written by "
       "the model (the state) and half given (the potential). In this film the solver's state is appended "
       "instead, so the panel scores the model word by word on a known text; generation is the autonomous "
       "rollout further down the page.")]),
    ("sensitivity", "C: what each forecast depends on",
     "L × L, each row adding to one. LLM: exact gradient saliency of the prediction.",
     [("What it shows", "Down: the forecast made on each row; across: the input rows it depends on. Brightness: "
       "each input row's share of how sensitive that forecast is to its inputs, so each row adds up to one. Row 0 "
       "is empty because the preparation row makes no forecast. The caption splits the newest forecast into its "
       "own row, the 4 rows before and further back."),
      ("In matrices", "The Jacobian J = ∂Z/∂X̃ is (L × 255) by (L × 383): for forecast row i and input row r it "
       "has a 255 × 383 block J_{ir}. C[i, r] = ‖J_{ir}‖²_F / Σ_r' ‖J_{ir'}‖²_F. It is exact: one backward pass per "
       "(row, rate) pair, 25,500 for a trajectory, so it is recomputed only every 10 epochs."),
      ("Shape", "L × L (101 × 101)."),
      ("LLM analogy", "Gradient saliency of the next-token prediction with respect to every earlier token, "
       "computed exactly over the whole context."),
      ("Read with care", "It is local (small nudges to one row at a time, which no real trajectory could make) "
       "and covers one step, not the rollout. Neighbouring rows carry nearly the same information, so a dark far "
       "row does not prove its information is unused; the model may read it from nearer rows. The decisive test "
       "is an intervention, such as training with a limited window (follow-up F1).")]),
]

# where each part's label sits on page 1 and which point of the part its arrow meets (CSS pixels)
CALLOUTS = {
    "input": ("left", (30, 330), None), "newest": ("left", (30, 580), None), "blocks": ("left", (607, 870), None),
    "overlay": ("top", (830, 162), 690), "rates": ("top", (1222, 214), 1340),
    "state": ("right", (1630, 360), None), "sensitivity": ("right", (1389, 720), None),
}


def build(work: Path, out: Path, layout: dict) -> int:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "E001"))
    import pages
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    from PIL import Image

    pages.A4_INCHES = (11.69, 8.27)          # landscape: the section is wider than it is tall
    width_in, height_in = pages.A4_INCHES
    boxes, shown = layout["boxes"], layout["shown"]
    picture = Image.open(work / "section.png")
    scale = picture.width / boxes["section"][2]                  # image pixels per CSS pixel

    doc = pages.Document(out, footer=f"E003 monitor guide · {shown}")
    doc.new_page(single_sheet=True)
    figure = doc.figure
    figure.text(pages.MARGIN * 0.5, 0.955, "The monitor's input → model → output section, part by part",
                fontsize=14, weight="bold", family=pages.FONT, color=pages.INK, va="top")
    subtitle = (f"One frame of the film: {shown}. L = 101 rows (the preparation row and 100 interval rows); "
                "rows 0 … k + 1 are lit. Details of each numbered part follow on the next pages.")
    for index, line in enumerate(doc.wrap(subtitle, 1 - pages.MARGIN, 8)):
        figure.text(pages.MARGIN * 0.5, 0.915 - index * doc._line_height(8), line, fontsize=8, family=pages.FONT,
                    color=pages.INK_SECONDARY, va="top", parse_math=False)

    image_h = 5.9
    image_w = image_h * picture.width / picture.height
    x0_in, y1_in = (width_in - image_w) / 2, 6.35
    axes = figure.add_axes((x0_in / width_in, (y1_in - image_h) / height_in, image_w / width_in, image_h / height_in))
    axes.imshow(picture, interpolation="lanczos")
    axes.axis("off")
    inch = image_w / boxes["section"][2]                          # inches per CSS pixel
    to_figure = lambda x, y: ((x0_in + x * inch) / width_in, (y1_in - y * inch) / height_in)

    def label(number: int, title: str, body: str, left: float, centre_y: float, width: float) -> tuple:
        """A numbered white box; returns its edges (left, right, bottom, top) in figure fractions."""
        title_lines = doc.wrap(f"{number}  {title}", width - 0.012, 8, "bold")
        body_lines = doc.wrap(body, width - 0.012, 7)
        step_t, step_b = doc._line_height(8), doc._line_height(7)
        height = len(title_lines) * step_t + len(body_lines) * step_b + 0.016
        bottom, top = centre_y - height / 2, centre_y + height / 2
        figure.add_artist(FancyBboxPatch((left, bottom), width, height, boxstyle="round,pad=0.002,rounding_size=0.004",
                                         transform=figure.transFigure, facecolor="white", edgecolor=ACCENT, linewidth=1))
        y = top - 0.008
        for line in title_lines:
            figure.text(left + 0.006, y, line, fontsize=8, weight="bold", family=pages.FONT, color=ACCENT, va="top",
                        parse_math=False)
            y -= step_t
        for line in body_lines:
            figure.text(left + 0.006, y, line, fontsize=7, family=pages.FONT, color=pages.INK, va="top", parse_math=False)
            y -= step_b
        return left, left + width, bottom, top

    column = 1.65 / width_in
    top_width = 1.9 / width_in
    for number, (part, title, short, _) in enumerate(PARTS_TEXT, start=1):
        side, (tx, ty), centre_x = CALLOUTS[part]
        target = to_figure(tx, ty)
        if side == "left":
            l, r, b, t = label(number, title, short, 0.25 / width_in, target[1], column)
            start = (r, (b + t) / 2)
        elif side == "right":
            l, r, b, t = label(number, title, short, (width_in - 0.25) / width_in - column, target[1], column)
            start = (l, (b + t) / 2)
        else:
            l, r, b, t = label(number, title, short, to_figure(centre_x, 0)[0] - top_width / 2, (y1_in + 0.48) / height_in,
                               top_width)
            start = ((l + r) / 2, b)
        figure.add_artist(FancyArrowPatch(start, target, transform=figure.transFigure, arrowstyle="-|>",
                                          mutation_scale=11, color=ACCENT, linewidth=1.4, shrinkA=0, shrinkB=1))

    # one block per part: its close-up on the left, the explanation on the right
    pad_x, pad_y = 4, 2        # CSS pixels round each part's box
    doc.new_page()
    doc.heading("Each part in detail", level=2)
    for number, (part, title, _, entries) in enumerate(PARTS_TEXT, start=1):
        x0, y0, x1, y1 = boxes[part]
        crop = picture.crop(tuple(round(v * scale) for v in (x0 - pad_x, y0 - pad_y, x1 + pad_x, y1 + pad_y)))
        crop_path = work / f"part-{number}.png"
        crop.save(crop_path)
        text_left = pages.MARGIN + 0.37
        text_width = 1 - pages.MARGIN - text_left
        blocks = [(doc.wrap(f"{number}  {title}", text_width, 10, "bold"), 10, "bold", ACCENT)]
        for name, text in entries:
            blocks.append(([name], 7.5, "bold", pages.INK))
            blocks.append((doc.wrap(text, text_width, 7.5), 7.5, "normal", pages.INK))
        text_height = sum(len(lines) * doc._line_height(size) for lines, size, _, _ in blocks) + 0.004 * len(entries)
        image_width = 0.33
        image_height = image_width * width_in / height_in * crop.height / crop.width
        if image_height > 0.36:
            image_width *= 0.36 / image_height
            image_height = 0.36
        block_height = max(text_height, image_height) + 0.03
        doc._need(block_height)
        top = doc.cursor
        axes = doc.figure.add_axes((pages.MARGIN, top - image_height, image_width, image_height))
        axes.imshow(crop, interpolation="lanczos")
        axes.axis("off")
        y = top
        for index, (lines, size, weight, colour) in enumerate(blocks):
            if index and weight == "bold":
                y -= 0.004
            for line in lines:
                doc.figure.text(text_left, y, line, fontsize=size, weight=weight, family=pages.FONT, color=colour,
                                va="top", parse_math=False)
                y -= doc._line_height(size)
        doc.cursor = top - block_height
        doc.figure.add_artist(pages.plt.Line2D([pages.MARGIN, 1 - pages.MARGIN], [doc.cursor + 0.012] * 2,
                                               transform=doc.figure.transFigure, color=pages.RULE, linewidth=0.4))

    doc.new_page()
    doc.heading("Shapes at a glance", level=2)
    doc.table(["Object", "Shape", "In the section"], [
        ["X, input rows", "L × 383", "part 1; row k + 1 is part 2"],
        ["W_E, embedding matrix", "383 × 256", "not drawn"],
        ["H, residual stream", "L × 256 after each stage", "the bars in the model diagram above the section"],
        ["Q, K, V of one head", "L × 64", "not drawn"],
        ["A, attention weights", "L × L per head, 16 in all", "not drawn (B replaced them)"],
        ["c, pieces moved by attention", "L × L × 256 per block", "part 4 draws their lengths"],
        ["B", "L × L per block", "part 4; its newest row, added over blocks, is part 3"],
        ["Z, rates", "L × 255", "part 5 draws row k + 1"],
        ["Next state", "128 + 127", "part 6"],
        ["J, Jacobian", "(L × 255) × (L × 383)", "part 7 draws C, L × L"],
    ], [2.2, 2.0, 3.6], fontsize=8, bold_first_column=True)
    doc.heading("How the film is made", level=3)
    doc.paragraph("The monitor puts the trajectory's whole exact history (101 rows) through the network once. Because "
                  "of the causal mask, the output on row k + 1 of that one pass is exactly the forecast from rows "
                  "0 … k + 1 alone, so one pass holds all 100 forecasts, and the page shows them one at a time, about "
                  "twelve a second. Adding a row never changes the outputs of earlier rows, which is also why a "
                  "rollout that recomputes the whole prefix each step gives the same answer as one that caches it. "
                  "In language-model terms, the film scores the model on a known text, token by token (teacher "
                  "forcing); it is not generation.", fontsize=8.5)
    doc.heading("B or C?", level=3)
    doc.paragraph("B answers where attention moves information inside one block. C answers how much the forecast "
                  "depends on each input row, end to end. A row can be bright in B and dark in C: the information "
                  "was moved and then cancelled, ignored, or also available from nearer rows. To ask how much the "
                  "forecast depends on history, read C, and remember its limits (part 7).", fontsize=8.5)
    return doc.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--monitor", default="http://127.0.0.1:8766/")
    parser.add_argument("--run", default="e003-lr1e-3-s46")
    parser.add_argument("--frame", type=int, default=45, help="Interval k of the trajectory to show")
    parser.add_argument("--member", default=None, help="Label of the pool trajectory to show, such as 'V1A001 D'; the first by default")
    parser.add_argument("--chrome", default=shutil.which("google-chrome-stable") or "google-chrome")
    parser.add_argument("--work", type=Path, required=True, help="Directory for the screenshot, part boxes and crops")
    parser.add_argument("--reuse", action="store_true", help="Lay out the PDF from an earlier screenshot in --work")
    parser.add_argument("--out", type=Path, default=Path("vizualisation/E003-monitor-guide.pdf"))
    args = parser.parse_args(argv)
    args.work.mkdir(parents=True, exist_ok=True)
    if not args.reuse:
        png, layout = shoot(args.monitor, args.run, args.frame, args.chrome, args.member)
        (args.work / "section.png").write_bytes(png)
        (args.work / "layout.json").write_text(json.dumps(layout, indent=1))
    layout = json.loads((args.work / "layout.json").read_text())
    count = build(args.work, args.out, layout)
    print(f"{args.out}: {count} pages, from {layout['shown']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
