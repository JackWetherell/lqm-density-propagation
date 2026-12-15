"""Budget of the proposed LQM transformer: parameters, arithmetic and memory against the grid.

Plain arithmetic on the design of vizualisation/LQM-Architecture.pdf (pages 1 to 3 and 7).
Nothing here builds a model, and every memory figure is an estimate that a measurement on a
small batch has to replace before any training run.

Symbols
-------
G grid points, P points per patch, H frames of history, T = H * G / P tokens, d model width,
h heads of width d_h (h * d_h = d), m MLP width, B blocks, F values per token.

Assumptions, each of which changes a count
------------------------------------------
1. Normalisation sits before each operation (pre-norm): one layer normalisation before the
   attention and one before the MLP of every block, and one after the last block. Each has a
   gain and a shift of d values.
2. Every linear map has a bias: the embedding, the query, key and value maps, the projection
   of the joined heads, both MLP layers and the readout. The guide states the bias of the
   embedding, of the MLP update and of the readout. Those of the four attention maps are
   assumed.
3. There is no learned position table. The patch centre and the relative time are two of the
   F input values, so the parameter count does not depend on the number of tokens.
4. One shared readout d -> P. The one-step baseline applies it to the newest G / P tokens and
   the eight-frame proposal to all T tokens. Its parameters are the same in both.
5. The conditioning of each forecast row on its allowed drive prefix (guide, page 8) is not
   specified yet and "costs extra". It is not counted anywhere here.
6. Multiply-adds count the matrix products only: one per weight per token for a linear map,
   and h * T^2 * d_h each for the attention scores and for the weighted sum of the values.
   Normalisations, activations, the softmax, biases and residual sums are left out. They are
   of order T * d and h * T^2 additions.
7. Activation memory counts stored values for one forward pass of one sample, two ways.
   `every_intermediate`: per block both normalisation outputs, the queries, keys and values,
   the joined head outputs, their projection, the MLP output and the two residual sums
   (10 T d), the attention scores and weights (2 h T^2) and the MLP hidden layer before and
   after its activation (2 T m). `needed_for_backward` drops what backpropagation does not
   need (the softmax keeps only its output and a sum keeps nothing): 8 T d + h T^2 + 2 T m.
   Both add the embedding output and the final normalisation output (T d each). A framework
   may store more or less than either.
8. A paired pass (guide, pages 9 and 13) is two forward passes whose activations are both
   kept, because the loss is backpropagated through the first prediction A[1].
9. Dataset v1 as section 6 of brief.md proposes it: 56 training families per class in three
   classes, seven drives, two sectors, 640 intervals, every stride-one start with a stationary
   start, and eight frames in and eight out.
"""

from __future__ import annotations

WIDTH, BLOCKS, HEADS, HEAD_WIDTH, MLP_WIDTH = 256, 4, 8, 32, 1024
HISTORY, HORIZON, PATCH = 8, 8, 8
# Fields per token of the three input designs. Each adds the patch centre and relative time.
FIELDS = {"A": 2, "B": 3, "C": 3}
EXTRA_VALUES = 2
GRIDS = (128, 168, 208)
BYTES_PER_VALUE = 4  # float32
MIB = 1024 * 1024
# Model calls per training start, from page 13 of the guide.
CALLS_PER_START = {"one_step": 1.0, "eight_horizons": 1.0, "pair_one_start_in_four": 1.25,
                   "pair_every_start": 2.0}
# Section 6 of brief.md.
TRAIN_FAMILIES_PER_CLASS, CLASSES, DRIVES, SECTORS, INTERVALS = 56, 3, 7, 2, 640
# Patch sizes offered as alternatives for a grid they divide.
PATCH_RANGE = range(4, 17)


def token_values(n_fields: int, patch: int = PATCH) -> int:
    """Return F = n_fields * patch + 2: the fields of one patch, its centre and its time."""
    _positive(n_fields=n_fields, patch=patch)
    return n_fields * patch + EXTRA_VALUES


def token_count(n_points: int, patch: int = PATCH, history: int = HISTORY) -> int:
    """Return T = history * n_points / patch. The patch size must divide the grid."""
    _positive(n_points=n_points, patch=patch, history=history)
    if n_points % patch:
        raise ValueError(f"A patch of {patch} points does not divide a grid of {n_points}")
    return history * (n_points // patch)


def parameter_count(values_per_token: int, *, patch: int = PATCH, width: int = WIDTH,
                    blocks: int = BLOCKS, mlp_width: int = MLP_WIDTH, biases: bool = True,
                    norm_parameters: bool = True) -> dict:
    """Return the number of trainable parameters, part by part.

    `values_per_token` is F and `patch` the number of readout values per token. With
    `biases=False` and `norm_parameters=False` only the matrices the guide draws are counted.

    Returns `embedding`, `attention_per_block`, `mlp_per_block`, `norms_per_block`,
    `per_block`, `all_blocks`, `final_norm`, `readout` and `total`.
    """
    _positive(values_per_token=values_per_token, patch=patch, width=width, blocks=blocks,
              mlp_width=mlp_width)
    bias = 1 if biases else 0
    norm = 2 * width if norm_parameters else 0
    embedding = width * values_per_token + bias * width
    attention = 4 * (width * width + bias * width)  # query, key, value, projection
    mlp = (width * mlp_width + bias * mlp_width) + (mlp_width * width + bias * width)
    per_block = attention + mlp + 2 * norm
    readout = patch * width + bias * patch
    return {"embedding": embedding, "attention_per_block": attention, "mlp_per_block": mlp,
            "norms_per_block": 2 * norm, "per_block": per_block, "all_blocks": blocks * per_block,
            "final_norm": norm, "readout": readout,
            "total": embedding + blocks * per_block + norm + readout}


def forward_multiply_adds(n_tokens: int, values_per_token: int, *,
                          readout_tokens: int | None = None,
                          patch: int = PATCH, width: int = WIDTH, blocks: int = BLOCKS,
                          mlp_width: int = MLP_WIDTH) -> dict:
    """Return the multiply-adds of one forward pass of one sample (assumption 6).

    With T tokens: embedding T F d; per block 3 T d^2 for the query, key and value maps,
    T^2 d for the scores, T^2 d for the weighted sum, T d^2 for the projection and 2 T d m
    for the MLP; readout `readout_tokens` * d * P, on all T tokens by default.

    Returns each part, `linear_in_tokens`, `quadratic_in_tokens` and `total`.
    """
    _positive(n_tokens=n_tokens, values_per_token=values_per_token, patch=patch, width=width,
              blocks=blocks, mlp_width=mlp_width)
    readout_tokens = n_tokens if readout_tokens is None else readout_tokens
    if not 1 <= readout_tokens <= n_tokens:
        raise ValueError(f"readout_tokens must lie in 1 ... {n_tokens}, got {readout_tokens}")
    embedding = n_tokens * values_per_token * width
    qkv = 3 * n_tokens * width * width
    scores = n_tokens * n_tokens * width
    mixing = n_tokens * n_tokens * width
    projection = n_tokens * width * width
    mlp = 2 * n_tokens * width * mlp_width
    per_block = qkv + scores + mixing + projection + mlp
    readout = readout_tokens * width * patch
    quadratic = blocks * (scores + mixing)
    total = embedding + blocks * per_block + readout
    return {"embedding": embedding, "qkv_per_block": qkv, "scores_per_block": scores,
            "mixing_per_block": mixing, "projection_per_block": projection, "mlp_per_block": mlp,
            "per_block": per_block, "readout": readout, "linear_in_tokens": total - quadratic,
            "quadratic_in_tokens": quadratic, "total": total}


def activation_values(n_tokens: int, *, readout_tokens: int | None = None, patch: int = PATCH,
                      width: int = WIDTH, blocks: int = BLOCKS, heads: int = HEADS,
                      mlp_width: int = MLP_WIDTH) -> dict:
    """Return the stored values of one forward pass of one sample (assumption 7).

    Returns
    -------
    dict
        attention_maps
            h T^2 per block times the blocks: the attention weights alone.
        every_intermediate, needed_for_backward
            The two totals of assumption 7, with the embedding output, the final
            normalisation output and the readout output.
        every_intermediate_mib, needed_for_backward_mib, attention_maps_mib
            The same in MiB of float32.
    """
    _positive(n_tokens=n_tokens, patch=patch, width=width, blocks=blocks, heads=heads,
              mlp_width=mlp_width)
    readout_tokens = n_tokens if readout_tokens is None else readout_tokens
    if not 1 <= readout_tokens <= n_tokens:
        raise ValueError(f"readout_tokens must lie in 1 ... {n_tokens}, got {readout_tokens}")
    token_state = n_tokens * width
    maps = heads * n_tokens * n_tokens
    hidden = n_tokens * mlp_width
    ends = 2 * token_state + readout_tokens * patch
    every = blocks * (10 * token_state + 2 * maps + 2 * hidden) + ends
    needed = blocks * (8 * token_state + maps + 2 * hidden) + ends
    result = {"attention_maps": blocks * maps, "every_intermediate": every,
              "needed_for_backward": needed}
    result.update({f"{key}_mib": value * BYTES_PER_VALUE / MIB
                   for key, value in list(result.items())})
    return result


def dataset_counts(n_points: int, n_parameters: int, *, train_families: int | None = None,
                   drives: int = DRIVES, sectors: int = SECTORS, n_intervals: int = INTERVALS,
                   history: int = HISTORY, horizon: int = HORIZON) -> dict:
    """Return the size of the training part of Dataset v1 beside a parameter count.

    Parameters
    ----------
    n_points
        Grid points G of every trajectory.
    n_parameters
        Trainable parameters of the model the counts are divided by.
    train_families
        Training families. The default is the brief's 56 per class in three classes.
    drives, sectors, n_intervals
        Trajectories per family and sector, sectors, and intervals K per trajectory.
    history, horizon
        Frames in and frames predicted. `history` does not change a count with a stationary
        start. It is kept so that the call names the scheme.

    Returns
    -------
    dict
        Counts are for all sectors together unless the key says `per_sector`.

        starts_per_trajectory, pairs_per_trajectory
            Stride-one starts with `horizon` targets, K - horizon + 1, and those with one
            more for a full pair, K - horizon.
        training_trajectories, training_starts, training_pairs
        target_values_per_start, supervised_values
            horizon * G, and that times the starts. Overlapping starts supervise the same
            density value up to `horizon` times.
        distinct_target_values
            trajectories * K * G: every frame after the first, counted once.
        starts_per_parameter, supervised_values_per_parameter,
        distinct_target_values_per_parameter, families_per_parameter, parameters_per_family
    """
    _positive(n_points=n_points, n_parameters=n_parameters, drives=drives, sectors=sectors,
              n_intervals=n_intervals, history=history, horizon=horizon)
    train_families = (TRAIN_FAMILIES_PER_CLASS * CLASSES if train_families is None
                      else train_families)
    _positive(train_families=train_families)
    if horizon + 1 > n_intervals:
        raise ValueError(f"A trajectory of {n_intervals} intervals has no pair with "
                         f"{horizon + 1} targets")
    starts_each, pairs_each = n_intervals - horizon + 1, n_intervals - horizon
    trajectories = train_families * drives * sectors
    starts, pairs = trajectories * starts_each, trajectories * pairs_each
    supervised = starts * horizon * n_points
    distinct = trajectories * n_intervals * n_points
    return {
        "n_points": n_points, "n_parameters": n_parameters, "train_families": train_families,
        "starts_per_trajectory": starts_each, "pairs_per_trajectory": pairs_each,
        "training_trajectories": trajectories,
        "training_trajectories_per_sector": train_families * drives,
        "training_starts": starts, "training_starts_per_sector": starts // sectors,
        "training_pairs": pairs,
        "target_values_per_start": horizon * n_points,
        "supervised_values": supervised, "distinct_target_values": distinct,
        "starts_per_parameter": starts / n_parameters,
        "supervised_values_per_parameter": supervised / n_parameters,
        "distinct_target_values_per_parameter": distinct / n_parameters,
        "families_per_parameter": train_families / n_parameters,
        "parameters_per_family": n_parameters / train_families,
    }


def grid_budget(n_points: int, *, patch: int = PATCH, n_fields: int = FIELDS["C"],
                history: int = HISTORY) -> dict:
    """Return tokens, parameters, multiply-adds and activation memory for one grid and patch.

    The readout is applied to all T tokens, as in the eight-frame proposal. `n_fields` is 3
    for inputs B and C and 2 for input A.
    """
    tokens = token_count(n_points, patch, history)
    values = token_values(n_fields, patch)
    return {"n_points": n_points, "patch": patch, "patches_per_frame": n_points // patch,
            "tokens": tokens, "values_per_token": values,
            "parameters": parameter_count(values, patch=patch)["total"],
            "multiply_adds": forward_multiply_adds(tokens, values, patch=patch),
            "activations": activation_values(tokens, patch=patch)}


def summarise() -> dict:
    """Return the whole budget as plain JSON data.

    architecture, assumptions
        The design counted and the numbered assumptions of the module docstring.
    parameters
        `parameter_count` for inputs A, B and C, and `matrices_only` for A and C without
        biases and normalisation parameters.
    formulas
        Multiply-adds and stored values as functions of the token count T, as text.
    grids
        G -> `grid_budget` for patches of eight (T = G tokens), with each total relative to
        G = 128 under `relative_to_128`.
    one_step_baseline
        G -> multiply-adds when the readout is applied to the newest G / P tokens only.
    paired_passes
        Calls per training start for each condition of page 13, and the factor on compute
        and on stored activations for a pair.
    dataset_v1
        G -> `dataset_counts` for input C.
    patch_alternatives
        G -> every patch size from 4 to 16 that divides G, with its tokens and cost.
    """
    parameters = {design: parameter_count(token_values(fields))
                  for design, fields in FIELDS.items()}
    parameters["matrices_only"] = {
        design: parameter_count(token_values(FIELDS[design]), biases=False,
                                norm_parameters=False)["total"] for design in ("A", "C")}
    grids, one_step, dataset, alternatives = {}, {}, {}, {}
    reference = grid_budget(GRIDS[0])
    for n_points in GRIDS:
        budget = grid_budget(n_points)
        budget["relative_to_128"] = {
            "tokens": budget["tokens"] / reference["tokens"],
            "multiply_adds": budget["multiply_adds"]["total"] / reference["multiply_adds"]["total"],
            "every_intermediate": (budget["activations"]["every_intermediate"]
                                   / reference["activations"]["every_intermediate"]),
            "attention_maps": (budget["activations"]["attention_maps"]
                               / reference["activations"]["attention_maps"]),
        }
        grids[str(n_points)] = budget
        one_step[str(n_points)] = forward_multiply_adds(
            budget["tokens"], budget["values_per_token"],
            readout_tokens=n_points // PATCH)["total"]
        dataset[str(n_points)] = dataset_counts(n_points, parameters["C"]["total"])
        alternatives[str(n_points)] = [_alternative(n_points, patch) for patch in PATCH_RANGE
                                       if n_points % patch == 0]
    if HEADS * HEAD_WIDTH != WIDTH:
        raise ValueError(f"{HEADS} heads of width {HEAD_WIDTH} do not make a width of {WIDTH}")
    return {
        "architecture": {"width": WIDTH, "blocks": BLOCKS, "heads": HEADS,
                         "head_width": HEAD_WIDTH, "mlp_width": MLP_WIDTH, "history": HISTORY,
                         "horizon": HORIZON, "patch": PATCH,
                         "values_per_token": {design: token_values(fields)
                                              for design, fields in FIELDS.items()}},
        "assumptions": list(ASSUMPTIONS),
        "parameters": parameters,
        "formulas": dict(FORMULAS),
        "grids": grids,
        "one_step_baseline": one_step,
        "paired_passes": {"calls_per_start": dict(CALLS_PER_START),
                          "compute_factor_for_a_pair": CALLS_PER_START["pair_every_start"],
                          "activation_factor_for_a_pair": CALLS_PER_START["pair_every_start"]},
        "dataset_v1": dataset,
        "patch_alternatives": alternatives,
    }


ASSUMPTIONS = (
    "1. Pre-norm: a layer normalisation before the attention and before the MLP of each block "
    "and one after the last block, each with a gain and a shift of d values.",
    "2. A bias on every linear map. Those of the query, key, value and projection maps are "
    "assumed; the guide states the others.",
    "3. No learned position table: patch centre and relative time are input values.",
    "4. One shared readout d -> P, on the newest G / P tokens (one step) or on all T tokens "
    "(eight frames).",
    "5. Drive conditioning of the forecast rows (guide, page 8) is unspecified and not counted.",
    "6. Multiply-adds count matrix products only.",
    "7. Activation memory counts stored values of one forward pass of one sample, as "
    "`every_intermediate` and as `needed_for_backward`. A framework may store more or less.",
    "8. A paired pass keeps the activations of both calls, because the loss is backpropagated "
    "through A[1].",
    "9. Dataset v1 as proposed in section 6 of brief.md: 168 training families, seven drives, "
    "two sectors, 640 intervals, stride one, stationary start, eight frames in and eight out.",
)

FORMULAS = {
    "tokens": "T = H G / P, which is G for H = P = 8",
    "parameters": "d F + d + B (4 (d^2 + d) + 2 d m + m + d + 4 d) + 2 d + P d + P, "
                  "independent of T",
    "multiply_adds": "T F d + B (4 T d^2 + 2 T d m + 2 T^2 d) + T d P",
    "every_intermediate": "B (10 T d + 2 h T^2 + 2 T m) + 2 T d + T P",
    "needed_for_backward": "B (8 T d + h T^2 + 2 T m) + 2 T d + T P",
    "attention_maps": "B h T^2",
}


def _alternative(n_points: int, patch: int) -> dict:
    """One row of the patch alternatives: `grid_budget` with its two tables reduced to totals."""
    budget = grid_budget(n_points, patch=patch)
    multiply_adds, activations = budget.pop("multiply_adds"), budget.pop("activations")
    return {**budget, "multiply_adds": multiply_adds["total"],
            "every_intermediate_mib": activations["every_intermediate_mib"]}


def _positive(**values: int) -> None:
    """Require each named value to be a positive integer."""
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
