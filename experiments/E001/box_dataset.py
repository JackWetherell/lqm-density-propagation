"""Turn the workers' dataset measures into what the box-study report shows.

Three measures were written by three workers: `repeats.summarise` (claude-data), and
`diversity.summarise` and `model_budget.summarise` (claude-model). Each returns a large
dictionary. A view here keeps that dictionary whole under `summary` and adds what the report
prints: `facts`, named and formatted values that box_notes.md may quote, and `tables`, each
with a header, rows and column widths. Nothing here measures anything.
"""

from __future__ import annotations

import numpy as np

SECTORS = ("1e", "2e")
SECTOR_LABEL = {"1e": "One electron", "2e": "Two electrons"}
CLASSES = ("single", "symmetric", "asymmetric")
SPLIT_TRAJECTORIES_PER_SECTOR = {"train": 1176, "validation": 252, "sealed test": 252}
# A family counts as mirror-symmetric about the grid centre below this mirror residual.
MIRROR_TOL = 1e-6


def share(part: float, whole: float) -> str:
    return "not measured" if not whole else f"{100 * part / whole:.1f}%"


def small(value: float) -> str:
    """Format a ratio that may span decades: fixed for ordinary sizes, powers of ten below."""
    if value is None or not np.isfinite(value):
        return "not measured"
    if abs(value) >= 1e-3:
        return f"{value:.3g}"
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa} × 10" + str(int(exponent)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


# --------------------------------------------------------------------------------------------
# Repeated examples
# --------------------------------------------------------------------------------------------

def repeats_view(eight: dict, nine: dict) -> dict:
    """Shape the count of repeated examples, for eight targets and for the nine of a full pair."""
    total, pair = eight["total"], nine["total"]
    examples = total["examples"]
    facts = {
        "examples": f"{examples:,}", "trajectories": str(total["trajectories"]),
        "share": share(total["repeats"], examples),
        "direct_share": share(total["direct_repeats"], examples),
        "within_share": share(total["within"], examples),
        "shared_share": share(total["shared_past"], examples),
        "mirror_share": share(total["mirror"], examples),
        "unique_share": share(total["unique"], examples),
        "padded": f"{total['padded']:,}",
        "pair_examples": f"{pair['examples']:,}", "pair_share": share(pair["repeats"], pair["examples"]),
        "tolerance": "10⁻⁶",
    }
    by_class = [[name, f"{group['examples']:,}", f"{group['unique']:,}", f"{group['within']:,}",
                 f"{group['shared_past']:,}", f"{group['mirror']:,}",
                 share(group["unique"], group["examples"])]
                for name in CLASSES if (group := eight["by_class"].get(name))]
    by_class.append(["all", f"{examples:,}", f"{total['unique']:,}", f"{total['within']:,}",
                     f"{total['shared_past']:,}", f"{total['mirror']:,}",
                     share(total["unique"], examples)])
    by_drive = [[drive, f"{group['examples']:,}", f"{group['within']:,}", f"{group['shared_past']:,}",
                 f"{group['mirror']:,}", share(group["repeats"], group["examples"])]
                for drive, group in eight["by_drive"].items()]
    estimate = []
    for split, trajectories in SPLIT_TRAJECTORIES_PER_SECTOR.items():
        for label, counted in (("eight targets", total), ("full pair", pair)):
            scale = trajectories / (counted["trajectories"] / len(SECTORS))
            estimate.append([split, label, f"{round(counted['examples'] / len(SECTORS) * scale):,}",
                             f"{round(counted['unique'] / len(SECTORS) * scale):,}",
                             f"{round((counted['examples'] - counted['direct_repeats']) / len(SECTORS) * scale):,}"])
    return {
        "facts": facts,
        "tables": [
            {"title": "By class", "header": ["Class", "Examples", "Unique", "Repeat within a trajectory",
                                             "Shared past", "Mirror image", "Unique share"],
             "rows": by_class, "widths": [1.3, 1.0, 1.0, 1.5, 1.1, 1.1, 1.1]},
            {"title": "By drive", "header": ["Drive", "Examples", "Repeat within a trajectory",
                                             "Shared past", "Mirror image", "Share that repeats"],
             "rows": by_drive, "widths": [0.8, 1.0, 1.6, 1.1, 1.1, 1.3]},
            {"title": "ESTIMATE for Dataset v1, per sector, from the pilot's fractions",
             "header": ["Split", "Scheme", "Examples", "Unique", "Unique counting identical inputs only"],
             "rows": estimate, "widths": [1.2, 1.2, 1.2, 1.2, 2.2]},
        ],
        "summary": {key: eight[key] for key in ("definition", "total", "by_sector", "by_class",
                                                "by_drive") if key in eight} | {"full_pair": pair},
    }


# --------------------------------------------------------------------------------------------
# Physical diversity
# --------------------------------------------------------------------------------------------

def _range(entry: dict, digits: int = 3) -> str:
    """Write a class entry as its median with the range and the families at each end."""
    def number(value: float) -> str:
        return small(value) if abs(value) < 1e-3 else f"{value:.{digits}g}"
    return (f"{number(entry['median'])} ({number(entry['min'])} {entry['min_family']} to "
            f"{number(entry['max'])} {entry['max_family']})")


def diversity_view(summary: dict) -> dict:
    """Shape the diversity measures: per class, the pooled example space, and one chart."""
    facts, class_rows, space_rows, electron_rows = {}, [], [], []
    chart = {"groups": ["One trajectory (median)", "One family (median)", "All twelve families",
                        "Sum of the twelve"], "series": {}}
    for sector in SECTORS:
        families = summary["families"].get(sector, {})
        trajectories = [entry for entry in summary["trajectories"].values()
                        if entry["sector"] == sector and entry["driven"]]
        if not families or not trajectories:
            continue
        effective = [entry["time"]["n_effective"] for entry in trajectories]
        dims = [entry["time"]["example_modes_9999"] for entry in trajectories]
        cosines = [entry["time"]["consecutive_cosine"] for entry in trajectories]
        starts = trajectories[0]["time"]["n_starts"]
        space = summary["example_space"][sector]
        family_dims = [entry["family_example_modes_9999"] for entry in families.values()]
        superposition = [entry["superposition_residual_ratio"] for entry in families.values()]
        even = [entry["tilt_even_ratio"] for entry in families.values()]
        mirrored = sorted(name for name, entry in families.items()
                          if entry["mirror_residual"] <= MIRROR_TOL)
        facts.update({
            f"n_effective_{sector}": f"{np.median(effective):.2f}",
            f"n_effective_max_{sector}": f"{max(effective):.2f}",
            f"starts_{sector}": str(starts),
            f"cosine_{sector}": f"{np.median(cosines):.4f}",
            f"dims_trajectory_{sector}": f"{np.median(dims):g}",
            f"dims_family_{sector}": f"{np.median(family_dims):g}",
            f"dims_all_{sector}": str(space["all families"]["modes_9999"]),
            f"dims_sum_{sector}": str(space["sum_over_families"]["modes_9999"]),
            f"superposition_min_{sector}": f"{100 * min(superposition):.0f}%",
            f"superposition_max_{sector}": f"{100 * max(superposition):.0f}%",
            f"tilt_even_min_{sector}": f"{100 * min(even):.1f}%",
            f"tilt_even_max_{sector}": f"{100 * max(even):.1f}%",
            f"mirror_families_{sector}": str(len(mirrored)),
            f"mirror_family_names_{sector}": ", ".join(mirrored),
        })
        for width in ("8", "16"):
            outside = {name: entry[f"novelty_across_r{width}"] for name, entry in families.items()}
            worst = max(outside, key=outside.get)
            facts[f"outside_r{width}_max_{sector}"] = f"{small(outside[worst])} ({worst})"
            facts[f"outside_r{width}_min_{sector}"] = small(min(outside.values()))
        chart["series"][SECTOR_LABEL[sector]] = [
            float(np.median(dims)), float(np.median(family_dims)),
            float(space["all families"]["modes_9999"]), float(space["sum_over_families"]["modes_9999"])]
        space_rows.append([SECTOR_LABEL[sector], f"{np.median(dims):g}", f"{np.median(family_dims):g}",
                           f"{space['all families']['modes_99']} / {space['all families']['modes_9999']}",
                           f"{space['sum_over_families']['modes_99']} / {space['sum_over_families']['modes_9999']}",
                           f"{np.median(effective):.2f} of {starts}"])
        for name in CLASSES:
            entry = summary["classes"].get(sector, {}).get(name)
            if entry is None:
                continue
            class_rows.append([f"{sector} {name}", _range(entry["modes_9999"]),
                               _range(entry["family_example_modes_9999"]), _range(entry["tilt_even_ratio"]),
                               _range(entry["superposition_residual_ratio"]),
                               _range(entry["novelty_across_r8"])])
    for name in CLASSES:
        entry = summary["electrons"]["classes"].get(name)
        if entry is not None:
            electron_rows.append([name, _range(entry["difference_ratio"]), _range(entry["amplitude_ratio"]),
                                  _range(entry["cosine"], 2)])
            facts[f"electron_cosine_{name}"] = f"{entry['cosine']['median']:.2f}"
    chart.update({
        "ylabel": "Dimensions holding 99.99% of the weight",
        "title": "How many independent directions the training examples span",
        "value_format": "{:.0f}",
        "caption": ("Dimensions of the space spanned by the eight-in, eight-out training examples of "
                    "the pilot, counted as the eigenmodes that hold 99.99% of the weight, each "
                    "trajectory given equal weight. If every family brought its own directions, the "
                    "twelve families together would reach the sum on the right."),
    })
    return {
        "facts": facts, "chart": chart if chart["series"] else None,
        "tables": [
            {"title": "The example space", "header": [
                "Sector", "Dimensions, one trajectory (median)", "Dimensions, one family (median)",
                "All twelve families pooled, 99% / 99.99%", "Sum over the twelve, 99% / 99.99%",
                "Effective examples per trajectory (median)"],
             "rows": space_rows, "widths": [1.2, 1.5, 1.5, 1.7, 1.6, 1.7]},
            {"title": "By class: median, with the range and the family at each end", "header": [
                "Sector and class", "Modes of one response at 99.99%", "Example dimensions, one family",
                "Part of the tilt response that is not odd", "B not given by superposition of T",
                "Share outside 8 modes of the other families"],
             "rows": class_rows, "widths": [1.2, 1.5, 1.6, 1.8, 1.8, 2.2]},
            {"title": "Two electrons, per electron, against one electron", "header": [
                "Class", "Difference ratio", "Amplitude ratio", "Cosine"],
             "rows": electron_rows, "widths": [1.2, 2.4, 2.4, 2.4]},
        ],
        "summary": {key: summary[key] for key in ("counts", "definitions", "settings", "classes",
                                                  "families", "example_space", "electrons",
                                                  "linearity", "novelty") if key in summary},
    }


# --------------------------------------------------------------------------------------------
# Model budget
# --------------------------------------------------------------------------------------------

def budget_view(summary: dict) -> dict:
    """Shape the parameter count and the cost against the number of tokens."""
    parameters = summary["parameters"]["C"]
    grids = summary["grids"]
    facts = {"parameters": f"{parameters['total']:,}",
             "parameters_input_a": f"{summary['parameters']['A']['total']:,}",
             "pair_factor": f"{summary['paired_passes']['compute_factor_for_a_pair']:g}"}
    grid_rows, data_rows, patch_rows = [], [], []
    for points, held in grids.items():
        relative, cost = held["relative_to_128"], held["multiply_adds"]
        facts[f"cost_{points}"] = f"{relative['multiply_adds']:.2f}"
        facts[f"maps_{points}"] = f"{relative['attention_maps']:.2f}"
        facts[f"quadratic_share_{points}"] = f"{100 * cost['quadratic_in_tokens'] / cost['total']:.1f}%"
        grid_rows.append([points, str(held["patches_per_frame"]), str(held["tokens"]),
                          f"{cost['total'] / 1e6:.1f} M", f"{relative['multiply_adds']:.2f}",
                          f"{held['activations']['every_intermediate_mib']:.1f} MiB",
                          f"{held['activations']['attention_maps_mib']:.2f} MiB"])
        counted = summary["dataset_v1"][points]
        data_rows.append([points, f"{counted['training_starts']:,}", f"{counted['supervised_values']:.3g}",
                          f"{counted['supervised_values_per_parameter']:.0f}",
                          f"{counted['distinct_target_values_per_parameter']:.0f}",
                          f"{counted['parameters_per_family']:,.0f}"])
        facts[f"parameters_per_family_{points}"] = f"{counted['parameters_per_family']:,.0f}"
        facts[f"training_starts_{points}"] = f"{counted['training_starts']:,}"
        for option in summary["patch_alternatives"].get(points, []):
            patch_rows.append([points, str(option["patch"]), str(option["patches_per_frame"]),
                               str(option["tokens"]), f"{option['parameters']:,}",
                               f"{option['multiply_adds'] / 1e6:.1f} M"])
    return {
        "facts": facts,
        "tables": [
            {"title": "Per forward pass of one sample", "header": [
                "Grid points", "Patches per frame", "Tokens", "Multiply-adds", "Against 128 points",
                "Stored activations (estimate)", "Attention maps (estimate)"],
             "rows": grid_rows, "widths": [1.0, 1.1, 0.9, 1.3, 1.2, 1.6, 1.5]},
            {"title": "Training part of Dataset v1 against the parameters", "header": [
                "Grid points", "Training starts, both sectors", "Supervised values",
                "Supervised values per parameter", "Distinct target values per parameter",
                "Parameters per training family"],
             "rows": data_rows, "widths": [1.0, 1.5, 1.3, 1.5, 1.6, 1.5]},
            {"title": "Other patch sizes that divide each grid", "header": [
                "Grid points", "Points per patch", "Patches per frame", "Tokens", "Parameters",
                "Multiply-adds"],
             "rows": patch_rows, "widths": [1.0, 1.2, 1.2, 0.9, 1.3, 1.3]},
        ],
        "summary": summary,
    }
