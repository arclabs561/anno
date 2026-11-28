"""Compare exact place-annotation matches in two disjoint person review queues."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plot_ner_language_length import INK, MUTED, RULE, TEAL

NAME = "norwegian-review-transfer"
TITLE = "Do flagged person suggestions\nmatch more place annotations?"
OUTCOMES = ("exact_place", "exact_person", "other_exact", "partial", "unmarked")
REFERENCES = {
    "gold": (
        "Human entity annotations",
        "The cue was examined on NorNE before this comparison.",
    ),
    "silver": (
        "Wikipedia silver labels",
        "Place labels were inferred from Wikipedia links.",
    ),
    "slots": (
        "Assistant task slots",
        "Human localizers annotated slots relevant to the command.",
    ),
    "clinical": (
        "Synthetic clinical notes",
        "Human annotations mark places for de-identification.",
    ),
}
ARMS = (
    ("flagged", "Flagged", TEAL, "o"),
    ("unflagged", "Unflagged", "#665679", "D"),
)


def evaluation_groups(receipt):
    if (
        receipt["schema"] != "anno.norwegian-review-transfer/v1"
        or receipt["backend"] != "heuristic"
        or set(receipt["cue_tokens"]) != {"i", "fra"}
    ):
        raise ValueError("Expected the Norwegian heuristic study of i and fra")
    groups = {key: [] for key in REFERENCES}
    seen = set()
    for panel in receipt["panels"]:
        if panel["split"] not in {"test", "external"}:
            continue
        cohort, reference = panel["cohort"], panel["reference"]
        if cohort in seen or reference not in groups:
            raise ValueError(
                f"Duplicate evaluation cohort or unknown reference for {cohort}"
            )
        seen.add(cohort)
        for key, *_ in ARMS:
            queue = panel["queues"][key]
            measures = [queue[name] for name in OUTCOMES]
            if (
                any(
                    type(n) is not int or n < 0
                    for n in [queue["suggestions"], *measures]
                )
                or sum(measures) != queue["suggestions"]
            ):
                raise ValueError(f"Review outcomes do not reconcile for {cohort} {key}")
        groups[reference].append(panel)
    if not seen:
        raise ValueError("No complete test or external cohort in the receipt")
    return {key: panels for key, panels in groups.items() if panels}


def draw(receipt):
    groups = evaluation_groups(receipt)
    width = 344
    row_height, group_height = 63, 56
    height = (
        109
        + sum(group_height + row_height * len(rows) for rows in groups.values())
        + 42
    )
    fig, ax = plt.subplots(figsize=(width / 72, height / 72), facecolor="white")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    left, axis_start, axis_end, percent_x, right = 13, 81, 191, 239, width - 13

    def text(x, y, string, *, size=10.9, color=INK, bold=False, align="left"):
        ax.text(
            x,
            y,
            string,
            va="top",
            ha=align,
            color=color,
            fontsize=size,
            weight="bold" if bold else "normal",
            linespacing=1.23,
        )

    text(left, 11, TITLE, size=17.1, bold=True)
    text(left, 59, "We flag heuristic PER outputs just after i or fra.", color=MUTED)
    text(left, 75, "Gap is flagged minus unflagged, in percentage points.", color=MUTED)
    y = 104
    for reference, panels in groups.items():
        heading, note = REFERENCES[reference]
        ax.hlines(y - 5, left, right, color=RULE, linewidth=0.9)
        text(left, y + 1, heading, size=13.2, bold=True)
        text(left, y + 20, note, size=10.4, color=MUTED)
        text(axis_start, y + 37, "0%", size=9.8, color=MUTED, align="center")
        text(axis_end, y + 37, "100%", size=9.8, color=MUTED, align="center")
        text(
            right,
            y + 36,
            "Place matches / queue",
            size=10.1,
            color=MUTED,
            align="right",
        )
        y += group_height
        for panel in panels:
            cohort, queues = panel["cohort"], panel["queues"]
            rates = {
                key: q["exact_place"] / q["suggestions"] if q["suggestions"] else None
                for key, q in queues.items()
                if key in {"flagged", "unflagged"}
            }
            text(left, y, cohort, size=12.0, bold=True)
            if None in rates.values():
                gap = "Gap unavailable"
            else:
                delta = 100 * (rates["flagged"] - rates["unflagged"])
                gap = f"Gap {delta:+.1f} pp" if delta else "Gap 0.0 pp"
            text(right, y + 1, gap, size=10.7, align="right")
            for i, (key, label, color, marker) in enumerate(ARMS):
                q, rate = queues[key], rates[key]
                top = y + 20 + 17 * i
                text(left, top, label, color=color)
                text(
                    right,
                    top,
                    f"{q['exact_place']:,} / {q['suggestions']:,}",
                    align="right",
                )
                if rate is None:
                    text(axis_start, top, "no suggestions", color=MUTED)
                    continue
                center = top + 6
                x = axis_start + (axis_end - axis_start) * rate
                ax.hlines(center, axis_start, axis_end, color=RULE, lw=1.2)
                ax.hlines(center, axis_start, x, color=color, lw=1.8)
                ax.plot(
                    x,
                    center,
                    marker=marker,
                    ms=5.7,
                    color=color,
                    markerfacecolor=color if key == "flagged" else "white",
                    markeredgewidth=1.35,
                    label=f"{cohort} {key}",
                )
                text(
                    percent_x, top, f"{rate:.1%}", color=color, bold=True, align="right"
                )
            y += row_height
    text(
        left,
        y + 1,
        "Matches require exact place boundaries. In partially marked\n"
        "sources, the true type of an unmarked name is unknown.",
        size=10.4,
        color=MUTED,
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    args.output.mkdir(exist_ok=True, parents=True)
    with plt.rc_context(
        {"svg.hashsalt": NAME, "svg.fonttype": "none", "font.family": "DejaVu Sans"}
    ):
        fig = draw(receipt)
        fig.savefig(args.output / f"{NAME}.png", dpi=170)
        fig.savefig(
            args.output / f"{NAME}.svg",
            metadata={"Title": TITLE.replace("\n", " "), "Date": None},
        )
        plt.close(fig)


if __name__ == "__main__":
    main()
