"""Compare the validation and test shares of unfamiliar marked places in all MASSIVE locales."""

import argparse
import csv
import re
import sys
from fractions import Fraction
from io import StringIO
from math import ceil, floor
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plot_ner_language_length import INK, MUTED, RULE, TEAL

sys.path.insert(0, str(Path(__file__).resolve().parent / "qa"))
from massive_place_familiarity import ARCHIVE, FIELDS, ORDERED_IDS, SPLIT_ROWS
from norwegian_nuner_places import write_atomic

NAME = "massive-place-familiarity"
TITLE = "How often are marked place spellings unfamiliar?"
LANGUAGES = {
    "af-ZA": "Afrikaans",
    "am-ET": "Amharic",
    "ar-SA": "Arabic",
    "az-AZ": "Azerbaijani",
    "bn-BD": "Bengali",
    "ca-ES": "Catalan",
    "cy-GB": "Welsh",
    "da-DK": "Danish",
    "de-DE": "German",
    "el-GR": "Greek",
    "en-US": "English",
    "es-ES": "Spanish",
    "fa-IR": "Persian",
    "fi-FI": "Finnish",
    "fr-FR": "French",
    "he-IL": "Hebrew",
    "hi-IN": "Hindi",
    "hu-HU": "Hungarian",
    "hy-AM": "Armenian",
    "id-ID": "Indonesian",
    "is-IS": "Icelandic",
    "it-IT": "Italian",
    "ja-JP": "Japanese",
    "jv-ID": "Javanese",
    "ka-GE": "Georgian",
    "km-KH": "Khmer",
    "kn-IN": "Kannada",
    "ko-KR": "Korean",
    "lv-LV": "Latvian",
    "ml-IN": "Malayalam",
    "mn-MN": "Mongolian",
    "ms-MY": "Malay",
    "my-MM": "Burmese",
    "nb-NO": "Norwegian Bokmål",
    "nl-NL": "Dutch",
    "pl-PL": "Polish",
    "pt-PT": "Portuguese",
    "ro-RO": "Romanian",
    "ru-RU": "Russian",
    "sl-SL": "Slovenian",
    "sq-AL": "Albanian",
    "sv-SE": "Swedish",
    "sw-KE": "Swahili",
    "ta-IN": "Tamil",
    "te-IN": "Telugu",
    "th-TH": "Thai",
    "tl-PH": "Tagalog",
    "tr-TR": "Turkish",
    "ur-PK": "Urdu",
    "vi-VN": "Vietnamese",
    "zh-CN": "Chinese (CN)",
    "zh-TW": "Chinese (TW)",
}
NORDIC = {"da-DK", "nb-NO", "sv-SE"}
FOLLOW_UP = {"de-DE", "tr-TR"}
OCHRE = "#83470e"
INDIGO = "#4c5487"


class Slots(NamedTuple):
    unfamiliar: int
    marked: int

    @property
    def share(self):
        return Fraction(self.unfamiliar, self.marked)


class Locale(NamedTuple):
    code: str
    validation: Slots
    test: Slots


class Census(NamedTuple):
    locales: list[Locale]
    source_rows: int
    padding_rows: int
    excluded_rows: int


def census(records):
    """Keep the training inventory separate from the two measured slot denominators."""
    by_locale = {code: {} for code in LANGUAGES}
    rows = padding = excluded = 0
    for record in records:
        code, split = record["locale"], record["split"]
        if code not in by_locale or split not in SPLIT_ROWS or split in by_locale[code]:
            raise ValueError(
                "Unknown or duplicate locale and split in the MASSIVE census"
            )
        if tuple(record) != FIELDS or any(
            not re.fullmatch(
                r"[0-9a-f]{64}" if field.endswith("_sha256") else r"[0-9]+",
                str(record[field]),
            )
            for field in FIELDS
            if field not in ("locale", "split")
        ):
            raise ValueError(
                "The published table requires only its registered counts and fingerprints"
            )
        size, strict, padded, unmatched, ambiguous, malformed = (
            int(record[key + "_rows"])
            for key in (
                "source",
                "strict",
                "literal_padding",
                "unmatched",
                "ambiguous",
                "malformed_markup",
            )
        )
        missing = unmatched + ambiguous + malformed
        if (
            min(strict, padded, unmatched, ambiguous, malformed) < 0
            or size != SPLIT_ROWS[split]
            or size != strict + padded + missing
            or record["archive_sha256"] != ARCHIVE["sha256"]
            or record["ordered_publisher_ids_sha256"] != ORDERED_IDS[split]
        ):
            raise ValueError(
                f"Incomplete MASSIVE 1.1 source inventory for {code} {split}"
            )
        marked, familiar, unfamiliar = (
            int(record[field])
            for field in (
                "marked_place_slots",
                "familiar_place_slots",
                "unfamiliar_place_slots",
            )
        )
        if (
            marked <= 0
            or min(familiar, unfamiliar) < 0
            or familiar + unfamiliar != marked
        ):
            raise ValueError(f"Invalid marked-place denominator for {code} {split}")
        if split == "train" and unfamiliar:
            raise ValueError(
                f"The training spelling inventory misses its own slots for {code}"
            )
        by_locale[code][split] = Slots(unfamiliar, marked)
        rows += size
        padding += padded
        excluded += missing
    if any(measured.keys() != SPLIT_ROWS.keys() for measured in by_locale.values()):
        raise ValueError("Expected the three complete splits for every MASSIVE locale")
    locales = [
        Locale(code, measured["validation"], measured["test"])
        for code, measured in by_locale.items()
    ]
    return Census(
        sorted(locales, key=lambda row: (row.validation.share, row.code)),
        rows,
        padding,
        excluded,
    )


def caption(data):
    low, high = (
        min(data.locales, key=lambda row: row.test.share),
        max(data.locales, key=lambda row: row.test.share),
    )

    def endpoint(row):
        slots = row.test
        return f"{slots.unfamiliar}/{slots.marked} ({float(slots.share):.1%}) in {LANGUAGES[row.code]}"

    return [
        f"On test, the share ranged from {endpoint(low)} to {endpoint(high)}.",
        f"The {len(data.locales)} parallel locales contain {sum(r.validation.marked for r in data.locales):,} marked place slots on validation and {sum(r.test.marked for r in data.locales):,} on test.",
        f"Across all splits, {data.padding_rows:,} of {data.source_rows:,} rows needed a unique spacing alignment. Projection excluded {data.excluded_rows:,} rows.",
    ]


def draw(data):
    width, height = 650, 657
    fig, ax = plt.subplots(figsize=(width / 72, height / 72), facecolor="white")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()

    def text(x, y, value, size=11, *, color=INK, bold=False, align="left"):
        ax.text(
            x,
            y,
            value,
            ha=align,
            va="center",
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
        )

    text(13, 22, TITLE, 18, bold=True)
    text(
        14,
        48,
        "Amazon MASSIVE 1.1  ·  Share of marked place slots whose lowercase spelling never appeared",
        11.3,
        color=MUTED,
    )
    text(
        14,
        64,
        "as a place in that locale’s training data. Every occurrence counts once.",
        11.3,
        color=MUTED,
    )
    ax.plot(18, 89, marker="o", ms=5.8, mfc="white", mec=INK, mew=1.3)
    text(29, 89, "Validation", 10.8)
    ax.plot(123, 89, marker="D", ms=5, color=TEAL)
    text(134, 89, "Test", 10.8)
    for x, color, marker, label in (
        (209, INDIGO, "s", "Nordic review study"),
        (364, OCHRE, "^", "Proposed follow-up"),
    ):
        ax.plot(x, 89, marker=marker, color=color, ms=5.5)
        text(x + 11, 89, label, 10.8)

    shares = [
        100 * float(slots.share)
        for r in data.locales
        for slots in (r.validation, r.test)
    ]
    step = 10
    low, high = 5 * floor(min(shares) / 5), 5 * ceil(max(shares) / 5)
    high = max(high, low + step)
    half = (len(data.locales) + 1) // 2
    top, pitch = 150, 16.75

    def position(percent, axis_left):
        return axis_left + 137 * (percent - low) / (high - low)

    for left, group, header in (
        (13, data.locales[:half], "Lower validation shares"),
        (338, data.locales[half:], "Higher validation shares"),
    ):
        axis_left = left + 157
        text(left, 116, header, 12.4, bold=True)
        end = top + (len(group) - 1) * pitch
        for pct in range(step * ceil(low / step), high + 1, step):
            x = position(pct, axis_left)
            text(x, 133, f"{pct}%", 9.7, color=MUTED, align="center")
            ax.vlines(x, top - 6, end + 6, color=RULE, lw=0.63, zorder=0)
        for i, row in enumerate(group):
            y = top + pitch * i
            code = row.code
            highlighted = code in NORDIC or code in FOLLOW_UP
            color = INDIGO if code in NORDIC else OCHRE
            if highlighted:
                ax.plot(
                    left + 2,
                    y,
                    marker="s" if code in NORDIC else "^",
                    ms=4.6,
                    color=color,
                )
            text(
                left + 10,
                y,
                LANGUAGES[code],
                10.6,
                color=color if highlighted else INK,
                bold=highlighted,
            )
            text(axis_left - 3, y, code, 8.3, color=MUTED, align="right")
            v, t = (
                position(100 * float(slots.share), axis_left)
                for slots in (row.validation, row.test)
            )
            ax.plot([v, t], [y - 1.3, y + 1.3], color="#8d9caa", lw=1.1, zorder=1)
            ax.plot(
                v,
                y - 1.3,
                marker="o",
                ms=5.1,
                mfc="white",
                mec=INK,
                mew=1.2,
                zorder=2,
                gid=f"validation-{code}",
            )
            ax.plot(
                t,
                y + 1.3,
                marker="D",
                ms=4.25,
                color=TEAL,
                zorder=3,
                gid=f"test-{code}",
            )
    ax.hlines(591, 14, width - 14, color=RULE, lw=0.9)
    for line, value in enumerate(caption(data)):
        text(
            14,
            609 + 16 * line,
            value,
            10.1,
            color=INK if line == 0 else MUTED,
            bold=line == 0,
        )
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="MASSIVE place familiarity census")
    parser.add_argument(
        "output", type=Path, help="Directory for the PNG, SVG and measured CSV"
    )
    args = parser.parse_args(argv)
    raw = args.csv.read_bytes()
    records = csv.DictReader(StringIO(raw.decode("utf-8"), newline=""))
    if records.fieldnames != list(FIELDS):
        parser.error("The chart uses the published aggregate census columns")
    data = census(records)
    args.output.mkdir(exist_ok=True, parents=True)
    with plt.rc_context(
        {"svg.hashsalt": NAME, "svg.fonttype": "none", "font.family": "DejaVu Sans"}
    ):
        fig = draw(data)
        fig.savefig(args.output / f"{NAME}.png", dpi=165)
        fig.savefig(
            args.output / f"{NAME}.svg",
            metadata={
                "Title": TITLE,
                "Description": " ".join(caption(data)),
                "Date": None,
            },
        )
        plt.close(fig)
    table = args.output / f"{NAME}.csv"
    if not table.exists() or not table.samefile(args.csv):
        write_atomic(table, [raw])


if __name__ == "__main__":
    main()
