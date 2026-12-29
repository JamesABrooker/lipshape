"""Time series of the lip measures through phoneme transitions, on GRID's word timings.

    python scripts/transition_series.py data/grid/clips.csv -o docs/img/transitions

Writes five figures and transitions.json:

1. aperture around word onsets by first sound, and all four measures at /b/ /p/ onsets;
2. aperture at the end of M against N, and aperture and width through the vowels R, E, U;
3. the /b/ /p/ onset curve for each speaker;
4. one sentence frame by frame, with its word timings;
5. whether there is enough data: frames per phoneme and examples per phoneme pair.

Measures are raw_measures on aligned landmarks, minus each speaker's mean over their good
frames; only good frames are used. Bands are 95% confidence intervals of the mean. GRID has
word timings only, so phoneme lengths are word length split evenly over the dictionary
pronunciation (LEXICON). See docs/transitions.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import warnings
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from articulation_check import BILABIAL, COLOURS, VOWELS, words
from validation_pack import load

from lipshape.measures import MEASURES, raw_measures

FPS = 25
PRE, POST = 5, 8  # frames before and after a boundary
ROUNDED = {"white", "with", "one", "y", "r", "u", "q"}
ONSET_BILABIAL = BILABIAL | {"b", "p"}
GROUPS = {
    "bp": ("/b/ /p/ onset", "#2a6fdb"),
    "round": ("rounded onset (w, r, u)", "#2a9d5c"),
    "other": ("other onset", "#999999"),
}
MEASURE_COLOURS = dict(zip(MEASURES, ("#2a6fdb", "#e07b00", "#7b4fc9", "#2a9d5c"), strict=True))
LEXICON = {  # ARPAbet without stress, for GRID's 51 words
    "bin": "B IH N", "lay": "L EY", "place": "P L EY S", "set": "S EH T",
    "blue": "B L UW", "green": "G R IY N", "red": "R EH D", "white": "W AY T",
    "at": "AE T", "by": "B AY", "in": "IH N", "with": "W IH DH",
    "a": "EY", "b": "B IY", "c": "S IY", "d": "D IY", "e": "IY", "f": "EH F", "g": "JH IY",
    "h": "EY CH", "i": "AY", "j": "JH EY", "k": "K EY", "l": "EH L", "m": "EH M", "n": "EH N",
    "o": "OW", "p": "P IY", "q": "K Y UW", "r": "AA R", "s": "EH S", "t": "T IY", "u": "Y UW",
    "v": "V IY", "x": "EH K S", "y": "W AY", "z": "Z IY",
    "zero": "Z IH R OW", "one": "W AH N", "two": "T UW", "three": "TH R IY", "four": "F AO R",
    "five": "F AY V", "six": "S IH K S", "seven": "S EH V AH N", "eight": "EY T",
    "nine": "N AY N", "again": "AH G EH N", "now": "N AW", "please": "P L IY Z", "soon": "S UW N",
}  # fmt: skip
MIN_PAIR_TOKENS = 30


def window(m: np.ndarray, frame: float) -> np.ndarray | None:
    k = round(frame)
    if k - PRE < 0 or k + POST + 1 > len(m):
        return None
    return m[k - PRE : k + POST + 1]


def collect(data, aligns: dict[str, str], example: str):
    out = {k: defaultdict(list) for k in ("onset", "measures", "mn", "speaker", "vowel")}
    lengths, pairs, pair_speakers = [], Counter(), defaultdict(set)
    shown = None
    for spk, clips in data.items():
        mu = np.nanmean(np.concatenate([raw_measures(c["aligned"])[c["good"]] for c in clips]), 0)
        for c in clips:
            m = raw_measures(c["aligned"]) - mu
            m[~c["good"]] = np.nan
            said = words(aligns[c["audio"]])
            if f"{spk}/{Path(c['audio']).stem}" == example:
                shown = (m, said)
            phones = []
            for start, end, w in said:
                ph = LEXICON[w].split()
                lengths += [(end - start) / len(ph)] * len(ph)
                phones += ph
                x = window(m, start)
                if x is None:
                    continue
                g = "bp" if w in ONSET_BILABIAL else "round" if w in ROUNDED else "other"
                out["onset"][g].append(x[:, 0])
                if g == "bp":
                    out["speaker"][spk].append(x[:, 0])
                    for j, name in enumerate(MEASURES):
                        out["measures"][name].append(x[:, j])
            for a, b in pairwise(phones):
                pairs[a, b] += 1
                pair_speakers[a, b].add(spk)
            if len(said) != 6:
                continue
            start, end, letter = said[3]
            if letter in "mn" and (x := window(m, end)) is not None:
                out["mn"][letter].append(x[:, 0])
            if letter in VOWELS:
                t = np.linspace(start, end, 11)
                for j, name in enumerate(MEASURES[:2]):
                    ok = ~np.isnan(m[:, j])
                    if ok.sum() > 5:
                        out["vowel"][letter, name].append(
                            np.interp(t, np.flatnonzero(ok), m[ok, j])
                        )
    return out, np.array(lengths), pairs, pair_speakers, shown


def mean_ci(tokens: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.array(tokens)
    n = np.sum(~np.isnan(x), 0)
    mean = np.nanmean(x, 0)
    half = 1.96 * np.nanstd(x, 0) / np.sqrt(n)
    return mean, mean - half, mean + half


def plot_band(ax, t, tokens, colour, label, band=True, **kw):
    mean, lo, hi = mean_ci(tokens)
    ax.plot(t, mean, "o-", c=colour, ms=3.5, label=label, **kw)
    if band:
        ax.fill_between(t, lo, hi, color=colour, alpha=0.2, lw=0)
    return mean


def boundary_axes(ax, xlabel: str) -> None:
    ax.axvline(0, c="k", ls="--", lw=0.8)
    ax.axhline(0, c="#bbb", lw=0.8)
    ax.set(xlabel=xlabel, ylabel="difference from speaker mean")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("clips", type=Path, help="clips.csv from fetch_grid.py")
    p.add_argument("-o", "--out", type=Path, required=True)
    p.add_argument("--example", default="s1/bbir6n", help="speaker/clip for figure 4")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 150, "savefig.bbox": "tight"})  # fmt: skip

    with open(args.clips) as f:
        aligns = {r["audio"]: r["align"] for r in csv.DictReader(f)}
    data = load(args.clips, min_clips=5)
    series, lengths, pairs, pair_speakers, shown = collect(data, aligns, args.example)
    t = np.arange(-PRE, POST + 1) * 1000 / FPS
    onset_x = "ms from word start (audio); dots are video frames"
    numbers: dict = {}

    # 1. Word onsets.
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 4.8))
    numbers["aperture_at_onset"] = {}
    for g, (label, colour) in GROUPS.items():
        tok = series["onset"][g]
        mean = plot_band(ax, t, tok, colour, f"{label}, n={len(tok)}")
        numbers["aperture_at_onset"][label] = {
            "tokens": len(tok),
            "mean_at_0ms": round(float(mean[PRE]), 4),
        }
    boundary_axes(ax, onset_x)
    ax.set_title("Lip aperture around word starts")
    ax.legend(frameon=False, fontsize=10)
    for name in MEASURES:
        plot_band(bx, t, series["measures"][name], MEASURE_COLOURS[name], name)
    boundary_axes(bx, onset_x)
    bx.set_title("All four measures at /b/ /p/ word starts")
    bx.legend(frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out / "fig1_onsets.png")

    # 2. M against N, and vowels.
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    labels = {"m": ("M /ɛm/ (lips close)", "#2a6fdb"), "n": ("N /ɛn/ (tongue closes)", "#999999")}
    numbers["aperture_at_letter_end"] = {}
    for k, (label, colour) in labels.items():
        tok = series["mn"][k]
        mean = plot_band(axes[0], t, tok, colour, f"{label}, n={len(tok)}")
        numbers["aperture_at_letter_end"][label] = {
            "tokens": len(tok), "min_mean": round(float(np.nanmin(mean)), 4)}  # fmt: skip
    boundary_axes(axes[0], "ms from end of letter (audio)")
    axes[0].set_title("Aperture at the end of M and N")
    axes[0].legend(frameon=False, fontsize=10)
    pct = np.linspace(0, 100, 11)
    for ax, name in zip(axes[1:], MEASURES[:2], strict=True):
        for v, label in VOWELS.items():
            tok = series["vowel"][v, name]
            plot_band(ax, pct, tok, COLOURS[v], f"{label}, n={len(tok)}")
        ax.axhline(0, c="#bbb", lw=0.8)
        ax.set(
            xlabel="% through the word (stretched for display)",
            ylabel="difference from speaker mean",
        )
        ax.set_title(f"Vowels: {name}")
    axes[1].legend(frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out / "fig2_closure_vowels.png")

    # 3. Each speaker.
    fig, ax = plt.subplots(figsize=(9, 4.8))
    cmap = plt.get_cmap("tab10")
    for i, (spk, tok) in enumerate(
        sorted(series["speaker"].items(), key=lambda kv: int(kv[0][1:]))
    ):
        plot_band(ax, t, tok, cmap(i), f"{spk} (n={len(tok)})", band=False, lw=1.5)
    boundary_axes(ax, onset_x)
    ax.set_title("Aperture at /b/ /p/ word starts, by speaker")
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="lower right")
    fig.tight_layout()
    fig.savefig(args.out / "fig3_speakers.png")

    # 4. One sentence.
    if shown is None:
        raise SystemExit(f"example clip {args.example} not found")
    m, said = shown
    ms = np.arange(len(m)) * 1000 / FPS
    fig, ax = plt.subplots(figsize=(14, 4.2))
    for i, (start, end, w) in enumerate(said):
        ax.axvspan(start * 40, end * 40, color="#eee" if i % 2 else "#ddd", lw=0)
        ax.text((start + end) * 20, 1.01, w, ha="center", transform=ax.get_xaxis_transform())
    for j, name in enumerate(MEASURES[:2]):
        ax.plot(ms, m[:, j], "o-", ms=3.5, c=MEASURE_COLOURS[name], label=name)
    ax.axhline(0, c="#bbb", lw=0.8)
    ax.set(
        xlabel="ms from clip start; dots are video frames", ylabel="difference from speaker mean"
    )
    ax.set_title(f"One sentence, frame by frame ({args.example})\n", fontsize=12)
    ax.legend(frameon=False, fontsize=10, loc="center right")
    fig.tight_layout()
    fig.savefig(args.out / "fig4_example.png")

    # 5. Is there enough data?
    counts = np.array(sorted(pairs.values(), reverse=True))
    enough = sum(
        n >= MIN_PAIR_TOKENS and len(pair_speakers[k]) == len(data) for k, n in pairs.items()
    )
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 4.6))
    ax.hist(lengths, bins=np.arange(0, 10.5, 0.5), color="#777")
    for x, ls in ((2, "--"), (3, ":")):
        ax.axvline(x, c="#d62728", ls=ls)
    ax.set(xlabel="frames per phoneme (word length / phonemes in word)", ylabel="phonemes")
    ax.set_title(f"Median {np.median(lengths):.1f} frames per phoneme; "
                 f"{np.mean(lengths < 2):.0%} under 2", fontsize=12)  # fmt: skip
    bx.bar(range(len(counts)), counts, width=1.0, color="#777")
    bx.axhline(MIN_PAIR_TOKENS, c="#d62728", ls="--")
    bx.set_yscale("log")
    bx.set(xlabel="phoneme pairs, most common first", ylabel="examples")
    bx.set_title(f"{enough} of {len(counts)} pairs have {MIN_PAIR_TOKENS}+ examples "
                 f"from all {len(data)} speakers", fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(args.out / "fig5_data_sufficiency.png")

    numbers["data"] = {
        "clips": sum(len(v) for v in data.values()),
        "speakers": len(data),
        "fps": FPS,
        "phonemes": len(lengths),
        "frames_per_phoneme_median": round(float(np.median(lengths)), 2),
        "frames_per_phoneme_p10_p90": np.percentile(lengths, [10, 90]).round(2).tolist(),
        "share_under_2_frames": round(float(np.mean(lengths < 2)), 3),
        "share_under_3_frames": round(float(np.mean(lengths < 3)), 3),
        "phoneme_pairs": len(counts),
        f"pairs_with_{MIN_PAIR_TOKENS}_examples_from_all_speakers": int(enough),
    }
    text = json.dumps(numbers, indent=1, ensure_ascii=False)
    (args.out / "transitions.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
