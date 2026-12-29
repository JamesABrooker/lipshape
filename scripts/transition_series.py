"""Time series of the lip measures through phoneme transitions, on GRID's word timings.

    python scripts/transition_series.py data/grid/clips.csv -o docs/img/transitions

Writes seven figures and transitions.json:

1. aperture around word onsets by first sound, and all four measures at /b/ /p/ onsets;
2. aperture at the end of M against N, and aperture and width through the vowels R, E, U;
3. the /b/ /p/ onset curve for each speaker;
4. one sentence frame by frame, with its word timings;
5. frames per phoneme and examples per phoneme pair (all pairs, estimated);
6. real phoneme-pair transitions: pairs across a word boundary with no pause, lined up on the
   boundary from the audio at sub-frame precision (PAIR_PANELS);
7. how many examples a pair needs for a reproducible curve (split-half correlation of its mean
   curve), and how many pairs have that many.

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

# Phoneme pairs across a word boundary with no pause: both sounds are known from LEXICON and
# the boundary is timed from the audio. Each panel holds the first sound fixed.
PAIR_PANELS = {
    "N": {("N", "B"): "/n/→/b/", ("N", "G"): "/n/→/g/", ("N", "W"): "/n/→/w/",
          ("N", "S"): "/n/→/s/"},
    "UW": {("UW", "B"): "/uː/→/b/", ("UW", "W"): "/uː/→/w/", ("UW", "IH"): "/uː/→/ɪ/",
           ("UW", "AE"): "/uː/→/æ/"},
}  # fmt: skip
PAIR_COLOURS = ("#2a6fdb", "#e07b00", "#2a9d5c", "#999999")
OFFSETS = np.arange(-6, 6.01, 0.5)  # frames from the exact boundary, so 20 ms steps
RELIABLE = 0.9  # split-half correlation of a pair's mean curve
GRID_SCALE = 33_000 / 600  # full GRID has about 33,000 usable clips
IPA = {"AA": "ɑː", "AE": "æ", "AH": "ə", "AO": "ɔː", "AW": "aʊ", "AY": "aɪ", "CH": "tʃ",
       "DH": "ð", "EH": "ɛ", "EY": "eɪ", "IH": "ɪ", "IY": "iː", "JH": "dʒ", "OW": "oʊ",
       "TH": "θ", "UW": "uː", "Y": "j"}  # fmt: skip


def ipa(pair: tuple[str, str]) -> str:
    return "→".join(f"/{IPA.get(p, p.lower())}/" for p in pair)


def boundaries(path: str) -> list[tuple[float, str, str]]:
    """(frame, last sound, first sound) where one word runs into the next with no pause."""
    rows = [line.split() for line in Path(path).read_text().splitlines() if line.strip()]
    out = []
    for (_, end, w1), (start, _, w2) in pairwise(rows):
        if {w1, w2} & {"sil", "sp"} or end != start:
            continue
        out.append((int(end) / 1000, LEXICON[w1].split()[-1], LEXICON[w2].split()[0]))
    return out


def at_offsets(m: np.ndarray, frame: float) -> np.ndarray:
    """m (T, K) linearly interpolated at frame + OFFSETS; NaN where a neighbour is missing."""
    x = frame + OFFSETS
    f = np.floor(x).astype(int)
    out = np.full((len(x), m.shape[1]), np.nan)
    ok = (f >= 0) & (f + 1 < len(m))
    w = (x - f)[ok, None]
    out[ok] = (1 - w) * m[f[ok]] + w * m[f[ok] + 1]
    return out


def collect_pairs(data, aligns: dict[str, str]):
    """Measure curves (n, len(OFFSETS), 4) and speakers for each cross-word phoneme pair."""
    curves, speakers = defaultdict(list), defaultdict(set)
    for spk, clips in data.items():
        mu = np.nanmean(np.concatenate([raw_measures(c["aligned"])[c["good"]] for c in clips]), 0)
        for c in clips:
            m = raw_measures(c["aligned"]) - mu
            m[~c["good"]] = np.nan
            for frame, a, b in boundaries(aligns[c["audio"]]):
                x = at_offsets(m, frame)
                if np.mean(np.isnan(x[:, 0])) < 0.25:
                    curves[a, b].append(x)
                    speakers[a, b].add(spk)
    return {k: np.array(v) for k, v in curves.items()}, speakers


def split_half(curves: np.ndarray, ns: list[int], reps: int = 300, seed: int = 0) -> np.ndarray:
    """Correlation between the mean curves of two disjoint random sets of n examples.

    Aperture and width are joined into one curve. Returns (len(ns), 3): quartiles over reps.
    """
    rng = np.random.default_rng(seed)
    x = curves[:, :, :2].transpose(0, 2, 1).reshape(len(curves), -1)
    out = np.full((len(ns), 3), np.nan)
    for i, n in enumerate(ns):
        if 2 * n > len(x):
            continue
        r = []
        for _ in range(reps):
            idx = rng.permutation(len(x))
            a, b = np.nanmean(x[idx[:n]], 0), np.nanmean(x[idx[n : 2 * n]], 0)
            ok = ~(np.isnan(a) | np.isnan(b))
            r.append(np.corrcoef(a[ok], b[ok])[0, 1])
        out[i] = np.percentile(r, [25, 50, 75])
    return out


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
    ax.plot(t, mean, "o-", c=colour, label=label, **{"ms": 3.5, **kw})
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

    # 6. Real phoneme pairs, across word boundaries.
    curves, pair_spk = collect_pairs(data, aligns)
    tp = OFFSETS * 1000 / FPS
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    numbers["phoneme_pairs_across_words"] = {}
    for row, (first, panel) in zip(axes, PAIR_PANELS.items(), strict=True):
        for ax, (j, name) in zip(row, enumerate(MEASURES[:2]), strict=True):
            for (pair, label), colour in zip(panel.items(), PAIR_COLOURS, strict=True):
                x = curves[pair]
                plot_band(ax, tp, list(x[:, :, j]), colour, f"{label}, n={len(x)}", ms=0)
            boundary_axes(ax, "ms from the boundary between the two sounds (audio)")
            ax.set_title(f"From /{'n' if first == 'N' else 'uː'}/: {name}")
            ax.legend(frameon=False, fontsize=10)
    for ax in axes[0]:
        ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(args.out / "fig6_phoneme_pairs.png")

    # 7. How many examples does a pair need, and how many pairs have that many?
    big = sorted((k for k, v in curves.items() if len(v) >= 80), key=lambda k: -len(curves[k]))
    ns = [3, 5, 8, 10, 15, 20, 30, 40, 60, 80, 100]
    needed = {}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 4.8))
    for i, pair in enumerate(big):
        q = split_half(curves[pair], ns)
        ok = ~np.isnan(q[:, 1])
        label = ipa(pair)
        ax.plot(np.array(ns)[ok], q[ok, 1], "o-", c=plt.get_cmap("tab10")(i), label=label)
        ax.fill_between(np.array(ns)[ok], q[ok, 0], q[ok, 2], color=plt.get_cmap("tab10")(i),
                        alpha=0.12, lw=0)  # fmt: skip
        reached = [n for n, r in zip(ns, q[:, 1], strict=True) if r >= RELIABLE]
        needed[label] = reached[0] if reached else None
    ax.axhline(RELIABLE, c="#d62728", ls="--")
    ax.set_xscale("log")
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.set(xlabel="examples averaged", ylabel="correlation between two independent averages",
           ylim=(0, 1))  # fmt: skip
    ax.set_title("How many examples make a reproducible curve?", fontsize=12)
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="lower right")
    n_star = int(max(v for v in needed.values() if v is not None))
    count = np.array(sorted((len(v) for v in curves.values()), reverse=True))
    many = np.array([len(pair_spk[k]) >= 8 for k in sorted(curves, key=lambda k: -len(curves[k]))])
    bx.bar(np.flatnonzero(many), count[many], width=1.0, color="#2a6fdb", label="8+ speakers")
    bx.bar(np.flatnonzero(~many), count[~many], width=1.0, color="#bbb", label="fewer speakers")
    bx.plot(range(len(count)), count * GRID_SCALE, c="#2a9d5c", lw=1.5,
            label="projected for full GRID")  # fmt: skip
    bx.axhline(n_star, c="#d62728", ls="--", label=f"{n_star} examples needed")
    bx.set_yscale("log")
    bx.set(xlabel="phoneme pairs across word boundaries, most common first", ylabel="examples")
    have = int(np.sum((count >= n_star) & many))
    bx.set_title(f"{have} of {len(count)} pairs have enough now; "
                 f"{int(np.sum(count * GRID_SCALE >= n_star))} would with full GRID",
                 fontsize=12)  # fmt: skip
    bx.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out / "fig7_how_much_data.png")

    numbers["phoneme_pairs_across_words"] = {
        "boundaries_without_pause": int(sum(len(v) for v in curves.values())),
        "pair_types": len(curves),
        "examples_per_pair": {
            label: {"examples": len(curves[p]), "speakers": len(pair_spk[p])}
            for panel in PAIR_PANELS.values()
            for p, label in panel.items()
        },
        "reliability_threshold": RELIABLE,
        "examples_needed_per_pair": needed,
        "examples_needed": n_star,
        "pairs_with_enough_examples_and_8_speakers": have,
        "pairs_with_enough_examples_full_grid_projection": int(
            np.sum(count * GRID_SCALE >= n_star)
        ),
    }
    text = json.dumps(numbers, indent=1, ensure_ascii=False)
    (args.out / "transitions.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
