"""Do the measures follow articulation? A check on GRID, using its word timings.

    python scripts/articulation_check.py data/grid/clips.csv -o data/validation_grid

GRID sentences put a spoken letter in a fixed slot, so letters can be compared directly:

- vowels: R /ɑː/, E /iː/, U /(j)uː/, averaged over 50-90% of the word;
- closures: M /ɛm/ against N /ɛn/, minimum aperture around the end of the word, and words
  starting with /b/ or /p/ against other words, minimum aperture around the start.

Timings are word-level, not phoneme-level, hence the windows. See docs/validation.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import confusion_matrix
from validation_pack import load

from lipshape.measures import MEASURES, raw_measures

VOWELS = {"r": "/ɑː/ (R)", "e": "/iː/ (E)", "u": "/uː/ (U)"}
COLOURS = {"r": "#d62728", "e": "#2a6fdb", "u": "#2a9d5c"}
BILABIAL = {"bin", "blue", "by", "place", "please"}
OTHER = {"lay", "set", "green", "red", "at", "in", "again", "now", "soon"}
CLOSED = 0.02  # inter-ocular units
WINDOW = (-3, 3)  # frames around the word boundary


def words(path: str) -> list[tuple[float, float, str]]:
    """(start, end, word) in frames. GRID's units are 1/1000 of a 25 fps frame."""
    rows = [line.split() for line in Path(path).read_text().splitlines() if line.strip()]
    return [(int(a) / 1000, int(b) / 1000, w) for a, b, w in rows if w not in ("sil", "sp")]


def min_near(aperture: np.ndarray, good: np.ndarray, frame: float) -> float:
    a = max(0, round(frame) + WINDOW[0])
    b = round(frame) + WINDOW[1] + 1
    x = aperture[a:b][good[a:b]]
    return float(x.min()) if len(x) >= 5 else np.nan


def collect(data, aligns: dict[str, str]):
    vowels, closures = [], defaultdict(list)
    for speaker, clips in data.items():
        for c in clips:
            m, good = raw_measures(c["aligned"]), c["good"]
            said = words(aligns[c["audio"]])
            if len(said) != 6:
                continue
            start, end, letter = said[3]
            if letter in VOWELS:
                a, b = (round(start + f * (end - start)) for f in (0.5, 0.9))
                x = m[a : b + 1][good[a : b + 1]]
                if len(x):
                    vowels.append((speaker, letter, x.mean(0)))
            if letter in "mn":
                closures[letter].append((speaker, min_near(m[:, 0], good, end)))
            for start, _, w in said:
                kind = "bp" if w in BILABIAL else "other" if w in OTHER else None
                if kind:
                    closures[kind].append((speaker, min_near(m[:, 0], good, start)))
    return vowels, closures


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("clips", type=Path, help="clips.csv from fetch_grid.py")
    p.add_argument("-o", "--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 150, "savefig.bbox": "tight"})  # fmt: skip

    with open(args.clips) as f:
        aligns = {r["audio"]: r["align"] for r in csv.DictReader(f)}
    vowels, closures = collect(load(args.clips, min_clips=5), aligns)

    # Vowels: remove each speaker's mean over the three vowels, then classify each speaker's
    # tokens with a model fitted on the other speakers.
    spk = np.array([v[0] for v in vowels])
    y = np.array([v[1] for v in vowels])
    x = np.array([v[2] for v in vowels])
    for s in set(spk):
        x[spk == s] -= np.mean([x[(spk == s) & (y == v)].mean(0) for v in VOWELS], axis=0)
    pred = np.empty_like(y)
    for s in set(spk):
        model = LinearDiscriminantAnalysis().fit(x[spk != s], y[spk != s])
        pred[spk == s] = model.predict(x[spk == s])

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 5))
    for v, label in VOWELS.items():
        k = y == v
        ax.scatter(x[k, 1], x[k, 0], s=14, alpha=0.45, c=COLOURS[v], lw=0)
        ax.scatter(*np.median(x[k][:, [1, 0]], axis=0), s=170, c=COLOURS[v], ec="k", label=label)
    ax.set(xlabel="mouth width (difference from speaker's mean)",
           ylabel="lip aperture (difference from speaker's mean)")  # fmt: skip
    ax.set_title(f"Vowels: {np.mean(pred == y):.0%} identified on unseen speakers (chance 33%)",
                 fontsize=13)  # fmt: skip
    ax.legend(frameon=False)

    groups = {"bp": "/b/ /p/\nword onset", "other": "other\nword onset",
              "m": "M /ɛm/\nword end", "n": "N /ɛn/\nword end"}  # fmt: skip
    result = {}
    rng = np.random.default_rng(0)
    for i, (g, label) in enumerate(groups.items()):
        ap = np.array([a for _, a in closures[g]])
        ap = ap[~np.isnan(ap)]
        colour = "#2a6fdb" if g in ("bp", "m") else "#999999"
        bx.scatter(i + rng.uniform(-0.28, 0.28, len(ap)), ap, s=8, alpha=0.3, c=colour, lw=0)
        bx.plot([i - 0.33, i + 0.33], [np.median(ap)] * 2, c="k", lw=2.5)
        bx.text(i, 1.0, f"{np.mean(ap < CLOSED):.0%} closed", ha="center",
                transform=bx.get_xaxis_transform(), fontsize=12)  # fmt: skip
        result[label.replace("\n", ", ")] = {
            "tokens": len(ap),
            "median_min_aperture": round(float(np.median(ap)), 4),
            "closed": round(float(np.mean(ap < CLOSED)), 3),
        }
    bx.axhline(CLOSED, c="#d62728", ls="--", lw=1)
    bx.set_xticks(range(4), groups.values())
    bx.set(ylabel="minimum lip aperture near boundary")
    bx.set_title(f"Closures: aperture on bilabials (closed = below {CLOSED})\n", fontsize=13)
    fig.tight_layout()
    fig.savefig(args.out / "fig5_articulation.png")

    numbers = {
        "vowel_tokens": {VOWELS[v]: int((y == v).sum()) for v in VOWELS},
        "vowel_accuracy_unseen_speakers": round(float(np.mean(pred == y)), 3),
        "vowel_confusion_rows_true": confusion_matrix(y, pred, labels=list(VOWELS)).tolist(),
        "vowel_medians": {
            VOWELS[v]: dict(zip(MEASURES, np.median(x[y == v], 0).round(4).tolist(), strict=True))
            for v in VOWELS
        },
        "closures": result,
    }
    text = json.dumps(numbers, indent=1, ensure_ascii=False)
    (args.out / "articulation.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
