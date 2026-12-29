"""Validation figures: PCA variance, PCA modes, speaker leak and noise floor.

    python scripts/validation_pack.py data/grid/clips.csv -o data/validation_grid

The CSV needs the columns ``landmarks`` (.npz from `lipshape extract`), ``speaker`` and
``audio`` (.wav). Writes fig1-fig4 and numbers.json. See docs/validation.md.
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
from scipy.io import wavfile
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from lipshape import (
    LandmarkSequence,
    ShapeSpace,
    SpeakerNormaliser,
    align,
    compute_measures,
    quality_flags,
    reference_shape,
)
from lipshape.indices import LIPS_ALL, LIPS_INNER, LIPS_OUTER
from lipshape.measures import MEASURES, raw_measures
from lipshape.normalise import lip_shapes

BLUE, ORANGE, RED, GREEN = "#2a6fdb", "#e8730c", "#d62728", "#2a9d5c"
N_COORDS = 3 * len(LIPS_ALL)


def load(path: Path, min_clips: int) -> dict[str, list[dict]]:
    """Clips per speaker, aligned to a per-speaker reference, with their good frames."""
    by = defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            seq = LandmarkSequence.load(row["landmarks"])
            if seq.n_valid >= 10:
                by[row["speaker"]].append({"seq": seq, "audio": row["audio"]})
    out = {}
    for spk in sorted(by):
        clips = by[spk]
        if len(clips) < min_clips:
            continue
        for c in clips:
            c["good"] = ~quality_flags(c["seq"]).any
        ref = reference_shape([c["seq"] for c in clips], [c["good"] for c in clips])
        for c in clips:
            c["aligned"] = align(c["seq"], ref)
        out[spk] = clips
    return out


def fit_normaliser(data: dict[str, list[dict]]) -> SpeakerNormaliser:
    return SpeakerNormaliser().fit(
        {k: [c["aligned"] for c in v] for k, v in data.items()},
        {k: [c["good"] for c in v] for k, v in data.items()},
    )


def variance_figure(data, norm, out: Path, n_test: int, max_k: int = 30) -> dict:
    speakers = list(data)
    test = set(np.random.default_rng(0).choice(speakers, n_test, replace=False).tolist())
    train = [k for k in speakers if k not in test]

    def frames(keys):
        return np.concatenate(
            [norm.transform(c["aligned"], k)[c["good"]] for k in keys for c in data[k]]
        )

    x_train, x_test = frames(train), frames(sorted(test)).reshape(-1, N_COORDS)
    full = ShapeSpace(keep_all=True).fit(x_train, train)
    seen = np.cumsum(full.full_explained_variance_ratio_)
    total = ((x_test - x_test.mean(0)) ** 2).sum()
    ks = np.arange(1, max_k + 1)
    unseen = np.array(
        [
            1 - ((x_test - ShapeSpace(n_components=int(k)).fit(x_train, train)
                  .reconstruct(x_test).reshape(-1, N_COORDS)) ** 2).sum() / total
            for k in ks
        ]
    )  # fmt: skip

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ks, seen[:max_k] * 100, "o-", ms=4, c=BLUE, label=f"training speakers ({len(train)})")
    ax.plot(ks, unseen * 100, "s--", ms=4, c=ORANGE, label=f"unseen speakers ({len(test)})")
    k95, k99 = (int(np.searchsorted(seen, v) + 1) for v in (0.95, 0.99))
    for v, k, xy in ((95, k95, (k95 + 4, 86)), (99, k99, (k99 + 5, 93))):
        ax.axhline(v, c="0.75", lw=0.8, ls=":")
        ax.annotate(f"{v}%: {k} components", (k, v), xy, fontsize=11,
                    arrowprops={"arrowstyle": "->", "color": "0.4"})  # fmt: skip
    ax.set(xlabel="number of components", ylabel="variance explained (%)", xlim=(0, max_k + 0.5))
    ax.set_ylim(min(50, seen[0] * 100 - 5, unseen[0] * 100 - 5), 100.5)
    ax.set_title("Lip shape space: cumulative explained variance")
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(out / "fig1_cumulative_variance.png")
    plt.close(fig)
    return {
        "frames": len(x_train) + len(x_test),
        "speakers_train": len(train),
        "speakers_unseen": len(test),
        "components_95": k95,
        "components_99": k99,
        "unseen_explained": {int(k): round(float(unseen[k - 1]), 4) for k in (3, 5, 8, 10, 12)},
    }


def modes_figure(data, norm, out: Path, names: list[str] | None) -> list[float]:
    x = np.concatenate(
        [norm.transform(c["aligned"], k)[c["good"]] for k, v in data.items() for c in v]
    )
    space = ShapeSpace(keep_all=True).fit(x, list(data))
    base = np.mean([norm.mean_shape(k) for k in data], axis=0)
    loops = [[LIPS_ALL.index(i) for i in (*lip, lip[0])] for lip in (LIPS_OUTER, LIPS_INNER)]
    styles = ((-2, BLUE, 1.8, "−2 SD"), (0, "k", 1.2, "mean"), (2, RED, 1.8, "+2 SD"))
    fig, axs = plt.subplots(2, 4, figsize=(16, 6.5))
    for i in range(4):
        for row, (h, v) in enumerate(((0, 1), (2, 1))):
            ax = axs[row, i]
            for sd, colour, lw, label in styles:
                z = np.zeros(space.n_components_)
                z[i] = sd * np.sqrt(space.explained_variance_[i])
                shape = space.inverse_transform(z) + base
                for loop, thin in zip(loops, (1, 0.7), strict=True):
                    ax.plot(shape[loop, h], shape[loop, v], c=colour, lw=lw * thin,
                            label=label if thin == 1 else None)  # fmt: skip
            ax.invert_yaxis()
            ax.set_aspect("equal")
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
        name = f": {names[i]}" if names else ""
        axs[0, i].set_title(
            f"PC{i + 1}{name}\n{space.explained_variance_ratio_[i]:.0%} of variance", fontsize=13
        )
    axs[0, 0].set_ylabel("front view")
    axs[1, 0].set_ylabel("side view\n(camera on left)")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Main ways the lips move (PCA modes, mean ± 2 SD)", fontsize=15)
    fig.savefig(out / "fig2_pca_modes.png")
    plt.close(fig)
    return [round(float(v), 4) for v in space.explained_variance_ratio_[:6]]


def leak_accuracy(data, seed: int, per_half: int = 250) -> list[float]:
    """Speaker accuracy at each stage, for one random split of every speaker's clips."""
    rng = np.random.default_rng(seed)
    halves = ({}, {})
    for k, clips in data.items():
        order = rng.permutation(len(clips))
        h = len(clips) // 2
        halves[0][k] = [clips[i] for i in order[:h]]
        halves[1][k] = [clips[i] for i in order[h:]]
    norm = fit_normaliser(halves[0])  # training clips only
    stages = (
        lambda c, k: c["aligned"].points[:, list(LIPS_ALL)].astype(float),
        lambda c, k: lip_shapes(c["aligned"]),
        lambda c, k: norm.transform(c["aligned"], k),
    )
    accuracy = []
    for stage in stages:
        sets = []
        for half in halves:
            xs, ys = [], []
            for k, clips in half.items():
                x = np.concatenate([stage(c, k)[c["good"]].reshape(-1, N_COORDS) for c in clips])
                x = x[rng.choice(len(x), min(per_half, len(x)), replace=False)]
                xs.append(x)
                ys += [k] * len(x)
            sets.append((np.concatenate(xs), np.array(ys)))
        (x0, y0), (x1, y1) = sets
        scale = StandardScaler().fit(x0)
        model = LogisticRegression(max_iter=2000).fit(scale.transform(x0), y0)
        accuracy.append(model.score(scale.transform(x1), y1))
    return accuracy


def leak_figure(data, out: Path, repeats: int) -> dict:
    labels = ["aligned (pixels)", "+ scaled by eye distance", "+ speaker mean removed"]
    acc = 100 * np.array([leak_accuracy(data, seed) for seed in range(repeats)])
    mean, sd, chance = acc.mean(0), acc.std(0, ddof=1), 100 / len(data)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    y = [2, 1, 0]
    ax.barh(y, mean, xerr=sd, color=["#bbbbbb", "#bbbbbb", GREEN], capsize=3)
    ax.set_yticks(y, labels)
    ax.axvline(chance, c=RED, ls="--", lw=1.2)
    ax.text(chance + 1, 2.47, f"chance {chance:.1f}%", color=RED, fontsize=11)
    for yi, m, s in zip(y, mean, sd, strict=True):
        ax.text(m + s + 1.5, yi, f"{m:.0f}%", va="center", fontsize=12)
    ax.set(xlabel="speaker identified from one frame (%)", xlim=(0, mean.max() * 1.25))
    ax.set_title(
        f"Speaker leak: logistic regression, {len(data)} speakers\n"
        f"(tested on different clips; mean ± SD of {repeats} splits)",
        fontsize=13,
    )
    fig.savefig(out / "fig3_speaker_leak.png")
    plt.close(fig)
    return {
        "chance": round(chance, 1),
        "splits": repeats,
        "accuracy_mean_sd": {
            k: [round(float(m), 1), round(float(s), 1)]
            for k, m, s in zip(labels, mean, sd, strict=True)
        },
    }


def audio_level(path: str, times: np.ndarray) -> np.ndarray:
    """RMS level in dB around each time, relative to the clip's 95th percentile."""
    rate, wav = wavfile.read(path)
    wav = wav.astype(float)
    if wav.ndim > 1:
        wav = wav.mean(1)
    rms = [
        np.sqrt(np.mean(wav[max(0, int((t - 0.02) * rate)) : int((t + 0.02) * rate)] ** 2) + 1e-12)
        if (t - 0.02) * rate < len(wav) - 1
        else np.nan
        for t in times
    ]
    return 20 * np.log10(rms / np.nanpercentile(rms, 95))


def noise_figure(data, out: Path, quiet_db: float = -30, speech_db: float = -15) -> dict:
    """SD of each measure within pauses of at least 6 frames, against its SD in speech."""
    pause_raw, pause_smooth, speech, frames = [], [], [], 0
    for clips in data.values():
        for c in clips:
            seq = c["aligned"]
            db = audio_level(c["audio"], seq.timestamps_ms / 1000)
            raw, smoothed = raw_measures(seq), compute_measures(seq).values
            edges = np.diff(np.r_[0, ((db < quiet_db) & c["good"]).astype(int), 0])
            for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
                if b - a >= 6:
                    pause_raw.append(np.nanstd(raw[a + 1 : b - 1], 0))
                    pause_smooth.append(np.nanstd(smoothed[a + 1 : b - 1], 0))
                    frames += int(b - a)
            speech.append(raw[(db > speech_db) & c["good"]])
    raw_sd, smooth_sd = np.median(pause_raw, 0), np.median(pause_smooth, 0)
    speech_sd = np.nanstd(np.concatenate(speech), 0)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(MEASURES))
    ax.bar(x - 0.27, speech_sd, 0.27, label="variation during speech", color=BLUE)
    ax.bar(x, raw_sd, 0.27, label="jitter in pauses (raw)", color="#bbbbbb")
    ax.bar(x + 0.27, smooth_sd, 0.27, label="jitter in pauses (smoothed)", color="#555555")
    for i in x:
        ax.text(i - 0.27, speech_sd[i] + 0.001, f"{speech_sd[i] / smooth_sd[i]:.0f}×", ha="center")
    ax.set_xticks(x, MEASURES)
    ax.set(ylabel="SD (inter-ocular units)", ylim=(0, speech_sd.max() * 1.5))
    ax.set_title(f"Noise floor: jitter in {len(pause_raw)} pauses vs variation in speech")
    ax.text(0.01, 0.98, "number above bar =\nspeech ÷ smoothed pause jitter", va="top",
            transform=ax.transAxes, fontsize=10, color="0.35")  # fmt: skip
    ax.legend(frameon=False, fontsize=11, loc="upper right")
    fig.savefig(out / "fig4_noise_floor.png")
    plt.close(fig)
    return {
        "pauses": len(pause_raw),
        "pause_frames": frames,
        "measures": {
            m: {
                "pause_sd_raw": round(float(raw_sd[i]), 4),
                "pause_sd_smoothed": round(float(smooth_sd[i]), 4),
                "speech_sd": round(float(speech_sd[i]), 4),
                "ratio_smoothed": round(float(speech_sd[i] / smooth_sd[i]), 1),
            }
            for i, m in enumerate(MEASURES)
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("clips", type=Path, help="CSV with landmarks, speaker and audio columns")
    p.add_argument("-o", "--out", type=Path, required=True)
    p.add_argument("--min-clips", type=int, default=5, help="skip speakers with fewer clips")
    p.add_argument("--unseen", type=int, default=6, help="speakers held out of the PCA fit")
    p.add_argument("--repeats", type=int, default=5, help="random splits for the speaker check")
    p.add_argument("--mode-names", nargs=4, help="names for PC1-PC4, once you've looked at them")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", category=RuntimeWarning)  # all-NaN pauses
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 150, "savefig.bbox": "tight"})  # fmt: skip

    data = load(args.clips, args.min_clips)
    norm = fit_normaliser(data)
    numbers = {
        "speakers": len(data),
        "clips": sum(len(v) for v in data.values()),
        "variance": variance_figure(data, norm, args.out, args.unseen),
        "mode_variance": modes_figure(data, norm, args.out, args.mode_names),
        "speaker_leak": leak_figure(data, args.out, args.repeats),
        "noise_floor": noise_figure(data, args.out),
    }
    text = json.dumps(numbers, indent=1, ensure_ascii=False)
    (args.out / "numbers.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
