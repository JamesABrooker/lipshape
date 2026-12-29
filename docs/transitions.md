# Phoneme transitions over time

How do the lip measures move through a transition between sounds, and is there enough data to
study transitions? These figures use GRID (10 speakers, 599 clips with a face, 25 fps),
like [validation.md](validation.md).

GRID provides word timings from the audio, but no phoneme timings. So the figures line up on
word boundaries, where a word's first phoneme starts or its last phoneme ends. Measures are
differences from each speaker's mean, in inter-ocular distances, using good frames only. Bands
are 95% confidence intervals of the mean. Numbers are in
[transitions.json](img/transitions/transitions.json).

## Word onsets

![Aperture around word starts](img/transitions/fig1_onsets.png)

At a /b/ or /p/ the lips close: aperture falls from about +0.02 to −0.042 at the audio onset
and reopens within about 120 ms (3 frames). Words starting with w, r or u dip slightly; other
words don't. Jaw follows aperture, moving less than half as far. Width and protrusion barely
move.

## Closures and vowels

![M against N, and vowels over the word](img/transitions/fig2_closure_vowels.png)

- **M against N.** The two letters differ only in their last sound. M closes the lips
  (minimum −0.045); N, closed with the tongue, stays open (minimum +0.016).
- **Vowels.** Each example is stretched to the same length for display only; each still has
  about 5 to 10 real frames. U closes and narrows towards its end (rounding); E is widest
  throughout; R is open and narrow.

## Each speaker

![Aperture at /b/ /p/ word starts, by speaker](img/transitions/fig3_speakers.png)

All 10 speakers close at the same time, but the depth varies by about three times (−0.02 for
s11 to −0.06 for s12). This is the spread that [normalisation.md](normalisation.md) discusses.

## One sentence

![One sentence frame by frame](img/transitions/fig4_example.png)

The raw data behind the averages: each dot is one frame, so a phoneme gets 1 to 4 dots. The
mouth opening before "bin" is in silence before speech starts, probably a breath.

## Is there enough data?

![Frames per phoneme and examples per phoneme pair](img/transitions/fig5_data_sufficiency.png)

| | |
| --- | --- |
| Frames per phoneme, median (10th–90th percentile) | 2.3 (1.5–3.75) |
| Phonemes shorter than 2 / 3 frames | 30% / 75% |
| Phoneme pairs with 30+ examples from all 10 speakers | 61 of 145 |

Phoneme lengths here are estimates: each word's length is split evenly over its dictionary
pronunciation (`LEXICON` in the script).

- **Enough for averages.** Each average combines hundreds of examples, and each example's
  boundary falls at a different point between frames, so the average curves are well
  resolved. Grouping phonemes by mouth shape (closed, rounded, spread, open) gives every
  common kind of transition dozens to hundreds of examples.
- **Not enough for single examples.** With 1 to 3 frames per phoneme, one example can't show
  the shape or timing of its own transition. Interpolating extra frames wouldn't add
  information.
- **Not enough for rare pairs.** 84 of 145 phoneme pairs have fewer than 30 examples.

To go further: get phoneme timings with a forced aligner (e.g. Montreal Forced Aligner,
which also supports Korean), and use more GRID clips (about 34,000 exist). KMSAV needs
transcripts and alignment before any of this applies to it.

## Reproducing

```bash
python scripts/fetch_grid.py
python scripts/transition_series.py data/grid/clips.csv -o docs/img/transitions
```
