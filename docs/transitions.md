# Phoneme transitions over time

Is there enough data to analyse phoneme transitions with time-series graphs? These figures
use GRID (10 speakers, 599 clips with a face, 25 fps), like [validation.md](validation.md).
Numbers are in [transitions.json](img/transitions/transitions.json).

## Answer

**Yes for averaged transitions between common phoneme pairs; no for single examples or rare
pairs; and only between words until we have phoneme timings.**

- A pair's average curve is reproducible from about **20 examples**: two independent sets of
  20 give curves that correlate at 0.9 or more, in every pair tested (figure 7).
- **38 of the 100** phoneme pairs that occur across word boundaries have at least 20 examples
  from 8 or more speakers. All 100 would with the full GRID corpus (about 55 times as many
  clips).
- One example on its own isn't enough: a phoneme lasts a median of 2.3 frames (figure 5).
- GRID only times words, so the pairs here are the last sound of one word followed by the first
  sound of the next, with no pause between. Transitions inside words (e.g. /b/→/ɪ/ in "bin")
  need phoneme timings from a forced aligner (e.g. Montreal Forced Aligner).

## Phoneme-pair transitions

![Aperture and width through eight phoneme pairs](img/transitions/fig6_phoneme_pairs.png)

Each row holds the first sound fixed and changes the second. Curves are lined up on the
boundary between the two sounds, timed from the audio. Each example is interpolated between
frames onto a 20 ms grid around its exact boundary, so the average is finer than the 40 ms
frame spacing.

- **From /n/.** Before /b/ the lips close, with aperture at its lowest at the boundary. Before
  /w/ the mouth narrows (width −0.04 about 60 ms after the boundary) and partly closes. Before
  /g/ there's a smaller dip after the boundary. Before /s/ nothing changes.
- **From /uː/.** All four start from the same rounded, narrow mouth, then diverge after the
  boundary. /ɪ/ and /æ/ open at once, and /æ/ widens most. /b/ stays closed for about 80 ms,
  then opens. /w/ stays narrow and opens slowly.
- Before the boundary, the /n/ curves differ, because the words before them differ ("bin" or
  "in"). Only the pair itself is controlled, not the sounds further away.

## How much data a pair needs

![Split-half reliability against examples, and examples per pair](img/transitions/fig7_how_much_data.png)

**Left.** For each pair with 80 or more examples, two disjoint random sets of n examples are
averaged, and the correlation between the two average curves (aperture and width together)
is measured: 300 draws for each n, showing the median and interquartile range. Pairs with a
large movement need 3 to 5 examples; /n/→/s/, which barely moves, needs 20. The red line is
0.9.

**Right.** Examples for each of the 100 pairs that occur across word boundaries. Blue pairs
have examples from 8 or more of the 10 speakers. The green line scales the counts to the full
corpus.

The 0.9 correlation test checks that a curve's shape is reproducible. Telling apart two
pairs with similar curves would need more examples, and the number depends on how similar
they are.

## Lip movement at word boundaries

These figures are lined up on word boundaries and grouped by one sound, not by pair, so each
averages over many different neighbouring sounds.

![Aperture around word starts](img/transitions/fig1_onsets.png)

At a /b/ or /p/ the lips close: aperture falls from about +0.02 to −0.042 at the audio onset
and reopens within about 120 ms (3 frames). Words starting with w, r or u dip slightly; other
words don't. Jaw follows aperture, moving less than half as far. Width and protrusion barely
move.

![M against N, and vowels over the word](img/transitions/fig2_closure_vowels.png)

- **M against N.** The two letters differ only in their last sound. M closes the lips
  (minimum −0.045); N, closed with the tongue, stays open (minimum +0.016).
- **Vowels.** Each example is stretched to the same length for display only; each still has
  about 5 to 10 real frames. U closes and narrows towards its end (rounding); E is widest
  throughout; R is open and narrow.

![Aperture at /b/ /p/ word starts, by speaker](img/transitions/fig3_speakers.png)

All 10 speakers close at the same time, but the depth varies by about three times (−0.02 for
s11 to −0.06 for s12). This is the spread that [normalisation.md](normalisation.md) discusses.

## One sentence

![One sentence frame by frame](img/transitions/fig4_example.png)

The raw data behind the averages: each dot is one frame, so a phoneme gets 1 to 4 dots. The
mouth opening before "bin" is in silence before speech starts, probably a breath.

## All phoneme pairs, estimated

![Frames per phoneme and examples per phoneme pair](img/transitions/fig5_data_sufficiency.png)

Counting pairs inside words too, 61 of 145 pairs have 30 or more examples from all 10
speakers. Without phoneme timings, phoneme lengths are estimates: each word's length is split
evenly over its dictionary pronunciation (`LEXICON` in the script).

| | |
| --- | --- |
| Frames per phoneme, median (10th–90th percentile) | 2.3 (1.5–3.75) |
| Phonemes shorter than 2 / 3 frames | 30% / 75% |

## Measures

Measures are differences from each speaker's mean, in inter-ocular distances, using frames
that pass the quality checks only. Bands are 95% confidence intervals of the mean.

## Reproducing

```bash
python scripts/fetch_grid.py
python scripts/transition_series.py data/grid/clips.csv -o docs/img/transitions
```
