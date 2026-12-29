# Validation (issue #9)

Does the representation measure articulation, rather than head pose or who is speaking?

The figures here come from **GRID**, a public corpus, so anyone can reproduce them. The same
analysis on the KMSAV pilot is summarised in numbers only, because KMSAV can't be shared.

## Results

| Check | GRID (10 speakers) | KMSAV pilot (28 speakers) |
| --- | --- | --- |
| Components for 95% / 99% of variance | 5 / 9 | 6 / 12 |
| Explained on unseen speakers, 12 components | 99.5% | 98.8% |
| Speaker identified, aligned lips | 99% | 71% |
| Speaker identified, speaker mean removed | **19%** (chance 10%) | **12%** (chance 3.6%) |
| Speech movement ÷ pause jitter | 9–12× | 6–9× |
| Vowels identified, unseen speakers | **84%** (chance 33%) | needs phoneme timings |
| Lips closed on /b/, /p/ and M | **92%** and **87%** | needs phoneme timings |

### Tracking

![Lip contours and rigid points on four frames](img/validation/fig0_overlay.png)

Outer lip orange, inner lip cyan, rigid points green. Bottom row: 3× zoom on the mouth.

### Shape space

![Cumulative explained variance](img/validation/fig1_cumulative_variance.png)
![PCA modes](img/validation/fig2_pca_modes.png)

The component names are my reading of the figure. After PC1 the order and meaning differ from
KMSAV (where PC3 is spread versus rounded), so fit the space on the data you'll use it for.

### Speaker leak

![Speaker leak](img/validation/fig3_speaker_leak.png)

Logistic regression predicts the speaker from one frame. Each speaker's clips are split in
half at random; the normaliser and the classifier only see the training half. Bars are the
mean and SD of five splits. Some identity remains after normalisation in both datasets.
([normalisation.md](normalisation.md) quotes 9.6% for KMSAV from a single split; the
five-split mean here, 12%, is the better estimate.)

### Noise floor

![Noise floor](img/validation/fig4_noise_floor.png)

Median SD within pauses (at least 6 frames, audio 30 dB below the clip's loud parts),
against the SD during speech. People still move in pauses, so this is an upper bound on
tracking noise. Smoothing doesn't always lower it: near the edge of a pause, the filter
mixes in movement from the speech beside it.

### Articulation

![Vowels and closures](img/validation/fig5_articulation.png)

GRID sentences ("bin blue at F 2 now") put a letter in a fixed slot, so letters compare
directly.

- **Vowels:** R /ɑː/, E /iː/ and U /uː/, four measures averaged over 50–90% of the word, 120 of
  each. /iː/ is widest and /uː/ has the smallest opening. A linear classifier fitted on nine
  speakers identifies 84% of the tenth's vowels.
- **Closures:** the smallest aperture within 3 frames of the word boundary, "closed" meaning
  below 0.02 inter-ocular distances. Words starting with /b/ or /p/: 92% closed, against 18%
  for other words. M: 87%, against 26% for N.

## Limits

- GRID is **English**, read aloud, frontal and filmed in a studio. It shows that the measures
  work, not how well they do on Korean or on harder video.
- Timings are for words, not phonemes, so the windows are approximate. That probably accounts
  for some of the misses, and for some closures in the comparison words (a neighbouring
  /b/, /p/ or /m/ can fall inside the window).
- The vowel classifier removes each speaker's average over the three vowels, which uses the
  test speaker's vowel labels to weight the three equally.
- 0.02 was chosen from KMSAV in #8, not tuned on GRID.

Time series through transitions, and whether there is enough data to study them, are in
[transitions.md](transitions.md).

## Reproduce

```bash
pip install -e ".[viz]"      # also needs ffmpeg
python scripts/fetch_grid.py # 600 clips, about 0.3 GB, into data/grid/
python scripts/validation_pack.py data/grid/clips.csv -o data/validation_grid --unseen 3
python scripts/articulation_check.py data/grid/clips.csv -o data/validation_grid
python scripts/transition_series.py data/grid/clips.csv -o docs/img/transitions
```

One clip (`s15/bgam1s`) has no detected face, so the figures use 599. The overlay is four frames
of `s4/bgbu1p`, from `lipshape overlay` with and without `--zoom`.

`validation_pack.py` runs on any CSV with `landmarks`, `speaker` and `audio` columns.
`aperture_review.py` makes a video of the mouth, aperture trace and sound, for checking by ear.

In the GRID release, speaker numbers differ between the video and timing archives (videos
`s5` are timings `s6`). `fetch_grid.py` matches them by sentence instead; I checked each match
against the audio.

## Attribution

Images and results are derived from the Grid Audio-Visual Speech Corpus by M. Cooke, J. Barker,
S. Cunningham and X. Shao, [doi:10.5281/zenodo.3625687](https://doi.org/10.5281/zenodo.3625687),
licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Landmarks were drawn on the
frames, which were also cropped and enlarged.
