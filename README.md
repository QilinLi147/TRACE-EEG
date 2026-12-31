# TRACE

**Testing the Recurrence of Attributions in Cross-cohort EEG**

TRACE distinguishes major depressive disorder from healthy controls using resting EEG. It estimates which contributions will retain their sign in later epochs from the same person.

## Quick start

Use Python 3.11 or 3.12 in a fresh virtual environment. Run the commands from the repository root.

```bash
python -m pip install -r requirements.txt
python example.py
python test_preprocess.py
```

The synthetic fixture in `example.csv` defines eight labelled source signals and three unlabelled queries by seed and beta amplitude. The example generates the waveforms, runs the training command and checks score reconstruction, probability bounds, term selection and agreement between single and batched predictions. Pass a new directory to `python example.py demo` to keep the generated files. The preprocessing test generates miniature MAT and EDF cohorts locally.

## Reproduce the aggregate results

```bash
python decompose.py cells/selection selection_counts.csv
python -m pip install -r requirements-figures.txt
python figures.py figures
```

Choose a new file and a new directory for these outputs. The first command reconstructs all 15 combinations of transfer and attribution in Table S14. The second script draws Figures 3, 4, 6, 7 and S1–S4 as PDFs and editable SVGs. The two schematics and the individual case figure are outside the aggregate plots. [Table guide](cells/README.md) lists the inputs, units and denominators. The study tables cover the 23 comparators reported in the paper. These commands work without access to the original EEG.

## Train and predict

Prepare two NumPy archives with distinct participants.

- `source.npz` contains `epochs` and a vector `y` with one label per person (0 for control, 1 for major depressive disorder). Include at least two people per class.
- `target.npz` contains `epochs` only.

Both `epochs` arrays have shape `(participants, 2, 12, 7680)` in µV. Each pair contains two 60 s eyes-closed epochs starting at 15 s and 90 s. When preparing inputs independently, filter each epoch with a 50 Hz notch (Q = 22) and a sixth-order 0.8–40 Hz Butterworth bandpass, both zero-phase, then resample to 128 Hz. Use channel order `Fp1 Fp2 F3 F4 F7 F8 C3 C4 P3 P4 O1 O2`.

```bash
python train.py source.npz target.npz predictions.npz
```

## Output

Rows follow target order. A non-negative `score` gives `decision` 1. The 69 signed `contributions` sum to the score minus the `intercept`. Positive values favour depression and negative values favour control. Columns follow `groups`, where F denotes the first six channels and X the remaining six.

`recurrence` estimates the probability that a contribution retains its sign. `joint` estimates the probability that it also supports the true class. The `selected` mask picks up to three terms by joint probability, keeping both signs when available.

## Prepare recordings

Unpack the original files locally. For a source cohort, supply a CSV with header `path,y`, with 0 for control and 1 for major depressive disorder. For a target cohort, use only `path`. Paths are absolute or relative to the CSV. Use one eyes-closed recording per participant and keep the two cohorts disjoint. The following example trains on MODMA and evaluates M20 and M22 separately.

```bash
python preprocess.py modma modma_train.csv source.npz --source
python preprocess.py m20 mumtaz_test.csv m20.npz
python preprocess.py m22 mumtaz_test.csv m22.npz
python train.py source.npz m20.npz pred_m20.npz
python train.py source.npz m22.npz pred_m22.npz
```

- **MODMA** uses 250 Hz resting MAT files (129 rows including the constant reference). Order records by numerical participant ID. The 12 sites correspond to one-based rows 22, 9, 24, 124, 33, 122, 36, 104, 52, 92, 70 and 83.
- **Mumtaz** uses all 58 eyes-closed EDF files in nm000114 v1.0.0, sorted by relative path. Include both formats in each manifest. The script removes both members of each pair of identical 19-channel recordings, then selects the 20- or 22-signal layout excluding the annotation channel. The expected counts are 31 and 23. For reverse transfer, use `m20` with `--source` or `m20star` with `--source` to restrict M20 to recording months containing both classes. Use an unlabelled MODMA manifest for the target.
- **Gülhane** uses the 200 Hz, 23-row MAT signal matrix `y`. Order eyes-closed files by release group (hcec, then depec) and number. The inferred one-based rows are 1, 5, 9, 13, 2, 6, 10, 14, 11, 15, 12 and 16. Both MAT readers retain the released amplitude scale. The EDF reader converts digital samples to µV.

Use `--later` on the same target CSV with a separate output file only after saving early forecasts. The two later epochs start at 155 and 225 s in Mumtaz and 165 and 240 s elsewhere. The extra `index` vector gives the zero-based row in the corresponding early cohort. Two M20 recordings lack a complete later pair. The model handles clipping and bipolar differencing during feature extraction. Keep all manifests, recordings and participant-level outputs private.

## Dataset papers

[MODMA](https://doi.org/10.1038/s41597-022-01211-x) · [Mumtaz (M20 and M22)](https://doi.org/10.1016/j.bspc.2016.07.006) · [Gülhane](https://doi.org/10.3390/brainsci16020139)

## Licence

The original code and documentation are available under the [MIT licence](LICENSE). Obtain the recordings from the providers described in the papers above under their respective access terms. This repository contains aggregate tables and synthetic test inputs only.
