# TRACE

**Testing the Recurrence of Attributions in Cross-cohort EEG**

TRACE distinguishes major depressive disorder from healthy controls using resting EEG. It estimates which contributions will retain their sign in later epochs from the same person.

## Run

Use Python 3.11 or 3.12. Prepare two NumPy archives with distinct participants.

- `source.npz` contains `epochs` and a vector `y` with one label per person (0 for control, 1 for major depressive disorder). Include at least two people per class.
- `target.npz` contains `epochs` only.

Both `epochs` arrays have shape `(participants, 2, 12, 7680)` in µV. Each pair contains two 60 s eyes-closed epochs starting at 15 s and 90 s. Filter each epoch with a 50 Hz notch (Q = 22) and a sixth-order 0.8–40 Hz Butterworth bandpass, both zero-phase, then resample to 128 Hz. Use channel order `Fp1 Fp2 F3 F4 F7 F8 C3 C4 P3 P4 O1 O2`.

```bash
python -m pip install -r requirements.txt
python train.py source.npz target.npz predictions.npz
```

## Output

Rows follow target order. A non-negative `score` gives `decision` 1. The 69 signed `contributions` sum to the score minus the `intercept`. Positive values favour depression and negative values favour control. Columns follow `groups`, where F denotes the first six channels and X the remaining six.

`recurrence` estimates the probability that a contribution retains its sign. `joint` estimates the probability that it also supports the true class. The `selected` mask picks up to three terms by joint probability, keeping both signs when available.

## Dataset papers

[MODMA](https://doi.org/10.1038/s41597-022-01211-x) · [Mumtaz (M20 and M22)](https://doi.org/10.1016/j.bspc.2016.07.006) · [Gülhane](https://doi.org/10.3390/brainsci16020139)
