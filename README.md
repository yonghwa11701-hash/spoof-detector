# spoof-detector

Scores every order in a simulated trading day by how likely it is to be a spoof (layering and spoofing as in EU Delegated Regulation 2016/522, Annex II). Built for the Simudyne Pulse spoofing-detection hackathon.

## Approach

1. **Order features** (`src/detector/features.py`, one day at a time, all relative so they carry over to unseen instruments): distance from the touch in ticks, size against the book and the day's typical order, lifetime, how it ended (cancel, fill, still resting), re-pricing, trades on each side during its life, time from the last opposite-side trade to its cancel, same-side place and cancel bursts, book imbalance before and after it arrived, plus within-day ranks of the key ones.
2. **Stage 1:** LightGBM on those features.
3. **Stage 2 (episodes):** spoofs come in groups placed and pulled together. Each order gets its neighbours' stage-1 scores (same side, placed within 100 ms / 1 s, ended within 50 / 200 ms; opposite side within 1 s), and a second LightGBM is trained on everything. Training uses out-of-fold stage-1 scores, so stage 2 never sees a score from a model trained on the same day.
4. **Validation:** 5-fold cross-validation grouped by day, and leave-one-instrument-out (the test sets contain an instrument-day not in training). Metric: average precision per day, averaged over days.

## Reproduce

```bash
uv sync
uv run predict --input <split folder with files.parquet and features/> --output predictions.parquet
```

Offline and CPU only. Uses the two models in `src/detector/` (`model.txt`, `model2.txt`).

Retrain on Modal (needs a Modal Secret `pulse` with `PULSE_API_KEY`):

```bash
uv run --with modal modal run scripts/modal_run.py                  # CV report + public predictions
uv run --with modal modal run scripts/modal_run.py --submit-public  # also upload to the public leaderboard
```

`--final-private` makes the single, final private submission; it first checks that all private files and every placed order are scored.

## Tests

```bash
uv run --with pytest --with pandas pytest -q tests
```
