# spoof-detector

Scores every order in a simulated trading day by how likely it is to be a spoof (layering and spoofing as in EU Delegated Regulation 2016/522, Annex II). Built for the Simudyne Pulse spoofing-detection hackathon.

## Approach

1. **Order features** (`src/detector/features.py`, one day at a time, all relative so they carry over to unseen instruments): distance from the touch in ticks, size against the book and the day's typical order, lifetime (orders still resting at the close live to the close), how it ended, re-pricing, trades on each side during its life, time from the last opposite- and same-side trade to its cancel, same-side place and cancel bursts, book imbalance before and after, and within-day ranks of the key ones.
2. **Genuine-order link** (the EU 2016/522 definition: spoof one side to trade the other): for each order, the opposite-side orders placed up to 5 s before it (or 200 ms after) that were filled while it was alive, their size relative to it, and the time from that fill to its cancel. Decoy layers usually have no such fill.
3. **Model:** one regularised LightGBM (31 leaves, at least 400 orders per leaf).
4. **Validation:** 5-fold cross-validation grouped by day; metric = average precision per day, averaged over days.

## Results

| Version | CV per-day AP | Public | Notes |
|---|---|---|---|
| v1 baseline | 0.524 | 0.500 | order features only |
| v2 two-stage | 0.541 | 0.488 | + neighbours' scores (episodes); better in CV, worse on public: did not transfer |
| v2 stage 1 only | 0.530 | 0.508 | |
| **v3 (submitted)** | **0.556** | **0.538** | + genuine-order link, regularised |

**Final private submission:** v3, score **0.542** (`sub_a62365fcac3cabcc`, 13 Dec 2026 12:46). `predict` reproduces the submitted scores exactly (checked on 3 private files, 150,278 orders, max difference 0).

The two-stage code (`add_neighbour_features`, `score_frame`, `train` in `scripts/modal_run.py`) is kept for reference; `predict` uses the single v3 model.

## Reproduce

```bash
uv sync
uv run predict --input <split folder with files.parquet and features/> --output predictions.parquet
```

Offline and CPU only. Uses `src/detector/model.txt` (v3).

Retrain on Modal (needs a Modal Secret `pulse` with `PULSE_API_KEY`):

```bash
uv run --with modal modal run scripts/modal_run.py::single          # v3: features, CV, public predictions + upload
uv run --with modal modal run scripts/modal_run.py::verify_cli      # predict reproduces the submitted scores
```

`private_stage1 --model-file <model> --go` made the single, final private submission; without `--go` it is a dry run that checks every private file and placed order is scored once.

## Tests

```bash
uv run --with pytest --with pandas pytest -q tests
```
