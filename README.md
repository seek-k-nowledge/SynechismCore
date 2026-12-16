> **Status:** main comparison complete (every model trained 200 epochs, 4 sampling regimes, 5 seeds). The technical report is in [`paper/`](paper/); ablations at 200 epochs and extra baselines are next.

# SynechismCore

**Can a continuous-time model keep chaotic forecasts accurate when data arrives at uneven times?**
Paul E. Harris IV · Independent Researcher, Mashantucket Pequot Nation
MIT License · Target: arXiv preprint, then a 2027 workshop

**Paper (v1.1.0, November 2026):** [*Continuous-Time Latent Dynamics for Long-Horizon Chaotic Forecasting under Irregular Sampling*](paper/Harris_2026_Continuous-Time_Latent_Dynamics_Irregular_Sampling.pdf) (PDF, 15 pages) · DOI: [10.5281/zenodo.23772387](https://doi.org/10.5281/zenodo.23772387) (always resolves to the latest version). v1.1.0 revises the statistics to treat each seed as one data point; the results are unchanged from v1.0.0.

**Listed in:** [Awesome Irregular & Incomplete Time Series](https://github.com/JeremyChou28/Awesome-irregular-incomplete-time-series) (Year 2026 section), a curated research list maintained by Jianping Zhou.

---

## Overview

Real-world data rarely arrives on a clock. Robot sensors drop readings, headset frame rates wobble, weather stations lose connection, and event logs come in bursts. A world model that forecasts from that data has to cope with uneven gaps.

Most sequence models step once per observation, as if readings were evenly spaced. Transformers, LSTMs and Mamba-style state-space models all work this way, even when they're given the gaps as extra input. **SynechismCore** is a latent neural ODE: it evolves a hidden state continuously in time, so it can be run forward over any gap, short or long.

This project compares SynechismV23 against Transformer, LSTM and Mamba-style (simplified selective state-space) forecasters on the chaotic Lorenz-63 system observed under four sampling regimes. All four regimes have the same nominal average rate but increasingly uneven timing. Every model gets the same data and the same timing information, and we measure how long each model's free-running forecast stays accurate.

Full experiment description: [`docs/IRREGULAR_TIMING.md`](docs/IRREGULAR_TIMING.md). Scope: [`PAPER_SCOPE.md`](PAPER_SCOPE.md).

---

## Architecture and test

![SynechismV23 for irregular timing, and the test](docs/architecture_irregular.png)

**(a) SynechismV23 hybrid.**
- **Encoder:** turns the last 50 observations, and the gap before each one, into a starting hidden state.
- **Latent ODE:** evolves that state to each requested future time. It uses an elastic attractor term that keeps forecasts bounded, golden-ratio (φ) sub-steps inside each gap, and a laminar bypass that switches to a simpler linear update in smooth stretches (the current implementation computes both updates and selects one, so it does not yet save compute).
- **HyperAgent:** corrects sudden jumps.
- **Decoder:** turns the hidden states into forecasts.

**(b) The test.** Every forecaster is told the past gaps and the future times it must predict. It runs forward on its own predictions, and accuracy is the valid prediction time (VPT) in Lyapunov times.

Component details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Results (Lorenz-63, 5 seeds, every model trained 200 epochs)

![Valid prediction time by sampling regime, 200 epochs](docs/irregular_results_200ep.png)

The table shows mean valid prediction time in Lyapunov times. Each value is the mean of 5 seeds, and each seed's value is the median of 30 test forecasts. Higher is better.

| Model | Regular | Jitter | Half missing | Exponential |
|---|---|---|---|---|
| **SynechismV23** | **3.55** | **2.45** | **2.32** | **2.03** |
| LSTM | 2.08 | 2.24 | 2.10 | 1.78 |
| Transformer | 2.79 | 1.44 | 0.79 | 0.55 |
| Mamba-style | 2.77 | 1.20 | 0.69 | 0.50 |

**What this shows:** with every model trained for 200 epochs (training-loss histories are in the result files), SynechismV23 had the longest valid prediction time in every regime.
- **Against the Transformer and the Mamba-style baseline:** it wins 5 of 5 seeds in every regime. These two baselines predict all future points at once, while SynechismV23 and the LSTM step forward through time, and under uneven sampling they also fit their training data less well. So this gap may come from decoding and training rather than from continuous time; a matched-decoding test (every model stepping forward) is next.
- **Against the LSTM, the strongest baseline:** it wins 5 of 5 seeds under regular sampling. Under uneven sampling the lead is small: 4 of 5 seeds per regime, 9–14% longer on average, 86–88 of 150 individual forecasts. Treating each seed as one data point (the conservative test, since forecasts within a seed share a trained model), the lead is **not yet statistically significant** (paired t over seed medians: p = 0.09 jitter, 0.10 half missing, 0.31 exponential; under exponential sampling the 95% bootstrap interval includes zero). More seeds are needed. Per-forecast Wilcoxon tests give smaller p-values but overstate independence. Against the Transformer and Mamba-style baselines the seed-level differences are also large (p ≤ 0.003 in every regime), with the decoding caveat above. Full re-analysis: [`results/irregular_200ep/seed_level_stats.txt`](results/irregular_200ep/seed_level_stats.txt).

**Caveats:**
- **Degradation:** the LSTM is the least affected by uneven sampling (−14% from regular to exponential, against −43% for SynechismV23). SynechismV23 ranks highest because it starts much higher.
- **The LSTM comparison:** with 5 seeds the lead under uneven sampling is not yet statistically significant; more seeds are planned.
- **Training budget:** at a shorter equal budget of 50 epochs no model had converged. The ranking was the same, but the margins differed ([`docs/irregular_results_50ep.png`](docs/irregular_results_50ep.png)). Training loss changed less than 5% over the last 20 of 200 epochs for every model, except 11% for the Transformer on regular sampling.
- **Ablations so far are at 50 epochs only.** Golden-ratio sub-steps had no measurable effect on VPT. The other V23 components beat the V22 configuration in 4 of 5 seeds; which component is responsible is not yet isolated.
- **Architecture and decoding are not yet separated.** SynechismV23 and the LSTM roll forward through the requested times, while the Transformer and Mamba-style baselines output a whole forecast block at once. Step-by-step versions of those baselines are planned.
- **Baselines.** The Mamba-style model is this project's own simplified state-space implementation, not a reference Mamba. A continuous-time Transformer (ContiFormer) and a simpler continuous-time baseline are planned; without them, the results show how this system performs, not which of its components are necessary.
- **Equal epochs, not equal cost.** Models share a hidden width and an epoch budget, but parameter counts differ (SynechismV23 877k, Transformer 847k, Mamba-style 228k, LSTM 201k), as do runtime and hyperparameter tuning; the latent ODE is the slowest to train.
- **Scope.** One system (Lorenz-63), a separately trained model per sampling regime, and no test on unseen gap distributions. Robots, headsets and weather stations motivate the problem; they are not tested applications.
- **Not peer reviewed.** This is a self-published technical report; it has not been through peer review.

Result files, with per-start VPTs and per-epoch training loss for every model and seed:
- [`results/irregular_200ep/`](results/irregular_200ep/) (main)
- [`results/irregular_50ep/`](results/irregular_50ep/)

---

## Project history

SynechismCore began as an exploratory study of forecasting under periodic correction with real observations. That line of work was discontinued and is not part of this project's claims; its code and notes are preserved, unchanged, in the branch [`archive/periodic-correction-study`](https://github.com/seek-k-nowledge/SynechismCore/tree/archive/periodic-correction-study). The results and claims of this repository are the irregular-sampling results above and in the technical report.

---

## Repository

```
SynechismCore/
├── run_irregular.py             # Irregular-timing experiment: train, roll out, measure VPT
├── run_irregular_parallel.sh    # Full run on one GPU: one worker per sampling regime
├── src/
│   ├── irregular_data.py        # Lorenz-63 observed under 4 sampling regimes
│   ├── irregular_models.py      # SynechismV23 for irregular timing + time-aware baselines
│   ├── v23_components.py        # SynechismV23 components (elastic ODE, bypass, shutter)
│   ├── models.py                # Encoder, Koopman lifting, baseline building blocks
│   ├── hyperagent.py            # Event detector + jump correction
│   └── ...                      # metrics, training and stats helpers
├── docs/
│   ├── IRREGULAR_TIMING.md          # The experiment: data, models, metric, how to run
│   ├── ARCHITECTURE.md              # Model description
│   ├── architecture_irregular.png   # Figure 1 (make_architecture_irregular.py)
│   ├── irregular_results_200ep.png  # Main results figure (make_results_figure.py)
│   └── irregular_results_50ep.png   # 50-epoch results figure
├── results/
│   ├── irregular_200ep/         # Main run (200 epochs): results JSON + logs per regime
│   └── irregular_50ep/          # 50-epoch run: results JSON + logs per regime
├── paper/                   # Technical report (PDF)
├── PAPER_SCOPE.md
└── requirements.txt
```

---

## Running the experiment (Paperspace A100)

The runs use a rented **Paperspace** machine with **1× A100**. It bills while it's running, so stop it when you're done. Stopping keeps the disk and your files.

```bash
cd ~/SynechismCore && git pull && pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"     # should print True

# quick crash test (a few minutes)
python -u run_irregular.py --seeds 0 --epochs 1 --n-train-obs 600 --n-starts 2 --horizon-lt 1 --smoke

# full run: 4 workers side by side, one per regime; powers off when finished
bash run_irregular_parallel.sh --shutdown
```

- **How long:** about 7 hours at 50 epochs and about 10 hours at 200 epochs on an A100 (pass `--epochs 200` to `run_irregular.py`). The latent ODE dominates the time; the baselines take minutes.
- **Watch progress:** `tail results/irregular/log_*.txt`.
- **Output:** results go to `results/irregular/<regime>/`. The `curves/` folders hold the full error curve of every forecast; they are large and aren't kept in the repo.
- **Redraw the figures:**

```bash
python docs/make_results_figure.py results/irregular_200ep docs/irregular_results_200ep "200 epochs"
python docs/make_architecture_irregular.py
```

---

## Reporting rules

Every result gets reported, including:
- results that don't favour SynechismV23;
- censored runs (forecasts still accurate at the 10-Lyapunov-time horizon), reported as lower bounds;
- per-epoch losses, so readers can check every model finished learning.

---

*SynechismCore · Paul E. Harris IV · Independent Researcher · November 2026 · MIT License*
