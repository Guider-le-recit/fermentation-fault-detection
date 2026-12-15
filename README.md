# Fermentation fault detection

Can you tell that a fermentation batch is going wrong while it's still running, instead of finding out at the end?

I tried this on IndPenSim, a simulated dataset of 100 industrial penicillin fermentation batches. Ten of them
have faults. I compare two ways of catching those faults:

- a z-score baseline, where every sensor is checked on its own against what's normal for that hour of the batch
- PCA, where a high reconstruction error means the sensor readings don't fit together the way they normally do

The goal is to catch the faults as early as possible without raising alarms on batches that are actually fine.

## Data

[IndPenSim](https://data.mendeley.com/datasets/pdnjz7zz5x/1) (Goldrick et al., 2019). 100 batches, around 30 process
variables recorded every 12 minutes, plus Raman spectra (which I don't use).

| Batches | Control |
|---|---|
| 1-30 | fixed recipe |
| 31-60 | operators |
| 61-90 | Raman-based process control |
| 91-100 | faulty |

How to download it is in [data/README.md](data/README.md).

## How it works

I average everything to one value per hour per batch. Then for every hour I work out the normal mean and spread
from the normal batches and scale against that. Without this step the detectors would just flag the normal
growth curve of the fermentation.

The 90 normal batches get split three ways: half for training, a quarter for setting the alarm limits, and a
quarter the detectors never see, so I can count false alarms. The limit is the 99th percentile on the
calibration batches, and the score has to stay above it for 3 hours in a row before it counts as an alarm.

For each faulty batch I measure how long after the fault started the alarm went off. For PCA I also look at
which sensors contributed most to the error, because an alarm isn't much use if you can't tell what's wrong.

As an extra, `scripts/run_yield.py` checks how early in a batch you can predict the final yield.

## Results

There are 21 fault episodes across the 10 faulty batches (most faults switch on and off a few times
during a batch). The z-score baseline caught 13 of them and PCA caught 11, so the simple method wasn't
beaten overall. The more interesting thing is that the two catch different kinds of fault:

| Fault type | Batches | Episodes | Z-score | PCA |
|---|---|---|---|---|
| Aeration | 94, 99, 100 | 6 | all 6, ~3 h | all 6, ~2-3 h |
| pH | 92, 98 | 4 | all 4, ~3-4 h | 2 of 4 (misses the short ones) |
| Temperature / base flow | 93, 96 | 2 | both, 14-15 h | both, **7-10 h** |
| Sugar feed | 91, 95, 97 | 9 | 1 of 9 | 1 of 9 |

PCA is about twice as fast on the subtle temperature and base-flow faults, where no single sensor moves
much but the combination looks wrong. The z-score is better on the pH faults: when pH moves a lot but
still fits the normal relationships between sensors, PCA can reconstruct it and the error stays low. The
sugar-feed faults are mostly missed by both; in practice you'd catch those by checking the feed rate
against the recipe, which is one of the inputs I leave out of the detectors on purpose.

On false alarms (on normal batches the detectors never saw), PCA raised none and the z-score raised one.

![Per-batch scores](images/control_charts.png)

*Each panel is one faulty batch. Red bands mark when a fault is active, the dashed line is the alarm
limit. Full walkthrough in [notebooks/walkthrough.ipynb](notebooks/walkthrough.ipynb).*

**Takeaway:** there's no single winner. The z-score handles big single-sensor changes, PCA handles subtle
changes spread across sensors.

## Running it

```bash
pip install -r requirements.txt
python scripts/prepare_data.py          # once, after downloading the data
python scripts/run_monitoring.py
python scripts/run_yield.py
python -m pytest -q
```

`python scripts/prepare_data.py --synthetic` makes a small fake dataset in the same format, which is handy for
testing without downloading 500 MB. The results on it don't mean anything.

## Code

```
src/ewarn/data.py         loading and cleaning, hourly data per batch
src/ewarn/monitor.py      the z-score and PCA detectors
src/ewarn/evaluate.py     detection delay and false alarms
src/ewarn/yield_model.py  early yield prediction
src/ewarn/synthetic.py    fake data for the tests
scripts/                  preparing the data, running everything, plots
```

## Limitations

It's simulated data, so it's cleaner than a real plant would be. There are also only 10 faulty batches, so I
look at the results batch by batch instead of trusting averages.
