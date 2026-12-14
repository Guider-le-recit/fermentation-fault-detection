# Data

Download `100_Batches_IndPenSim.zip` (about 500 MB, 2.5 GB unzipped) from
https://data.mendeley.com/datasets/pdnjz7zz5x/1 and unzip it here, so you end up with:

```
data/Mendeley_data/100_Batches_IndPenSim_V3.csv
data/Mendeley_data/100_Batches_IndPenSim_Statistics.csv
```

Then run `python scripts/prepare_data.py` once. It drops the Raman spectra, averages everything per hour and
saves `data/process_hourly.parquet`, which is only a few MB, so everything after that loads quickly.

The raw files aren't in git. If you use the data, cite:
Goldrick S. et al. (2019), Modern day monitoring and control challenges outlined on an industrial-scale
benchmark fermentation process. Computers & Chemical Engineering 130, 106471.
