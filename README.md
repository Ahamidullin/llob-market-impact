# Nonlinear market impact

Numerical replication of [Donier, Bonart, Mastromatteo and Bouchaud (2015)](articles/19-donier-2015/materials/article.pdf), *A fully consistent, minimal model for non-linear market impact*.

[Results](articles/19-donier-2015/report/assembly/README.md) · [Reproduction guide](articles/19-donier-2015/README.md) · [Source code](articles/19-donier-2015/src) · [Tests](articles/19-donier-2015/tests)

## Replication

We reproduced the transition from linear to square-root impact and compared our calculations with [177 points from Figures 2–8](articles/19-donier-2015/report/assembly/comparison.csv). Some differences remain after trading stops or reverses.

## Extension

How far below the current price must a trader go to sell a fixed quantity? We used the full latent order book as a benchmark and estimated that distance from the local slope, then added curvature. The table counts how often the distance error stayed below 10% across ten buying rates.

| Sale size | Slope only | Slope and curvature |
| --- | ---: | ---: |
| 0.01% of the purchase | 7/10 | 10/10 |
| 0.1% of the purchase | 5/10 | 8/10 |
| 1% of the purchase | 3/10 | 6/10 |
| **All scenarios** | **15/30** | **24/30** |

Curvature reduced the error in [all 30 model scenarios](articles/19-donier-2015/report/curvature.csv). The comparison measures accuracy against the model at the end of buying. We have no transaction data for an empirical test.

## Quick start

```sh
cd articles/19-donier-2015
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python src/rate_sweep.py
python src/assemble.py
```

The last command collects the eight archived runs and the extension tables in `build/handoff/`.
