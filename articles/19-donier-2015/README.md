# Donier et al. (2015)

[Paper](materials/article.pdf) · [Results](report/assembly/README.md) · [Run index](index.csv) · [Review notes](notes/review.md)

The locally linear order book (LLOB) model relates trading volume to price changes. We reproduce the model in Figures 2–8 and test an approximation for the price level needed to sell a fixed quantity.

## Reproduce the results

Run these commands from `articles/19-donier-2015` in a Python virtual environment.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python src/rate_sweep.py
python src/assemble.py
```

- `rate_sweep.py` recalculates [the rate sweep](report/rate_sweep.csv) and [the curvature comparison](report/curvature.csv). It prints the buying rates where each method reaches 10% error.
- `assemble.py` collects the indexed runs, their comparison and experiment tables, and both extension tables in `build/handoff/`. Running it again replaces that output directory. With the archived figures present, assembly alone uses the Python standard library.

## Model and runs

| Component | Method | Output |
| --- | --- | --- |
| Constant-rate buying | [Stationary book and Eq. (12)](src/base.py) | [Figure 2](runs/base-001/figure2.png) |
| Price dynamics | [Integral equation (9)](src/solver.py) and [independent checks](ROLE4.md) | [Stop](runs/dynamics-001/figure3.png), [reversal](runs/dynamics-001/figure6.png), [information](runs/dynamics-001/figure7.png) |
| Order book | [Profiles and quotes](src/book.py) | [Figure 4](runs/book-001/figure4.png), [Figure 5](runs/book-001/figure5.png), [Figure 8](runs/book-001/figure8.png) |
| Sale size | [Slope approximation](src/book_experiment.py) | [Thresholds by sale size](report/assembly/experiment.csv) |
| Buying rate | [Curvature correction](src/rate_sweep.py) | [30 scenarios](report/curvature.csv) |

We set price diffusion $D$ and background trading rate $J$ to one. The fund buys $Q=m_0T$ shares in time $T$ at relative rate $r=m_0/J$. Figure 2 holds duration fixed and varies volume. The quote experiments hold volume fixed and vary duration.

## Recalculate individual runs

Choose fresh run IDs to preserve the archived outputs. For the baseline, copy [base.json](configs/base.json) to `configs/repeat.json` and set `run_id` to `base-repeat`. The other commands use their configured upstream inputs unless you change the input paths in the corresponding config.

```sh
python src/base.py configs/repeat.json
python src/plot.py runs/base-repeat
python src/dynamics.py configs/dynamics.json --id dynamics-repeat
python src/plot_dynamics.py runs/dynamics-repeat
python src/book.py configs/book.json --id book-repeat
python src/plot_book.py runs/book-repeat
python src/book_experiment.py configs/book-experiment.json --id experiment-repeat
python src/plot_book.py runs/experiment-repeat
```

The [dynamics audit](ROLE4.md) and [order book notes](ROLE5.md) describe numerical checks and figure readings. Optional PDF checks use [additional dependencies](audit/requirements.txt). The eight archived runs retain their original `self_checked` status.
