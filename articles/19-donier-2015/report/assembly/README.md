# Replication results

[Paper](../../materials/article.pdf) · [177 figure readings](comparison.csv) · [Sale-size experiment](experiment.csv) · [Rate sweep](../rate_sweep.csv) · [Curvature estimates](../curvature.csv)

We compared our numerical solutions with approximate values read from the published figures. Each panel uses its own normalization. The source figures limit the precision of the comparison.

| Figure | Test | Result |
| --- | --- | --- |
| [2](../../runs/base-001/figure2.png) | Impact and volume | The largest relative gap across six readings was 0.11%. The stationary slope was −0.995 against a theoretical −1. |
| [3](../../runs/dynamics-001/figure3.png) | Decay after buying | The largest gap on the main panel was 0.00020 of peak impact. At $r=10$ and $t=10T$, the inset gives about 17.75% of peak versus 21.39% in our calculation. |
| [4](../../runs/book-001/figure4.png) | Bid and ask | We reproduced the asymmetry. At $r=10$ and $t=2T$, the paper gives about 37.2% of peak versus 45.6% in our calculation. |
| [5](../../runs/book-001/figure5.png) and [8](../../runs/book-001/figure8.png) | Book profiles | Maximum absolute gaps were 0.00287 and 0.00455 in the respective axis units. |
| [6](../../runs/dynamics-001/figure6.png) | Reversal | At $r=10$ and $t=1.1T$, the paper gives about +2.9% of peak versus −13.3% in our calculation. A [second solver](../../ROLE4.md) confirmed the negative sign. |
| [7](../../runs/dynamics-001/figure7.png) | Information and mechanical impact | The absolute gap was below 0.00027 at the sampled points. |

## Estimating the distance to the bid

We fix $Q=D=J=1$ and request a sale of size $q$ when buying ends. The reference distance $d$ is the drop from the current price needed to find enough buyers in the full profile from Eq. (11). At $q/Q=0.1\%$, this distance rises from 0.0581 to 0.4433 as the buying rate rises from 1 to 10.

The [sale-size experiment](../../src/book_experiment.py) varies $q$ and records when a straight-line approximation overestimates the distance by 10%. The threshold falls from 169.25% of the purchase at $r=1$ to 0.00171% at $r=10$. The first value extrapolates beyond the original purchase.

The [rate experiment](../../src/rate_sweep.py) adds the curvature of buyer density on the bid side. For local slope $s$ and second derivative $k$, we solve for the positive distance $d$.

$$
q \approx \frac{s d^2}{2} + \frac{k d^3}{6}
$$

The first term uses slope alone. The second accounts for buyers the straight line misses. Both coefficients come from the model in Appendix C.

| Buying rate | Full distance | Slope error | Error with curvature |
| ---: | ---: | ---: | ---: |
| 1 | 0.0581 | 0.271% | 0.001% |
| 6 | 0.2184 | 13.64% | 1.77% |
| 8 | 0.3274 | 33.03% | 6.87% |
| 10 | 0.4433 | 70.29% | 18.40% |

For this 0.1% sale, the 10% error threshold moves from $r=5.38$ to $r=8.69$. Across three sale sizes and ten rates, curvature reduced absolute error in every case. Six estimates still exceeded 10% error. At $r=10$ and a sale of 1% of the purchase, the corrected error reached 50.65%.

These results concern a local approximation at the instant buying stops. Accuracy on live quotes and performance during recovery remain untested.

## Sources

The [run index](../../index.csv) records the inputs and review status. The original implementation stages are `933e7ae` (baseline), `3d6d8b2` (dynamics), `a24c672` (order book) and `ec1d2f2` (assembly). The two new CSV files are separate from the archived runs. [Reproduction instructions](../../README.md) cover both.
