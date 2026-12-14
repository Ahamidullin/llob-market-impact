# Role 4 · Dynamics and independent equation audit

**Recommendation.** Keep the r = 10 calculations. Report Figure 3's main panel as reproduced at the sampled times. Treat its inset and Figure 6 as partial matches. The independent computation below supports the written equations. The source of the graphical discrepancies cannot be confirmed without the authors' programs or original data.

## Use from the article directory

~~~sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python src/dynamics.py configs/dynamics.json --quick
python src/dynamics.py configs/dynamics.json --id repeat-001
python src/plot_dynamics.py runs/repeat-001
python src/assemble.py
~~~

For the optional equation audit install the PDF reader and run

~~~sh
python -m pip install -r audit/requirements.txt
python audit/check.py
~~~

The audit prints convergence and residuals and rewrites [results.csv](audit/results.csv). It reads the supplied PDF and the archived trajectories for comparison. No changes were made to the production solver or published run. The audit code does not import any team numerical routines. Last digits can differ by platform.

## Independent calculation

Set D = J = T = 1. Write $a=A(r)$ and $P=y/a$. The source is $+r$ before the switch and $-r$ after. Define $B$ as the buy integral of Eq. (16) without the factor r. Use $s=t\sin^2\theta$ in B. For the sell history use $u=\sqrt{t-1}$ and $s=1+u^2\sin^2\theta$. The sell integral per unit rate is then

$$
S=\frac{u}{\sqrt{\pi}}\int_0^{\pi/2}
\sin\theta\,\exp\left[-\frac{a^2(P(t)-P(1+u^2\sin^2\theta))^2}{4u^2\cos^2\theta}\right]d\theta.
$$

Solve $P-r(B-S)/a=0$. Stopping sets S to zero. The initial buy history is $a\sqrt{s}$ from §V. The switch changes the source by $-2r$ relative to continuing the buy. Subtracting S twice from the already stopped book would double-count the change.

The audit solves Eq. (12) with Newton's method, then (16) directly, without the continued-book subtraction. For (9) it represents the whole sell leg by a polynomial at Chebyshev–Lobatto nodes in u and solves all nodal equations simultaneously with a dense Newton Jacobian. Fejér quadrature samples both integrals. Starting from the weak solution, continuation in r follows the branch from low rates. There is no monotonicity bound, linear last-cell approximation or production starting path. Agreement does not prove uniqueness of the nonlinear solution.

| Sell degree / quadrature order | Zero delay / T | P(1.1) | P(1.5) | P(2) |
|---|---:|---:|---:|---:|
| 24 / 48 | 0.0558494 | −0.132531 | −0.625226 | −0.942986 |
| 48 / 96 | 0.0558532 | −0.132532 | −0.625223 | −0.942986 |
| 96 / 192 and 96 / 384 | 0.0558532 | −0.132532 | −0.625223 | −0.942986 |
| dynamics-001 | 0.0558597 | −0.132515 | −0.625216 | −0.942982 |
| Figure 6 vector path, approximate | 0.10993 | +0.0292 | −0.5438 | −0.9006 |

The different numerical methods agree within 0.000018 at the three prices. The paper's red curve differs even before reversal. For 25 interior buy vertices the RMS deviation from the exact $\sqrt{t}$ is 0.01876. Over 43 interior sell vertices it is 0.1490 against the independent solution. The windows 0.02–0.95 and 1.01–1.98 exclude the sharp start, switch and clipped end. These are exploratory graphical diagnostics.

As another check, interpolate the red sell curve linearly, averaging duplicates in the PDF time coordinates and anchoring P(1) = 1. Keeping the exact buy, substitute this history into Eq. (9). The normalised residual (RHS minus price) is −0.06069 at 1.1 and −0.02828 at 1.5. Doubling a uniform square-root-lag integration from 50,000 to 100,000 panels leaves both unchanged to seven decimal places. This checks integration error only. Digitisation and interpolation remain sources of uncertainty. A coarse price grid or different input could contribute. No unique explanation for Figure 6 has been established.

## Figure 3 inset

| Time / T | Direct Eq. (16), r = 10 | Paper inset | Diagnostic rate A(10) |
|---|---:|---:|---:|
| 10 | 0.213927 | ≈0.1775 | 0.177649 |
| 100 | 0.072116 | ≈0.0563 | 0.056300 |

The main panel at 5T gives ≈0.2923, consistent with the direct result 0.292241. The inset at 5T is visibly lower. One striking explanation is **passing the amplitude as the rate**. With $A(10)=3.861891$, recalculate the amplitude at that new rate and normalise by the new peak. This is a post hoc diagnostic only. It also brings the r = 1 inset into close agreement. For r = 0.1 both alternatives are nearly indistinguishable.

The script verifies the 81 log-spaced x coordinates against the PDF with a 0.06-point tolerance and excludes the shared peak from error summaries. On the 80 remaining blue vertices the vertical RMS error falls from 6.834 to 0.0247 PDF points. The maximum drops from 9.384 to 0.0489 points. A PDF point measures page distance, not price. This supports a parameter mix-up or equivalent change of curve. It cannot identify a specific mistake in unavailable author code.

## Role 5

Use [dynamics-001](runs/dynamics-001) with base-001. Each row has an outgoing signed rate m_next. For Fig. 4 use stop_1.csv, stop_10.csv and stop_100.csv with t_fixed_Q and y_fixed_Q at Q = 1. For Figs. 5 and 8 take t and y at 0.01, 0.1 and 1 for r = 1 and 10. Keep the prior rows. An extra schedule can be run with `python src/dynamics.py configs/example.json`. The alternative rate diagnostic changes none of these inputs.
