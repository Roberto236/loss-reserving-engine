# loss-reserving-engine

This is a Python toolkit for property and casualty loss development triangles.
It starts with the triangle itself, then calculates chain ladder reserves and
Mack standard errors. A synthetic data generator keeps the unobserved future
alongside each triangle, so later prediction methods can be checked against
claims that actually emerge.

Version 0.1.0 contains those basics. Bootstrap prediction intervals, Bayesian
reserving and fitted tails are planned work.

## Getting started

The runtime needs Python 3.9+ and numpy. From this directory, install the
package and pytest with:

```bash
python -m pip install -e '.[test]'
```

`requirements.txt` also lists the dependencies. Once installed, the code runs
offline on a CPU.

```python
from reserving import Triangle, chain_ladder, mack, taylor_ashe, generate_triangle

tri = taylor_ashe()  # or Triangle.from_csv("my_triangle.csv")
print(tri)
increments = tri.incremental
calendar_claims = tri.calendar_diagonal(9)  # zero-based calendar period

cl = chain_ladder(tri, tail=1.0)
print(cl.factors, cl.ultimate, cl.reserve, cl.total_reserve)

result = mack(tri)
print(result.se, result.total_se, result.cv)

sim = generate_triangle(n=10, process="odp", phi=1000, seed=1)
print(sim.observed)
print(sim.true_reserve)  # realized future claims, one value per origin
```

From the command line:

```bash
python -m reserving --reference-check
python -m reserving --csv tri.csv
python -m reserving --csv incremental_tri.csv --incremental
```

A CSV has a header `origin,<development labels...>` and one row per origin.
Leave unobserved cells empty. Observations must start in the first development
column without gaps, and later origins cannot have more observed periods than
earlier ones. Rectangular triangles are allowed.

## What works now

`Triangle` provides cumulative and incremental copies, latest observed values,
calendar diagonals and totals, CSV input/output and a text table. Chain ladder
estimates volume-weighted age-to-age factors and projects ultimates and
reserves. You can supply a numeric tail factor; `1.0` means no tail.

`mack()` adds per-origin and total standard errors, split into process and
parameter error. The total includes covariance from shared factor estimates.
It uses Mack's extrapolation when the final variance parameter has only one
observed link ratio; that requires two preceding development steps.

Mack calculations require strictly positive observed cumulative claims.
Negative increments are allowed when cumulative claims remain positive.
Invalid input raises a clear error. A coefficient of variation is undefined
(`NaN`) when its reserve is zero. `mack()` does not accept a tail factor,
since uncertainty beyond the estimated development steps needs its own model.

The generator draws independent over-dispersed Poisson or lognormal
increments from a known pattern. It returns both realized and expected future
reserves. It does not generate negative increments, and it does not yet
construct prediction intervals.

## Checking the results

```bash
python -m pytest
python -m reserving --reference-check
```

The reference check uses the bundled Taylor-Ashe triangle and these published
Mack totals:

| Quantity | Computed | Published |
|---|---:|---:|
| Total reserve | 18,680,855.61 | 18,680,856 |
| Total Mack standard error | 2,447,094.86 | 2,447,095 |

The command fails if either total differs by more than half a unit. The tests
also check the per-origin figures, covariance contribution, deterministic
cases, CSV round trips and synthetic data.

## Work still to do

1. An ODP residual bootstrap with a documented treatment of negative claims.
2. A Bayesian model with origin, development and calendar effects, fitted
   with MCMC. Calendar effects need identifying constraints and proper priors.
   I'll first check the no-calendar Poisson fit against chain ladder; the
   Bayesian posterior mean will be assessed separately. The connection to
   chain ladder concerns a particular model and fitting method, as discussed
   by [England and Verrall (2002)](https://doi.org/10.1017/S1357321700003809).
3. Tail fitting, for example exponential decay or inverse power, with tail
   uncertainty included in the reserve distribution.
4. A 500-triangle coverage study, targeting 85% to 95% coverage for nominal
   90% predictive intervals and reporting simulation uncertainty by scenario.

## References

- Mack, T. (1993). Distribution-free calculation of the standard error of chain
  ladder reserve estimates. *ASTIN Bulletin* 23(2), 213-225.
- Taylor, G. C. and Ashe, F. R. (1983). Second moments of estimates of
  outstanding claims. *Journal of Econometrics* 23, 37-61.
