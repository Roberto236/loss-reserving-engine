# loss-reserving-engine

An offline Python engine for property-casualty claims reserving on loss
development triangles. It runs on a plain desktop with Python 3.9+ and numpy;
no internet access or GPU is needed.

This is version 0.1.0, the foundation. It currently provides:

- `Triangle`: an origin x development data model with cumulative and
  incremental views, the latest diagonal, calendar-year diagonals and totals,
  checks that the data has an upper-left shape, wide-format CSV load/save, and
  text printing.
- A deterministic chain ladder: volume-weighted age-to-age factors, an optional
  tail factor that you supply as a number, ultimates and reserves.
- Mack (1993) distribution-free standard errors for each origin year and for
  the total. This includes Mack's extrapolation of the last `sigma^2` and a
  split into process and parameter error.
- The Taylor-Ashe (1983) triangle as a bundled dataset.
- A seeded synthetic triangle generator. It draws over-dispersed Poisson or
  lognormal incrementals from a known development pattern, and it returns the
  true future claims along with the observed triangle.

## Install

```bash
pip install -e .          # or: pip install -r requirements.txt
```

The runtime needs only numpy. To run the tests you also need pytest.

## Usage

```python
from reserving import Triangle, chain_ladder, mack, taylor_ashe, generate_triangle

tri = taylor_ashe()                 # or Triangle.from_csv("my_triangle.csv")
print(tri)                          # cumulative text table
tri.incremental                     # numpy array, NaN where unobserved
tri.calendar_diagonal(9)            # incremental claims paid in calendar period 9

cl = chain_ladder(tri, tail=1.0)    # tail is a number you supply
cl.factors, cl.ultimate, cl.reserve, cl.total_reserve

m = mack(tri)
m.se, m.total_se, m.cv

sim = generate_triangle(n=10, process="odp", phi=1000, seed=1)
sim.observed            # Triangle of the past
sim.true_reserve        # the claims that actually emerged in the future, per origin
```

Command line:

```bash
python -m reserving --reference-check             # Taylor-Ashe chain ladder / Mack table
python -m reserving --csv tri.csv [--incremental] # analyse your own triangle
```

CSV layout: a header row `origin,<dev labels...>`, then one row per origin.
Unobserved cells are left empty.

`mack()` does not accept a tail factor. Mack's formula only covers the
development steps that were estimated from the data, so tail uncertainty is
left to the roadmap.

## Correctness check

`python -m reserving --reference-check` reproduces the results Mack (1993) published for
the Taylor-Ashe triangle:

| quantity             | computed        | published  |
|----------------------|-----------------|------------|
| total reserve        | 18,680,855.61   | 18,680,856 |
| total Mack std error | 2,447,094.86    | 2,447,095  |

The per-origin reserves and standard errors also match the published figures
to the nearest unit, from 75,535 for origin 2 to 1,363,155 for origin 10. The
command exits with a non-zero status if either total differs by more than 0.5.

Run the tests with:

```bash
python -m pytest
```

## Roadmap

These are not implemented yet:

1. **ODP bootstrap** (England & Verrall) of the predictive distribution of
   reserves. It needs explicit handling of negative incremental claims, which
   break the standard residual bootstrap.
2. **Bayesian cross-classified model** with origin, development and
   calendar-year effects, fit with a self-written MCMC sampler. Target: with
   flat priors, the posterior mean reserve should land within 1% of the chain
   ladder reserve.
3. **Tail-factor estimation** by fitting curves to the age-to-age factors (for
   example exponential decay or inverse power), together with tail uncertainty
   in the standard errors.
4. **Coverage study**: 500 synthetic triangles, checking that the 90%
   predictive intervals for outstanding claims contain the true value between
   85% and 95% of the time.

## References

- Mack, T. (1993). Distribution-free calculation of the standard error of chain
  ladder reserve estimates. *ASTIN Bulletin* 23(2), 213-225.
- Taylor, G. C. and Ashe, F. R. (1983). Second moments of estimates of
  outstanding claims. *Journal of Econometrics* 23, 37-61.
