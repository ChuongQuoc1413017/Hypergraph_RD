# Publication roadmap for HyperRD 0.2

This document explains what the 0.2 upgrade changed, why, and what is still needed before a submission to a
Q1/Q2 venue. Quartiles differ by indexing service (SJR or JCR), subject category and year, so **check each
venue's current ranking against the list your institution uses before you choose.**

## 1. Where the 2024 preprint stood

arXiv:2401.03917 described HyperRD 0.1, roughly 500 lines of code. A reviewer at a Q1/Q2 venue would likely
have raised these objections:

| Objection | Status in 0.2 |
|---|---|
| Dense `O(n·m)` Python loops; no scalability evidence | Sparse core and vectorized algorithms. The benchmark (`benchmarks/bench_core.py`) shows HyperRD faster than XGI on every operation measured at 10⁵ nodes and 5·10⁵ edges (components ≈9×, Laplacian ≈4×, degrees ≈4×). Construction is on par with Hypergraphx. |
| No tests, CI, packaging, docs, versioning | 95 tests (91% coverage), CI on 3 OSes × 4 Python versions, `pyproject.toml`, mkdocs API site, CHANGELOG, CITATION.cff |
| Several correctness bugs (see CHANGELOG) | Fixed, with regression tests |
| Non-reproducible randomness | Every stochastic routine takes `seed`; ensembles use `SeedSequence.spawn` |
| Dynamics only as notebook code, without validation | Library-grade SIS/SIR (Gillespie, discrete, mean field), Kuramoto, consensus, Schelling, validated against theory and published results |
| Mutual-information estimator in the notebooks was incorrect | Consistent histogram estimator and KSG estimator, tested against the closed form |
| Feature table claims XGI has no random generators or multilayer support | **Must be rewritten.** As of 2025–26, XGI, Hypergraphx and HyperNetX all have generators, and XGI/Hypergraphx include dynamics. The claim of being "the only library integrating other platforms" will not survive review. |
| No novelty beyond existing toolkits | See §3. This is the deciding factor. |

## 2. Positioning (statement of need)

In 2026 the general-purpose ecosystem is crowded: XGI, HyperNetX, Hypergraphx, DHG, Reticula,
HyperGraphX.jl and others. A software paper therefore needs a **specific, defensible niche**. The one 0.2
supports is:

> *HyperRD is a reproducible simulation and analysis toolkit for **stochastic dynamics on higher-order
> networks**. In a single API it provides an exact event-driven (Gillespie) solver for group contagion with
> arbitrary infection kernels, matching mean-field equations, degree- and size-preserving null models,
> higher-order synchronization and consensus, and the time-series analysis (information theory,
> early-warning signals with surrogate tests) needed to study transitions in these systems.*

Before you write the comparison table, check each claim against the **current** versions of the other
libraries. The Gillespie solver and the EWS/information-theory layer are the most likely to be
distinctive.

## 3. Two publication routes

### Route A: software paper

| Venue (verify current quartile) | Fit | Notes |
|---|---|---|
| *SoftwareX* (Elsevier) | Good | Short paper with a mandatory code-metadata table; needs a public repo, license and release DOI |
| *Computer Physics Communications* (program library) | Very good for the simulation core | Expects careful validation and performance analysis; the examples and benchmarks are the core of the paper |
| *Journal of Statistical Software* | High bar | Long review; needs very thorough docs and a methodological contribution |
| *PeerJ Computer Science* | Good | Software/tool papers accepted |
| *Journal of Open Source Software* | Excellent review process | Check whether your evaluation committee counts it as Q1/Q2 |

Minimum checklist for Route A:

- [ ] **License** (MIT/BSD-3/GPL; check university IP policy) → `LICENSE`, `pyproject.toml`, `CITATION.cff`
- [ ] Public GitHub release `v0.2.0`, PyPI upload (`pip install hyperrd`), Zenodo DOI
- [ ] Docs site deployed (GitHub Pages: `mkdocs gh-deploy`); notebooks rewritten for the 0.2 API
- [ ] Re-run `benchmarks/bench_core.py` on a quiet machine, report hardware/versions, add Gillespie scaling
- [ ] Feature comparison table checked against current XGI/Hypergraphx/HyperNetX releases
- [ ] Figures: the three `examples/` figures plus the benchmark figure
- [ ] `CONTRIBUTING.md`, issue templates, code of conduct (reviewers check for community readiness)

### Route B: scientific paper that uses HyperRD (stronger for Q1)

A physics or complex-systems journal (e.g. *Phys. Rev. E*, *Chaos*, *Chaos Solitons & Fractals*,
*J. Complex Networks*, *Commun. Phys.*) publishes **new findings**, with the software as a supporting
artifact. Candidate questions the library is now ready for:

1. **Early-warning signals for explosive (discontinuous) transitions in higher-order contagion.**
   `examples/03` shows that variance and AC1 rise before collapse, but a single ramp is not significant
   against AR(1) surrogates (τ = 0.29 / 0.48, p = 0.36 / 0.21). A systematic study would be a real
   contribution: ensembles, ROC/AUC versus null runs, and dependence on λ_Δ, N, ramp rate, edge overlap
   and higher-order structure (RSC vs. hypergraph vs. configuration-model null). Information-theoretic
   indicators (MI, transfer entropy between pairwise and group infection channels) are also a natural
   extension of your 2024 notebooks.
2. **Generalized Schelling segregation on hypergraphs.** Phase diagram in (τ, vacancy, edge-size
   distribution), comparison with the pairwise model, and effect of null-model rewiring (`edge_swap`).
3. **Random walks on hypergraphs.** Mixing times and MFPTs across the Zhou, Carletti and clique
   kernels on real datasets (load them via XGI's data repository and `convert.from_xgi`).

**Run a systematic literature search before you claim novelty for any of these.** Higher-order contagion,
EWS and hypergraph Schelling are active areas.

## 4. Technical follow-ups that would strengthen either route

- **Gillespie scaling**: sampling events is `O(N)` per event (cumulative sum). A Fenwick tree or
  composition–rejection sampler gives `O(log N)` and matters above about 10⁵ nodes.
- **Temporal hypergraphs**: a major current trend; `Hypergraph` snapshots plus a `TemporalHypergraph`
  container.
- **Hypergraph inference/reconstruction** from time series or pairwise data (named as future work in the
  preprint).
- **Real-data case study** (e.g. contact or co-authorship hypergraphs) so the paper is not only synthetic.
- **Parallel ensembles** (`concurrent.futures` / joblib) on top of `epidemic_ensemble`'s seed spawning.
- Optional numba/JAX acceleration for the ODE models.

## 5. Reproducing all figures

```bash
pip install -e ".[plot,interop]"
python examples/01_simplicial_contagion_bistability.py
python examples/02_explosive_synchronization.py
python examples/03_early_warning_explosive_collapse.py
python benchmarks/bench_core.py
pytest -q
```
