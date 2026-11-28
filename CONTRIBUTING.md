# Contributing to HyperRD

1. Fork the repository and create a feature branch.
2. Install the development environment: `pip install -e ".[dev]"`.
3. Add tests for new behaviour. Stochastic code must accept `seed` and be tested against an analytical
   result or a published benchmark where possible.
4. Run `ruff check HyperRD tests` and `pytest` before opening a pull request.
5. Document public functions with NumPy-style docstrings and cite the reference for each model.

Report bugs and request features through GitHub issues. For a bug, include a minimal reproducible example
with a fixed `seed`.
