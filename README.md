# asm-ols — Ordinary Least Squares in x86-64 Assembly

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[![CI](https://github.com/devansh1012007/linear_regression_assembly/actions/workflows/verify.yml/badge.svg)](https://github.com/devansh1012007/linear_regression_assembly/actions/workflows/verify.yml)
[![Release workflow](https://github.com/devansh1012007/linear_regression_assembly/actions/workflows/.github/workflows/release.yml/badge.svg)](https://github.com/devansh1012007/linear_regression_assembly/actions/workflows/.github/workflows/release.yml)

A numerical computing project that implements ordinary least squares (OLS) in hand-written **NASM x86-64 assembly**, with a C ABI, Python-based verification harness, benchmark tooling, and reproducible evidence.

The goal is not to claim that assembly automatically beats NumPy or BLAS. The project investigates where a low-level implementation can deliver numerical accuracy, controlled ABI behavior, predictable execution, and competitive throughput—and records the cases where the measurements do not support the hypothesis.

## What is implemented

- **Regression core:** simple and multiple OLS, Gram-matrix construction, Cholesky, and Householder QR paths, including pivoted QR and rank handling.
- **Numerical diagnostics:** coefficient estimates, prediction, residual and fit statistics, standard errors, t/F statistics, p-values, and confidence intervals.
- **Library and interfaces:** public C header, shared and static libraries, CSV/`.olsb` input, JSON and human-readable CLI output, plus a freestanding CLI build.
- **Parallel path:** row-partitioned multithreaded Gram computation with deterministic merge ordering.
- **Low-level correctness:** ABI probes, guard-page tests, upper-half/SSE transition checks, mutation testing, parser fuzzing, and differential tests against trusted numerical references.

## CLI demonstration

This screenshot shows the output of the built NASM-backed CLI fitting a small deterministic sample dataset. It is a reproducible smoke demonstration, not a benchmark result.

![asm-ols regression fit output](docs/screenshots/ols-fit.png)

## Architecture at a glance

```mermaid
flowchart TD
    DATA["CSV / .npy / .olsb data"] --> CLI["CLI and input adapters"]
    CLI --> API["Public C ABI"]
    API --> DISPATCH["CPU capability dispatch"]
    DISPATCH --> GRAM["Gram + Cholesky"]
    DISPATCH --> QR["Householder QR"]
    GRAM --> STATS["Regression statistics and inference"]
    QR --> STATS
    STATS --> OUT["C library / CLI / JSON"]
    TESTS["C ABI, guard, mutation, fuzz and numerical tests"] -. validate .-> API
```

Core kernels live in `src/core/`; the public interface is in `include/ols.h`. The C thread shim is separate from the NASM kernels. Build artifacts are kept under `build/`, and test-only objects are not linked into the production libraries.

## Build and verify

The build uses NASM, GCC, Make, and Python. The implementation targets Linux x86-64; optimized paths depend on supported CPU features and use the repository's dispatch logic.

```bash
make verify          # lint, build, and the full test pyramid
make bench           # characterize the host and write machine.json
make repro           # reproduce the documented evidence workflow
```

See [`PLAN.md`](PLAN.md) for project gates and [`docs/README.md`](docs/README.md) for the developer and numerical documentation index. The complete evidence chain — every test and benchmark command, data provenance, and the rules for updating this README — is in [`docs/runbook.md`](docs/runbook.md).

## Numerical evidence

The repository separates kernel-level results from full-fit results; they should not be conflated.

| Area | Recorded evidence |
|---|---|
| Simple-fit NIST StRD table | Worst reported LRE: 11.9 |
| Full Gram + Cholesky fit path | Worst reported NIST LRE: 7.40 on Wampler1 (the documented gate is 7.0) |
| Inference kernels | t-quantile worst error 2.3e-10 and confidence-interval endpoint error 2.8e-10 versus SciPy in the recorded tests |
| CLI end-to-end check | Fit-to-confidence-interval comparison recorded at 1.1e-15 |
| Parser robustness | Two recorded fuzz runs: 29,687 cases total; four discovered CLI defects were fixed and regression-locked |

The numerical methods, test inputs, tolerances, and evidence artifacts are documented in `results/`, `docs/numerical_stability.md`, and the relevant ADRs. Re-run `make verify` before relying on the artifacts for a new release.

## Performance: measured, not marketed

The current evidence does **not** show a universal speed advantage over NumPy/SciPy.

- The pre-registered H1 comparison is recorded **RED**: NumPy wins the two q=8 cases; the assembly kernel wins one q=17, large, DRAM-resident case by 10.9%.
- The assembly-versus-intrinsics H2 comparison is recorded **GREEN** under its stated 5% q=8 criterion, with larger q=17 cases favoring the assembly path in the recorded benchmark.
- The multithreaded bandwidth H5 and fused-Gram G2 gates are recorded **RED**. The project keeps the failed hypotheses and their evidence rather than hiding them.

Machine-specific measurements and the reasoning behind these outcomes are in [`results/ladder.json`](results/ladder.json), [`results/machine.json`](results/machine.json), [`docs/perf-log.md`](docs/perf-log.md), and [`docs/adr/`](docs/adr/).

## Further reading

- [Documentation index](docs/README.md)
- [Architecture and call graph](docs/architecture.md)
- [Numerical stability and accuracy evidence](docs/numerical_stability.md)
- [Performance methodology](docs/performance.md)
- [Predict-then-measure log](docs/perf-log.md)
- [Architecture decision records](docs/adr/)
- [Generated results and plots](results/)

## Project governance

- [Contributing guidelines](CONTRIBUTING.md)
- [Security policy and private vulnerability reporting](SECURITY.md)

## License

This project is licensed under the **MIT License**. You may use, modify, distribute, and sublicense the project in accordance with the terms in [`LICENSE`](LICENSE).

Third-party dependencies, model weights, datasets, and other bundled assets may be governed by separate licenses. See their respective notices and terms.

## Repository metadata, releases, and deployment

- [GitHub About description and topic tags](.github/REPOSITORY_METADATA.md)
- [Release process](RELEASE.md) · [Changelog](CHANGELOG.md)
- [Deployment guide](DEPLOYMENT.md)
- [CI workflow](.github/workflows/)
- [Dependency update automation](.github/dependabot.yml)
