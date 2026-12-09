# Contributing to asm-ols

This project is a low-level numerical library. Contributions should be backed by reproducible correctness evidence and must preserve the public ABI and the separation between production objects and test-only code.

## Before opening a pull request

For changes to public interfaces, numerical algorithms, CPU dispatch, or performance gates, open an issue or design note first. Keep changes focused and update the relevant ADR, performance log, and result artifacts.

## Local verification

The canonical project gate is:

```bash
make verify
```

For performance-sensitive changes, characterize the machine and run the benchmark/reproduction targets:

```bash
make bench
make repro
```

Record CPU model, compiler/toolchain versions, build mode, and benchmark command. Do not compare measurements from different hosts as though they were directly interchangeable.

## Correctness expectations

- Preserve the public C ABI and calling-convention guarantees.
- Add guard-page and ABI coverage for new memory or register behavior.
- Test numerical paths against independent references and documented tolerances.
- Keep test-only probes and adapters out of production libraries.
- Document precision, rank, conditioning, and unsupported-input behavior.
- Report negative benchmark outcomes and falsified hypotheses as faithfully as positive ones.

## Pull request checklist

Describe the numerical or systems problem, algorithmic choice, ABI implications, test commands, result artifacts, and any performance regression or limitation. A benchmark improvement without correctness evidence is not sufficient.