# Runbook — the full evidence chain, from data to README

One page that answers "how do I actually run all of this": every test that
touches real data, every benchmark, what each writes, and the rules for
promoting a number into `docs/` and `README.md`. Commands are taken from the
drivers themselves; the data URLs and the `make verify` / `make ladder` /
`make plots` chains were re-verified end-to-end on this content on
2026-11-27 (verify re-produced every committed test artifact byte-identically;
the heavy bench drivers are the exact ones that produced the committed
evidence). Read `AGENTS.md` §2 first — the single non-negotiable is:
**no number is typed into a doc unless a script produced it at the current
commit.**

## 0. Map: artifact → producer command

| Artifact (under `results/` unless noted) | Producer command | Runs in `make verify`? | Runs in `make repro`? |
| --- | --- | --- | --- |
| `pyramid-summary.json` | `tests/py/run_all.py` (pyramid) | yes | yes (via verify) |
| `nist-phase1.json` | `run_all.py` level 6 (4 datasets, simple fits) | yes | yes |
| `nist-phase2.json`, `nist-phase3.json` | `tests/py/test_phase2.py` (full `ols_fit` path; 11 datasets × 3 methods) | yes | yes |
| `binary-size.json` | `tests/py/freestanding_check.py` | yes | yes |
| `machine.json` | `make bench` → `bench/machine/characterize.py` | no | yes |
| `gram-bench-v3.json` / `gram-bench-v4.json` | `python3 bench/kernels/gram_bench_v3.py` / `..._v4.py` | no | no (manual) |
| `gram-bench-mt-study.json` | `python3 bench/kernels/gram_bench_mt_study.py` (30 reps/config) | no | no (manual) |
| `avx512-probe.json` | `python3 bench/kernels/avx512_probe.py [reps]` (stretch evidence) | no | no (manual) |
| `ladder.json` | `make ladder` (builds rungs + `bench/ladder/run_ladder.py`) | no | yes |
| `accuracy/kappa-sweep.json` | `python3 tests/py/kappa_sweep.py` (H4) | no | no (manual) |
| `e2e-1e7.json` | `python3 tests/py/e2e_1e7.py` (needs ~1.5 GB free in `/tmp`) | no | no (manual) |
| `fuzz-csv.json` / `fuzz-csv-seed1337.json` | `python3 tests/py/fuzz_csv.py [--seed S --budget B --out F]` | no | no (manual) |
| `mutation-phase1.json` (raw) | `python3 tools/mutate.py` (slow; see §7.5) | no | no (manual) |
| `mutation-phase3.json` (verdicts + survivor analysis) | manual analysis over phase-1 raw | — | — |
| `plots/*.png` (roofline, thread-scaling, ladder, kappa-sweep) | `make plots` → `tools/make_plots.py` (reads committed JSONs) | no | yes |
| `docs/perf-log.md` "Measurements" section | `make bench-report` → `tools/update_perflog.py` (regenerates; DO NOT hand-edit) | no | yes |

`gram-bench.json` (v1) is a **historical phase-2 artifact**: its producer was
replaced by v3/v4; it is kept only as the v1 comparison basis cited by
`gram-bench-v3.json` and ADR-0005/0012.

## 1. Host and toolchain requirements

- **CPU**: x86-64. SSE2 is the mandatory floor (the library dispatches to it);
  AVX2+FMA3 is the primary path and what all committed performance evidence
  was measured on. AVX-512 is probed (never required) by
  `bench/kernels/avx512_probe.py`.
- **OS**: Linux (the freestanding CLI uses raw x86-64 syscalls; the pthread
  shim targets Linux). CI runs `ubuntu-latest`.
- **Tools**: `nasm` (2.16.x used throughout), `gcc` (needs `-mavx2 -mfma` for
  the ladder/intrinsics code; 13.x/14.x verified), `make`, `git`, `python3`
  (3.12 verified) with `requirements.txt`: `numpy`, `scipy`, `mpmath`, and
  `matplotlib` (plots only, not needed by `make verify`).
- CI parity check: `.github/workflows/verify.yml` installs exactly `nasm` +
  `numpy mpmath scipy` and runs `make verify` — if your box can do that, it
  can run everything in this runbook.

```sh
# Debian/Ubuntu host setup
sudo apt-get install -y nasm build-essential python3-dev
python3 -m pip install -r requirements.txt
```

## 2. Get the code and build

```sh
git clone https://github.com/devansh1012007/linear_regression_assembly.git asm-ols
cd asm-ols
make harness        # libols.so + libols.a, CLI (libc + freestanding), 5 test binaries
```

Build outputs land only in `build/` (`build/lib`, `build/tests`, `build/cli`,
`build/bench`); the source tree stays clean (`.gitignore` enforces this).
`make` with no arguments is `make harness`. Verify the freestanding build
passed its two link-time gates (no dynamic section, NX stack) — the make
output prints `freestanding OK: ...`.

## 3. Data

### 3.1 NIST StRD (the only external real-world data)

The 11 datasets in `data/nist/*.dat` are the NIST/ITL **Statistical Reference
Datasets** for linear least squares (certified values embedded in each file).
Git is the distribution: they are committed, so nothing to download. Provenance
and refresh procedure (verified 2026-11-27 against the live NIST server):

```sh
# canonical source: https://www.itl.nist.gov/div898/strd/lls/ (Linear Least Squares)
# per-file raw URLs follow the pattern:
#   https://www.itl.nist.gov/div898/strd/lls/data/LINKS/DATA/<Name>.dat
for f in data/nist/*.dat; do
  name=$(basename "$f")
  curl -s "https://www.itl.nist.gov/div898/strd/lls/data/LINKS/DATA/$name" -o "/tmp/$name"
done
```

Byte-for-byte status of the committed copies: 7 of 11 (Filip, Longley,
Wampler1–Wampler5) are identical to the server. The other four (Norris,
Pontius, NoInt1, NoInt2) were committed with LF line endings while NIST serves
CRLF — content is identical after `\r\n` → `\n` normalization (verified:
Norris local 2591 B vs remote 2688 B, diff = exactly 97 CR bytes; all data and
certified values match). To reproduce the committed form exactly:

```sh
curl -s "https://www.itl.nist.gov/div898/strd/lls/data/LINKS/DATA/Norris.dat" \
  | tr -d '\r' > data/nist/Norris.dat     # same for Pontius, NoInt1, NoInt2
```

The parser (`tests/ref/ols_ref.py::parse_nist`) strips `\r` anyway, so either
line-ending style works for tests. Integrity check beyond bytes: the committed
`nist-phase1.json` / `nist-phase2.json` / `nist-phase3.json` embed the
certified values they verified against — if NIST ever disagrees, §4 fails,
not silently passes.

Datasets used per stage: **Norris, Pontius, NoInt1, NoInt2** (pyramid L6,
gate LRE ≥ 10); **all 11** through the full `ols_fit` path (phase 2/3
artifacts; Wampler1 is the binding case at worst LRE 7.40 against its 7.0
gate — the ONE number in the whole suite that sits below the old dream of
"everything ≥ 10", and it is documented, not hidden).

### 3.2 Synthetic data (all seeds fixed in-tree — no downloads)

- Kappa study (H4): `tests/ref/ols_ref.py::make_kappa_problem` — condition
  numbers swept 1e0…1e8 (see `tests/py/kappa_sweep.py`), mpmath as truth.
- E2E (G4): `tests/py/e2e_1e7.py` streams a synthetic 1e7 × 17 matrix to
  `/tmp/e2e_1e7.olsb` (~1.4 GB) with a fixed seed, then fits via the CLI and
  compares against a streamed NumPy pipeline. Needs ~1.5 GB free in `/tmp`.
- Fuzz (G4): `tests/py/fuzz_csv.py` generates its own CSV corpus from
  `--seed` (default 42) for a fixed wall-clock `--budget`. Committed runs:
  seeds 42 (`fuzz-csv.json`) and 1337 (`fuzz-csv-seed1337.json`, 23,956 cases).
- Your own data: CSV or `.olsb` binary — `scripts/to_olsb.py` converts
  CSV / .npy / .npz into the compact binary the CLI prefers:
  `python3 scripts/to_olsb.py data.csv --target y -o data.olsb`.

## 4. The verify chain (CI-equivalent, run this first, always)

```sh
make verify          # == CI: lint, build, all tests
```

What actually runs, in order (exit 0 = ALL GREEN):

1. **lint** — `tools/lint_contracts.py`: ABI/contract lint over all asm
   sources; a second pass `--check-src` runs at the end.
2. **C harness tests** (5 binaries, linked against the production lib):
   `test_abi` (clobber canary on every exported kernel, MXCSR/DF preserved),
   `test_guard`, `test_guard_full`, `test_guard_p2` (page-guarded reads
   n = 0…300, deliberate-overread must SIGSEGV), `test_upper_half` (dirty
   upper half detection via cold/warm timing).
3. **The pyramid** — `tests/py/run_all.py`, levels L1–L8:
   differential vs numpy/mpmath over 25 shapes × 4 byte-offsets × both ISAs;
   ABI probe on every export; guard pages; special values (NaN/Inf/denormal/
   huge/tiny/-0); properties (scale/shift/permutation, the adversarial
   1e9-offset vs mpmath); **NIST L6 → `results/nist-phase1.json` (gate:
   worst coefficient LRE ≥ 10)**; cross-ISA bounds; props suite. Then
   `cli_regression.py` (7 CLI cases incl. the 4 fuzz-found bug locks) and
   `freestanding_check.py` (bitwise parity fs-vs-libc CLI, 13 shared fields;
   writes `results/binary-size.json`). Writes `results/pyramid-summary.json`.
   Expected closing line: `PYRAMID: ALL GREEN`.
4. **Kernel/phase suites** — `test_gram.py`, `test_fit.py`, `test_qr.py`,
   `test_phase2.py` (writes `nist-phase2.json` and `nist-phase3.json`),
   `test_mt.py` (cross-thread bitwise + scaling; expected `mt gram: ALL OK`),
   `test_special.py` (exp/log/lgamma/ibeta vs mpmath, t/F identity, t-quantile
   vs scipy; expected `special: ALL OK`).

Runtime: ~8 s on a GitHub `ubuntu-latest` runner (verified in CI logs for
commit 10e0b0a); a few minutes on a throttled 2-vCPU dev sandbox. If you touch
any source, re-run this before anything else — nothing downstream is
meaningful if this is not green.

## 5. Real-data accuracy chain (beyond the pyramid's L6)

These are manual runs (not in `make verify`) that deepen the NIST story:

```sh
# full ols_fit path on all 11 datasets, three methods (chol / csne / qr)
# -> results/nist-phase2.json, results/nist-phase3.json  (also produced by make verify)
python3 tests/py/test_phase2.py

# H4: kappa sweep, gram_chol vs gram_csne vs qr, mpmath truth
# -> results/accuracy/kappa-sweep.json (gate: kappa* where plain chol degrades)
python3 tests/py/kappa_sweep.py
```

Read the verdicts from the JSONs, never from memory: the committed verdict is
H4 CONFIRMED with kappa\* = 1e6 (`gram_csne` holds QR-like accuracy through
kappa 1e6; plain `gram_chol` loses digits near 1e8). Any change to the
numerics stack (`src/core/chol.asm`, `qr.asm`, `stats.asm`) must re-run both.

## 6. Benchmark chain

**Predict first**: write the prediction into `docs/perf-log.md` BEFORE the
measurement (house rule; `update_perflog.py` appends the measured row after).

```sh
# (1) machine limits: FMA peak ladder, bandwidth ladder L1/L2/L3/DRAM
#     (1-thread + all-thread), clock calibration, roofline crossover p*
#     -> results/machine.json   [~2-5 min]
make bench

# (2) Gram kernel v3: 4 cases (q8/q17 DRAM, q32/q65 L2), 30 reps, CV policy
#     >3% flags instability -> results/gram-bench-v3.json   [~2 min]
python3 bench/kernels/gram_bench_v3.py

# (3) Gram kernel v4 + mt2 rungs (same methodology) -> gram-bench-v4.json
python3 bench/kernels/gram_bench_v4.py

# (4) H5 attribution study: 30 reps/config, per-thread streams, cgroup
#     evidence -> results/gram-bench-mt-study.json   [~10-20 min]
python3 bench/kernels/gram_bench_mt_study.py

# (5) baseline ladder: naive-O2/O3, intrinsics, asm-v3, numpy-BLAS
#     over 4 (n,q) cases -> results/ladder.json   [~3-5 min]
make ladder

# (6) stretch evidence only: AVX-512 probe (zmm vs ymm FMA + L1 load)
#     -> results/avx512-probe.json   [optional, needs AVX-512 host]
python3 bench/kernels/avx512_probe.py        # optional arg: reps (default 15)
```

Notes that keep this honest:

- **Re-running regenerates the committed artifacts.** The committed numbers
  were measured on one specific shared-KVM host (2 CPUs visible, no CFS quota,
  noisy neighbors; DRAM anchor drifts 16.2–18.9 GB/s run to run). On different
  hardware the absolute numbers WILL differ — that is expected and is exactly
  why `make repro` exists (the ladder's own note says: relative ordering is
  the sandbox claim; absolute claims belong to a bare-metal re-run).
- The ladder binaries (`build/bench/ladder_o2` / `ladder_o3`) are built by
  `make ladder` with `-mavx2 -mfma` (required by the intrinsics rung; without
  those flags gcc fails the build on the AVX ABI — verified). Both binaries
  contain all C rungs and differ only in `-O2` vs `-O3`.
- `ols_gram_mt` thread scaling is covered inside `test_mt.py` (bitwise
  cross-thread + 1/2/4-thread scaling) — the *performance* attribution lives
  in the mt-study artifact, not the test.
- FMA/bandwidth probes in `bench/machine/*.c` are compiled on the fly by
  `characterize.py` with `-march=native`; binaries land in `bench/machine/`
  (git-ignored).

## 7. G4 evidence chain (E2E, fuzz, freestanding, mutation)

```sh
# (1) end-to-end 1e7 x 16 fit through the CLI + .olsb path vs streamed numpy
#     -> results/e2e-1e7.json; needs ~1.5 GB free /tmp  [~2-4 min]
python3 tests/py/e2e_1e7.py

# (2) parser fuzzing, fixed budget, seeded
python3 tests/py/fuzz_csv.py                          # seed 42 -> results/fuzz-csv.json
python3 tests/py/fuzz_csv.py --seed 1337 \
       --out results/fuzz-csv-seed1337.json            # second committed corpus
# repro a failure verbatim (dumps the exact CLI invocation + input):
python3 scripts/replay_fuzz.py

# (3) ground-truth 3-way differential fs CLI vs libc CLI vs ctypes ols_fit
python3 tests/py/fs_differential.py

# (4) mutation testing (SLOW — rebuilds the lib per mutant, 34 mutants)
#     -> results/mutation-phase1.json (raw); verdicts in mutation-phase3.json
python3 tools/mutate.py
```

The freestanding checks (parity, link gates, `binary-size.json`) already run
inside `make verify` (§4). Mutation is the one expensive piece: budget it
last, and only when a kernel changed — score to beat is 28/34 = 0.8235 with
the 3 survivors documented (2 equivalents + 1 known test gap in `sums.asm`).

## 8. Evidence plots

```sh
make plots           # reads committed results/*.json, writes results/plots/*.png
```

Produced: `roofline.png` (bandwidth ceilings + FMA peak + kernels + p\*),
`thread-scaling.png` (mt 1t/2t vs ceilings), `ladder.png` (4 cases × 5
rungs), `kappa-sweep.png`. Needs `matplotlib`; requires nothing else, performs
no measurement — plots are strictly a view of committed JSONs, so a fresh
clone can `make plots` immediately (the artifacts are committed). If a plot
is missing a JSON, the script names the bench to run first.

## 9. Updating the record (perf-log → docs → README) — the discipline

This is the part most repos get wrong; ours is deliberately strict.

1. **Before measuring**: write the prediction row into `docs/perf-log.md`
   (append-only ledger: prediction, date, kernel, basis). A measurement
   without a pre-registered prediction is inadmissible as a verdict.
2. **After measuring**: `make bench-report` regenerates the machine-derived
   "Measurements" section of `docs/perf-log.md` from `results/machine.json`
   — that section is machine-written (`tools/update_perflog.py`); DO NOT
   hand-edit it.
3. **Read every number out of the artifact JSONs.** When updating
   `README.md`'s "Results" table or `docs/performance.md`, the chain is:
   run the bench → open `results/<artifact>.json` → cite the exact values
   AND name the artifact in the table/bullet. The README rule is printed in
   its own header: "generated from results/, never hand-typed".
4. **Verdicts**: each H1–H6 row in the README states the verdict, the
   artifact, and the honest caveat. Verdict flips (or any re-opened
   question) require an ADR under `docs/adr/` — never a silent edit; log
   the change in `docs/agent-comms.md` (append-only, cross-session).
5. **Audit**: claims edits get a fresh-context read-through — this repo
   shipped two auditor rounds (P9) that falsified 10 README/doc claims,
   all fixed with recomputed evidence. When you change measured numbers,
   re-audit at least the rows you touched, and grep the docs for the old
   value before committing.
6. **New artifacts**: add the row to the table in `docs/README.md` §Results
   (artifact, producer, content) and to the map in this runbook §0.

## 10. Delivery chain (branch → PR → CI → merge)

```sh
git checkout -b <branch>
# ... work, run `make verify` until ALL GREEN ...
git commit -am "<what + why, evidence named>"
git push -u origin <branch>
# open the PR (web UI or API), then:
# poll check-runs on the PR tip; MERGE ONLY when every conclusion is success
# (this repo: two runs per tip — push + pull_request events)
# after merge: verify origin/main tip is the merge SHA, delete the branch.
```

CI is exactly `make verify` (§4) — local green implies CI green. One
operational gotcha learned the hard way on this project: GitHub's git
smart-HTTP endpoint rejects `http.extraHeader="Authorization: token …"`
(401 → a headless push dies asking for a username) but accepts credential
Basic auth — put the PAT in `~/.git-credentials` with
`git config --global credential.helper store` instead of a header. Before
merging, poll the tip's check-runs and merge ONLY when every conclusion is
`success` and the count is > 0 (this repo's workflow fires twice per tip —
push + pull_request events). After merging, confirm `origin/main`'s tip is
the merge SHA, then delete the feature branch. A guarded merge script used
by this project's maintainers (PAT → push → open PR → poll → merge-if-green
→ post-merge verify) lives outside the repo in the delivery workspace;
the essential guard, verbatim:

```sh
SHA=$(git rev-parse <branch>)     # tip of the PR head
curl -s -H "Authorization: token $GITHUB_TOKEN" \
  -H "Accept: application/vnd.github+json" \
  "https://api.github.com/repos/<owner>/<repo>/commits/$SHA/check-runs" \
  | python3 -c "import json,sys; d=json.load(sys.stdin); \
      n=d['total_count']; ok=sum(1 for r in d['check_runs'] \
      if r.get('conclusion')=='success'); \
      print(f'{ok}/{n} green'); sys.exit(0 if n>0 and ok==n else 1)" \
  && curl -s -X PUT -H "Authorization: token $GITHUB_TOKEN" \
       -H "Accept: application/vnd.github+json" \
       "https://api.github.com/repos/<owner>/<repo>/pulls/<N>/merge" \
       -d '{"merge_method": "merge"}'
```

## 11. One-shot full re-run (the "prove it on your machine" chain)

```sh
make clean && make repro     # verify + bench + bench-report + plots + ladder
python3 bench/kernels/gram_bench_v3.py && python3 bench/kernels/gram_bench_v4.py
python3 bench/kernels/gram_bench_mt_study.py
python3 tests/py/kappa_sweep.py
python3 tests/py/e2e_1e7.py
python3 tests/py/fuzz_csv.py
python3 tools/mutate.py          # optional, slow
```

`make repro` alone regenerates: machine.json, the perf-log measurements
section, all four plots, ladder.json, plus everything `make verify` writes.
The manual commands cover the artifacts intentionally left out of `repro`
(bench drivers with long wall times and dedicated host requirements). On
completion, walk §9 for every artifact whose numbers differ from the
committed versions.

## 12. Known host caveats (read before comparing your numbers)

- Committed performance evidence is from a shared, 2-CPU-visible KVM sandbox:
  no CFS quota (falsified by measurement: `cpu.cfs_quota_us = -1`, zero
  throttle events), but noisy neighbors. DRAM anchors drift 16.2–18.9 GB/s
  between runs — always cite which anchor a percentage uses.
- H5 (thread efficiency) is kernel-attributed, not host-attributed: the
  gate needs 14.20 GB/s/thread, one stream thread demonstrably reaches
  17.74, the kernel delivers 3.58 (~4× per-thread shortfall). A bare-metal
  re-run re-measures it but is not expected to flip the verdict
  (ADR-0012 re-open conditions; tested by the AVX-512 probe: 1.84× FMA
  but only 1.23× L1 load — the ~2× load condition was NOT met).
- The e2e-1e7 test allocates ~1.4 GB in `/tmp` — clean up or raise tmpfs
  limits on small hosts.
- Filip (n=82, p=11) is refused at fit level by design (rank/conditioning
  guard); its raw-kernel LRE 7.11 evidence lives in the P3.x commit messages
  by explicit decision, not in a committed artifact.
