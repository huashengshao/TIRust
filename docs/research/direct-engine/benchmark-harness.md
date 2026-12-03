# Benchmark harness notes (for the new direct numerical recursion engine)

Author: benchmark-harness subagent, 2026-10-30. Repo: `/shared/external/iregi/iregi-rust` (HEAD `2d970ec`,
branch `main`, remote `https://github.com/huashengshao/iregi-rust.git`). Nothing in the repo was modified.
Scratch artifacts: `/tmp/claude-1134/-shared-external-iregi/51459884-d9a1-4d95-b1cf-eefdc021c0f5/scratchpad/notes/scratch-benchmark-harness/`
(abbreviated `$S` below).
*[Note, 3 Dec 2026: the scratch scripts were later copied next to this note, in `harness-scratch/`. The raw timings
`prelim-cpu152.jsonl` moved to huashengshao/iregi-rust-evidence at the same path
([f968257](https://github.com/huashengshao/iregi-rust-evidence/blob/f968257/docs/research/direct-engine/harness-scratch/prelim-cpu152.jsonl)).]*

## 0. Key findings (TL;DR)

1. **There are no archived original-IREGI timings for the 18 opening inputs.** The repo has only IREGI reference
   *arrays*, taken from a quad-precision (kind=16) IREGI build with no timing. The old paired Rust/IREGI
   harness (`validation/benchmark/run.py`) only covers bubble/triangle rank 0-3 families. The opening tables state
   "No cross-session IREGI/COLLIER speed ratio is inferred".
2. **The prebuilt binaries are still present and runnable now** (I checked their hashes and ran smoke tests):
   - original IREGI binary64 timing driver `target/benchmark/iregi-benchmark`, sha256 `4c2241f6…d389`. This
     matches `target/benchmark/reference-build.json`, and the driver source `validation/benchmark/driver.f90` is unchanged (`f58a1d1b…`).
   - IREGI objects `target/reference/objects/*.o` + repaired `target/reference/patched/funlib.o`; I relinked a new
     generalized driver from them in 0.7 s (`$S/iregi-benchmark-general`).
   - COLLIER wrapper `target/reference/collier/opening-double-build001/collier-opening-double`, sha256
     `0c1cc996…76d0` (= receipt). Library `target/reference/collier/build-attempt001/source/libcollier.a`, modules in
     `…/source/modules`. I also relinked a batch-capable variant (`$S/collier-batch`) in about 1 s.
   - old TIRust frozen example `target/opening-double-20261026/opening_double`, sha256 `6e076087…7c1f` (= receipt).
     It ran N3R2 in this session at 1.32 ms/call (plan 69 ms, workspace 1.13 s).
3. **Preliminary same-CPU (CPU 152, a core with no SMT sibling online) IREGI + COLLIER timings for all 18 inputs**
   are in [`prelim-cpu152.jsonl`](https://github.com/huashengshao/iregi-rust-evidence/blob/f968257/docs/research/direct-engine/harness-scratch/prelim-cpu152.jsonl) and in the table in §7. COLLIER reproduced its archived CPU-18 means to within
   about 3%, so CPU 152 is a good quiet core. **Original IREGI f64 (IBP) gets every one of the 18 inputs right**, including
   the two N4R6 dot2/dot3 rows that TIRust f64 refuses: E/A is 7.8e-14 and 9.9e-14 at about 15 ms and 18.5 ms. IREGI PV/Hybrid:
   N2R6 hits Fortran `STOP` ("ERROR:out of range of pave_UV", exit code 0, no RESULT). N3R6/N4R6/N6R6 give E/A of about 2e-3 to 6e-3, and N5R6 PV is unstable.
4. Rough gaps (old TIRust from 26 Oct on CPU 18, vs today's prelim; **not a displayable ratio**, because the sessions differ):
   N3R2 TIRust 1309 µs vs IREGI 25 µs (PV) vs COLLIER 8.3 µs. N4R6 11.3 ms vs 12.5 ms vs 0.27 ms. N6R6 419 ms vs 205 ms (IBP) vs
   COLLIER nonfinite. TIRust already beats IREGI on N5R5/N5R6 (5.4 / 13.0 ms vs 8.9 / 49 ms).
5. PDF rebuild: `typst compile --root . --creation-timestamp 1792972800 docs/benchmark.typ OUT.pdf` was **byte-identical**
   to the committed `docs/benchmark.pdf` (71 pages, typst 0.15.1, about 1 s). The opening tables are driven by `results.json` key
   `opening_double_precision_examples.snapshot` (benchmark.typ:110, 484).
6. The report has a sealing layer. `docs/data/report-validation.json` → `report_artifacts` hashes
   `docs/benchmark.typ`, `docs/benchmark.pdf`, `docs/data/results.json`, **`HANDOFF.md`, `README.md`** and others.
   `scripts/check-benchmark-report.py` fails after any edit to these unless the proof is resealed. `results.json` is
   append-only: the raw JSON spelling of all 486 existing top-level members must survive (see §9).

## 1. Environment

```bash
cd /shared/external/iregi/iregi-rust
source .local/tirust-current-toolchain-roots/env.sh; source scripts/env.sh; source .local/symbolica-license.env 2>/dev/null
ulimit -s 65536; export RUST_MIN_STACK=67108864 RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```
(Only `scripts/env.sh` puts python3/typst/gfortran on PATH. `$S/env.sh` does all three sources plus the `cd`.)

CPU topology: AMD EPYC 9754, 2 sockets × 128 cores × SMT2, but only CPUs 0-383 are online. **CPUs 128-255 have no
online SMT sibling**; the siblings of 0-127 are 256-383, so for example 377's sibling is 121. Pin benchmarks to an idle CPU in **150-255**.
A 3 s /proc/stat sample showed CPUs 152, 168, 172-174, 178, 180, 201 at 0-1% busy. Host load average is about 130-170.
Previous campaigns used CPU 18 (sibling 274); don't reuse it.

## 2. The 18 opening inputs

Source of truth: `validation/benchmark/opening-rank6-20261026/inputs.json` (sha256 `a0655111…a43a`, generated by
`make-inputs.py` there from `validation/highpoint-seven-point-current-cargo/fixture.json` sample 0). The binary64 campaign
copy `validation/benchmark/opening-double-20261026/inputs.json` (sha `5ff2278f…9659`, from its `make-inputs.py`) adds
precision/candidate fields only.

Kinematics ("E family"). Metric (+,−,−,−), time-first. Every value is an exact dyadic rational string and is exactly
representable in f64. Take the first N propagators of:

| i | shift p_i (t,x,y,z) | m_i² (re,im) |
|---|---|---|
| 1 | (0,0,0,0) | (1,0) |
| 2 | (0,1,0,0) | (2,0) |
| 3 | (0,0,1,0) | (3,0) |
| 4 | (0,0,0,1) | (4,0) |
| 5 | (1/2,0,0,0) | (2,0) |
| 6 | (0,1,1,0) | (3,0) |

Scale μ = 3 (the scale itself, not μ²). Denominators are (q+p_i)² − m_i² + i0, with powers ν_i and D = 4 + 2h − 2ε. The numerator is the
4-dimensional Cartesian monomial q^α. Every call requests **all cumulative moments |α| ≤ R** (count C(R+4,4)) × 4 Laurent slots.
Dots always sit on the **first** propagator.

| id | table | N | R | powers | h | moments | alg (old TIRust) | requested_bits (f64 campaign) |
|---|---|---|---|---|---|---|---|---|
| ordinary-n1-r0 | ordinary | 1 | 0 | [1] | 0 | 1 | Hybrid | 53 |
| ordinary-n1-r6 | ordinary | 1 | 6 | [1] | 0 | 210 | Hybrid | 53 |
| ordinary-n2-r1 | ordinary | 2 | 1 | [1,1] | 0 | 5 | Hybrid | 53 |
| ordinary-n2-r6 | ordinary | 2 | 6 | [1,1] | 0 | 210 | Hybrid | 53 |
| ordinary-n3-r2 | ordinary | 3 | 2 | 1×3 | 0 | 15 | Hybrid | 53 |
| ordinary-n3-r3 | ordinary | 3 | 3 | 1×3 | 0 | 35 | Hybrid | 53 |
| ordinary-n3-r6 | ordinary | 3 | 6 | 1×3 | 0 | 210 | Hybrid | 53 |
| ordinary-n4-r4 | ordinary | 4 | 4 | 1×4 | 0 | 70 | Hybrid | 53 |
| ordinary-n4-r6 | ordinary | 4 | 6 | 1×4 | 0 | 210 | Hybrid | 53 |
| ordinary-n5-r5 | ordinary | 5 | 5 | 1×5 | 0 | 126 | Hybrid | 39 |
| ordinary-n5-r6 | ordinary | 5 | 6 | 1×5 | 0 | 210 | Hybrid | 39 |
| ordinary-n6-r6 | ordinary | 6 | 6 | 1×6 | 0 | 210 | Hybrid | 39 |
| extended-n1-r6-dot2 | extended | 1 | 6 | [2] | 0 | 210 | Ibp | 53 |
| extended-n2-r2-dot2 | extended | 2 | 2 | [2,1] | 0 | 15 | Ibp | 53 |
| extended-n3-r4-dot2 | extended | 3 | 4 | [2,1,1] | 0 | 70 | Ibp | 53 |
| extended-n4-r6-dot2 | extended | 4 | 6 | [2,1,1,1] | 0 | 210 | Ibp | 53 |
| extended-n4-r6-dot3 | extended | 4 | 6 | [3,1,1,1] | 0 | 210 | Ibp | 53 |
| extended-n3-r2-h1 | extended | 3 | 2 | [1,1,1] | 1 | 15 | Ibp | 53 |

requested_bits b means the TIRust internal admission target is 2^(19−b): 53 → 2^-34, and 39 → 2^-20 ≈ 9.5e-7. COLLIER requests 1e-6 for
the high three rows and 1e-10 for the others. COLLIER can only take the 12 ordinary rows, because its public tensor API has no powers or dimension-shift input.

Per-case JSON (`cases[i].driver_request`) holds `id, n, rank, powers, dimension_shift, algorithm, numeric_type, working_bits,
requested_bits, samples:[{shifts:[[t,x,y,z] strings], masses_squared:[[re,im] strings], mu:"3"}], warmup, repeats,
iterations, target_block_ns, maximum_iterations`. The opening-double copy adds `candidates:[{id, request}]`, which adds
`master_policy` ("NativeF64Abc" | "Symbolica") and `postconstruction_profiling`.

TIRust packs this into `KinematicsBatch{rows, components:1, values}` with **5N+1 complex values per row**, in this order: 4N shift
components (row-major p_1(t,x,y,z), p_2…, imag 0), then N complex m², then μ (imag 0)
(`crates/iregi-rust/examples/opening_double.rs:171-198`; the same layout is in `kernel_benchmark.rs`).

## 3. Reference arrays: location, format, ordering, normalization

**Primary reference used by every opening comparison:** `validation/benchmark/opening-rank6-20261026/cases/<id>/result.json` →
`first_output` (`final_output` is identical). This is the previous TIRust output, independently admitted against original-IREGI
**quad** IBP arrays in all 8,968 complex fields at a mixed 1e-10 tolerance (max 2.714e-13). See `reference-comparison.json`
(sha `5d72855e…`), produced by `compare-reference.py`.
- `first_output.basis`: list of [t,x,y,z] exponents. Order: rank blocks ascending; inside a block the t exponent descends, then x,
  then y, and z is the remainder. Rank 2 is `00,01,02,03,11,12,13,22,23,33` (`compare-reference.py::basis`, and the
  `degrees()` helpers in `run.py:197` and `collier/run.py:133`). This matches IREGI's native order with `ML5_CONVENTION=.true.`
  (unweighted raw monomials, no multinomial weights) and COLLIER's (nt,nx,ny,nz) loop.
- `first_output.laurent_order = ["UV single","IR single","IR double","finite"]` (IREGI's `uv1, ir1, ir2, finite`).
- `first_output.lanes[0].values`: flat list of length 4·M. **Index = 4·moment + slot.** Each entry is `[re, im]`, and each part is
  `{"exact_rational": "p/q", "finite": bool, "negative_sign": bool, "working_bits": int}`. Decode with `Fraction(exact_rational)`.
- `convention: "IregiNative"`, `tensor_weights: "Components"`, `components: 1`. Status `Success`.
- Precision of the references: ordinary N1-N4 are f64 TIRust Hybrid outputs (53 bits, agreeing with quad IREGI to ≤ 1e-13 mixed).
  N5/N6 ordinary and all six extended rows are Symbolica `Float` 128-bit (Hybrid / Ibp) outputs. Many fields are exactly zero:
  IR slots are 0 on this IR-finite family, plus symmetry zeros. For example, N3R2 has 48 of 60 fields with both parts zero.
- Original quad-IREGI raw arrays (decimal text, `poles` uv1/ir1/ir2/finite) live in hash-pinned capsules
  `validation/quad-original-iregi-{small-n-rank7,generalized-rank7,positive-rank-anchors,rank7-adjudication,low-n-rank6-dot-triple}/payload.tar.gz`.
  The per-row mapping is in `opening-rank6-20261026/independent-timing-boundary-and-fixture-review.json` → `fixture_rows[*].reference_*`.
  `compare-reference.py` extracts them. They are not needed for E/A.

**Native IREGI normalization vs COLLIER** (COLLIER driver `collier/driver.f90:39-40, 396-416`, with μ_UV² = μ_IR² = μ² and Δ_UV = Δ_IR = 0):
`slot UV = iπ²·T_uv`, `IR1 = IR2 = 0`, `finite = iπ²·(T − (γ_E + ln π)·T_uv)`. Here T and T_uv are COLLIER's tensor and UV-coefficient
arrays for Aten/Bten/Cten/Dten/TNten. A scaleless bubble in native IREGI has UV +iπ² and IR1 −iπ² (`validation/reference/README.md`).

## 4. Accuracy metric E/A (documented "array-relative error")

From `opening-double-20261026/run.py:152-189` (`accuracy()`) and `collier/run.py:157-199` (`inspect_array()`):

- weight `w_j = μ^(d_j + 4 + 2h − 2·Σν_i)`, where d_j = Σα of moment j (COLLIER uses d+4−2N, which is the same for ordinary rows)
- `E = max_j |x_j − x_j^ref| / w_j` and `A = max_j |x_j^ref| / w_j`, with j running over **all moments × all 4 Laurent slots**
  (complex modulus)
- `δ_rel = E/A` (if A = 0, the result is 0 when E = 0 and undefined otherwise). The computation is done in exact `Fraction`s on the represented binary values, as squared quantities, with a sqrt at the end.
- Also retained: the mixed metric `max_j |x−x^ref|² / max(w_j², |x^ref|²)` (sqrt is reported), and booleans `≤1e-6`, `≤1e-3`.
- The old 1e-10 gate in `compare-reference.py` uses `natural_scale_squared = max(1, μ², |m²|, |s_ij|) = 9`, which for this family is the same as μ² = 9.
- Selection policy ("optimistic"): fastest mean among candidates that give a complete finite array with E/A ≤ 1e-3. If none qualifies,
  the fastest diagnostic is shown amber with "Refused output · diagnostic timing" and "accuracy unavailable". Refused lanes stay `null` and are
  never zero-filled. Nonfinite fields are counted, and any finite-subset error is diagnostic only.
- Ready-made helper: `$S/smoke_iregi.py::ea(case, moments)`, where `moments[m][slot] = [re, im]` (floats or strings). It reads the
  reference from the path above and returns E/A as a float.

## 5. Existing timings for these inputs

**TIRust (old engine)**: `validation/benchmark/opening-double-20261026/summary.json` (combined) / `tirust-summary.json`.
Recorded 2026-10-26 on CPU 18 with the frozen binary above. Example `crates/iregi-rust/examples/opening_double.rs`. Timing scope: one
`Instant` around each `workspace.reduce_batch(&batch)` call, **with the profiler enabled** (it needs `last_profile()`, line 287;
it errors "profile missing" if profiling is off). Excluded: plan/workspace/first call/warmup/checks/IO. N≤4 runs 3 warmups and
11 blocks, with the per-block call count calibrated from the last warmup to 30 ms (cap 10,000). N≥5 runs 1 warmup and 5 one-call blocks. Stats are
mean/median/min/max/stdev/SE over the block means (`run.py:140`). Selected values (µs, mean ± SE; prep times in s):

| id | cand | total µs | SE | E/A | plan s | workspace s | first call ms |
|---|---|---|---|---|---|---|---|
| n1r0 | native-abc | 0.966 | 0.002 | 0 | 0.006 | 0.90 | 0.31 |
| n1r6 | symbolica | 60.08 | 1.73 | 0 | 0.03 | 0.92 | 0.14 |
| n2r1 | native-abc | 6.70 | 0.19 | 4.4e-16 | 0.005 | 0.83 | 0.16 |
| n2r6 | symbolica | 1485 | 23 | 0 | 0.30 | 3.76 | 2.2 |
| n3r2 | native-abc | 1309 | 1.4 | 4.0e-15 | 0.017 | 1.04 | 4.1 |
| n3r3 | native-abc | 1450 | 4.9 | 4.0e-15 | 0.04 | 1.14 | 3.8 |
| n3r6 | native-abc | 5651 | 20 | 4.0e-15 | 1.54 | 5.99 | 8.0 |
| n4r4 | symbolica | 1522 | 31 | 0 | 0.58 | 6.20 | 2.3 |
| n4r6 | native-abc | 11256 | 35 | 1.7e-14 | 7.90 | 37.4 | 11.7 |
| n5r5 | symbolica | 5388 | 13 | 6.3e-12 | 10.7 | 7.6 | 5.7 |
| n5r6 | symbolica | 12952 | 16 | 2.5e-11 | 12.9 | 16.6 | 13.8 |
| n6r6 | symbolica (AffinePower) | 419120 | 969 | 1.2e-11 | 24.8 | 85.2 | 119520 |
| ext n1r6dot2 | native-abc | 69.66 | 0.88 | 4.2e-16 | 0.02 | 0.86 | 0.14 |
| ext n2r2dot2 | native-abc | 71.44 | 0.31 | 5.5e-16 | 0.006 | 1.01 | 0.30 |
| ext n3r4dot2 | native-abc | 1552 | 16 | 7.0e-15 | 0.09 | 1.45 | 2.3 |
| ext n4r6dot2 | pv-permuted (REFUSED) | 26117 diag | 54 | n/a | 7.1 | 35.2 | 27.3 |
| ext n4r6dot3 | pv-permuted (REFUSED) | 25511 diag | 111 | n/a | 7.2 | 36.8 | 27.4 |
| ext n3r2h1 | native-abc | 127.9 | 0.35 | 1.7e-14 | 0.016 | 1.03 | 0.66 |

**COLLIER 1.2.10**: `validation/benchmark/opening-double-20261026/collier/summary.json` (rows: `timing_us{mean,median,stddev,
standard_error,confidence_95_half_width_student_t,min,max}`, `array_relative_error`, `nonfinite_complex_fields`,
`selected_candidate`, `mode`, `all_candidate_attempts`, …). There are 32 public-option candidates (`collier/run.py:101 candidates()`):
COLI(1) or DD(2) × tensor threshold 6/7 (N6 only) × argument permutation 0/1 (N≥5); DD is excluded for N5R6. The protocol is:
preflight CHECK (pole probes Δ_UV/Δ_IR variations), pilot (3 warmups + 1 call) → iterations = ceil(30 ms / pilot) capped at 1e6,
then timed (3 warmups + 11 blocks), then postflight CHECK. Timer scope covers per-root `InitEvent_cll`, invariant prep, the public tensor call (with masters), and
normalization/gathering into the IREGI-native array. Diagnostics and finite scans are outside the timer. Captured on CPU 18 in 16.7 s total.
Selected means (µs): n1r0 0.381, n1r6 4.367 (DD), n2r1 1.089, n2r6 8.36 (DD), n3r2 8.20, n3r3 10.45, n3r6 49.97,
n4r4 48.97, n4r6 261.9, n5r5 293.3, n5r6 1051.8 (perm1), n6r6 2819 (195 nonfinite fields, diagnostic only).
The earlier `validation/benchmark/opening-collier-20261026/` campaign is historical (COLI only, strict 1e-10 gate, 100 ms blocks).

**Original IREGI**: none archived for these inputs (verified by grep; the HANDOFF and README say so too).

## 6. Original IREGI: limits, build and run

Original sources: `/shared/external/iregi/references/madgraph/vendor/IREGI/src` (read-only). Reference build (already present):
`bash scripts/build-reference.sh` → `validation/reference/build.py`. Its outputs are `target/reference/{objects/*.o,*.mod, patched/funlib.{f90,o},
iregi-reference, iregi-reference-original, provenance.json}`. Flags are `-O3 -fPIC -std=legacy -fallow-argument-mismatch`, gfortran 15.2.0.
The only patch is the factorial_pair table (`validation/reference/factorial_pair.patch`), which is needed by `general_ti_reduce`.

**Limits** (`global.f90:6` `MAXRANK_IREGI=7, MAXNLOOP_IREGI=7, MAXINDICES_IREGI=10`; `ti_reduce.f90:118-123`,
`gti_reduce.f90:79-98`):
- n_eff = N − #(propagators with |p_i| < 1e-10) must be **< 7**. With zero-origin routing that means N ≤ 7. Rank ≤ 7.
- Powers 1..10. The dimension shift `idim = d−4+2ε` must be **even** (`idim = 2h`); odd values hit `STOP`. Powers ≠ 1 or idim ≠ 0 require
  `general_ti_reduce`, which needs real masses and **a zero first shift**. The ordinary `tensor_integral_reduce` requires unit powers and h = 0.
- Modes 0 = IBP, 1 = PV, 2 = Hybrid (PV → IBP). The general API uses PV coefficients for any nonzero mode.
- Failure modes: Fortran `STOP` exits with **code 0 and no RESULT** (for example PV/Hybrid on N2R6: "ERROR:out of range of pave_UV").
  So **use one process per (input, mode)** and treat a missing RESULT as failure. `stable=false` means the lane cannot be used.

**Existing timing driver** `validation/benchmark/driver.f90` → `target/benchmark/iregi-benchmark`, built by
`validation/benchmark/build_reference.py`. Careful: that script *overwrites* `target/benchmark/iregi-benchmark` and `reference-build.json`, so
build new copies elsewhere. Link command:
```bash
R=target/reference; OBJS=$(ls $R/objects/*.o | grep -v -E '/(driver|factorial_table|funlib)\.o$')
gfortran -O3 -std=legacy -fallow-argument-mismatch -J OUTDIR -I $R/objects DRIVER.f90 $OBJS $R/patched/funlib.o -o OUTDIR/BIN
```
Wire protocol (stdin; banner then `READY IREGI_BENCHMARK_V1`):
```
BENCH id mode n rank mu batch warmup repeats iterations        (batch ≤ 4096, one common mu per batch)
p0 p1 p2 p3 (m2re,m2im)                                         (n rows per lane, lane-major)
...
QUIT
```
→ `RESULT {"id","stable","clock_ticks_per_second","total_ns":[per-call mean of each repeat block],"lanes":[{"status":"success"|"unstable","moments":[[[re,im]×4] × C(R+4,4)]}]}`.
Each repeat block times `iterations` complete batches. Per lane this covers mass-reference setup, `tensor_integral_reduce` (or `comp_…` for complex masses),
a finiteness check and `IREGI_FREE_PS`. `INITIREGI(.true.,2,1d-12)`, `ONSHELL_IREGI=.false.`, `ML5_CONVENTION=.true.` and `MU_R_IREGI=mu`
are set per request, outside the timer. Output moments are the final evaluation's array, in the same order and slots as the reference.

**Generalized timing driver (new, scratch prototype)**: `$S/driver_general.f90`, built as `$S/iregi-benchmark-general` with the command above.
Its header is `BENCH id api mode n rank idim mu batch warmup repeats iterations`, where `api` is `tensor`|`general` and `idim = 2h`. Rows are
`p0 p1 p2 p3 (m2re,m2im) power`. The output format is the same. It was verified on all 6 extended rows plus N3R2 (general and tensor give the same E/A).

Smoke and prelim runner scripts: `$S/smoke_iregi.py`, `$S/smoke_iregi_general.py`, `$S/prelim_iregi_collier.py`.

## 7. Preliminary same-session IREGI + COLLIER timings (CPU 152, 2026-10-30, NOT archival)

[`prelim-cpu152.jsonl`](https://github.com/huashengshao/iregi-rust-evidence/blob/f968257/docs/research/direct-engine/harness-scratch/prelim-cpu152.jsonl). Protocol: pilot (3 warmups + 1 call) → iterations = ceil(20 ms / pilot); then 3 warmups + 7 blocks. The table shows the median of the block means (µs);
SE was ≤ 1% in every case. E/A is against the §3 reference. COLLIER used the archived selected option.

| id | IREGI IBP | IREGI PV | IREGI Hybrid | best eligible IREGI | COLLIER (archived CPU18) |
|---|---|---|---|---|---|
| n1r0 | 1.008 | 0.823 | 0.876 | 0.82 PV | 0.383 (0.381) |
| n1r6 | 32.7 | 23.9 | 23.8 | 23.8 Hyb | 4.54 (4.37) |
| n2r1 | 4.99 | 3.11 | 3.18 | 3.11 PV | 1.11 (1.09) |
| n2r6 | 386 | STOP | STOP | 386 IBP | 8.56 (8.36) |
| n3r2 | 61.3 | 25.4 | 26.0 | 25.4 PV | 8.32 (8.20) |
| n3r3 | 154 | 70.1 | 69.8 | 69.8 Hyb | 10.5 (10.45) |
| n3r6 | 2776 | 2369 (E/A 1.9e-3) | 2327 (1.9e-3) | 2776 IBP | 51.9 (50.0) |
| n4r4 | 1331 | 536 | 533 | 533 Hyb | 50.3 (49.0) |
| n4r6 | 12542 | 10246 (6.2e-3) | 10272 (6.2e-3) | 12542 IBP | 269 (262) |
| n5r5 | 12707 | 8925 | 9057 | 8925 PV | 307 (293) |
| n5r6 | 49268 | unstable | 50602 | 49268 IBP | 1069 (1052) |
| n6r6 | 204771 | 123324 (5.9e-3) | 121411 (5.9e-3) | 204771 IBP | 1863 unstable (2819 diag) |
| ext n1r6dot2 | 36.4 | – | – | IBP (general) | outside API |
| ext n2r2dot2 | 27.8 | – | – | | |
| ext n3r4dot2 | 549 | – | – | | |
| ext n4r6dot2 | 15296 (E/A 7.8e-14) | – | – | | |
| ext n4r6dot3 | 18524 (9.9e-14) | – | – | | |
| ext n3r2h1 | 80.7 (1.1e-14) | – | – | | |

IREGI IBP E/A across ordinary rows: ≤ 1e-14 for N ≤ 4, 9.7e-12 for N5R5, 3.7e-11 for N5R6, 1.8e-11 for N6R6. This sets a realistic f64 accuracy target
for the new engine: E/A ≲ 1e-13 for N ≤ 4 and ≲ 1e-10 for N5/N6.

## 8. How to rerun COLLIER

Existing archived runner (single-lane, 32 candidates, writes under `target/` only, and refuses to overwrite an existing directory):
```bash
python3 validation/benchmark/opening-double-20261026/collier/run.py \
  --binary target/reference/collier/opening-double-build001/collier-opening-double \
  --binary-sha256 0c1cc996fdbbb2a21ad33eda9a84172f27639802cc35cbf53f0c049b009c76d0 \
  --inputs validation/benchmark/opening-double-20261026/inputs.json \
  --output target/<new-dir>/collier-capture001 --cpu <152..255> --quiet-note '<text>'
python3 validation/benchmark/opening-double-20261026/collier/independent_check.py --capture <capture dir> --output <review.json>  # saved-data Decimal100 replay
python3 validation/benchmark/opening-double-20261026/collier/summarize.py --capture <capture dir> --review <review.json> --output <summary.json> [--qualification q.json]
```
The runner imports `validation/benchmark/run.py`'s `Process` class (transport) through importlib. `--timeout 60` applies per request and `--cohort-timeout 600` overall.
COLLIER wire: `BENCH|CHECK id mode n rank mu batch warmup repeats iterations reqacc critacc tenred argperm` followed by the n rows
`p0 p1 p2 p3 (m2re,m2im)`. It requires a zero first shift, positive real masses, and the bound min m² − max(s_ij⁺)/2 > 0. The archived driver enforces `batch == 1`
(`driver.f90:63`). For batch-32, use the one-line variant `$S/collier_driver_batch.f90` (`batch<1.or.batch>4096`), which I linked and smoke-tested at batch 4:
```bash
C=target/reference/collier/build-attempt001/source
gfortran -O3 -std=legacy -fallow-argument-mismatch -Wtabs -J OUTDIR -I $C/modules DRIVER.f90 $C/libcollier.a -o OUTDIR/collier-batch
```
Inside a batch, COLLIER loops over lanes and calls the scalar API per lane, so batch throughput is the sum of the scalar calls.

## 9. Report: typst, results.json keys, sealing

- Rebuild the canonical PDF: `bash scripts/build-benchmark-report.sh`. It runs `typst compile --creation-timestamp <ts> docs/benchmark.typ docs/benchmark.pdf`,
  where ts is midnight UTC of `results.json["rank6_current_report_updated_on"]` (else `report_updated_on`, else `date`). Today that is 2026-10-26 → 1792972800.
  Independent rebuild: `typst compile --root . --creation-timestamp 1792972800 docs/benchmark.typ target/<dir>/independent.pdf`.
  I verified it is byte-identical. The PDF has 71 pages and builds in about 1 s.
- `benchmark.typ:2` `#let data = json("data/results.json")`. Line 3 sets the report date from the same keys. Line 110 is
  `#let opening-examples = data.at("opening_double_precision_examples", default: none)`. Line 484 is `#if opening-examples != none
  { opening-timing-pages(opening-examples.snapshot) }`, placed right after the title, reading guide and "Current priorities" box (lines 450-483;
  that box still says Performance optimization is "Deferred").
- Opening-table helpers (`benchmark.typ:191-448`): `example-duration`, `example-error`, `example-accuracy(record)`, `example-warning`,
  `example-refused`, `example-failure`, `example-timing-cell(stats, phase:, record:, show-accuracy:)`, `example-input-cell(row)`,
  `example-powers-cell(row)`, `example-timing-table(rows, extended:)` and `opening-timing-pages(examples)`. `cmp-cell(a, b, reference:"IREGI")`
  (line 41) draws a ratio cell colored by `ratio-fill(a/b)` (green means TIRust is faster).
- Row fields the typst consumes (snapshot = the combined `summary.json`): `rows[*].{id, table ("ordinary"|"extended"), label ("N=3, R=2"),
  numeric_type == "f64" (asserted), working_bits == 53 (asserted), moments, engine, powers, dimension_shift,
  timing.{outer_total_us, tirust_exclusive_us, scalar_masters_us}.{mean, standard_error}, accuracy.{measured, relative_error,
  nonfinite_complex_fields}, successful_finite_full_array, status, failure_label, attempts, collier}`. The `collier` sub-dict holds
  `{numeric_type in ("f64","binary64"), working_bits 53, timing_us.{mean,standard_error}, accuracy.{measured,relative_error,
  nonfinite_complex_fields}, mode, status, failure_label}`. `combine.py` builds this (§10 of the old campaign: `tirust-summary.json` +
  `collier/summary.json` + `supplemental/`).
- **Append-only publication** (`opening-double-20261026/publish.py`, `AUDIT-MANIFEST.md`): `bind` appends
  `{source, sha256, snapshot}` records under a new prefix to `docs/data/results.json`, preserving the raw JSON spelling of every existing member
  (now 486 at HEAD 2d970ec; the old script pins 469 at 78193d6). It also writes a campaign `manifest.json` covering every file in the
  campaign directory. `seal` needs a root review JSON in `docs/data/` with status starting "passed" and an independent byte-identical PDF at
  a different path. It then rewrites `docs/data/report-validation.json`: report_artifacts hashes, source_ledger, page_count, and the preserved
  previous proof. Afterwards run `python3 -I -S -B scripts/check-benchmark-report.py --preserve-from 2d970ec`, which passes at HEAD today
  (438 bound sources, 469 preserved vs 78193d6).
  Note: `report_artifacts` includes `HANDOFF.md`, `README.md`, `docs/benchmark.{typ,pdf}`, `docs/data/results.json` and both report
  scripts. **Reseal after the final edits to any of these.** No CI runs the checker, but AGENTS.md requires keeping provenance current.
- AGENTS.md rules that apply: every displayed ratio is TIRust/reference (< 1 means faster). **Never infer TIRust ratios across sessions**,
  so TIRust/IREGI/COLLIER must be measured in the same session to show ratios. Show the original IREGI-vs-COLLIER comparison on shared undotted
  topologies separately. Keep failed/noisy/unmeasured rows. Update typst+pdf at each pushed milestone and give the GitHub link
  (`https://github.com/huashengshao/TIRust/blob/main/docs/benchmark.pdf`). Commit as huashengshao <erdissshaw@gmail.com>.

## 10. Concrete plan: new campaign `validation/benchmark/fast-engine-<YYYYMMDD>/`

Goal: measure TIRust (new direct engine; default path), original IREGI f64 and COLLIER f64 in the **same session, on the same pinned CPU, interleaved**.
Cover the 18 inputs (singleton) plus batch-32 throughput, validate every array, and report honest statistics.

Files:
1. `make-inputs.py` → `inputs.json`. Copy the 18 `driver_request`s from `opening-rank6-20261026/inputs.json`, binding its sha256 `a0655111…`.
   Set `numeric_type:"f64", working_bits:53`, and requested_bits 39 for N5R5/N5R6/N6R6 and 53 otherwise (the same as opening-double). Add a `batch32` variant per row:
   lane 0 is the exact reference kinematics. Lanes ℓ = 1..31 are binary-exact perturbations, as in `validation/benchmark/run.py:157 suite()`:
   shifts × (256+ℓ)/256 and m² + ℓ/64 (exact dyadics as rational strings), with μ = 3 kept common because the IREGI driver needs one μ per batch.
   These stay IR-finite and below threshold, and they pass COLLIER's F-polynomial bound.
2. `drivers/iregi.f90`: copy of `$S/driver_general.f90` (tensor + general API, batch ≤ 4096). `drivers/collier.f90`: copy of
   `$S/collier_driver_batch.f90`. Use the link commands from §6 and §8, writing to `target/fast-engine-<date>/`, and record sha256 of the binaries, objects,
   `libcollier.a` and the module directory, as `collier/build.json` does.
3. TIRust driver: a new example `crates/iregi-rust/examples/opening_fast.rs`. Make it a **persistent JSONL process**, like `kernel_benchmark.rs`: one
   request per stdin line → `RESULT {json}`, with workspaces cached by (n, rank, powers, h, algorithm, engine). The Python runner can then
   interleave blocks. Request fields are those of opening_double plus `engine` ("fast" | "existing") and `profile` (bool). Timing: `Instant` around a block of
   k `reduce_batch` calls, including result drop and **profiling off**. Run a separate profiled pass if a masters/exclusive split is wanted, because
   `opening_double.rs` times with the profiler on and *requires* `last_profile()`. Report per-lane `status`, `fallback_used`,
   `analytic_used`, the actual engine kind (so it is verified that the new engine ran rather than the fallback), plan/workspace/first-call ns, and the final arrays
   as exact rationals (reuse `output()`/`operand()` from opening_double.rs:83-121). Build:
   `cargo build --release --locked --offline -p iregi-rust --example opening_fast --features native-f64-abc -j2` with
   `CARGO_TARGET_DIR=target/optimized-build`. The last such build took about 654 s, with release thin-LTO and codegen-units 1. Freeze a copy of the binary.
   Optionally include the old frozen `target/opening-double-20261026/opening_double` as "TIRust (previous engine)" with the opening-double requests.
4. `run.py`: reuse the `Process` transport (`validation/benchmark/run.py:84`) and `summarize`/`ratio_summary`/`quantile` (lines 268-302;
   10,000-resample bootstrap of the median with a 99% CI). For each input × batch ∈ {1, 32}:
   - Candidates. TIRust: the default engine, plus the existing engine as a reference if wanted. IREGI: modes IBP/PV/Hybrid (extended rows: general IBP only), with
     **one process per candidate** because of STOP. COLLIER: the archived selected option per row from `collier/summary.json`, or the full 32 list (cheap, about 17 s).
   - Pilot per engine with 3 warmups + 1 call → k = ceil(30 ms / t) capped at 1e6 (k ≥ 1; N6R6 IREGI ≈ 200 ms/call gives k = 1).
   - **21 blocks**. In each block every engine runs one block, in a seeded random order (paired design, as in run.py). Save every raw block value.
   - Outside the timers: validate the final arrays of every engine. Lane 0 gets E/A vs the §3 reference. Lanes 1-31 get E/A vs the same-session IREGI IBP array,
     and if desired also vs TIRust's existing engine computed once without timing. Also record nonfinite counts and refusals.
   - Record `/proc/loadavg`, the per-CPU busy fraction of the pinned CPU over about 2 s before and after each row, CPU id, `uname`, and `lscpu`.
5. `summarize.py` → `summary.json`. Keep the old row schema (§9) so the existing typst helpers work, and add:
   `iregi: {numeric_type:"binary64", working_bits:53, mode, timing_us{mean,median,standard_error,ci99}, accuracy{...}, all_modes[...]}`,
   `tirust_previous: {...}`, and `ratios: {tirust_over_iregi: {median, ci99, gate}, tirust_over_collier: {...}}`, using paired per-block ratios
   and the run.py gate (CI width ≤ 2% → improvement/parity/regression, else inconclusive-noise). Add `batch32` sub-rows with µs/point =
   ns_per_batch / (1000·32). Selection rule: same optimistic rule (fastest with complete finite E/A ≤ 1e-3). Also report the
   IBP-only IREGI time. Keep `timing.outer_total_us` filled (the new engine's total). If no profiled split exists, set `tirust_exclusive_us` and
   `scalar_masters_us` to `null`, which the typst shows as "Unmeasured".
6. `check.py`: saved-data-only recomputation of E/A (Fractions) and of the statistics from the raw blocks (pattern: `independent_check.py`).
7. Typst: append the new key (for example `fast_engine_opening_examples` = {source, sha256, snapshot}) via a copied `publish.py` with
   `BASE=2d970ec7758e1dc52f5c72b1fe9d4942e0b55ecf`, `PREFIX="fast_engine_"`, the history count changed to 486, and a validator adapted to the new schema.
   In `benchmark.typ`:
   (a) next to line 110, add `#let fast-opening = data.at("fast_engine_opening_examples", default: none)`;
   (b) add a page function `fast-opening-pages(rows)` built from `example-input-cell`, `example-powers-cell`,
   `example-timing-cell(row.timing.outer_total_us, phase: 2, record: row, show-accuracy: true)`, an IREGI cell
   `example-timing-cell(row.iregi.timing_us, phase: 3, record: row.iregi, show-accuracy: true)`, the COLLIER cell as today, and ratio cells
   `cmp-cell(tirust_us, iregi_us, reference: "IREGI")` / `cmp-cell(tirust_us, collier_us, reference: "COLLIER")`, plus a batch-32 table;
   (c) at line 484, render `fast-opening-pages` first and keep `opening-timing-pages(opening-examples.snapshot)` as the historical table,
   or move it later;
   (d) update the "Current priorities" box (lines 476-483) and the report date. To move the date, `scripts/build-benchmark-report.sh` and
   `benchmark.typ:3` must prefer a **new** key (for example `fast_engine_report_updated_on`), because the existing `rank6_current_report_updated_on` member must not change.
   Then `bash scripts/build-benchmark-report.sh` → `typst compile --root . --creation-timestamp <ts> docs/benchmark.typ target/<dir>/independent.pdf`,
   then cmp, then write the root review `docs/data/fast-engine-root-review-<date>.json` (status "passed…", page count, pages inspected), then `publish.py seal …`,
   then `scripts/check-benchmark-report.py --preserve-from 2d970ec`. Do the seal last, after the HANDOFF.md/README.md edits.

Honest-statistics checklist: same-session paired interleaving; ≥ 21 blocks of about 30 ms; report median + bootstrap 99% CI + mean ± SE; show
min-of-blocks only as "best observed"; give ratios only from paired blocks; mark "inconclusive-noise" when the CI is wider than 2%; never drop
failed/refused/STOP rows (show "IREGI STOP" or "unstable"); give prep cost (plan/workspace/first call) separately, never folded into warm time; never compare
against numbers from another session (old TIRust CPU-18 numbers can only appear as "historical").

## 11. Gotchas

- The old `run.py summarize` and `accuracy()` only accept 1 lane (`len(lanes)!=1` → unmeasured). Batch-32 needs new code.
- The opening-double `collier/run.py request()` rejects non-ordinary rows and `len(samples)!=1`.
- The IREGI benchmark driver does not dedupe mass references the way `validation/reference/driver.f90` does. Results still agree (E/A ≤ 4e-11).
- The IREGI driver writes a OneLOop banner before `READY…`. Parse only `RESULT ` lines.
- `validation/benchmark/build_reference.py` and `build.py` write fixed paths (`target/benchmark/iregi-benchmark`, `target/optimized`);
  don't clobber them. Point new builds at `target/fast-engine-<date>/`.
- The old TIRust per-call `Instant` timing at sub-µs scale (N1R0 0.97 µs) includes timer overhead. Prefer block timing.
- `opening_double.rs` validates `requested_bits ∈ [20, 53]` and `n ≤ 6`, `rank ≤ 6`. Keep the same domain checks.
- The COLLIER N6R6 output is nonfinite in every public configuration: a diagnostic time only, amber.
