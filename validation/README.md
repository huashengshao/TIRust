# validation/

This directory keeps only the fixtures that tests, the CLI default and the
examples read (listed in [scripts/keep-validation.txt](../scripts/keep-validation.txt)).
The validation evidence (captures, qualification records, reviews, reference
builders, payload archives, logs and the full benchmark data) lives outside the
repository, in the public
[huashengshao/iregi-rust-evidence](https://github.com/huashengshao/iregi-rust-evidence)
(huashengshao/TIRust#15).

- Commit [`177671f`](https://github.com/huashengshao/iregi-rust-evidence/tree/177671f)
  holds `validation/` and `docs/data/` of pre-rewrite main `01c9104` (`42cc441`
  after the history rewrite), together with the sources of the full benchmark
  report.
- A path `validation/<path>` cited in the documentation or in source comments
  that is not one of the files below is at the same path there.
- 47 files are left out: those that copy or patch Symbolica's source, and the
  `sources.tar.gz` snapshots. Its
  [EXCLUDED.md](https://github.com/huashengshao/iregi-rust-evidence/blob/177671f/EXCLUDED.md)
  lists each with its SHA-256; only those stay in the maintainers' private
  backup of the pre-rewrite history.
- Files removed from this tree later keep their path there; its README lists
  them under "Added later".

Benchmark reports and their evidence bundles are release assets:

- [tirust-bench-20261106](https://github.com/huashengshao/TIRust/releases/tag/tirust-bench-20261106):
  the captures of the slim summary [docs/benchmark.pdf](../docs/benchmark.pdf)
  and the full report of 6 November 2026.
- [tirust-bench-20261109b](https://github.com/huashengshao/TIRust/releases/tag/tirust-bench-20261109b):
  the latest full report, with every capture rerun on main `df8eaa2`.
- [madloop-tirust-benchmarks-v1](https://github.com/huashengshao/TIRust/releases/tag/madloop-tirust-benchmarks-v1)
  and [v2](https://github.com/huashengshao/TIRust/releases/tag/madloop-tirust-benchmarks-v2):
  MadLoop's report with TIRust as its reduction backend; v2 qualifies TIRust
  `1c130a8`.
- Every release: <https://github.com/huashengshao/TIRust/releases>.

New captures written under `validation/` are git-ignored (slimness
policy, docs/PYAMPLICOL-COLLABORATION.md section 5); new evidence goes to the
evidence repository or to a release asset.

| Fixture | Read by |
|---|---|
| `physical/ggh-numerator-reference.json` | `crates/iregi-prepare/tests/madloop_numerator.rs` |
| `physical/madloop/fixtures/{gghh,gghhh,gggg-up}-helicity-1.json` | `crates/iregi-prepare/tests/madloop_numerator.rs` |
| `physical/gghh-tensor-reference.json` | `crates/iregi-rust/tests/physical_box.rs` |
| `physical/gghhh-cli-input.json` | `crates/iregi-rust/examples/pv_physical_precision.rs` (default input) |
| `reference/fixtures.json` | `crates/iregi-rust/tests/oracle.rs`, unit tests in `plan.rs` and `rescue.rs`, `iregi-cli compare` (default) |
| `reference/snapping/reductions.json` | `crates/iregi-rust/tests/legacy_rescue.rs`, unit tests in `snapping.rs` |
| `pv-high-rank/lightlike-feynman-parameters.json` | unit tests in `crates/iregi-rust/src/pv.rs` |
| `highpoint-seven-point-current-cargo/fixture.json` | unit tests in `certified_tensor.rs`, `tests/python/test_tirust_dispatch.py` |
| `generalized-pv/reference{,-mixed,-complex}-capture.json` | `crates/iregi-rust/tests/generalized_pv.rs` |
| `public-highpoint/fixture-conditioned_masses.json` | `tests/python/test_tirust_dispatch.py` |
| `benchmark/opening-rank6-20261026/inputs.json` | `crates/iregi-rust/tests/direct_engine.rs` (reference values in `crates/iregi-rust/tests/fixtures/opening-rank6-20261026-references.json`) |
| `benchmark/baseline-6b24c03-licensed/results.json`, `collier-reference/timing-initial8/summary.json`, `selected-native-four-engine/{posthoc-revision2/{summary,qualification},v3-frozen/qualification}.json` | `examples/notebooks/_presentation.py` (sha256-bound), through `tests/python/test_gallery_{evidence,runtime}.py` |
