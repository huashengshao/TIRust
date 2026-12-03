#!/usr/bin/env python3
"""Condense one set of benchmark captures into docs/benchmark-summary.json.

The slim report (docs/benchmark-summary.typ -> docs/benchmark.pdf) shows
mostly summary tables; the captures, raw deltas and logs stay outside the
repository (huashengshao/iregi-rust-evidence or release assets). This script
reads the capture summaries and build records and keeps only what the tables
print, with the provenance needed to find the evidence again.

usage: build-benchmark-summary.py --timing SUMMARY --timing-build BUILD
           --amplitude SUMMARY --amplitude-build BUILD
           --stability SUMMARY --stability-build BUILD
           --release-url URL [--evidence-repo URL] [--madloop-report-url URL]
           [--pins-from COMMIT] [--commit-map FILE] [--main REF]
           [--inputs-root DIR] [--output docs/benchmark-summary.json]

Ratios are TIRust/reference as measured in the same capture (below one:
TIRust faster); none is reconstructed across captures. A ratio is kept only
when both sides qualify:
- single integrals: both engines `accepted` by the campaign's summarize.py
  (every lane complete and finite, lane-0 E/A <= 1e-3 against the archived
  reference), and no best-effort TIRust lane;
- amplitudes: TIRust certified every integral lane (no best-effort lane) and
  its arrays are identical with sharing on and off; COLLIER has no non-finite
  coefficient sum, no finiteness mismatch between cache on and off, and no
  error flag in the compared cache mode.
Otherwise the ratio is dropped and the reason is recorded ("withheld").

Provenance per capture comes from the build records (TIRust head, rustc,
RUSTFLAGS, profile; reference compilers and flags; binary hashes, checked
against the capture summary) and from the Cargo.lock and rust-toolchain.toml
of the TIRust head (or of --pins-from). A head that is not on main (the
history rewrite of 7 Nov 2026) is mapped with --commit-map, a file of
"old new" commit pairs (huashengshao/TIRust#20). --main names the branch the
staleness statement compares the captured head with.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUALIFYING_ERROR = 1e-3


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str, check: bool = True) -> str | None:
    run = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    if run.returncode != 0:
        if check:
            sys.exit(f"git {' '.join(args)} failed: {run.stderr.strip()}")
        return None
    return run.stdout.strip()


def capture_id(path: Path) -> str | None:
    m = re.search(r"(\d{3})\.json$", path.name)
    return m.group(1) if m else None


# --- provenance -------------------------------------------------------------

def load_commit_map(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    pairs = {}
    for line in path.read_text().splitlines():
        hashes = re.findall(r"\b[0-9a-f]{40}\b", line)
        if len(hashes) == 2:
            pairs[hashes[0]] = hashes[1]
    return pairs


def on_main(commit: str, main: str) -> bool:
    exists = git("cat-file", "-e", f"{commit}^{{commit}}", check=False) is not None
    return exists and git("merge-base", "--is-ancestor", commit, main, check=False) is not None


def resolve_head(recorded: str, main: str, commit_map: dict[str, str]) -> dict:
    """The recorded TIRust head as a commit of today's main."""
    if on_main(recorded, main):
        return {"recorded": recorded, "commit": recorded, "mapped": False, "on_main": True}
    mapped = commit_map.get(recorded)
    if mapped and on_main(mapped, main):
        return {"recorded": recorded, "commit": mapped, "mapped": True, "on_main": True}
    print(f"warning: TIRust head {recorded} is not on {main} (no --commit-map entry)", file=sys.stderr)
    return {"recorded": recorded, "commit": None, "mapped": False, "on_main": False}


def pins_at(commit: str) -> dict:
    """Git-sourced dependencies of Cargo.lock and the toolchain channel."""
    lock = git("show", f"{commit}:Cargo.lock")
    repos: dict[tuple[str, str], list[str]] = {}
    name = None
    for line in lock.splitlines():
        if line.startswith("name = "):
            name = line.split('"')[1]
        elif line.startswith('source = "git+'):
            url, rev = re.match(r'source = "git\+([^?#"]+)[^#"]*#([0-9a-f]+)"', line).groups()
            repo = re.sub(r"^https://github\.com/|\.git$", "", url)
            repos.setdefault((repo, rev), []).append(name)
    toolchain = git("show", f"{commit}:rust-toolchain.toml", check=False) or ""
    channel = re.search(r'channel\s*=\s*"([^"]+)"', toolchain)
    return {
        "from": commit,
        "rust_toolchain": channel.group(1) if channel else None,
        "git": [{"repository": repo, "rev": rev, "crates": sorted(set(crates))}
                for (repo, rev), crates in sorted(repos.items())],
    }


def dirty(build: dict) -> bool:
    """Timing and amplitude records carry source_tree_dirty; the stability
    record lists the changed paths instead."""
    if build.get("source_tree_dirty") is not None:
        return bool(build["source_tree_dirty"])
    return bool(build.get("source_changes") or build.get("tracked_changes"))


def summary_binaries(summary: dict) -> dict[str, str]:
    out = {}
    for name, entry in (summary.get("binaries") or {}).items():
        out[name] = entry.get("sha256") if isinstance(entry, dict) else entry
    return out


def check_binaries(role: str, summary: dict, build: dict) -> None:
    """The capture must have run the binaries of the build record given."""
    for name, digest in summary_binaries(summary).items():
        recorded = (build.get(name) or {}).get("sha256") if isinstance(build.get(name), dict) else None
        if recorded is not None and digest is not None and recorded != digest:
            sys.exit(f"{role}: summary binary {name} {digest[:12]} is not the build record's {recorded[:12]}")


REFERENCES = ("iregi", "collier", "ninjars", "quad_reference")
REFERENCE_FIELDS = ("sha256", "flags", "archive_sha256", "repository", "git_head", "upstream_base",
                    "repairs", "cargo")


def reference_details(builds: dict[str, dict]) -> dict[str, dict]:
    """Reference binaries by hash, merged across the build records (a record
    may only point at the build that produced a binary, e.g. NinjaRS)."""
    by_hash: dict[str, dict] = {}
    for build in builds.values():
        for name in REFERENCES:
            entry = build.get(name)
            if isinstance(entry, dict) and entry.get("sha256"):
                merged = by_hash.setdefault(entry["sha256"], {})
                merged.update({k: entry[k] for k in REFERENCE_FIELDS if entry.get(k) is not None})
                if name in ("iregi", "collier"):
                    merged.setdefault("compiler", build.get("toolchains", {}).get("gfortran"))
    return by_hash


def provenance(role: str, summary_path: Path, build_path: Path, summary: dict, build: dict,
               references: dict[str, dict], main: str, commit_map: dict[str, str],
               pins_from: str | None) -> dict:
    check_binaries(role, summary, build)
    t = build["tirust"]
    head = resolve_head(t["git_head"], main, commit_map)
    pins_commit = pins_from or head["commit"]
    refs = {}
    for name in REFERENCES:
        entry = build.get(name)
        if isinstance(entry, dict) and entry.get("sha256"):
            refs[name] = references[entry["sha256"]]
    return {
        "capture": capture_id(summary_path),
        "build_record": capture_id(build_path),
        "summary_sha256": sha256(summary_path),
        "build_record_sha256": sha256(build_path),
        "host": build.get("host"),
        "tirust": {
            "head": head,
            "head_date": git("show", "-s", "--format=%cs", head["commit"]) if head["commit"] else None,
            "source_tree_dirty": dirty(t),
            "rustc": build.get("toolchains", {}).get("rustc"),
            "rustflags": t.get("rustflags"),
            "profile": t.get("profile"),
            "cargo": t.get("cargo"),
            "sha256": t.get("sha256"),
        },
        "pins": pins_at(pins_commit) if pins_commit else None,
        "references": refs,
    }


def staleness(heads: list[str | None], main: str) -> dict:
    """How far the measured head is from --main when the summary is built."""
    main_head = git("rev-parse", main)
    measured = sorted({h for h in heads if h})
    out = {"main_ref": main, "main_head": main_head,
           "main_date": git("show", "-s", "--format=%cs", main_head), "heads": []}
    main_pins = {(p["repository"], p["rev"]) for p in pins_at(main_head)["git"]}
    for head in measured:
        pins = {(p["repository"], p["rev"]) for p in pins_at(head)["git"]}
        changed = git("diff", "--numstat", head, main_head, "--", "crates/*/src/**").splitlines()
        counts = [line.split("\t")[:2] for line in changed]
        out["heads"].append({
            "head": head,
            "head_date": git("show", "-s", "--format=%cs", head),
            "commits_since": int(git("rev-list", "--count", f"{head}..{main_head}")),
            "source_files_changed": len(changed),
            "source_lines_added": sum(int(a) for a, _ in counts if a.isdigit()),
            "source_lines_removed": sum(int(r) for _, r in counts if r.isdigit()),
            "pins_before": [{"repository": r, "rev": v} for r, v in sorted(pins - main_pins)],
            "pins_now": [{"repository": r, "rev": v} for r, v in sorted(main_pins - pins)],
        })
    return out


# --- single integrals ---------------------------------------------------------

ENGINE_NAMES = {"tirust": "TIRust", "tirust_contracted": "TIRust", "iregi": "IREGI",
                "collier": "COLLIER", "ninjars": "NinjaRS"}
OUTSIDE = {"collier": "outside COLLIER's API (dotted or D≠4)",
           "ninjars": "outside NinjaRS's API (rank > N+2, dotted or D≠4)",
           "iregi": "not measured"}


def lane_text(statuses: dict) -> str:
    total = sum(statuses.values())
    bad = {k: v for k, v in statuses.items() if k not in ("success", "best_effort")}
    return ", ".join(f"{v} of {total} lane{'s' if total > 1 else ''} {k}" for k, v in bad.items())


def rejection(key: str, e: dict) -> str | None:
    """Why an engine's measurement cannot carry a ratio; None if it can."""
    name = ENGINE_NAMES[key]
    if e.get("status") != "measured":
        return f"{name} {e.get('status')}"
    if key.startswith("tirust") and e.get("best_effort_lanes"):
        return f"{name}: {e['best_effort_lanes']} best-effort lanes"
    if e.get("accepted"):
        return None
    statuses = e.get("lane_statuses") or {}
    if not e.get("complete_finite"):
        if key == "ninjars" and "unknown" in statuses:
            engine = e.get("ninjars_engine") or "fast"
            tried = "fast and generic engines" if engine == "generic" else "fast engine"
            total = sum(statuses.values())
            return f"NinjaRS: {statuses['unknown']} of {total} lane{'s' if total > 1 else ''} failed ({tried})"
        return f"{name}: {lane_text(statuses) or 'incomplete'}"
    error = e.get("relative_error")
    if error is None:
        return f"{name}: no lane-0 error"
    return f"{name}: lane-0 E/A {error:.1e} > {QUALIFYING_ERROR:.0e}"


def engine(e: dict | None) -> dict | None:
    if not e:
        return None
    return {
        "status": e.get("status"),
        "mode": e.get("mode"),
        "us": e.get("per_point_us"),
        "lanes": e.get("lane_statuses"),
        "error": e.get("relative_error"),
        "accepted": bool(e.get("accepted")),
        "best_effort_lanes": e.get("best_effort_lanes", 0),
        **({"ninjars_engine": e["ninjars_engine"]} if e.get("ninjars_engine") else {}),
    }


def ratio(entry: dict | None) -> dict | None:
    if not entry or entry.get("median") is None:
        return None
    return {"median": entry["median"], "ci99": entry.get("ci99"), "pairs": entry.get("pairs")}


def comparison(ratio_entry: dict | None, sides: list[tuple[str, dict | None]], absent: str | None) -> dict:
    """A ratio only if both sides qualify; otherwise why not."""
    if absent is not None:
        return {"kind": "absent", "note": absent}
    reasons = [r for r in (rejection(k, e) for k, e in sides) if r]
    if reasons:
        return {"kind": "withheld", "note": "; ".join(reasons)}
    r = ratio(ratio_entry)
    if r is None:
        return {"kind": "absent", "note": "no ratio in the capture"}
    return {"kind": "ratio", "ratio": r}


def timing_rows(summary: dict) -> list[dict]:
    rows = []
    for row in summary["rows"]:
        out = {k: row[k] for k in ("id", "table", "label", "n", "rank", "powers", "dimension_shift")}
        for name in ("batch1", "batch32"):
            b = row.get(name) or {}
            ratios = b.get("ratios") or {}
            tirust, contracted = b.get("tirust"), b.get("tirust_contracted")
            iregi, collier, ninjars = b.get("iregi"), b.get("collier"), b.get("ninjars")
            iregi_absent = ("IREGI not run at this batch (too slow)" if b.get("iregi_skipped")
                            else None if iregi else "no accepted IREGI mode")
            out[name] = {
                "tirust": engine(tirust),
                "tirust_contracted": engine(contracted),
                "iregi": engine(iregi),
                "collier": engine(collier),
                "ninjars": engine(ninjars),
                "vs": {
                    "iregi": comparison(ratios.get("tirust_over_iregi"),
                                        [("tirust", tirust), ("iregi", iregi)], iregi_absent),
                    "collier": comparison(ratios.get("tirust_over_collier"),
                                          [("tirust", tirust), ("collier", collier)],
                                          None if collier else OUTSIDE["collier"]),
                    "ninjars": comparison(ratios.get("tirust_contracted_over_ninjars"),
                                          [("tirust_contracted", contracted), ("ninjars", ninjars)],
                                          None if ninjars else OUTSIDE["ninjars"]),
                },
            }
        rows.append(out)
    return rows


# --- amplitudes ---------------------------------------------------------------

def tirust_amplitude(final: dict) -> dict:
    expected = final["integrals"] * final["lanes"]
    why = []
    if final["successful_integral_lanes"] != expected:
        why.append(f"TIRust: {final['successful_integral_lanes']} of {expected} integral lanes certified")
    if final["best_effort_integral_lanes"]:
        why.append(f"TIRust: {final['best_effort_integral_lanes']} best-effort integral lanes")
    if final["differing_integrals"]:
        why.append(f"TIRust: {final['differing_integrals']} integrals differ with sharing on and off")
    return {"qualified": not why, "why": why, "successful": final["successful_integral_lanes"],
            "expected": expected, "best_effort": final["best_effort_integral_lanes"],
            "sharing_on_equals_off": final["differing_integrals"] == 0,
            "fingerprint": final.get("fingerprint_on")}


def collier_amplitude(final: dict, cache: int) -> dict:
    """COLLIER in one cache mode (the harness's key 1: cache on, 0: off)."""
    c = str(cache)
    why = []
    if final["nonfinite_sums"][c]:
        why.append(f"COLLIER: {final['nonfinite_sums'][c]} non-finite sums")
    if final["finiteness_mismatch"]:
        why.append(f"COLLIER: {final['finiteness_mismatch']} sums finite in one cache mode only")
    if final["error_flagged"][c]:
        why.append(f"COLLIER: error flag on {final['error_flagged'][c]} calls")
    return {"qualified": not why, "why": why, "nonfinite_sums": final["nonfinite_sums"][c],
            "error_flagged": final["error_flagged"][c], "accuracy_flagged": final["accuracy_flagged"][c]}


def amplitude_rows(summary: dict) -> list[dict]:
    rows = []
    for amp in summary["amplitudes"]:
        t = amp["timing_ms_per_call"]
        tirust = tirust_amplitude(amp["tirust_final"])
        cf = amp["collier_final"]
        collier = {"cache": collier_amplitude(cf, 1), "nocache": collier_amplitude(cf, 0),
                   "calls": cf["calls"],
                   "cache_vs_nocache_max_relative_sum_difference": cf["cache_vs_nocache_max_relative_sum_difference"]}

        def vs(key: str, mode: str) -> dict:
            why = tirust["why"] + collier[mode]["why"]
            if why:
                return {"kind": "withheld", "note": "; ".join(why)}
            r = ratio(amp["ratios"].get(key))
            return {"kind": "ratio", "ratio": r} if r else {"kind": "absent", "note": "no ratio in the capture"}

        rows.append({
            "id": amp["id"], "label": amp["label"], "n": amp["n"], "integrals": amp["integrals"],
            "lanes": amp["lanes"],
            "ms": {k: t[k]["median"] for k in ("tirust-shared", "tirust-separate", "collier-cache", "collier-nocache")},
            "tirust": tirust,
            "collier": collier,
            "vs": {"collier_cache": vs("tirust_shared_over_collier_cache", "cache"),
                   "collier_nocache": vs("tirust_separate_over_collier_nocache", "nocache")},
        })
    return rows


# --- accuracy -----------------------------------------------------------------

CODE_FIELDS = ("code", "label", "median", "p99", "max", "above_1e-3", "no_array", "flagged", "rescued_by_bits")


def stability_rows(summary: dict) -> list[dict]:
    rows = []
    for integral in summary["integrals"]:
        codes = [{k: code.get(k) for k in CODE_FIELDS} for code in integral["codes"]]
        ninjars = next((c for c in integral.get("contracted_codes", []) if c["code"] == "ninjars"), None)
        if ninjars:
            codes.append({k: ninjars.get(k) for k in CODE_FIELDS} | {"contracted": True})
        rows.append({k: integral[k] for k in ("id", "label", "n", "rank", "points", "evaluated", "with_reference")}
                    | {"reference_rules": integral.get("reference_rules"), "codes": codes})
    return rows


# --- main ---------------------------------------------------------------------

def command_line(argv: list[str], inputs_root: Path | None, inputs: set[str], main_head: str) -> str:
    """This invocation, with input paths relative to --inputs-root and --main
    resolved to the commit it named."""
    out, skip = ["python3", "scripts/build-benchmark-summary.py"], False
    for k, arg in enumerate(argv):
        if skip:
            skip = False
            continue
        if arg in ("--inputs-root", "--output", "--main"):
            skip = True
            continue
        if k > 0 and argv[k - 1] in inputs:
            p = Path(arg).resolve()
            if inputs_root is not None:
                p = p.relative_to(inputs_root.resolve())
            arg = str(p)
        out.append(arg)
    return " ".join(out + ["--main", main_head])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    roles = ("timing", "amplitude", "stability")
    for role in roles:
        p.add_argument(f"--{role}", type=Path, required=True, help=f"{role} capture summary")
        p.add_argument(f"--{role}-build", type=Path, required=True, help=f"build record of the {role} binaries")
    p.add_argument("--release-url", "--evidence", dest="release_url", required=True,
                   help="release with the full report and the evidence tarball of these captures")
    p.add_argument("--evidence-repo", default="https://github.com/huashengshao/iregi-rust-evidence",
                   help="repository with the campaign harness and report source")
    p.add_argument("--madloop-report-url", help="MadLoop (physical process) benchmark report")
    p.add_argument("--pins-from", help="commit whose Cargo.lock gives the pins (default: each capture's TIRust head)")
    p.add_argument("--commit-map", type=Path, help='"old new" commit pairs for heads from before the history rewrite')
    p.add_argument("--main", default="origin/main", help="branch for the head check and the staleness statement")
    p.add_argument("--inputs-root", type=Path, help="print input paths relative to this directory")
    p.add_argument("--output", type=Path, default=ROOT / "docs/benchmark-summary.json")
    a = p.parse_args()

    paths = {role: (getattr(a, role), getattr(a, f"{role}_build")) for role in roles}
    summaries = {role: json.loads(s.read_text()) for role, (s, _) in paths.items()}
    builds = {role: json.loads(b.read_text()) for role, (_, b) in paths.items()}
    commit_map = load_commit_map(a.commit_map)
    references = reference_details(builds)
    if a.pins_from:
        a.pins_from = git("rev-parse", "--verify", f"{a.pins_from}^{{commit}}")
    prov = {role: provenance(role, s, b, summaries[role], builds[role], references, a.main, commit_map, a.pins_from)
            for role, (s, b) in paths.items()}
    timing, amplitude, stability = (summaries[r] for r in roles)
    inputs = {f"--{r}" for r in roles} | {f"--{r}-build" for r in roles}

    out = {
        "schema_version": 2,
        "release_url": a.release_url,
        "evidence_repo": a.evidence_repo,
        "madloop_report_url": a.madloop_report_url,
        "ratio_direction": "TIRust/reference, measured in the same capture; below one: TIRust faster",
        "qualifying_error": QUALIFYING_ERROR,
        "captures": {
            "timing": {"campaign": timing.get("campaign"), "environment": timing["environment"],
                       "selection_rule": timing.get("selection_rule"), "provenance": prov["timing"]},
            "amplitude": {"campaign": amplitude.get("campaign"), "environment": amplitude["environment"],
                          "provenance": prov["amplitude"]},
            "stability": {"campaign": stability.get("campaign"), "points_sha256": stability.get("points_sha256"),
                          "setup": stability.get("setup"), "accuracy_metric": stability.get("accuracy_metric"),
                          "provenance": prov["stability"]},
        },
        "timing": {"accuracy_metric": timing.get("accuracy_metric"), "rows": timing_rows(timing)},
        "amplitudes": amplitude_rows(amplitude),
        "stability": stability_rows(stability),
        "staleness": staleness([x["tirust"]["head"]["commit"] for x in prov.values()], a.main),
    }
    out["reproduce"] = {"summary": command_line(sys.argv[1:], a.inputs_root, inputs, out["staleness"]["main_head"])}
    a.output.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {a.output} ({a.output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
