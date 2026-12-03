// Slim benchmark summary: docs/benchmark.pdf. Mostly summary tables; the
// captures, raw deltas, logs and full reports live in the release named by
// `data.release_url`. Data: docs/benchmark-summary.json, written by
// scripts/build-benchmark-summary.py from one set of captures, which also
// decides which ratios qualify (`vs.*.kind`: ratio, withheld or absent).
#let data = json("benchmark-summary.json")
#let caps = data.captures
#let tc = caps.timing.environment
#let ac = caps.amplitude.environment
#let report-date = tc.finished.slice(0, 10)
#set document(title: "TIRust benchmark summary", author: "Hua-Sheng Shao")
#set page(paper: "a4", margin: (x: 1.5cm, y: 1.6cm), numbering: "1 / 1",
  header: context {
    if counter(page).get().first() > 1 {
      set text(8pt, fill: luma(110))
      [TIRust benchmark summary #h(1fr) #report-date]
    }
  },
)
#set text(font: "Libertinus Serif", size: 10pt, lang: "en")
#set par(justify: true, leading: 0.6em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => { v(0.4em); block(text(13pt, fill: rgb("#1f3b63"), it)); v(0.1em) }
#show raw: set text(font: "DejaVu Sans Mono", size: 8pt)
#show link: set text(fill: rgb("#1f5fa8"))
#show figure.where(kind: table): set block(breakable: true)
#show figure.where(kind: table): set figure.caption(position: top)

#let navy = rgb("#1f3b63")
#let pale = rgb("#eef3f9")
#let pending = rgb("#f0f1f3")
#let caution = rgb("#fff4dc")
#let palette = gradient.linear(rgb("#5aae61"), rgb("#d9f0d3"), white, rgb("#fddbc7"), rgb("#d6604d"))
#let is-num(x) = type(x) == int or type(x) == float
#let ratio-fill(r) = palette.sample(calc.clamp(0.5 + calc.log(r, base: 2) / 4, 0, 1) * 100%)
#let fixed(x, digits: 2) = {
  let parts = str(calc.round(x, digits: digits)).split(".")
  let tail = if parts.len() > 1 { parts.at(1) } else { "" }
  parts.at(0) + if digits > 0 { "." + tail + "0" * (digits - tail.len()) } else { "" }
}
// Integer with thousands separators.
#let grouped(x) = {
  let s = str(int(calc.round(float(x))))
  let out = ""
  for (k, c) in s.clusters().enumerate() {
    if k > 0 and calc.rem(s.len() - k, 3) == 0 { out += "," }
    out += c
  }
  out
}
// Time with three significant figures.
#let us(x) = if x == none { [—] } else if x >= 100 { fixed(x, digits: 0) } else if x >= 10 { fixed(x, digits: 1) } else { fixed(x, digits: 2) }
#let sci(x) = if x == none { [—] } else if x == 0 { [0] } else {
  let e = calc.floor(calc.log(calc.abs(x), base: 10))
  let m = calc.round(x / calc.pow(10.0, e), digits: 1)
  if calc.abs(m) >= 10 { m = m / 10; e = e + 1 }
  [#fixed(m, digits: 1)e#e]
}
// A ratio with two significant figures below 0.1, two decimals otherwise.
#let rfmt(r) = if r >= 0.1 { fixed(r) } else {
  fixed(r, digits: calc.min(6, 1 - calc.floor(calc.log(r, base: 10))))
}
#let hash(h, n: 12) = if h == none [—] else { raw(h.slice(0, n)) }
#let issue(n) = link("https://github.com/huashengshao/TIRust/issues/" + str(n))[\##n]
#let head(body) = table.cell(fill: navy, text(fill: white, weight: "bold", size: 8.5pt, body))
#let table-stroke = (x, y) => (top: if y <= 1 { none } else { 0.4pt + luma(225) })

// A comparison cell, mirroring the full report's de-ratio-cell: the paired
// TIRust/reference ratio (median, 99% CI) and the reference's time only when
// both sides qualify; otherwise a grey cell with the reason.
#let vs-cell(entry, cmp, unit: "µs") = {
  if cmp.kind == "ratio" {
    let r = cmp.ratio
    table.cell(fill: ratio-fill(r.median), {
      set par(leading: 0.3em, justify: false)
      text(size: 9pt, weight: "bold")[×#rfmt(r.median)]
      if r.ci99 != none { text(size: 6.5pt, fill: luma(80))[ [#rfmt(r.ci99.at(0)), #rfmt(r.ci99.at(1))]] }
      linebreak()
      text(size: 7pt, fill: luma(70))[#us(entry.us) #unit]
    })
  } else {
    table.cell(fill: pending, {
      set par(leading: 0.25em, justify: false)
      if cmp.kind == "withheld" {
        text(size: 7.5pt, weight: "semibold", fill: luma(70))[No ratio: not qualified]
        linebreak()
      }
      text(size: 6.5pt, fill: luma(85))[#cmp.note]
    })
  }
}

// One provenance paragraph per table, from the build records.
#let when(env) = [#env.started.slice(0, 10) #env.started.slice(11, 16)–#env.finished.slice(11, 16) UTC]
#let tirust-prov(p) = {
  let t = p.tirust
  let h = t.head
  let parts = (
    [TIRust main #hash(h.commit, n: 7)#if t.head_date != none [ (#t.head_date)]#if h.mapped [, recorded as pre-rewrite #hash(h.recorded, n: 7) and mapped with #issue(20)]#if not h.on_main [ (#text(fill: red)[not on main])], #if t.source_tree_dirty [with uncommitted changes] else [clean tree]],
    [#t.rustc.split(" (built").at(0)],
  )
  if t.profile != none { parts.push([#t.profile]) }
  parts.push([RUSTFLAGS #raw(t.rustflags)])
  parts.push([binary #hash(t.sha256)])
  parts.join("; ")
}
#let pins-prov(p) = if p.pins != none [Pins (Cargo.lock at #hash(p.pins.from, n: 7)): Rust #p.pins.rust_toolchain, #p.pins.git.map(g => [#g.repository #hash(g.rev, n: 7)]).join(", ").]
#let refs-prov(p) = {
  let r = p.references
  let fortran(name, x) = [#name #hash(x.sha256) (#x.compiler, #raw(x.flags.join(" ")), baseline x86-64)]
  let parts = ()
  if "iregi" in r { parts.push(fortran([IREGI], r.iregi)) }
  if "collier" in r { parts.push(fortran([COLLIER 1.2.10 (libcollier.a #hash(r.collier.archive_sha256))], r.collier)) }
  if "ninjars" in r {
    let n = r.ninjars
    parts.push([NinjaRS #hash(n.sha256) (#link(n.repository)[alphal00p/ninjars] #hash(n.git_head, n: 7)#if "upstream_base" in n [, upstream #hash(n.upstream_base, n: 7) plus #n.repairs.len() repair]\; #raw(n.cargo))])
  }
  if "quad_reference" in r { parts.push([quadruple-precision IREGI #hash(r.quad_reference.sha256)]) }
  [References: #parts.join("; ").]
}
#let records(p) = [Records: summary #hash(p.summary_sha256), build record #p.build_record #hash(p.build_record_sha256) (SHA-256 prefixes).]
#let prov-block(body) = block(width: 100%, inset: (x: 6pt, y: 5pt), fill: pale, radius: 2pt, {
  set text(size: 7.5pt, fill: luma(40))
  show raw: set text(size: 7pt)
  set par(justify: false, leading: 0.45em)
  [*Provenance.* ]
  body
})
#let timing-prov = {
  let p = caps.timing.provenance
  prov-block[Capture timing #p.capture (#caps.timing.campaign), #when(tc), on CPU #tc.cpu (#tc.cpu_model, host #p.host), one-minute load #grouped(tc.loadavg_start.at(0)) at the start and #grouped(tc.loadavg_end.at(0)) at the end; #tc.rounds.batch1 rounds at batch 1, #tc.rounds.batch32 at batch 32. #tirust-prov(p). #pins-prov(p) #refs-prov(p) #records(p)]
}

#align(center)[
  #text(18pt, weight: "bold", fill: navy)[TIRust benchmark summary]
  #v(-0.4em)
  #text(10pt, fill: luma(80))[#report-date #h(0.6em)·#h(0.6em) TIRust main #raw(caps.timing.provenance.tirust.head.commit.slice(0, 7)) #h(0.6em)·#h(0.6em) #tc.cpu_model]
]

#let st = data.staleness
#let stale = st.heads.filter(s => s.commits_since > 0)
#if stale.len() > 0 {
  block(width: 100%, inset: 7pt, fill: caution, radius: 3pt, {
    set text(size: 9pt)
    for s in stale [
      *Measured on main #raw(s.head.slice(0, 7)) (#s.head_date), not on current main.* When this summary was built, #raw(st.main_ref) was #raw(st.main_head.slice(0, 7)) (#st.main_date), #s.commits_since commits later, with #s.source_files_changed source files under #raw("crates/*/src") changed (+#grouped(s.source_lines_added)/−#grouped(s.source_lines_removed) lines)#if s.pins_now.len() > 0 [ and other pins]. Nothing below was re-measured on that head (Section 4).
    ]
  })
}

Ratios are *TIRust/reference*, each measured in the same capture as paired block medians with a 99% bootstrap interval (below one: TIRust faster; green faster, red slower). No ratio is reconstructed across captures. *A ratio is printed only when both sides qualify*: for single integrals, the campaign accepts both measurements (every lane complete and finite, lane-0 E/A ≤ #data.qualifying_error against the archived reference) and TIRust has no best-effort lane; amplitudes have their own rule (Section 2). Otherwise the cell is grey and names the reason: "No ratio: not qualified" with the failing side, or a request outside the reference's API. TIRust is built in release mode with #raw(caps.timing.provenance.tirust.rustflags) (bit-identical outputs; huashengshao/TIRust\#5); IREGI and COLLIER are built with gfortran `-O3`, baseline x86-64, and NinjaRS with its own release profile. This document keeps the summary tables only; the captures, per-point accuracy deltas and the full report are assets of the release #link(data.release_url)[#data.release_url.split("/").last()].

= Single integrals

#let timing-table(batch) = {
  let rows = data.timing.rows
  figure(kind: table, caption: [#if batch == "batch1" [Single phase-space point] else [Batch of 32 points, time per point]: TIRust (default path, automatic precision rescue) against original IREGI, COLLIER and NinjaRS (contraction with a dense random numerator, against NinjaRS's integrand reduction of it)])[
    #set text(size: 8.5pt)
    #table(columns: (auto, 1fr, 1.3fr, 1.3fr, 1.3fr), stroke: table-stroke, inset: (x: 4pt, y: 3pt), align: (left, right, center, center, center),
      head[Integral], head[TIRust µs], head[vs IREGI], head[vs COLLIER], head[vs NinjaRS],
      ..rows.map(row => {
        let b = row.at(batch)
        let label = [#row.label#if row.table == "extended" [ #text(size: 7pt, fill: luma(90))[(#row.id.split("-").slice(3).join(", "))]]]
        (label, [#us(b.tirust.us)],
         vs-cell(b.iregi, b.vs.iregi),
         vs-cell(b.collier, b.vs.collier),
         vs-cell(b.ninjars, b.vs.ninjars))
      }).flatten())
  ]
}
#let counts = {
  let all = data.timing.rows.map(r => ("batch1", "batch32").map(b => r.at(b).vs.values())).flatten()
  (ratio: all.filter(c => c.kind == "ratio").len(), withheld: all.filter(c => c.kind == "withheld").len(),
   absent: all.filter(c => c.kind == "absent").len())
}
The rows are synthetic: one phase-space point per row with unit-vector shifts and real squared masses 1 to 4; at batch 32, lane $l$ scales the shifts by $(256+l)\/256$ and adds $l\/64$ to the squared masses. Of the #(counts.ratio + counts.withheld + counts.absent) comparisons in the two tables, #counts.ratio carry a ratio, #counts.withheld are withheld because the reference's measurement does not qualify, and #counts.absent are outside the reference's API or not run.

#let timing-prov-short = {
  let p = caps.timing.provenance
  let r = p.references
  prov-block[Capture timing #p.capture, with the builds given under Table 1: TIRust #hash(p.tirust.head.commit, n: 7) (binary #hash(p.tirust.sha256)), IREGI #hash(r.iregi.sha256), COLLIER #hash(r.collier.sha256), NinjaRS #hash(r.ninjars.sha256).]
}
#timing-table("batch1")
#timing-prov
#timing-table("batch32")
#timing-prov-short

== Original IREGI against COLLIER

Reference-only comparison on the shared undotted rows, as absolute times and outcomes from the same capture (no ratio is formed here). Measurements the campaign does not accept are marked.

#figure(kind: table, caption: [Original IREGI (its accepted mode) and COLLIER, µs per point, and their lane outcomes])[
  #set text(size: 8.5pt)
  #table(columns: (auto, 1fr, 1fr, 1fr, 1fr), stroke: table-stroke, inset: (x: 4pt, y: 3pt), align: (left, right, right, right, right),
    head[Integral], head[IREGI, 1 point], head[COLLIER, 1 point], head[IREGI, 32 points], head[COLLIER, 32 points],
    ..data.timing.rows.filter(row => row.table == "ordinary").map(row => {
      let cell(e, absent, mode: false) = if e == none [#text(size: 7pt)[#absent]] else if e.us == none [#e.status] else {
        let lanes = if e.lanes != none and e.lanes.keys() != ("success",) { e.lanes.pairs().map(p => p.at(0) + " " + str(p.at(1))).join(", ") }
        table.cell(fill: if e.accepted { none } else { caution })[#us(e.us)#if mode and e.mode != none [ #text(size: 7pt)[#e.mode]]#if lanes != none [ #text(size: 7pt, fill: luma(90))[(#lanes)]]#if not e.accepted [ #text(size: 7pt, weight: "semibold")[not accepted]]]
      }
      (row.label, cell(row.batch1.iregi, row.batch1.vs.iregi.at("note", default: none), mode: true),
       cell(row.batch1.collier, none), cell(row.batch32.iregi, row.batch32.vs.iregi.at("note", default: none), mode: true),
       cell(row.batch32.collier, none))
    }).flatten())
]
#timing-prov-short

= Amplitudes

Every integral of a one-loop amplitude in one call, #data.amplitudes.at(0).lanes phase-space points per call. TIRust shares sub-results between the integrals of a call (results bit-identical to separate evaluation); COLLIER caches them. Each TIRust lane keeps its loop-rotation test and precision rescue. A ratio is printed only when TIRust certified every integral lane, with no best-effort lane and identical arrays with sharing on and off, and COLLIER returned no non-finite coefficient sum, no sum finite in one cache mode only and no error flag in the compared mode. COLLIER's accuracy flag does not disqualify; its count is shown. The amplitude harness does not compare TIRust's values with COLLIER's: Section 3 gives both codes' accuracy on the same physical points.

#figure(kind: table, caption: [Time per amplitude call and same-capture ratios (ms per call; paired block medians). Shared: one call for all integrals (TIRust's subset store, COLLIER's cache); separate: each integral on its own (no store, no cache)])[
  #set text(size: 8.5pt, hyphenate: false)
  #set par(justify: false)
  #table(columns: (1.5fr, 0.75fr, 1.3fr, 0.8fr, 1.3fr, 1.7fr), stroke: table-stroke, inset: (x: 4pt, y: 3pt), align: (left, right, center, right, center, left),
    head[Amplitude], head[TIRust shared], head[vs COLLIER, cache], head[TIRust separate], head[vs COLLIER, no cache], head[Qualification],
    ..data.amplitudes.map(a => (
      [#a.label #text(size: 7pt, fill: luma(90))[(#a.integrals integrals)]],
      [#fixed(a.ms.at("tirust-shared"), digits: 1)],
      vs-cell((us: a.ms.at("collier-cache")), a.vs.collier_cache, unit: "ms"),
      [#fixed(a.ms.at("tirust-separate"), digits: 1)],
      vs-cell((us: a.ms.at("collier-nocache")), a.vs.collier_nocache, unit: "ms"),
      text(size: 7pt)[TIRust: #grouped(a.tirust.successful) of #grouped(a.tirust.expected) integral lanes certified, #a.tirust.best_effort best effort#if a.tirust.sharing_on_equals_off [, shared = separate bit for bit]. COLLIER: #(a.collier.cache.nonfinite_sums + a.collier.nocache.nonfinite_sums) non-finite sums, #(a.collier.cache.error_flagged + a.collier.nocache.error_flagged) error flags; accuracy flag on #a.collier.nocache.accuracy_flagged of #grouped(a.collier.calls) calls without cache.]
    )).flatten())
]
#{
  let p = caps.amplitude.provenance
  prov-block[Capture amplitude #p.capture (#caps.amplitude.campaign) with the binaries of build record #p.build_record, #when(ac), on CPU #ac.cpu, one-minute load #grouped(ac.loadavg_start.at(0)) at the start and #grouped(ac.loadavg_end.at(0)) at the end; #ac.rounds rounds, points from #raw(ac.points). #tirust-prov(p). TIRust array fingerprints (sharing on): #data.amplitudes.map(a => [#a.id #raw(a.tirust.fingerprint)]).join(", ") (#raw("crates/iregi-rust/tests/amplitude_fingerprints.rs")). #pins-prov(p) #refs-prov(p) #records(p)]
}

= Accuracy

Per-point relative error $E\/A$ against the high-precision reference, on the points of the stability study, with $E = max_j |x_j - x_j^"ref"| \/ w_j$, $A = max_j |x_j^"ref"| \/ w_j$ and $w_j = mu^(d_j + 4 - 2N)$, where $d_j$ is the degree of tensor coefficient $j$; the maxima run over all Cartesian moments and the four complex Laurent slots. This is a dimensionally rescaled whole-array discrepancy against the reference, not an error bound. NinjaRS is measured on the contracted dense random numerator. "Flagged" counts lanes the code itself marks (TIRust: lanes that used the precision rescue).

#figure(kind: table, caption: [Per-point E/A: median, 99th percentile and maximum, points worse than 10#super[−3] and points without an array])[
  #set text(size: 8pt)
  #set par(justify: false)
  #table(columns: (4.4cm, auto, 1fr, 1fr, 1fr, auto, auto, auto), stroke: table-stroke, inset: (x: 4pt, y: 2.5pt), align: (left, left, right, right, right, right, right, right),
    head[Integral], head[Code], head[median], head[p99], head[max], head[> 10#super[−3]], head[no array], head[flagged],
    ..data.stability.map(it => it.codes.enumerate().map(((k, c)) => (
      if k == 0 { table.cell(rowspan: it.codes.len())[#it.label #text(size: 7pt, fill: luma(90))[(#grouped(it.evaluated) points#if it.with_reference != it.evaluated [, #grouped(it.with_reference) with a reference])]] },
      [#c.code#if c.at("contracted", default: false) [ (contracted)]],
      [#sci(c.median)], [#sci(c.p99)], [#sci(c.max)],
      table.cell(fill: if is-num(c.at("above_1e-3")) and c.at("above_1e-3") > 0 { caution } else { none })[#c.at("above_1e-3")],
      [#if c.no_array == none [—] else [#c.no_array]], [#if c.flagged == none [—] else [#c.flagged]],
    ).filter(x => x != none)).flatten()).flatten())
]

*Reference.* TIRust's 256-bit array, used only where quadruple-precision original IREGI (IBP or PV mode) agrees with it to #box[E/A ≤ 10#super[−9]], or, where quadruple-precision IREGI fails (the heptagon and a few hexagon points), where both COLLIER branches (COLI and DD) do; on those points COLLIER's figures are conditioned on that agreement. Points without a confirmed reference are left out. Points per rule: #data.stability.map(it => [#it.id: #it.reference_rules.pairs().map(((rule, n)) => [#rule.replace("256-bit, confirmed by ", "") #grouped(n)]).join(", ")#if it.with_reference != it.evaluated [ (#(it.evaluated - it.with_reference) of #grouped(it.evaluated) points without one)]]).join("; ").

#{
  let p = caps.stability.provenance
  let s = caps.stability.setup
  prov-block[Capture stability #p.capture (#caps.stability.campaign): #grouped(data.stability.map(it => it.evaluated).sum()) points (#hash(caps.stability.points_sha256)), seed #s.seed, $sqrt(s)$ = #s.sqrt_s GeV, $m_t^2$ = #s.mt2 GeV², $m_H$ = #s.mh GeV, $mu$ = #s.mu GeV, $p_T > #s.pt_min$ GeV, $Delta R > #s.dr_min$; accuracy only, so the host's load does not enter. #tirust-prov(p). #pins-prov(p) #refs-prov(p) #records(p)]
}

= Scope and limits

#set par(justify: false)
- *What is measured.* TIRust's default facade (binary64 direct engine, Hybrid, automatic precision rescue) on the 19 synthetic rows of Section 1 and on top-loop physical points: $g g -> H H$ boxes (ranks 4 and 6), $g g -> H g g$ pentagon, $g g -> g g g g$ hexagon and $g g -> g g g g g$ heptagon (Sections 2 and 3).
- *Families not measured* (no timing and no accuracy figure here): $N = 4$ to 7 below rank $N$; massless internal lines and IR-divergent integrals; complex masses; thresholds and other exceptional kinematics; dotted propagators at $N >= 5$ and dimension shifts other than $h = 1$ at $N = 3$; supplied scalar products (#raw("PijMatrix")) at $N >= 6$, where the specialised six- and seven-point plans take Cartesian shifts only.
- *Batch sizes* 1 and 32 only; batch scaling is not measured.
- *Numeric types.* Only binary64 requests are timed (the automatic double-double and MPFR rescue runs inside them). Double-double, Float (MPFR) and Dual workspaces are not timed (deferred by decision of 3 Dec 2026). No per-stage breakdown (preparation, numerator, reduction, scalar masters) is given for the direct engine.
- *Seven points.* N7R7 and the $g g -> g g g g g$ heptagon are measured, but seven-point integrals, including the quarkonium (onia) domain with raised powers of #raw("benchmarks/onia/"), lie outside the validated claim ($N <= 6$, rank $<= 6$).
- *Known defects away from these points.* Open issues #issue(60), #issue(65), #issue(66), #issue(81) and #issue(85) report Success with wrong values at exceptional kinematics (degenerate invariants, near-collinear or nearly coincident shifts, small Gram or Källén determinants, soft lines); #issue(69) is an over-refusal at a soft vertex. Further classes from the MadLoop work are being filed: raised-power (dotted) pentagons served Direct up to 1.1e-7 off, collinear tripled massless lines, an electron line beside a massless line, 1024-bit references that drop the IR pole near a shell, a gate-blind C0 with two massless lines and a small leg, and light-mass residuals. None of them occurs in the benchmark points, and the accuracy figures above do not cover them.
- *Shared host.* Timing ran on one pinned core of a shared host; the load averages are in each provenance block. Same-capture paired ratios cancel most of the drift, absolute times do not, and amplitude ratios against COLLIER moved by up to about 5% between sessions.
#if data.madloop_report_url != none [- *Physical processes.* TIRust inside MadLoop (embedder and bridge, physical processes) is reported separately in #link(data.madloop_report_url)[#data.madloop_report_url.split("/").last()]\; its timings are shared-host measurements whose timing acceptance is not qualified.
]
#for s in st.heads [- *Staleness.* These captures measure main #raw(s.head.slice(0, 7)) (#s.head_date). When this summary was built, #raw(st.main_ref) was #raw(st.main_head.slice(0, 7)) (#st.main_date): #s.commits_since commits later, #s.source_files_changed source files under #raw("crates/*/src") changed (+#grouped(s.source_lines_added)/−#grouped(s.source_lines_removed) lines)#if s.pins_now.len() > 0 [, and the pins moved from #s.pins_before.map(g => [#g.repository #hash(g.rev, n: 7)]).join(", ") to #s.pins_now.map(g => [#g.repository #hash(g.rev, n: 7)]).join(", ")]. No timing or accuracy in this summary was re-measured on that head.
]

= Reproduction

#let tag = data.release_url.split("/").last()
#let cmd(body) = block(width: 100%, inset: 6pt, fill: pending, radius: 2pt, {
  show raw: set text(size: 7pt)
  raw(block: true, lang: "sh", body)
})
#let tp = caps.timing.provenance
#let ap = caps.amplitude.provenance
#let sp = caps.stability.provenance
*This summary* from the release's records, in a TIRust checkout that has #raw(st.main_head.slice(0, 7)) (#raw("scripts/env.sh") provides python3 and typst; #raw("--check") rebuilds the PDF and compares it byte for byte with the committed one):
#cmd("gh release download " + tag + " --repo huashengshao/TIRust -p '" + tag + "-evidence.tar.xz' -p SHA256SUMS\nsha256sum -c --ignore-missing SHA256SUMS && tar xJf " + tag + "-evidence.tar.xz\n" + data.reproduce.summary.split(" --").join(" \\\n    --") + "\nbash scripts/build-benchmark-report.sh --check")

*The captures.* The campaign harness (#raw("build.py"), #raw("run.py"), #raw("summarize.py"), Fortran drivers and the archived reference arrays under #raw("validation/benchmark/")) is in #link(data.evidence_repo)[huashengshao/iregi-rust-evidence]\; the release tarball adds the exact scripts that built and ran these captures (#raw("harness/"), including the amplitude runner used here), their logs and a README. In a checkout of #raw(tp.tirust.head.commit.slice(0, 7)) with that tree, the TIRust binaries are built as recorded (references: flags in the provenance blocks):
#cmd(("timing", "amplitude", "stability").map(r => "RUSTFLAGS=\"" + caps.at(r).provenance.tirust.rustflags + "\" " + caps.at(r).provenance.tirust.cargo).join("\n"))
and the captures run, stability first (accuracy only), then timing and amplitudes on an idle core in 128–255 while the one-minute load is below 300:
#cmd("H=validation/benchmark/" + caps.stability.campaign + "; D=validation/benchmark/" + caps.timing.campaign + "\n" +
  "python3 $H/run.py " + ac.points + " OUT-S --workers 24 --only ID   # per integral\n" +
  "python3 $H/summarize.py OUT-S " + ac.points + " $H/build-" + sp.build_record + ".json $H/summary-" + sp.capture + ".json\n" +
  "python3 $D/run.py --cpu CPU --inputs inputs-003.json --build-record build-" + tp.build_record + ".json" + tc.skip_iregi.map(x => " --skip-iregi " + x).join("") + " --output OUT-T\n" +
  "python3 $D/summarize.py OUT-T $D/summary-" + tp.capture + ".json $D/build-" + tp.build_record + ".json\n" +
  "python3 $D/amplitude/run.py --cpu CPU --build-record build-" + ap.build_record + ".json --output summary-" + ap.capture + ".json --amplitudes " + data.amplitudes.map(a => a.id).join(","))
The full report of these captures (method, every lane, earlier captures) is #raw("benchmark-full-*.pdf") in the same release, built from #raw("docs/benchmark.typ") of the evidence repository plus the release's #raw(".typ") patch.
