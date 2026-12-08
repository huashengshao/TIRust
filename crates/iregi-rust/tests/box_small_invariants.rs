//! Binary64 boxes with small external invariants against heavy internal lines
//! (huashengshao/TIRust#101): the issue's lanes at ranks 0 to 3 through the
//! raw direct engine and MadGraph's embedder (each at the default gate and
//! at MadGraph's request, 1e-10) and the default facade, against the direct
//! engine at 1024 bits on the same binary64 inputs.
//!
//! The lanes come from a set of random boxes with light lines beside heavy
//! ones (MadLoop convention, supplied invariants, `mu^2` the largest squared
//! mass). On main e4f03f1 MadGraph's embedder served them `Direct`,
//! `Success`, every master accurate and both normalized Gram determinants
//! ordinary: lane 4726 (`s` = 12.6 against `m_t^2`) 1.4e-8 off at rank 1,
//! 1.4e-4 at rank 2 and 0.97 at rank 3. A PV step solves `Z x = R` with `R`
//! of the masses' size `h = max |f_i|` (`f_i = s_0i - m_i^2 + m_0^2`) and `Z`
//! of the size of the invariants, so it amplifies rounding by about
//! `h ||Z^-1||` per rank, where the Gram gate held only the smaller of the
//! two factors (`h / max |Z_ij|` and the Gram system's conditioning). The
//! gate now also holds a heavy-line estimate to a fixed-precision floor
//! (`2^19` in binary64, `2^82` in double-double): the amplification
//! `A = (h - 2 max |Z_ij|) ||Z^-1||` raised to the subset's rank, times an
//! allowance for the binary64 masters, which lose accuracy with the same
//! kinematics (`A^(3/2)` for a triangle, `A^(1/2)` for a box; a bubble's
//! estimate is `A^rank / 16`). The refused lanes go to the precision tiers.
//!
//! Every lane at every rank is `Success` within the request, or refused and
//! served by the tiers within it, but those in `KNOWN_RESIDUAL`: wrong
//! `Success` lanes the fix does not reach, held to twice their measured
//! error. The default facade (loop-rotation test, its own rescue) serves
//! every lane here within the request; its residual elsewhere on the random
//! boxes is for its a posteriori checks (P4b), not for this gate.
use iregi_rust::{
    Convention, DirectReductionPlan, EmbedderOptions, InvariantInput, KinematicsBatch, LaneRoute, LaneStatus,
    ReductionSettings, ScaleInput, TensorReductionPlan, TensorWeights, TensorWorkspace,
};
use symbolica::domains::float::{Complex, Float, RealLike};

/// MadGraph's request.
const REQUEST: f64 = 1e-10;

/// A lane: label, shifts q0..q3, invariants (s01, s02, s03, s12, s13, s23),
/// squared masses, mu^2.
struct Lane {
    label: &'static str,
    shifts: [f64; 16],
    invariants: [f64; 6],
    masses: [f64; 4],
    mu2: f64,
}

const TAU: f64 = 3.157729;
const TOP: f64 = 29929.0;
const ELECTRON: f64 = 2.6112099999999997e-7;

const LANES: [Lane; 5] = [
    Lane {
        label: "4726 (tau, t, tau, 0), s = 12.6",
        shifts: [
            0.0, 0.0, 0.0, 0.0, 2.221043513138875, 0.0, 0.0, 1.3324058267871224, 3.5534493399259977, 0.0, 0.0, 0.0,
            1.3324058267871228, -1.2499357722827737, 0.0, -0.46148223413706957,
        ],
        invariants: [TAU, 12.627002211420509, 0.0, 0.0, -3.990696872353896, TAU],
        masses: [TAU, TOP, TAU, 0.0],
        mu2: TOP,
    },
    Lane {
        label: "15640 (0, tau, t, 0), s = 3.23",
        shifts: [
            0.0, 0.0, 0.0, 0.0, 1.7771220627955235, 0.0, 0.0, 0.020828491894922176, 1.7979505546904442, 0.0, 0.0,
            0.0, 0.869389890585314, -0.8367627604858136, 0.0, 0.23593826420507877,
        ],
        invariants: [TAU, 3.232626197111676, 0.0, 0.0, 0.07753356498629912, 0.106386125071416],
        masses: [0.0, TAU, TOP, 0.0],
        mu2: TOP,
    },
    Lane {
        label: "6668 (c, Z, b, c), s = 37.2",
        shifts: [
            0.0, 0.0, 0.0, 0.0, 5.574035871692692, 0.0, 0.0, 0.5215941858710831, 6.0956300575637625, 0.0, 0.0, 0.0,
            3.0478150287818813, -1.0095420166366087, 0.0, 2.4535691077110484,
        ],
        invariants: [30.797815404182387, 37.1567057986748, 2.25, 0.0, 1.6300895651837548, 2.25],
        masses: [2.25, 8315.251344, 22.090000000000003, 2.25],
        mu2: 8315.251344,
    },
    Lane {
        label: "18564 (tau, tau, t, e), s = 340",
        shifts: [
            0.0, 0.0, 0.0, 0.0, 17.36479451475356, 0.0, 0.0, 1.0680101774849775, 18.432804692238538, 0.0, 0.0, 0.0,
            9.216402346119269, -7.331163464026975, 0.0, 5.585348195884367,
        ],
        invariants: [300.39544280040377, 339.76828882221105, 0.0, 0.0, -7.756005574899888, 0.0],
        masses: [TAU, TAU, TOP, ELECTRON],
        mu2: TOP,
    },
    Lane {
        label: "10505 (0, t, e, H), s = 1.66e4, s12 = m_e^2",
        shifts: [
            0.0, 0.0, 0.0, 0.0, 64.93257332607172, 0.0, 0.0, 63.769370018469985, 128.70194334658908, 0.0, 0.0, 0.0,
            125.05324078325862, -3.371714084340507, 0.0, -1.3944800210523396,
        ],
        invariants: [149.70652619314234, 16564.190221188623, 15625.0, ELECTRON, -643.201152342243, 0.0],
        masses: [0.0, TOP, ELECTRON, 15625.0],
        mu2: TOP,
    },
];

/// What the binary64 pass (raw, and MadGraph's first pass) does with a lane.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Pass {
    /// Served within the request.
    Served,
    /// Refused by the heavy-line floor at both gates; the tiers serve it.
    Heavy,
    /// Within the request on main e4f03f1: served within the request, or
    /// refused on the heavy-line floor and served by a tier within it (the
    /// floor's calibration trades some such lanes for wrong ones caught).
    Good,
    /// A wrong `Success` this fix does not reach (`KNOWN_RESIDUAL`).
    Residual,
}

/// (lane, rank, binary64 pass, MadGraph's embedder at gate None on main
/// e4f03f1). Lane 10505 at rank 3 is refused on its bubble of lines 1 and 2
/// (`p^2 = m_e^2` against `m_t^2`), the others on a box or triangle.
const CASES: [(usize, u16, Pass, &str); 20] = [
    (0, 0, Pass::Served, "Direct, 2.1e-12 off"),
    (0, 1, Pass::Heavy, "Direct, 1.4e-8 off"),
    (0, 2, Pass::Heavy, "Direct, 1.4e-4 off"),
    (0, 3, Pass::Heavy, "Direct, 0.97 off"),
    (1, 0, Pass::Served, "Direct, 3.4e-16 off"),
    (1, 1, Pass::Heavy, "Direct, 1.5e-8 off"),
    (1, 2, Pass::Heavy, "Direct, 0.96 off"),
    (1, 3, Pass::Heavy, "Tier(106), 1.3e-8 off"),
    (2, 0, Pass::Served, "Direct, 2.8e-14 off"),
    (2, 1, Pass::Heavy, "Direct, 2.5e-10 off"),
    (2, 2, Pass::Heavy, "Direct, 7.9e-6 off"),
    (2, 3, Pass::Heavy, "Direct, 0.37 off"),
    (3, 0, Pass::Served, "Direct, 4.8e-16 off"),
    (3, 1, Pass::Good, "Direct, 1.2e-11 off"),
    (3, 2, Pass::Heavy, "Direct, 4.0e-7 off"),
    (3, 3, Pass::Heavy, "Direct, 1.1e-2 off"),
    (4, 0, Pass::Served, "Direct, 2.2e-15 off"),
    (4, 1, Pass::Served, "Direct, 2.3e-12 off"),
    (4, 2, Pass::Residual, "Direct, 6.3e-10 off"),
    (4, 3, Pass::Heavy, "Direct, 6.9e-5 off"),
];

/// Lanes whose Gram estimate is also below the default gate (1e-12): the
/// others the heavy-line floor refuses alone (an `Unstable` without the
/// threshold's or the relations' text).
const GRAM_REFUSED_AT_DEFAULT_GATE: [(usize, u16); 1] = [(1, 3)];

/// Wrong `Success` lanes left: (lane, rank, measured error, why). Raw binary64
/// and MadGraph's embedder serve them `Direct` at both gates with the same
/// value; the test holds them to twice the measured error (or accepts a
/// refusal the tiers serve within the request).
const KNOWN_RESIDUAL: [(usize, u16, f64, &str); 1] = [(
    4,
    2,
    6.33e-10,
    "a box Gram system of ordinary size (estimate 1.2e-8 at rank 2) that both gates admit, not a heavy line; the binary64 masters are within 5.1e-14",
)];

fn settings(rank: u16) -> ReductionSettings {
    let mut settings = ReductionSettings::new(4, rank);
    settings.convention = Convention::MadLoop;
    settings.tensor_weights = TensorWeights::Components;
    settings.invariants = InvariantInput::SuppliedInvariants;
    settings.scale_input = ScaleInput::MuSquared;
    settings
}

fn values(lane: &Lane) -> Vec<Complex<f64>> {
    lane.shifts
        .iter()
        .chain(&lane.invariants)
        .chain(&lane.masses)
        .chain([&lane.mu2])
        .map(|&x| Complex::new(x, 0.0))
        .collect()
}

fn batch<T: symbolica::domains::float::SingleFloat>(values: Vec<Complex<T>>) -> KinematicsBatch<T> {
    KinematicsBatch { rows: 1, components: 1, values }
}

fn madgraph(gate: Option<f64>) -> EmbedderOptions {
    EmbedderOptions {
        method_choice: false,
        precision_tiers: true,
        tier_margin_bits: 0,
        double_double_headroom_bits: 26,
        gate,
        ..EmbedderOptions::default()
    }
}

/// The same binary64 inputs at 1024 bits, taken as exact.
fn reference(values: &[Complex<f64>], rank: u16) -> Vec<(f64, f64)> {
    let bits = 1024;
    let mut workspace = DirectReductionPlan::new(settings(rank)).unwrap().workspace(Float::new(bits)).unwrap();
    workspace.set_stability_threshold(Float::with_val(bits, 2f64.powi(-(bits as i32 - 120))));
    let lifted = values.iter().map(|z| Complex::new(Float::with_val(bits, z.re), Float::with_val(bits, z.im))).collect();
    let result = workspace.reduce_batch(&batch(lifted)).unwrap();
    assert_eq!(result.statuses[0], LaneStatus::Success, "1024-bit reference");
    result.lane(0).unwrap().iter().map(|z| (z.re.to_f64(), z.im.to_f64())).collect()
}

/// max |v - r| / max |r| over the whole tensor.
fn error(values: &[Complex<f64>], reference: &[(f64, f64)]) -> f64 {
    assert_eq!(values.len(), reference.len(), "value and reference lengths");
    assert!(values.iter().all(|z| z.re.is_finite() && z.im.is_finite()), "non-finite value: {values:?}");
    let scale = reference.iter().map(|r| r.0.hypot(r.1)).fold(0.0, f64::max);
    let worst = values.iter().zip(reference).map(|(v, r)| (v.re - r.0).hypot(v.im - r.1)).fold(0.0, f64::max);
    worst / scale
}

/// The measured error of a `KNOWN_RESIDUAL` lane.
fn residual(lane: usize, rank: u16) -> Option<f64> {
    KNOWN_RESIDUAL.iter().find(|&&(l, r, _, _)| l == lane && r == rank).map(|&(_, _, e, _)| e)
}

/// A served lane: within the request, or, for a known residual, within
/// twice its measured error.
fn check_served(tag: &str, e: f64, known: Option<f64>, failures: &mut Vec<String>) {
    match known {
        Some(measured) if e > 2.0 * measured => failures.push(format!("{tag}: {e:e} off, beyond twice the measured {measured:e}")),
        None if e > REQUEST => failures.push(format!("{tag}: {e:e} off")),
        _ => {}
    }
}

/// The raw binary64 direct engine at the default gate (1e-12) and at
/// MadGraph's request: `Success` within the request (or a known residual),
/// or, for `Pass::Heavy` and `Pass::Good`, the heavy-line floor's refusal
/// (the tiers' values are checked on MadGraph's embedder). At the default
/// gate a refusal on the floor alone carries neither the threshold's text
/// nor the relations'.
fn check_direct(lane: &Lane, index: usize, rank: u16, pass: Pass, reference: &[(f64, f64)], failures: &mut Vec<String>) {
    let plan = DirectReductionPlan::new(settings(rank)).unwrap();
    for gate in [None, Some(REQUEST)] {
        let mut workspace = plan.workspace(0.0f64).unwrap();
        if let Some(gate) = gate {
            workspace.set_stability_threshold(gate);
        }
        let result = workspace.reduce_batch(&batch(values(lane))).unwrap();
        let tag = format!("{}, rank {rank}, raw binary64 at gate {gate:?}", lane.label);
        match &result.statuses[0] {
            LaneStatus::Success => {
                let e = error(result.lane(0).unwrap(), reference);
                println!("{tag}: Success, {e:e} off");
                if pass == Pass::Heavy {
                    failures.push(format!("{tag}: served {e:e} off, not refused"));
                } else {
                    check_served(&tag, e, residual(index, rank), failures);
                }
            }
            LaneStatus::Unstable(reason) => {
                println!("{tag}: refused ({reason})");
                if pass == Pass::Served {
                    failures.push(format!("{tag}: refused ({reason})"));
                } else if matches!(pass, Pass::Heavy | Pass::Good) {
                    if !reason.contains("heavy lines against small invariants") {
                        failures.push(format!("{tag}: refused, but not by the heavy-line floor ({reason})"));
                    }
                    let floor_alone = gate.is_none() && !GRAM_REFUSED_AT_DEFAULT_GATE.contains(&(index, rank));
                    if floor_alone && (reason.contains("below the threshold") || reason.contains("linearly dependent")) {
                        failures.push(format!("{tag}: refused, but not by the heavy-line floor alone ({reason})"));
                    }
                }
            }
            other => failures.push(format!("{tag}: {other:?}")),
        }
    }
}

/// MadGraph's embedder (`madgraph(gate)`, gate None and the request) or the
/// default facade (`None`): `Success` within the request on the expected
/// route (`Direct` for a served lane, a precision tier for a refused one,
/// either for `Pass::Good`), or a known residual within twice its measured
/// error.
fn check_facade(
    facade: &mut TensorWorkspace<f64>,
    tag: &str,
    lane: &Lane,
    index: usize,
    rank: u16,
    pass: Pass,
    reference: &[(f64, f64)],
    failures: &mut Vec<String>,
) {
    let result = facade.reduce_batch(&batch(values(lane))).unwrap();
    let route = facade.last_lane_routes().map(|routes| routes[0]);
    if result.statuses[0] != LaneStatus::Success {
        failures.push(format!("{tag}: {:?} ({route:?})", result.statuses[0]));
        return;
    }
    let e = error(result.lane(0).unwrap(), reference);
    println!("{tag}: {route:?}, {e:e} off");
    match route {
        // The default facade reports no routes: within the request.
        None => check_served(tag, e, None, failures),
        Some(LaneRoute::Direct) if pass != Pass::Heavy => check_served(tag, e, residual(index, rank), failures),
        Some(LaneRoute::Tier(_)) if pass != Pass::Served => check_served(tag, e, None, failures),
        Some(other) => failures.push(format!("{tag}: route {other:?}, {e:e} off")),
    }
}

#[test]
fn boxes_with_small_invariants_against_heavy_lines_are_refused_and_served_by_the_tiers() {
    let mut failures = Vec::new();
    for &(index, rank, pass, before) in &CASES {
        let lane = &LANES[index];
        println!("{}, rank {rank}: {before} on main e4f03f1", lane.label);
        let reference = reference(&values(lane), rank);
        check_direct(lane, index, rank, pass, &reference, &mut failures);
        let plan = TensorReductionPlan::new(settings(rank)).unwrap();
        let mut default = TensorWorkspace::new(&plan, 0.0f64).unwrap();
        let tag = format!("{}, rank {rank}, default facade", lane.label);
        check_facade(&mut default, &tag, lane, index, rank, pass, &reference, &mut failures);
        for gate in [None, Some(REQUEST)] {
            let mut embedded = TensorWorkspace::new_embedded(&plan, 0.0f64, madgraph(gate)).unwrap();
            let tag = format!("{}, rank {rank}, MadGraph's embedder at gate {gate:?}", lane.label);
            check_facade(&mut embedded, &tag, lane, index, rank, pass, &reference, &mut failures);
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Rank 3 of lane 15640: binary64 refuses it on its triangle of lines 1 to 3
/// (reported estimate `(6.6e6)^-3.5 = 1.3e-24`, which MadGraph's
/// double-double tier admits from `2^-80 = 8.3e-25`); the double-double tier
/// refuses it on its triangle of lines 0 to 2, which the binary64 pass did not
/// reach, whose estimate `(6.9e7)^3.5 = 2.7e27` is beyond double-double's
/// floor `2^82` (it served the lane 1.3e-8 off before the floor), and the
/// 256-bit tier serves it.
#[test]
fn double_double_keeps_its_own_heavy_line_floor() {
    let lane = &LANES[1];
    let rank = 3;
    let reference = reference(&values(lane), rank);
    let plan = TensorReductionPlan::new(settings(rank)).unwrap();
    let mut embedded = TensorWorkspace::new_embedded(&plan, 0.0f64, madgraph(None)).unwrap();
    let result = embedded.reduce_batch(&batch(values(lane))).unwrap();
    assert_eq!(result.statuses[0], LaneStatus::Success);
    assert_eq!(embedded.last_lane_routes().unwrap()[0], LaneRoute::Tier(256));
    let e = error(result.lane(0).unwrap(), &reference);
    assert!(e <= REQUEST, "{e:e}");
    let diagnostics = &embedded.last_diagnostics()[0];
    let double_double = diagnostics
        .iter()
        .find(|note| note.starts_with("direct engine at 106 bits:"))
        .unwrap_or_else(|| panic!("no double-double pass: {diagnostics:#?}"));
    assert!(
        double_double.contains("Unstable") && double_double.contains("heavy lines against small invariants"),
        "{double_double}"
    );
}

/// The default `EmbedderOptions` (the a priori method choice, no precision
/// tiers): a lane refused on the heavy-line floor alone has a Gram system of
/// ordinary size, which the method choice's small-Gram expansions do not
/// target, so it does not take the choice and comes back refused. Lane 4726
/// at rank 3 was served `Direct` 0.97 off on main e4f03f1 with these options.
#[test]
fn default_embedder_options_refuse_lanes_on_the_heavy_line_floor() {
    let lane = &LANES[0];
    let plan = TensorReductionPlan::new(settings(3)).unwrap();
    let mut embedded = TensorWorkspace::new_embedded(&plan, 0.0f64, EmbedderOptions::default()).unwrap();
    let result = embedded.reduce_batch(&batch(values(lane))).unwrap();
    match &result.statuses[0] {
        LaneStatus::Unstable(reason) => {
            assert!(reason.contains("heavy lines against small invariants"), "{reason}");
            assert!(!reason.contains("below the threshold"), "{reason}");
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(embedded.last_lane_routes().unwrap()[0], LaneRoute::Refused);
    let diagnostics = &embedded.last_diagnostics()[0];
    assert!(
        diagnostics.iter().any(|note| note == "a priori method choice: not taken (heavy-line floor)"),
        "{diagnostics:#?}"
    );
}
