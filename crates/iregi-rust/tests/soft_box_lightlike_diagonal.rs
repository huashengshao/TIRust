//! The soft box with a lightlike diagonal (huashengshao/TIRust#81) at every
//! precision, and the hexagon of finding 3 of the review of #71 that contains
//! it, on MadGraph's facade.
//!
//! The box: lines with squared masses (6, 2.328125, 0, 24.25), legs
//! (-1.140625, 2.328125, 24.25, 15.28125), the diagonal between lines 0 and 2
//! lightlike and the other one -5.890625. Line 2 is massless and both its legs
//! are on the shells of its neighbours, so the box has a soft 1/eps pole. Up to
//! oneloop cdbc912 every D0 entry point returned NaN or a finite value without
//! the pole here, and only the 512-bit tier served the hexagon (#81).
//! alphal00p/oneloopmaster#25 (2977cf7) fixed the D0; TIRust pins it since #83.
//!
//! Reference: oneloopmaster's `tests/d0_infrared_relabelling.rs` (cb60f3d, the
//! revision pinned here), case "three-masses-light-like-soft-channel". That case
//! is this box scaled by 1e4 at mu^2 = 1e6: the limit of the lightlike channel
//! to zero, as the mean of the channel at +-1e-21 at 512 bits, with COLLIER's
//! COLI at the channel 0 agreeing to 1e-15. D0 scales as lambda^-2 in its
//! invariants, masses and mu^2, so here (mu^2 = 100) the reference is 1e8
//! times that case's values.
use iregi_rust::{
    Convention, DirectReductionPlan, EmbedderOptions, KinematicsBatch, LaneRoute, LaneStatus, ReductionSettings,
    ScaleInput, TensorReductionPlan, TensorWorkspace,
};
use symbolica::domains::float::{Complex, DoubleFloat, Float, Real, RealLike};

const BITS: u32 = 1200;

/// The hexagon of finding 3 (native convention, invariants from the shifts).
/// Lines 0, 3, 4, 5 are the box of #81.
const SHIFTS: [[f64; 4]; 6] = [
    [0.0, 0.0, 0.0, 0.0],
    [-0.75, -3.125, -1.25, -2.375],
    [-2.875, -1.25, -1.75, -1.375],
    [-1.375, 1.0, 1.375, -0.375],
    [1.125, -0.125, 0.5, 1.0],
    [-4.5, -1.375, -1.75, 0.125],
];
const MASSES: [f64; 6] = [6.0, 4.5, 2.75, 2.328125, 0.0, 24.25];
const BOX: [usize; 4] = [0, 3, 4, 5];

/// oneloopmaster's values for the box scaled by 1e4 at mu^2 = 1e6 (OneLoop's
/// normalization): finite part and 1/eps; the 1/eps^2 part is zero.
const OLM_FINITE: &str = "-3.68844815032443930075378605383714008E-10";
const OLM_SINGLE: &str = "-8.13642625824364612816020103648584122E-11";

fn settings(n: usize, rank: u16, powers: &[u16]) -> ReductionSettings {
    let mut settings = ReductionSettings::new(n, rank);
    settings.powers = powers.to_vec();
    settings.scale_input = ScaleInput::MuSquared;
    settings
}

fn row(members: &[usize], mu2: f64) -> Vec<Complex<f64>> {
    members
        .iter()
        .flat_map(|&k| SHIFTS[k])
        .chain(members.iter().map(|&k| MASSES[k]))
        .chain([mu2])
        .map(|x| Complex::new(x, 0.0))
        .collect()
}

fn batch<T: symbolica::domains::float::SingleFloat>(values: Vec<Complex<T>>) -> KinematicsBatch<T> {
    KinematicsBatch { rows: 1, components: 1, values }
}

fn madgraph() -> EmbedderOptions {
    EmbedderOptions {
        method_choice: false,
        precision_tiers: true,
        tier_margin_bits: 0,
        double_double_headroom_bits: 26,
        ..EmbedderOptions::default()
    }
}

fn big(x: f64) -> Float {
    Float::with_val(BITS, x)
}

fn lift_f64(values: &[Complex<f64>]) -> Vec<Complex<Float>> {
    values.iter().map(|z| Complex::new(big(z.re), big(z.im))).collect()
}

fn dd_to_float(x: &DoubleFloat) -> Float {
    let hi = x.to_f64();
    let lo = (x.clone() - DoubleFloat::from(hi)).to_f64();
    big(hi) + big(lo)
}

/// The direct engine at `bits` on the binary64 inputs, with the stability
/// threshold 2^-(bits - 120) capped at 2^-1000 (as in #81), and the result
/// rounded to `BITS`.
fn direct_float(settings: &ReductionSettings, values: &[Complex<f64>], bits: u32) -> (LaneStatus, Vec<Complex<Float>>) {
    let mut workspace = DirectReductionPlan::new(settings.clone()).unwrap().workspace(Float::new(bits)).unwrap();
    workspace.set_stability_threshold(Float::with_val(bits, 2f64.powi(-(bits as i32 - 120).min(1000))));
    let lifted = values.iter().map(|z| Complex::new(Float::with_val(bits, z.re), Float::with_val(bits, z.im))).collect();
    let result = workspace.reduce_batch(&batch(lifted)).unwrap();
    let widen = |x: &Float| {
        let mut x = x.clone();
        x.set_prec(BITS);
        x
    };
    let lane = result.lane(0).map(|l| l.iter().map(|z| Complex::new(widen(&z.re), widen(&z.im))).collect());
    (result.statuses[0].clone(), lane.unwrap_or_default())
}

/// `max |value - reference| / max |reference|` over the lane. A lane with a
/// non-finite slot is infinitely far off (`f64::max` would drop a NaN).
fn error(values: &[Complex<Float>], reference: &[Complex<Float>]) -> f64 {
    assert_eq!(values.len(), reference.len(), "value and reference lengths");
    if !values.iter().all(|z| z.re.to_f64().is_finite() && z.im.to_f64().is_finite()) {
        return f64::INFINITY;
    }
    let norm = |re: Float, im: Float| (re.clone() * &re + &(im.clone() * &im)).sqrt().to_f64();
    let scale = reference.iter().map(|z| norm(z.re.clone(), z.im.clone())).fold(0.0, f64::max);
    let worst = values
        .iter()
        .zip(reference)
        .map(|(v, r)| norm(v.re.clone() - &r.re, v.im.clone() - &r.im))
        .fold(0.0, f64::max);
    worst / scale
}

/// The box's invariants are those of the reference case divided by 1e4, exactly.
#[test]
fn box_kinematics_match_the_oneloopmaster_case() {
    let square = |a: [f64; 4]| a[0] * a[0] - a[1] * a[1] - a[2] * a[2] - a[3] * a[3];
    let sub = |a: [f64; 4], b: [f64; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
    let q = BOX.map(|k| SHIFTS[k]);
    // D0 order: p1^2, p2^2, p3^2, p4^2 (lines 0-1, 1-2, 2-3, 3-0), then the
    // channels between lines 0-2 and 1-3.
    let invariants = [
        square(sub(q[1], q[0])),
        square(sub(q[2], q[1])),
        square(sub(q[3], q[2])),
        square(sub(q[0], q[3])),
        square(sub(q[2], q[0])),
        square(sub(q[3], q[1])),
    ];
    let case = [-11406.25, 23281.25, 242500.0, 152812.5, 0.0, -58906.25];
    assert_eq!(invariants, case.map(|x| x / 1e4));
    assert_eq!(BOX.map(|k| MASSES[k]), [60000.0, 23281.25, 0.0, 242500.0].map(|x| x / 1e4));
}

/// The #81 box on every route of #81's table (binary64, double-double, 256 to
/// 3072 bits, the default facade and MadGraph's) against oneloopmaster's
/// reference: success with the soft pole, and the finite part to the precision
/// of each route (for the MPFR routes, to the 36 digits of the reference).
#[test]
fn soft_box_with_a_lightlike_diagonal_at_every_precision() {
    let mut s = settings(4, 0, &[1; 4]);
    s.convention = Convention::OneLoop;
    let values = row(&BOX, 100.0);
    let scale = big(1e8);
    let parse = |x: &str| Float::parse(x, Some(BITS)).unwrap() * &scale;
    let zero = || Complex::new(big(0.0), big(0.0));
    // Slots: UV, 1/eps, 1/eps^2, finite.
    let reference = vec![zero(), Complex::new(parse(OLM_SINGLE), big(0.0)), zero(), Complex::new(parse(OLM_FINITE), big(0.0))];

    let mut results: Vec<(String, LaneStatus, Vec<Complex<Float>>, f64)> = Vec::new();
    {
        let mut w = DirectReductionPlan::new(s.clone()).unwrap().workspace(0.0f64).unwrap();
        let r = w.reduce_batch(&batch(values.clone())).unwrap();
        results.push(("binary64".into(), r.statuses[0].clone(), r.lane(0).map(lift_f64).unwrap_or_default(), 1e-14));
    }
    {
        let mut w = DirectReductionPlan::new(s.clone()).unwrap().workspace(DoubleFloat::from(0.0)).unwrap();
        let lifted = values.iter().map(|z| Complex::new(DoubleFloat::from(z.re), DoubleFloat::from(z.im))).collect();
        let r = w.reduce_batch(&batch(lifted)).unwrap();
        let lane = r.lane(0).map(|l| l.iter().map(|z| Complex::new(dd_to_float(&z.re), dd_to_float(&z.im))).collect());
        results.push(("double-double".into(), r.statuses[0].clone(), lane.unwrap_or_default(), 1e-30));
    }
    for bits in [256u32, 384, 512, 640, 768, 1024, 1536, 2048, 3072] {
        let (status, lane) = direct_float(&s, &values, bits);
        results.push((format!("{bits} bits"), status, lane, 1e-34));
    }
    let plan = TensorReductionPlan::new(s.clone()).unwrap();
    for (name, options) in [("default facade", None), ("MadGraph's facade", Some(madgraph()))] {
        let mut facade = match options {
            Some(o) => TensorWorkspace::new_embedded(&plan, 0.0f64, o).unwrap(),
            None => TensorWorkspace::new(&plan, 0.0f64).unwrap(),
        };
        let r = facade.reduce_batch(&batch(values.clone())).unwrap();
        if options.is_some() {
            assert_eq!(facade.last_lane_routes().unwrap()[0], LaneRoute::Direct, "{name}");
        }
        results.push((name.into(), r.statuses[0].clone(), r.lane(0).map(lift_f64).unwrap_or_default(), 1e-14));
    }

    let mut failures = Vec::new();
    for (name, status, lane, tolerance) in results {
        if status != LaneStatus::Success {
            failures.push(format!("{name}: {status:?}"));
            continue;
        }
        assert!(lane[1].re.to_f64() < 0.0, "{name}: the soft pole is missing: {:?}", lane[1].re.to_f64());
        let e = error(&lane, &reference);
        println!("{name}: {e:.2e} off oneloopmaster's reference");
        if !(e <= tolerance) {
            failures.push(format!("{name}: {e:e} (tolerance {tolerance:e})"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Finding 3 of the review of #71: the hexagon with lines 3 and 4 doubled, the
/// same hexagon with unit powers, and the two pentagons of the doubled one that
/// contain the #81 box, ranks 0 to 3, on MadGraph's facade options. Before
/// oneloopmaster#25 only the 512-bit tier served them; now binary64 does
/// (`Direct`), within 1e-10 of the direct engine at 1024 bits.
#[test]
fn finding_three_hexagon_and_pentagons_on_madgraphs_facade() {
    let integrals: [(&str, Vec<usize>, Vec<u16>); 4] = [
        ("hexagon", vec![0, 1, 2, 3, 4, 5], vec![1, 1, 1, 2, 2, 1]),
        ("unit-power hexagon", vec![0, 1, 2, 3, 4, 5], vec![1; 6]),
        ("pentagon {0, 1, 3, 4, 5}", vec![0, 1, 3, 4, 5], vec![1, 1, 2, 2, 1]),
        ("pentagon {0, 2, 3, 4, 5}", vec![0, 2, 3, 4, 5], vec![1, 1, 2, 2, 1]),
    ];
    let mut failures = Vec::new();
    for (name, members, powers) in &integrals {
        for rank in 0..=3u16 {
            let s = settings(members.len(), rank, powers);
            let values = row(members, 4.0);
            let (status, reference) = direct_float(&s, &values, 1024);
            assert_eq!(status, LaneStatus::Success, "{name}, rank {rank}: 1024-bit reference");
            let plan = TensorReductionPlan::new(s).unwrap();
            let mut facade = TensorWorkspace::new_embedded(&plan, 0.0f64, madgraph()).unwrap();
            let r = facade.reduce_batch(&batch(values)).unwrap();
            let route = facade.last_lane_routes().unwrap()[0];
            if r.statuses[0] != LaneStatus::Success || route != LaneRoute::Direct {
                failures.push(format!("{name}, rank {rank}: {route:?} {:?}", r.statuses[0]));
                continue;
            }
            let e = error(&lift_f64(r.lane(0).unwrap()), &reference);
            println!("{name}, rank {rank}: Direct, {e:.2e} off 1024 bits");
            if !(e <= 1e-10) {
                failures.push(format!("{name}, rank {rank}: {e:e}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
