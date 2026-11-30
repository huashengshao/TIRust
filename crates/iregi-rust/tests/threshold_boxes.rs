//! Binary64 rank-3 boxes with `s` or a leg next to the two-particle threshold
//! of two massive propagators, on MadGraph's facade options
//! (huashengshao/TIRust#89, from the review of #88).
//!
//! oneloopmaster's binary64 D0 takes its double-double kernels next to such a
//! threshold since alphal00p/oneloopmaster#28, but up to 870387c its B0 and C0
//! did not, and lost about `u |a| / √|λ|` there (`a = m_i + m_j - p`, `λ` the
//! Källén function of the leg). The direct engine's checks do not see a
//! master's loss, so it served these lanes `Direct`, `Success`, 2.5e-9 to
//! 1.4e-7 off. Since alphal00p/oneloopmaster#34 bubbles and triangles take the
//! double-double kernels too, and the lanes are within 1e-12 of the direct
//! engine at 1024 bits on the same binary64 inputs.
use iregi_rust::{
    Convention, DirectReductionPlan, EmbedderOptions, InvariantInput, KinematicsBatch, LaneRoute, LaneStatus,
    ReductionSettings, ScaleInput, TensorReductionPlan, TensorWeights, TensorWorkspace,
};
use symbolica::domains::float::{Complex, Float, RealLike};

const RANK: u16 = 3;

fn settings() -> ReductionSettings {
    let mut settings = ReductionSettings::new(4, RANK);
    settings.convention = Convention::MadLoop;
    settings.tensor_weights = TensorWeights::Components;
    settings.invariants = InvariantInput::SuppliedInvariants;
    settings.scale_input = ScaleInput::MuSquared;
    settings
}

/// 2 -> 2 in the centre-of-mass frame: legs p1, p2 in (squared masses `l[0]`,
/// `l[1]`), p3, p4 out (`l[2]`, `l[3]`), at `s` and `cos`. Shifts q0 = 0,
/// q1 = p1, q2 = p1 + p2, q3 = p1 + p2 - p3, all in binary64; the supplied
/// invariants are the legs and `s` as given and `t` from the momenta.
fn lane(l: [f64; 4], s: f64, cos: f64, masses: [f64; 4]) -> Vec<Complex<f64>> {
    let rs = s.sqrt();
    let e1 = (s + l[0] - l[1]) / (2.0 * rs);
    let k = (e1 * e1 - l[0]).max(0.0).sqrt();
    let e3 = (s + l[2] - l[3]) / (2.0 * rs);
    let k3 = (e3 * e3 - l[2]).max(0.0).sqrt();
    let sin = (1.0 - cos * cos).sqrt();
    let p1 = [e1, 0.0, 0.0, k];
    let p2 = [rs - e1, 0.0, 0.0, -k];
    let p3 = [e3, k3 * sin, 0.0, k3 * cos];
    let add = |a: [f64; 4], b: [f64; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
    let sub = |a: [f64; 4], b: [f64; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
    let q = [[0.0; 4], p1, add(p1, p2), sub(add(p1, p2), p3)];
    let square = |a: [f64; 4]| a[0] * a[0] - a[1] * a[1] - a[2] * a[2] - a[3] * a[3];
    // (s01, s02, s03, s12, s13, s23)
    let invariants = [l[0], s, l[3], l[1], square(sub(q[3], q[1])), l[2]];
    let mu2 = masses.iter().cloned().fold(1.0, f64::max);
    q.iter()
        .flatten()
        .chain(&invariants)
        .chain(&masses)
        .chain([&mu2])
        .map(|&x| Complex::new(x, 0.0))
        .collect()
}

fn batch<T: symbolica::domains::float::SingleFloat>(values: Vec<Complex<T>>) -> KinematicsBatch<T> {
    KinematicsBatch { rows: 1, components: 1, values }
}

/// The same binary64 inputs at 1024 bits, taken as exact.
fn reference(values: &[Complex<f64>]) -> Vec<(f64, f64)> {
    let bits = 1024;
    let mut workspace = DirectReductionPlan::new(settings()).unwrap().workspace(Float::new(bits)).unwrap();
    workspace.set_stability_threshold(Float::with_val(bits, 2f64.powi(-(bits as i32 - 120))));
    let lifted = values.iter().map(|z| Complex::new(Float::with_val(bits, z.re), Float::with_val(bits, z.im))).collect();
    let result = workspace.reduce_batch(&batch(lifted)).unwrap();
    assert_eq!(result.statuses[0], LaneStatus::Success, "1024-bit reference");
    result.lane(0).unwrap().iter().map(|z| (z.re.to_f64(), z.im.to_f64())).collect()
}

/// Largest error of a slot over that slot's largest reference entry.
fn error(values: &[Complex<f64>], reference: &[(f64, f64)]) -> f64 {
    assert_eq!(values.len(), reference.len(), "value and reference lengths");
    assert!(values.iter().all(|z| z.re.is_finite() && z.im.is_finite()), "non-finite value: {values:?}");
    (0..4)
        .map(|slot| {
            let entries: Vec<usize> = (slot..values.len()).step_by(4).collect();
            let scale = entries.iter().map(|&k| reference[k].0.hypot(reference[k].1)).fold(0.0, f64::max);
            let worst = entries
                .iter()
                .map(|&k| (values[k].re - reference[k].0).hypot(values[k].im - reference[k].1))
                .fold(0.0, f64::max);
            if scale == 0.0 { worst } else { worst / scale }
        })
        .fold(0.0, f64::max)
}

#[test]
fn boxes_next_to_a_two_particle_threshold_in_binary64() {
    let mt = 173.0f64 * 173.0;
    let mw = 80.419002f64 * 80.419002;
    let mh = 125.0f64 * 125.0;
    let mz = 91.188f64 * 91.188;
    let mb = 4.7f64 * 4.7;
    let mq = 2.78515625f64;
    let threshold = |mi: f64, mj: f64| (mi.sqrt() + mj.sqrt()).powi(2);
    // (label, propagator masses, legs, s, cos theta, served error up to 870387c)
    let s_lane = |m: [f64; 4], legs: [f64; 4], delta: f64| (m, legs, threshold(m[0], m[2]) * (1.0 + delta));
    let leg_lane = |m: [f64; 4], mut legs: [f64; 4], delta: f64| {
        legs[2] = threshold(m[2], m[3]) * (1.0 + delta);
        (m, legs, 1.5 * (legs[2].sqrt() + legs[3].sqrt()).powi(2))
    };
    let lanes = [
        ("four quarks, s at 4 m^2", s_lane([mq; 4], [0.0; 4], 0.0), 0.7, 1.4e-7),
        ("four Ws, s 1e-15 below 4 m^2", s_lane([mw; 4], [0.0; 4], -1e-15), 0.7, 3.4e-8),
        ("gg > HH tops, s 1e-15 below 4 m^2", s_lane([mt; 4], [0.0, 0.0, mh, mh], -1e-15), 0.7, 2.2e-8),
        ("b quarks and a Z, a leg at the b Z threshold", leg_lane([mb, mb, mb, mz], [0.0, 0.0, 0.0, mz], 0.0), 0.7, 1.0e-8),
        ("four tops, a leg 1e-15 below 4 m^2", leg_lane([mt; 4], [0.0, 0.0, 0.0, mh], -1e-15), 0.7, 3.0e-9),
        ("four Ws, a leg 1e-15 below 4 m^2", leg_lane([mw; 4], [0.0, 0.0, 0.0, mh], -1e-15), 0.7, 3.1e-9),
        ("t W t and a massless line, s 1e-15 below 4 m_t^2", s_lane([mt, mw, mt, 0.0], [mt, mt, 0.0, 0.0], -1e-15), -0.3, 2.5e-9),
    ];
    let options = EmbedderOptions {
        method_choice: false,
        precision_tiers: true,
        tier_margin_bits: 0,
        double_double_headroom_bits: 26,
        ..EmbedderOptions::default()
    };
    let plan = TensorReductionPlan::new(settings()).unwrap();
    let mut facade = TensorWorkspace::new_embedded(&plan, 0.0f64, options).unwrap();
    let mut failures = Vec::new();
    for (label, (masses, legs, s), cos, before) in lanes {
        let values = lane(legs, s, cos, masses);
        let result = facade.reduce_batch(&batch(values.clone())).unwrap();
        let route = facade.last_lane_routes().unwrap()[0];
        assert_eq!(result.statuses[0], LaneStatus::Success, "{label}");
        assert_eq!(route, LaneRoute::Direct, "{label}");
        let e = error(result.lane(0).unwrap(), &reference(&values));
        println!("{label}: {e:e} off 1024 bits ({before:e} up to oneloop 870387c)");
        if e > 1e-12 {
            failures.push(format!("{label}: {e:e}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
