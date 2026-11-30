//! Binary64 boxes with an electron or muon line beside heavy ones, on
//! MadGraph's facade options (huashengshao/TIRust#91, from the review of #90).
//!
//! Where a light propagator meets an invariant on the shell of the other line
//! it joins, the point is a soft or collinear singularity that only the light
//! mass regulates, and oneloopmaster's binary64 masters lose up to about
//! `20 u S / |m_l|` there (`S` the largest argument). The direct engine's
//! checks do not see a master's loss, so up to oneloop fb2e118 it served these
//! lanes `Direct`, `Success`, 2.2e-8 to 8.6e-2 off. Since
//! alphal00p/oneloopmaster#35 such masters take the double-double kernels, and
//! the lanes are within 1e-12 of the direct engine at 1024 bits on the same
//! binary64 inputs. Boxes with two electron lines as opposite soft lines are
//! left out: double-double itself is still up to 1e-8 off there.
use iregi_rust::{
    Convention, DirectReductionPlan, EmbedderOptions, InvariantInput, KinematicsBatch, LaneRoute, LaneStatus,
    ReductionSettings, ScaleInput, TensorReductionPlan, TensorWeights, TensorWorkspace,
};
use symbolica::domains::float::{Complex, Float, RealLike};

fn settings(rank: u16) -> ReductionSettings {
    let mut settings = ReductionSettings::new(4, rank);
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
fn reference(values: &[Complex<f64>], rank: u16) -> Vec<(f64, f64)> {
    let bits = 1024;
    let mut workspace = DirectReductionPlan::new(settings(rank)).unwrap().workspace(Float::new(bits)).unwrap();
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
fn boxes_with_a_light_line_beside_heavy_ones_in_binary64() {
    let sq = |x: f64| x * x;
    let (me, mmu) = (sq(0.000511), sq(0.10566));
    let (mt, mw, mz, mh) = (sq(173.0), sq(80.419002), sq(91.188), sq(125.0));
    // (label, propagator masses, legs, s, served error up to oneloop fb2e118 at ranks 0 to 3);
    // all at cos theta = 0.8, the legs on the shells of the heavy lines.
    let lanes = [
        ("an electron beside three tops", [me, mt, mt, mt], [mt; 4], 6.3e5, [8.2e-5, 9.8e-4, 3.2e-3, 8.3e-3]),
        ("an electron beside three Ws", [me, mw, mw, mw], [mw; 4], 9.5e5, [1.7e-3, 1.5e-2, 3.9e-2, 8.6e-2]),
        ("an electron beside three Zs", [me, mz, mz, mz], [mz; 4], 4e5, [1.1e-3, 1.1e-2, 3.2e-2, 7.7e-2]),
        ("two electron lines side by side", [me, me, mt, mt], [0.0, mt, mh, mt], 3e5, [1.7e-5, 1.1e-4, 4.0e-4, 1.4e-3]),
        ("a muon beside three tops", [mmu, mt, mt, mt], [mt; 4], 6.3e5, [2.2e-8, 1.7e-7, 5.6e-7, 1.5e-6]),
    ];
    let options = EmbedderOptions {
        method_choice: false,
        precision_tiers: true,
        tier_margin_bits: 0,
        double_double_headroom_bits: 26,
        ..EmbedderOptions::default()
    };
    let mut failures = Vec::new();
    for rank in 0..=3u16 {
        let plan = TensorReductionPlan::new(settings(rank)).unwrap();
        let mut facade = TensorWorkspace::new_embedded(&plan, 0.0f64, options).unwrap();
        for (label, masses, legs, s, before) in lanes {
            let values = lane(legs, s, 0.8, masses);
            let result = facade.reduce_batch(&batch(values.clone())).unwrap();
            let route = facade.last_lane_routes().unwrap()[0];
            assert_eq!(result.statuses[0], LaneStatus::Success, "{label}, rank {rank}");
            assert_eq!(route, LaneRoute::Direct, "{label}, rank {rank}");
            let e = error(result.lane(0).unwrap(), &reference(&values, rank));
            let before = before[rank as usize];
            println!("{label}, rank {rank}: {e:e} off 1024 bits ({before:e} up to oneloop fb2e118)");
            if e > 1e-12 {
                failures.push(format!("{label}, rank {rank}: {e:e}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
