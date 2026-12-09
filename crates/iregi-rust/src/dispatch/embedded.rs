//! Embedder mode of the facade: the direct engine at the workspace's own
//! precision, with no hidden check, no hidden escalation and never the
//! symbolic engine.
//!
//! A host that runs its own stability checks (a re-evaluation in another
//! frame, a comparison with another backend) needs the reduction to do exactly
//! what it was asked: [`TensorWorkspace::new_embedded`] builds such a
//! workspace for every number type the direct engine serves (binary64,
//! double-double, MPFR). Every lane first runs through the direct engine's
//! conditioning gates. Then, in this order and only as configured
//! ([`EmbedderOptions`]):
//!
//! 1. *method choice* (on by default): lanes the gates refuse are evaluated
//!    again with COLLIER's a priori per-box choice (boxes and triangles whose
//!    Passarino-Veltman estimate exceeds the request, or that their gate
//!    refuses, by the small-Gram expansions or the alternative PV reduction).
//!    Unchecked here: the lanes are flagged ([`TensorWorkspace::last_lane_routes`])
//!    for the host's own check. That check must be able to see form-factor
//!    errors: a comparison of the two loop directions (MadLoop's) cannot, as
//!    the form factors depend only on the invariants and both directions
//!    repeat the same error. Such hosts turn the method choice off and the
//!    precision tiers on (see [`EmbedderOptions::method_choice`]);
//! 2. *partial rescue* (binary64 only, off by default): boxes and triangles a
//!    gate refuses inside a binary64 lane are computed in double-double;
//! 3. *precision tiers* (binary64 only, off by default): lanes still refused
//!    on conditioning are evaluated again by the direct engine at 106, 256 and
//!    512 bits (conditioning gates only, no rotation test) and rounded once.
//!
//! There is no loop-rotation test, no rescue-first routing of refused lanes
//! and no symbolic fallback: a lane nothing accepted stays `Unstable` with the
//! reason in [`TensorWorkspace::last_diagnostics`], a scalar-master failure
//! stays `MasterFailure`. The facade's ordinary binary64 workspace (with its
//! rotation test, retries, rescue and fallback) is unchanged.
//!
//! Next to a two-particle threshold (an invariant within about 6e-5 of
//! `(m_i + m_j)²`, relatively, for equal masses, and less for unequal ones),
//! binary64 boxes, triangles and bubbles take oneloopmaster's double-double
//! kernels, rounded once. Such a call costs more, in one measurement from the
//! review of alphal00p/oneloopmaster#34: a box about 163 µs instead of 85 µs,
//! a native triangle about 42 µs instead of 3.2 µs, a native bubble about
//! 3.0 µs instead of 0.14 µs. The first one in a workspace also builds the
//! double-double evaluators, up to 17 ms once. A scan along a threshold pays
//! this on every call; elsewhere the test costs 45 to 240 retired instructions
//! per master call.
//!
//! So do binary64 masters where a light propagator meets an invariant on the
//! shell of the other line it joins (an electron or muon line beside heavy
//! ones, a soft or collinear singularity that only the light mass regulates;
//! alphal00p/oneloopmaster#35). In one measurement from its review a caught
//! box costs about 0.4 ms instead of 19 µs, a triangle 77 µs instead of 4 µs,
//! a bubble 6 µs instead of 0.2 µs. Elsewhere that test adds about 160 to 740
//! retired instructions per master call.

use iregi_masters::{MasterExecutionPolicy, NativeFloat};
use symbolica::{
    domains::float::{Complex, DoubleFloat, Float},
    evaluate::EvaluationDomain,
};

use super::direct_hybrid::{
    DirectExecutionStats, DirectRescueTier, RESCUE_MARGIN, add_direct_profile, first_tier_with_margin, masters_for,
    prepare_tier, run_tier,
};
use crate::{
    BatchResult, DirectReductionPlan, DirectWorkspace, ExecutionProfile, KinematicsBatch, LaneStatus, ReductionError,
    types::filled,
};

/// Configuration of an embedder-mode workspace ([`TensorWorkspace::new_embedded`]).
///
/// [`TensorWorkspace::new_embedded`]: super::TensorWorkspace::new_embedded
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EmbedderOptions {
    /// Gate-refused lanes get COLLIER's a priori method choice (unchecked,
    /// flagged per lane). Default `true`.
    ///
    /// Its small-Gram expansions stop at a relative change of
    /// [`EXPANSION_TOLERANCE`](crate::direct::EXPANSION_TOLERANCE) (2^-30), and the
    /// higher-rank triangles they read add their own rounding; no per-lane
    /// estimate is reported. A host whose check cannot see form-factor errors
    /// (a comparison of the two loop directions repeats them) sets `false`
    /// with [`Self::precision_tiers`], so that each tier's gate bounds the
    /// error. Measured in MadLoop with the method choice: Zggg tensors up to
    /// 7e-6 from the tiers' values, and forward e+e- > mu+mu- at a scattering
    /// angle of 5e-4, 2.8e-5 off in the matrix element, while the direction
    /// check reported 1e-15.
    ///
    /// A box or triangle whose points have an affine relation is not the
    /// method choice's: it keeps the gates' relation search there too
    /// ([`DirectWorkspace::enable_gram_expansion`](crate::DirectWorkspace::enable_gram_expansion)),
    /// so a lane whose relation the binary64 pass refused is not served by
    /// the expansions. Where the a priori estimate would have switched such
    /// a subset, its gate is binary64's default threshold, 1e-12, and not the
    /// method choice's gate. Refused there, or by the search again, the lane
    /// goes to the precision tiers, or comes back refused
    /// (huashengshao/TIRust#79).
    pub method_choice: bool,
    /// Binary64 workspaces: boxes and triangles refused inside a lane are
    /// computed in double-double. Default `false`. Their double-double gate
    /// is fixed at 2^-66 (40 bits of headroom);
    /// [`Self::double_double_headroom_bits`] does not change it.
    pub partial_rescue: bool,
    /// Binary64 workspaces: lanes still refused on conditioning are evaluated
    /// again by the direct engine at 106, 256 and 512 bits. Default `false`.
    pub precision_tiers: bool,
    /// Threshold of the first pass's conditioning gates; `None` keeps the
    /// direct engine's default (1e-12). Each Gram, Cayley or coordinate
    /// system is held to an estimate of its conditioning (a PV Gram system's
    /// raised to the recursion depth; for a triangle integral with unit
    /// powers, the Passarino-Veltman estimate of huashengshao/TIRust#62).
    /// These are conditioning heuristics, not error
    /// bounds. They do not measure the right-hand sides' own rounding, the
    /// scalar masters' errors or cancellation in the tensor assembly, and
    /// they are Lorentz invariant, so a lane's error can exceed what the
    /// threshold suggests (huashengshao/TIRust#65, huashengshao/TIRust#66).
    ///
    /// Whatever the threshold, binary64 and double-double workspaces also
    /// refuse a triangle integral whose Gram system alone amplifies rounding
    /// by more than `2^(p - 34)` (p = 53 or 106 bits). This is a floor on the
    /// Gram system's conditioning, not a promise of 34 correct bits. A triangle
    /// whose points are affinely dependent to the inputs' rounding is reduced
    /// by its affine relation instead, where the relation's denominator
    /// identity passes its own error estimate (huashengshao/TIRust#78). With
    /// neither [`Self::method_choice`] nor [`Self::precision_tiers`], the other
    /// lanes come back [`LaneStatus::Unstable`], as they do from a plain
    /// binary64 or double-double direct workspace at any stability
    /// threshold. The caller must handle that, for example by evaluating
    /// them at a higher precision.
    ///
    /// Whatever the threshold, they also refuse a PV subset whose heavy-line
    /// estimate (heavy lines against small invariants, huashengshao/TIRust#101)
    /// exceeds `2^19` (binary64) or `2^82` (double-double). Its Gram system
    /// is of ordinary size, so the method choice's small-Gram expansions do
    /// not take it: with [`Self::method_choice`] and without
    /// [`Self::precision_tiers`] (the default options) such a lane comes back
    /// [`LaneStatus::Unstable`] ([`LaneRoute::Refused`]); with the tiers it
    /// is served from double-double up. With [`Self::partial_rescue`] a
    /// refused pinched triangle or box is computed in double-double inside
    /// the lane instead.
    pub gate: Option<f64>,
    /// Gate of the method-choice pass; `None`: 1e-15, the gate the binary64
    /// facade's choice runs with (its rows are checked by the host).
    pub method_choice_gate: Option<f64>,
    /// Scalar-master implementation (see [`MasterExecutionPolicy`]).
    pub master_policy: MasterExecutionPolicy,
    /// Precision tiers: bits of margin by which a lane's binary64
    /// conditioning estimate must clear a tier's limit for the lane to start
    /// at that tier (default 8). A lane whose estimate falls inside the
    /// margin skips the tier, on the expectation that the tier would refuse
    /// it. Every tier still applies its own gate (accuracy is unchanged);
    /// with 0, a lane starts at the lowest tier whose limit admits its
    /// estimate and moves up only if that tier refuses it. On amplitudes
    /// with many near-limit lanes (massless QCD), 0 replaces most 256-bit
    /// evaluations by double-double ones.
    pub tier_margin_bits: u32,
    /// Precision tiers: bits the double-double tier keeps between its working
    /// precision (106 bits) and the conditioning it accepts (default 40: it
    /// accepts estimates down to 2^-66, amplifying its rounding by at most
    /// 2^-40). A smaller headroom accepts worse-conditioned lanes in
    /// double-double instead of 256 bits, with a correspondingly larger bound
    /// (26: down to 2^-80, at most 2^-26). The MPFR tiers keep 40 bits, and
    /// [`Self::partial_rescue`] keeps its 2^-66 subset gate whatever this
    /// headroom. Values of 106 and above are clamped to 105: the tier then
    /// accepts only estimates of at least 2^-1, so almost every gate-refused
    /// lane goes on to 256 bits.
    pub double_double_headroom_bits: u32,
    /// Binary64 workspaces with [`Self::precision_tiers`]: lanes the first
    /// pass serves through an affine relation (a constant identity
    /// sum_i c_i D_i = K, or a partial fraction of linearly dependent
    /// propagators) are evaluated again from the double-double tier up,
    /// whatever their conditioning. Default `false`.
    ///
    /// The identity's weights are of order 1/K, so a relation whose constant
    /// is small against the lane's invariants (a heavy-quark threshold at
    /// high energy, K = 4 m^2 against s) cancels its pinches by about s/K,
    /// which no gate sees. The tiers declare the binary64 inputs as such
    /// (`set_input_precision(53)`), so they find the same relations. A lane
    /// every tier refuses is refused (`Unstable`), not returned from its
    /// first pass: that value is the one the option replaces. (A lane the
    /// first pass serves meets every double-double gate at the same input
    /// precision, so only a tier's master failure could refuse it.) Meant for hosts that
    /// amplify these lanes' rounding, such as MadLoop's P-wave quarkonium
    /// sums over raised-power calls: measured on u u~ > chi_c0 g at
    /// sqrt(s) = 1 TeV, binary64 pentagons 2e-10 off, double-double 1e-22.
    pub relation_tiers: bool,
    /// Binary64 workspaces with [`Self::precision_tiers`]: also keep, per
    /// entry of each lane a precision tier served, the residual of its
    /// binary64 value (the tier's value minus that value, rounded to
    /// binary64; see [`TensorWorkspace::last_low_words`]). Value plus residual
    /// carries the tier's value to about 106 bits, for a host that contracts
    /// in more than binary64. Values, statuses and routes are unchanged.
    /// Default `false`.
    ///
    /// [`TensorWorkspace::last_low_words`]: super::TensorWorkspace::last_low_words
    pub low_words: bool,
}

impl Default for EmbedderOptions {
    fn default() -> Self {
        Self {
            method_choice: true,
            partial_rescue: false,
            precision_tiers: false,
            gate: None,
            method_choice_gate: None,
            master_policy: MasterExecutionPolicy::Default,
            tier_margin_bits: RESCUE_MARGIN,
            double_double_headroom_bits: TIER_HEADROOM,
            relation_tiers: false,
            low_words: false,
        }
    }
}

/// How the most recent call of an embedder-mode workspace computed a lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneRoute {
    /// The first pass: the direct engine with its gates (and, if enabled,
    /// double-double boxes and triangles inside the lane).
    Direct,
    /// The a priori method choice (unchecked: the host checks it).
    MethodChoice,
    /// The direct engine at this many bits (precision tiers), rounded once.
    Tier(u32),
    /// No value: refused, invalid input or a master failure (see the status).
    Refused,
}

// The facade's own constants: the method choice runs with its gate and
// small-Gram boost, the precision tiers on its rescue ladder.
use super::direct_hybrid::{
    GRAM_BOOST, RESCUE_BITS as TIER_BITS, RESCUE_HEADROOM as TIER_HEADROOM,
    ROTATION_GATE as METHOD_CHOICE_GATE, from_binary64,
};

/// A tier accepts conditioning down to `2^-(bits - TIER_HEADROOM)`: its
/// rounding error amplified by at most `2^-40` relative, below binary64's
/// accuracy (no a posteriori check in this mode).
fn tier_threshold(bits: u32) -> f64 {
    2f64.powi(-((bits - TIER_HEADROOM) as i32))
}

#[derive(Clone)]
pub(crate) struct EmbeddedWorkspace<T: NativeFloat> {
    plan: DirectReductionPlan,
    options: EmbedderOptions,
    prototype: T,
    direct: DirectWorkspace<T>,
    choice: Option<Box<DirectWorkspace<T>>>,
    double: Option<Box<DirectWorkspace<DoubleFloat>>>,
    mpfr: [Option<Box<DirectWorkspace<Float>>>; 2],
    /// The tiers for inputs with low words, at their declared precision
    /// (bits): their own workspaces, so that nothing decided at binary64
    /// input rounding is reused, and no shared store.
    extended_double: Option<(u32, Box<DirectWorkspace<DoubleFloat>>)>,
    extended_mpfr: [Option<(u32, Box<DirectWorkspace<Float>>)>; 2],
    routes: Vec<LaneRoute>,
    /// [`EmbedderOptions::low_words`]: per entry of the last result.
    low: Vec<Complex<T>>,
    /// During [`Self::reduce_batch_with_low_inputs`]: the inputs' low words
    /// (the layout of the batch values), their precision, and which lanes
    /// have any. Empty otherwise.
    input_low: Vec<Complex<T>>,
    input_bits: u32,
    extended_lanes: Vec<bool>,
    diagnostics: Vec<Vec<String>>,
    last: DirectExecutionStats,
    profiling: bool,
    last_profile: Option<ExecutionProfile>,
    /// The caller's tensor store (`crate::TensorStore`), for every direct
    /// workspace of this lane pipeline, present and future.
    store: Option<std::sync::Arc<crate::direct::shared::SubsetStore>>,
}

impl<T: NativeFloat> EmbeddedWorkspace<T>
where
    Complex<T>: EvaluationDomain,
{
    pub(crate) fn new(plan: DirectReductionPlan, prototype: T, options: EmbedderOptions) -> Result<Self, ReductionError> {
        let binary64 = Self::is_binary64(&prototype);
        if !binary64 && (options.partial_rescue || options.precision_tiers) {
            return Err(ReductionError::Unsupported(
                "partial rescue and precision tiers serve binary64 workspaces; a double-double or MPFR workspace runs at its own precision".into(),
            ));
        }
        let mut direct = plan.workspace_with_masters(prototype.clone(), masters_for(options.master_policy))?;
        if let Some(gate) = options.gate {
            direct.set_stability_threshold(from_binary64(&prototype, gate));
        }
        if options.partial_rescue {
            direct.enable_partial_rescue(tier_threshold(TIER_BITS[0]));
        }
        Ok(Self {
            plan,
            options,
            prototype,
            direct,
            choice: None,
            double: None,
            mpfr: [None, None],
            extended_double: None,
            extended_mpfr: [None, None],
            routes: Vec::new(),
            low: Vec::new(),
            input_low: Vec::new(),
            input_bits: 53,
            extended_lanes: Vec::new(),
            diagnostics: Vec::new(),
            last: DirectExecutionStats::default(),
            profiling: false,
            last_profile: None,
            store: None,
        })
    }

    /// Share through the caller's tensor store (`None`: detach): the direct
    /// pass, the method choice and the double-double tier.
    pub(crate) fn set_shared_subsets(&mut self, store: Option<std::sync::Arc<crate::direct::shared::SubsetStore>>) {
        self.direct.set_shared_subsets(store.clone());
        if let Some(choice) = self.choice.as_mut() {
            choice.set_shared_subsets(store.clone());
        }
        if let Some(double) = self.double.as_mut() {
            double.set_shared_subsets(store.clone());
        }
        self.store = store;
    }

    pub(crate) fn plan(&self) -> &DirectReductionPlan {
        &self.plan
    }

    fn is_binary64(prototype: &T) -> bool {
        T::FIXED_BITS == Some(53) && prototype.get_precision() == 53
    }

    pub(crate) fn options(&self) -> EmbedderOptions {
        self.options
    }

    pub(crate) fn binary_precision(&self) -> u32 {
        self.prototype.get_precision()
    }

    pub(crate) fn last_diagnostics(&self) -> &[Vec<String>] {
        &self.diagnostics
    }

    pub(crate) fn last_routes(&self) -> &[LaneRoute] {
        &self.routes
    }

    /// [`EmbedderOptions::low_words`]: the residuals of the last result.
    pub(crate) fn last_low_words(&self) -> Option<&[Complex<T>]> {
        self.options.low_words.then_some(&self.low[..])
    }

    /// [`Self::reduce_batch`] for inputs given as hi + lo: `batch` holds the
    /// binary64 hi words, `low` the lo words in the same layout, and
    /// `input_bits` (54 to 106) the precision hi + lo carries. A lane with
    /// low words keeps no value of the binary64 pass (on the hi words) or of
    /// the method choice: the precision tiers evaluate hi + lo at that
    /// declared precision (relations, thresholds and on-shell decisions at
    /// its rounding), from double-double up. Lanes whose low words are all
    /// zero are reduced exactly as by [`Self::reduce_batch`].
    pub(crate) fn reduce_batch_with_low_inputs(
        &mut self,
        batch: &KinematicsBatch<T>,
        low: &KinematicsBatch<T>,
        input_bits: u32,
    ) -> Result<BatchResult<T>, ReductionError> {
        if low.rows != batch.rows || low.components != batch.components || low.values.len() != batch.values.len() {
            return Err(ReductionError::InvalidInput("low words need the layout of the batch".into()));
        }
        if !(54..=106).contains(&input_bits) {
            return Err(ReductionError::InvalidInput(format!(
                "inputs with low words carry 54 to 106 bits, not {input_bits}"
            )));
        }
        if !self.options.precision_tiers {
            return Err(ReductionError::Unsupported("low words of the inputs are read by the precision tiers".into()));
        }
        let width = batch.values.len() / batch.rows.max(1);
        let extended: Vec<bool> = (0..batch.rows)
            .map(|lane| {
                low.values[lane * width..(lane + 1) * width]
                    .iter()
                    .any(|z| z.re.to_f64() != 0.0 || z.im.to_f64() != 0.0)
            })
            .collect();
        if !extended.contains(&true) {
            return self.reduce_batch(batch);
        }
        self.input_low.clone_from(&low.values);
        self.input_bits = input_bits;
        self.extended_lanes = extended;
        let result = self.reduce_batch(batch);
        self.input_low.clear();
        self.extended_lanes.clear();
        result
    }

    pub(crate) fn last_execution(&self) -> &DirectExecutionStats {
        &self.last
    }

    pub(crate) fn last_profile(&self) -> Option<ExecutionProfile> {
        self.last_profile
    }

    pub(crate) fn set_profiling(&mut self, enabled: bool) {
        self.profiling = enabled;
        self.direct.set_profiling(enabled);
        if let Some(choice) = self.choice.as_mut() {
            choice.set_profiling(enabled);
        }
    }

    pub(crate) fn reduce_batch(&mut self, batch: &KinematicsBatch<T>) -> Result<BatchResult<T>, ReductionError> {
        let started = self.profiling.then(std::time::Instant::now);
        let mut profile = ExecutionProfile::default();
        let mut result = self.direct.reduce_batch(batch)?;
        result.estimated_errors = filled(batch.rows, None);
        result.best_effort = filled(batch.rows, false);
        add_direct_profile(&mut profile, self.direct.last_profile());
        self.last = DirectExecutionStats {
            input_rows: batch.rows,
            master_rows: self.direct.last_master_rows(),
            ..DirectExecutionStats::default()
        };
        self.routes.clear();
        self.routes.extend(result.statuses.iter().map(|status| {
            if *status == LaneStatus::Success { LaneRoute::Direct } else { LaneRoute::Refused }
        }));
        self.diagnostics.clear();
        self.diagnostics.resize(batch.rows, Vec::new());
        self.last.direct_successes = self.routes.iter().filter(|&&route| route == LaneRoute::Direct).count();
        // Lanes refused on conditioning (a master failure or invalid input is
        // final), with their binary64 conditioning estimate.
        let mut conditions: Vec<Option<f64>> = self.direct.last_conditions().to_vec();
        let mut refused: Vec<usize> = (0..batch.rows)
            .filter(|&lane| matches!(result.statuses[lane], LaneStatus::Unstable(_)) && conditions[lane].is_some())
            .collect();
        for lane in 0..batch.rows {
            if let LaneStatus::Unstable(note) | LaneStatus::MasterFailure(note) = &result.statuses[lane] {
                self.diagnostics[lane].push(format!("direct engine: {note}"));
            }
        }
        // Lanes with low words in their inputs (`reduce_batch_with_low_inputs`)
        // keep nothing the binary64 pass or the method choice decided at
        // binary64 rounding: the tiers decide them at the declared precision.
        let extended = std::mem::take(&mut self.extended_lanes);
        let low_inputs = |lane: usize| extended.get(lane).copied().unwrap_or(false);
        if self.options.method_choice && !refused.is_empty() {
            // Lanes refused on the heavy-line floor alone have Gram systems
            // of ordinary size, which the method choice's small-Gram
            // expansions do not target (their auxiliary executors keep no
            // floor): the tiers serve them, or they stay refused
            // (huashengshao/TIRust#101).
            let heavy = self.direct.last_heavy_lanes();
            for &lane in &refused {
                if heavy.get(lane).copied().unwrap_or(false) {
                    self.diagnostics[lane].push("a priori method choice: not taken (heavy-line floor)".into());
                }
            }
            let choice: Vec<usize> = refused
                .iter()
                .copied()
                .filter(|&lane| !low_inputs(lane) && !heavy.get(lane).copied().unwrap_or(false))
                .collect();
            if !choice.is_empty() {
                self.method_choice(batch, &choice, &mut result, &mut conditions, &mut profile)?;
            }
            refused.retain(|&lane| result.statuses[lane] != LaneStatus::Success && conditions[lane].is_some());
        }
        // (lane, whether its inputs have low words)
        let mut rerun_lanes = Vec::new();
        let relation_tiers = self.options.precision_tiers && self.options.relation_tiers;
        if relation_tiers || extended.contains(&true) {
            // Served through an affine relation, or by the binary64 pass with
            // low input words: from the double-double tier up (an estimate of
            // 1 starts there).
            let relation = self.direct.last_relation_lanes();
            for lane in 0..batch.rows {
                if result.statuses[lane] != LaneStatus::Success {
                    continue;
                }
                let through_relation = relation_tiers && relation.get(lane).copied().unwrap_or(false);
                if low_inputs(lane) {
                    self.diagnostics[lane].push("direct engine: inputs with low words, from the double-double tier".into());
                } else if through_relation {
                    self.diagnostics[lane].push("direct engine: served through an affine relation (relation_tiers)".into());
                } else {
                    continue;
                }
                rerun_lanes.push((lane, low_inputs(lane)));
                refused.push(lane);
                conditions[lane] = Some(1.0);
            }
            refused.sort_unstable();
        }
        self.extended_lanes = extended;
        // Zero for every lane no tier serves.
        self.low.clear();
        if self.options.low_words {
            let zero = Complex::new(self.prototype.zero(), self.prototype.zero());
            self.low.resize(result.values.len(), zero);
        }
        if self.options.precision_tiers && !refused.is_empty() {
            self.precision_tiers(batch, &refused, &conditions, &mut result, &mut profile)?;
        }
        // A relation lane, or a lane with low input words, that no tier
        // accepted is refused: its first-pass value is the one being replaced
        // (the host rescues it or reports it).
        for &(lane, low_inputs) in &rerun_lanes {
            if self.routes[lane] == LaneRoute::Direct {
                result.statuses[lane] = LaneStatus::Unstable(if low_inputs {
                    "inputs with low words, refused by every precision tier".into()
                } else {
                    "served through an affine relation, refused by every precision tier (relation_tiers)".into()
                });
                self.routes[lane] = LaneRoute::Refused;
                self.last.direct_successes -= 1;
            }
        }
        if let Some(started) = started {
            profile.total = started.elapsed();
            self.last_profile = Some(profile);
        } else {
            self.last_profile = None;
        }
        Ok(result)
    }

    fn sub_batch(batch: &KinematicsBatch<T>, lanes: &[usize]) -> KinematicsBatch<T> {
        let width = batch.values.len() / batch.rows.max(1);
        let mut values = Vec::with_capacity(lanes.len() * width);
        for &lane in lanes {
            values.extend_from_slice(&batch.values[lane * width..(lane + 1) * width]);
        }
        KinematicsBatch { rows: lanes.len(), components: batch.components, values }
    }

    fn method_choice(
        &mut self,
        batch: &KinematicsBatch<T>,
        lanes: &[usize],
        result: &mut BatchResult<T>,
        conditions: &mut [Option<f64>],
        profile: &mut ExecutionProfile,
    ) -> Result<(), ReductionError> {
        if self.choice.is_none() {
            let mut workspace = self
                .plan
                .workspace_with_masters(self.prototype.clone(), masters_for(self.options.master_policy))?;
            let gate = from_binary64(&self.prototype, self.options.method_choice_gate.unwrap_or(METHOD_CHOICE_GATE));
            workspace.set_stability_threshold(gate.clone());
            workspace.enable_estimated_method_choice(GRAM_BOOST, gate);
            if self.options.partial_rescue {
                workspace.enable_partial_rescue(tier_threshold(TIER_BITS[0]));
            }
            workspace.set_profiling(self.profiling);
            workspace.set_shared_subsets(self.store.clone());
            self.choice = Some(Box::new(workspace));
        }
        let workspace = self.choice.as_mut().unwrap();
        let chosen = workspace.reduce_batch(&Self::sub_batch(batch, lanes))?;
        self.last.master_rows += workspace.last_master_rows();
        add_direct_profile(profile, workspace.last_profile());
        self.last.expansion_rows += lanes.len();
        let stride = result.basis.len() * 4 * result.components;
        let choice_conditions = workspace.last_conditions();
        for (k, &lane) in lanes.iter().enumerate() {
            result.fallback_used[lane] = true;
            if chosen.statuses[k] == LaneStatus::Success {
                result.values[lane * stride..(lane + 1) * stride]
                    .clone_from_slice(&chosen.values[k * stride..(k + 1) * stride]);
                result.statuses[lane] = LaneStatus::Success;
                self.routes[lane] = LaneRoute::MethodChoice;
                self.last.expansion_successes += 1;
                self.diagnostics[lane].push("a priori method choice: accepted (unchecked)".into());
            } else {
                self.diagnostics[lane].push(format!("a priori method choice: {:?}", chosen.statuses[k]));
                if !matches!(chosen.statuses[k], LaneStatus::Unstable(_)) {
                    conditions[lane] = None;
                } else if let Some(condition) = choice_conditions.get(k).copied().flatten() {
                    // The smaller (worse) estimate decides the first tier.
                    conditions[lane] = Some(conditions[lane].map_or(condition, |c| c.min(condition)));
                }
            }
        }
        Ok(())
    }

    /// The conditioning a precision tier of `bits` accepts (see
    /// [`EmbedderOptions::double_double_headroom_bits`]).
    fn tier_limit(&self, bits: u32) -> f64 {
        if bits == TIER_BITS[0] {
            2f64.powi(-((bits - self.options.double_double_headroom_bits.min(bits - 1)) as i32))
        } else {
            tier_threshold(bits)
        }
    }

    fn precision_tiers(
        &mut self,
        batch: &KinematicsBatch<T>,
        lanes: &[usize],
        conditions: &[Option<f64>],
        result: &mut BatchResult<T>,
        profile: &mut ExecutionProfile,
    ) -> Result<(), ReductionError> {
        // The first tier admitting the binary64 estimate with margin (an
        // exactly singular binary64 pivot carries a zero estimate: 256 bits).
        let mut pending: Vec<(usize, usize)> = lanes
            .iter()
            .map(|&lane| {
                let condition = conditions[lane].unwrap_or(0.0);
                (lane, first_tier_with_margin(condition, |bits| self.tier_limit(bits), self.options.tier_margin_bits))
            })
            .collect();
        self.last.fallback_rows += pending.len();
        let masters = masters_for(self.options.master_policy);
        let mut low = std::mem::take(&mut self.low);
        let outcome = self.run_tiers(batch, &mut pending, result, low.as_mut_slice(), profile, masters);
        self.low = low;
        outcome
    }

    fn run_tiers(
        &mut self,
        batch: &KinematicsBatch<T>,
        pending: &mut Vec<(usize, usize)>,
        result: &mut BatchResult<T>,
        low: &mut [Complex<T>],
        profile: &mut ExecutionProfile,
        masters: crate::DirectMasters,
    ) -> Result<(), ReductionError> {
        let low_words = self.options.low_words;
        for (tier, &bits) in TIER_BITS.iter().enumerate() {
            let current: Vec<usize> =
                pending.iter().filter(|&&(_, start)| start <= tier).map(|&(lane, _)| lane).collect();
            if current.is_empty() {
                continue;
            }
            // Lanes with low words in their inputs go to the tiers' extended
            // workspaces (`reduce_batch_with_low_inputs`).
            let (extended, plain): (Vec<usize>, Vec<usize>) =
                current.iter().partition(|&&lane| self.extended_lanes.get(lane).copied().unwrap_or(false));
            let input_bits = self.input_bits;
            let mut outcomes = Vec::with_capacity(current.len());
            // Accepted lanes are rounded into `result` by the facade's tier runner.
            if tier == 0 {
                if !plain.is_empty() {
                    if self.double.is_none() {
                        self.double = Some(prepare_tier::<DoubleFloat>(
                            self.plan.workspace_with_masters::<DoubleFloat>(DoubleFloat::from(0.0), masters),
                            DoubleFloat::from(self.tier_limit(bits)),
                            self.profiling,
                        )?);
                    }
                    let workspace = self.double.as_mut().unwrap();
                    workspace.set_shared_subsets(self.store.clone());
                    let served = run_tier::<T, DoubleFloat>(workspace, DoubleFloat::from, batch, &plain, &self.prototype, result, None, low_words.then_some(&mut *low), profile, &mut self.last)?;
                    outcomes.extend(plain.iter().copied().zip(served));
                }
                if !extended.is_empty() {
                    if self.extended_double.as_ref().is_none_or(|(declared, _)| *declared != input_bits) {
                        let mut workspace = prepare_tier::<DoubleFloat>(
                            self.plan.workspace_with_masters::<DoubleFloat>(DoubleFloat::from(0.0), masters),
                            DoubleFloat::from(self.tier_limit(bits)),
                            self.profiling,
                        )?;
                        workspace.set_input_precision(input_bits);
                        self.extended_double = Some((input_bits, workspace));
                    }
                    let workspace = &mut self.extended_double.as_mut().unwrap().1;
                    let served = run_tier::<T, DoubleFloat>(workspace, DoubleFloat::from, batch, &extended, &self.prototype, result, Some(&self.input_low), low_words.then_some(&mut *low), profile, &mut self.last)?;
                    outcomes.extend(extended.iter().copied().zip(served));
                }
            } else {
                if !plain.is_empty() {
                    let slot = &mut self.mpfr[tier - 1];
                    if slot.is_none() {
                        *slot = Some(prepare_tier::<Float>(
                            self.plan.workspace_with_masters::<Float>(Float::new(bits), masters),
                            Float::with_val(bits, tier_threshold(bits)),
                            self.profiling,
                        )?);
                    }
                    let workspace = slot.as_mut().unwrap();
                    let served = run_tier::<T, Float>(workspace, |x| Float::with_val(bits, x), batch, &plain, &self.prototype, result, None, low_words.then_some(&mut *low), profile, &mut self.last)?;
                    outcomes.extend(plain.iter().copied().zip(served));
                }
                if !extended.is_empty() {
                    let slot = &mut self.extended_mpfr[tier - 1];
                    if slot.as_ref().is_none_or(|(declared, _)| *declared != input_bits) {
                        let mut workspace = prepare_tier::<Float>(
                            self.plan.workspace_with_masters::<Float>(Float::new(bits), masters),
                            Float::with_val(bits, tier_threshold(bits)),
                            self.profiling,
                        )?;
                        workspace.set_input_precision(input_bits);
                        *slot = Some((input_bits, workspace));
                    }
                    let workspace = &mut slot.as_mut().unwrap().1;
                    let served = run_tier::<T, Float>(workspace, |x| Float::with_val(bits, x), batch, &extended, &self.prototype, result, Some(&self.input_low), low_words.then_some(&mut *low), profile, &mut self.last)?;
                    outcomes.extend(extended.iter().copied().zip(served));
                }
            }
            let mut successes = 0;
            for (lane, (status, condition)) in &outcomes {
                let lane = *lane;
                if *status == LaneStatus::Success {
                    result.statuses[lane] = LaneStatus::Success;
                    result.fallback_used[lane] = true;
                    self.routes[lane] = LaneRoute::Tier(bits);
                    self.diagnostics[lane].push(format!("direct engine at {bits} bits: accepted"));
                    successes += 1;
                    pending.retain(|&(other, _)| other != lane);
                } else {
                    self.diagnostics[lane].push(format!("direct engine at {bits} bits: {status:?}"));
                    if condition.is_none() || tier + 1 == TIER_BITS.len() {
                        pending.retain(|&(other, _)| other != lane);
                    }
                }
            }
            self.last.fallback_successes += successes;
            self.last.precision_rescue.push(DirectRescueTier { bits, rows: current.len(), successes });
        }
        Ok(())
    }
}
