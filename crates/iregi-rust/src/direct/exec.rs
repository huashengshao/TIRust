//! Numerical execution of a direct plan.
//!
//! Lanes are processed one at a time. With the default
//! [`DirectMasters::Native`], each lane evaluates its scalar masters with
//! oneloopmaster's native kernels, then runs the recurrence program and the
//! Cartesian gather on flat, reused buffers. Only [`DirectMasters::Policy`]
//! first collects the master arguments of the whole batch and makes one
//! `MasterEvaluator` call per family; that call also evaluates row by row
//! unless a non-default generated-kernel feature serves the family. A lane
//! whose required Gram, Cayley or thin-six system is numerically singular
//! reports `Unstable` and exposes no coefficients.

use std::{collections::HashMap, sync::Arc, time::Instant};

mod gram;

use iregi_masters::{MasterEvaluator, MasterExecutionPolicy, NativeFloat, ScalarIntegral};
use symbolica::{domains::float::Complex, evaluate::EvaluationDomain};

use super::{
    numeric::{
        C, L4, SolveQuality, cadd, cfma, cfma_real, cinv, cmul, cnorm2, cscale, csub, czero, div_dimension,
        lfma, lfma_slots, lzero, mul_dimension, real_lfma_slots, solve_in_place, times_epsilon,
    },
    plan::{DirectPlanData, FastMap, Gather, Instruction, Jet, NO_GEOMETRY, PostOp, Subset, SubsetKind, SubsetMask, Term, members},
    shared::{MASTER_KEY_WORDS, SharedValue, SubsetStore},
};
use crate::{
    types::filled,
    BatchResult, Convention, InputLayout, KinematicsBatch, LaneStatus, ReductionError,
    ReductionSettings, ScaleInput, TensorWeights,
    types::ResultMetadata,
};

/// Scalar-master implementation used by a direct workspace.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DirectMasters {
    /// oneloopmaster's direct Rust kernels (hand-written binary64 C0/D0 sectors),
    /// evaluated per lane inside the lane loop. C0 opts into the hand-written
    /// 't Hooft--Veltman kernel for three massive propagators with a negative
    /// Källén function (oneloop's default there is the generated code, about
    /// 2x slower per C0; huashengshao/TIRust#22).
    #[default]
    Native,
    /// `MasterEvaluator` with an explicit policy: one call per family for all
    /// lanes of a batch. Symbolica evaluates its rows one at a time; only the
    /// non-default `native-batch`/`native-f64-abc` generated kernels evaluate
    /// across lanes.
    Policy(MasterExecutionPolicy),
}

/// Marks a monomial not yet reached by the product being built.
const NO_SLOT: u32 = u32::MAX;

/// A bubble is lightlike when |p^2| is at most `2^-(p - LIGHTLIKE_MARGIN_BITS)`
/// of its largest scale (|p^2|, |m0^2|, |m1^2|). In binary64 and double-double
/// `p` is the precision of the inputs (by default the working precision): 2^-40
/// for binary64 inputs, also in the double-double tier. In MPFR it is the
/// working precision, whatever the inputs (`set_input_precision`).
const LIGHTLIKE_MARGIN_BITS: i64 = 13;
/// `rounding` is 8 units of 2^-p: `tolerance_at(p, ROUNDING_MARGIN_BITS)`.
const ROUNDING_MARGIN_BITS: i64 = 3;
/// Bits of the working precision `p` a binary64 or double-double triangle
/// integral keeps through its PV Gram system near a vanishing Källén function
/// (huashengshao/TIRust#62): whatever the stability threshold, the Gram gate
/// also refuses a triangle whose Gram system alone (`triangle_estimates`)
/// costs more than `p - TRIANGLE_KEPT_BITS` bits, so that it keeps about the
/// facade's default request (2^-34). MPFR workspaces keep their threshold
/// alone (the precision tiers' own limits keep 40 bits).
const TRIANGLE_KEPT_BITS: i64 = 34;
/// Bits of binary64's 53 a PV subset keeps against heavy lines and small
/// invariants (huashengshao/TIRust#101): whatever the stability threshold,
/// the Gram gate also refuses a subset whose heavy-line estimate
/// ([`heavy_estimate`]) exceeds `2^(53 - HEAVY_KEPT_BITS)`, so that `2^-53`
/// times the estimate stays at about MadGraph's request (`2^-34`, 5.8e-11).
///
/// The estimate's allowances and bubble weight are empirical. The scan pins
/// the bubble floor only to the gap between two of its mass clusters
/// (`A^power` from `2^22.5` to `2^25.3`); `2^23` is that gap's conservative
/// edge, which the bubble-only error at the floor supports (see
/// [`heavy_estimate`]). They were calibrated on 20,000 random boxes with light lines beside heavy ones
/// (MadLoop convention, MadGraph's embedder options, ranks 1 to 3, against
/// the direct engine at 1024 bits on the same binary64 inputs): at gate None
/// binary64 serves 58,880 of their lanes, 3,444 of them beyond 1e-10 (1,505
/// beyond 1e-8); at gate 1e-10, 57,648 and 2,627 (946). Good lanes refused /
/// bad lanes caught / bad lanes left (beyond 1e-8) / good rank-3 lanes
/// refused at `s` from 1e4, every box at `A^(power + 1/2)`:
///
/// | triangle, bubbles from `A^power =`, kept bits | gate None | gate 1e-10 |
/// |---|---|---|
/// | `A^(power + 1)`, `2^21`, 34 | 1,147 / 2,371 / 1,073 (151) / 487 | 1,081 / 1,819 / 808 (62) / 431 |
/// | `A^(power + 1)`, `2^23`, 36 | 1,068 / 2,382 / 1,062 (121) / 221 | 1,000 / 1,803 / 824 (46) / 169 |
/// | `A^(power + 3/2)`, `2^23`, 34 (this one) | 1,044 / 2,438 / 1,006 (112) / 244 | 967 / 1,848 / 779 (42) / 190 |
///
/// The engine's refusals agree lane for lane with a simulation from its own
/// gate quantities. Of 2,340 simulated variants (triangle `A^(power + e)`
/// with `e` from 0 to 2 and box from 0 to 1 in halves, 30 to 41 kept bits,
/// bubbles from `2^17` to `2^29`) none matches this one on good lanes
/// refused, bad lanes left and those beyond 1e-8 and beats it on one, at
/// either gate. Held out: on each half of the boxes (split by index parity)
/// this one beats the first row on all three counts at both gates, and no
/// variant beats it so on the even half at either gate or on the odd half
/// at gate None. The second row refuses 23 fewer good rank-3 lanes at `s`
/// from 1e4, but 24 more good lanes in all and leaves 56 more bad lanes (9
/// more beyond 1e-8) at gate None. The lanes this one leaves beyond 1e-10
/// at gate None are Gram systems the threshold admits
/// (huashengshao/TIRust#65; 618, 88 beyond 1e-8), binary64 masters off by
/// more than 1e-12 (145, 22), masters within 1e-12 whose rounding the heavy
/// lines amplify below the floor (225, 2) and 18 others. A lane that
/// double-double masters fix is classed by its masters: 136 of the 225 and
/// 17 of the 145 also meet the Gram criterion. An eight-point lane
/// of masses 1 to 5 against unit shifts (rank 8, `tests/direct_engine.rs`)
/// keeps its binary64 value: its largest estimates are `2^15.9` (a box) and
/// `2^15.0` (a triangle). MPFR workspaces keep their threshold alone, and so
/// do the expansions' auxiliary executors.
const HEAVY_KEPT_BITS: i64 = 34;
/// Bits of double-double's 106 a PV subset keeps against the same estimate
/// (the same allowances and bubble weight, in units of `2^-106`): `2^82`.
/// MadGraph's embedder admits a lane to the double-double tier where the
/// binary64 pass reported an estimate of at least `2^-80` (headroom 26), and
/// a binary64 pass that refuses a subset on this estimate reports its
/// inverse where that is smaller than the Gram gate's. The double-double
/// pass computes the same estimate of that subset, at most `2^80`, so its
/// floor (two bits beyond, for the estimate's own rounding) never refuses
/// that subset; any floor of at least `2^80` would keep this. It can still
/// refuse a subset the binary64 pass did not reach, since that pass stops at
/// the first subset it refuses: on the scan (see [`HEAVY_KEPT_BITS`]), 19 of
/// the lanes MadGraph's embedder sends to the tiers (16 of them within 1e-10
/// at double-double without this floor, the three it catches 6.2e-9 to
/// 7.7e-7 off); 5 more reach a double-double pass that refuses on its Gram
/// threshold (at gate None they went straight to 256 bits before, the
/// binary64 pass now stopping at a pinched subset; at gate 1e-10 lane 3942
/// already reached that refusal). A lane whose binary64 pass reports an
/// inverse heavy-line estimate below `2^-80` skips double-double: 3 on the
/// scan (1778, 1923, 19128 at rank 3), one of them (1778, `2^81.0`) within
/// this floor's two-bit margin, which double-double would have served
/// (9.1e-15 off). The floor admits double-double reduction losses up to about
/// `2^-24`: lane 4290 at rank 3 is 1.4e-10 off at double-double with
/// accurate double-double masters. Lane 2656 at rank 2 is 1.3e-7 off there,
/// its double-double box master only binary64-accurate
/// (huashengshao/TIRust#104). On the scan's 59,987 double-double lanes at
/// ranks 1 to 3 (threshold `2^-80`) this floor refuses 21, 18 of them within
/// 1e-10 without it.
const HEAVY_DOUBLE_DOUBLE_KEPT_BITS: i64 = 24;
/// Divisor of a bubble's heavy-line estimate ([`heavy_estimate`]): binary64
/// refuses a bubble from `A^power = 2^23` on, double-double from `2^86`.
const HEAVY_BUBBLE_WEIGHT: usize = 16;

/// Stage timings of the most recent profiled call.
#[derive(Clone, Copy, Debug, Default)]
pub struct DirectProfile {
    pub geometry: std::time::Duration,
    pub masters: std::time::Duration,
    pub recurrence: std::time::Duration,
    pub gather: std::time::Duration,
    pub output: std::time::Duration,
}

/// The denominator identity of an affinely dependent propagator set.
enum AffineRelation<T: NativeFloat> {
    /// `sum_i c_i D_i = 1` to the inputs' rounding: the weights `c` in member
    /// order.
    Constant(Vec<C<T>>),
    /// `sum_i c_i D_i = 0` (linearly dependent propagators) to the working
    /// precision's rounding of the inputs: `c` in member order,
    /// unnormalized.
    Homogeneous(Vec<C<T>>),
    /// `sum_i c_i D_i` vanishes relative to 2^-33 but not to the working
    /// precision's rounding: nearly linearly dependent propagators (a small
    /// nonzero relative velocity). The engine refuses them, as it does
    /// without Coulomb-exchange support: their value is not the `v = 0` one.
    /// `c` only locates the relation's support.
    NearlyHomogeneous(Vec<C<T>>),
}

/// Why a lane's geometry cannot use the current plan variant.
enum GeometryFailure {
    /// Singular or ill-conditioned Gram system of this subset; it may be
    /// affinely dependent and reducible by a denominator identity.
    Singular(SubsetMask, String),
    /// A relation or lightlike assumption of the current variant does not
    /// hold on this lane.
    Relation(String),
    /// A bubble with (numerically) lightlike or vanishing momentum.
    Lightlike(SubsetMask),
    Unstable(String),
}

/// Partial rescue of a binary64 executor: boxes and triangles refused by
/// their Gram gate are evaluated by double-double executors of their own
/// plans (same members, origin and coefficient rank), and the rounded
/// coefficients replace the binary64 recursion; everything else stays
/// binary64.
#[derive(Clone)]
pub(crate) struct PartialRescue {
    executors: HashMap<(usize, u16), DirectExecutor<symbolica::domains::float::DoubleFloat>>,
    threshold: f64,
}

/// Most step-1 schedules an executor keeps (one per zero pattern of the
/// momenta; real kinematics rarely have more than a few).
const MAX_PRODUCT_SCHEDULES: usize = 8;

/// The fewest distinct momenta for which the gather keeps real products
/// (see [`DirectExecutor::gather_with`]).
const REAL_PRODUCT_MOMENTA: usize = 2;

/// A recorded step-1 pass of [`DirectExecutor::real_products`]: where every
/// term of the sparse product lists goes, for one plan and zero pattern.
#[derive(Clone, Debug)]
struct ProductSchedule {
    plan: Arc<DirectPlanData>,
    /// Per distinct momentum: its nonzero components (bits 0-3); then, when
    /// products are skipped, `u8::MAX` and whether each product is needed.
    key: Vec<u8>,
    /// Local monomial of every entry before exact zeros are dropped, in order.
    locals: Vec<u32>,
    /// Whether each of those entries is kept (not an exact zero).
    keep: Vec<bool>,
    /// Per product: its entries before and after dropping exact zeros.
    counts: Vec<(u32, u32)>,
    /// Entry (from the product's first) each (parent entry, axis) term
    /// accumulates into, in order.
    slots: Vec<u32>,
}

#[derive(Clone)]
pub(crate) struct DirectExecutor<T: NativeFloat> {
    /// Partial rescue (binary64 only) and the subsets it serves on this lane.
    partial: Option<Box<PartialRescue>>,
    external: Vec<usize>,
    /// Small-Gram expansion of refused boxes (`gram.rs`) and the boxes it
    /// serves on this lane.
    gram: Option<Box<gram::GramRescue<T>>>,
    gram_external: Vec<usize>,
    /// Auxiliary executor of the expansion: its top box is filled from its
    /// triangles up to this rank instead of its Gram system, and lanes
    /// return no moments.
    gram_top: Option<u16>,
    /// Auxiliary executor of the alternative-PV stage: skip the expansions.
    gram_alt_only: bool,
    /// Auxiliary executor of a nested triangle whose expansion cannot
    /// converge: the alternative PV reduction without its a priori estimate
    /// (as after a failed expansion).
    gram_alt_direct: bool,
    /// Alternative PV first for refused boxes and triangles whose a priori
    /// estimate is at most this (with a small-Gram method choice).
    gram_alternative_first: Option<f64>,
    /// Plan-derived tables of `expand_top`, per plan variant (built once).
    gram_tables: Vec<(Arc<DirectPlanData>, Arc<gram::TopTables>)>,
    /// Reused coefficient storage of `expand_top`.
    gram_pool: gram::CoefficientPool<T>,
    /// Auxiliary expansion executor: ranks the next larger boost adds (0 at
    /// the largest). When neither expansion converges and their observed
    /// convergence predicts that those ranks suffice, the executor reports
    /// failure so that the next boost is tried; otherwise it falls back to
    /// the alternative PV reduction.
    gram_extra_ranks: u16,
    /// Auxiliary expansion executor at the largest boost (`gram_extra_ranks`
    /// 0) whose expansions do not converge and whose alternative PV is
    /// refused: the further ranks the observed convergence rate predicts
    /// (`gram::predicted_ranks`), for the parent's one data-derived attempt.
    gram_wanted_ranks: Option<u16>,
    /// Auxiliary expansion executor of its parent's last attempt (its
    /// largest boost, or the data-derived one): its own boxes and triangles
    /// get the data-derived boost too.
    gram_final: bool,
    /// Every box and triangle by the expansions or the alternative PV
    /// reduction, whatever its Gram conditioning (COLLIER chooses per box).
    gram_everywhere: bool,
    /// A priori choice: a box or triangle leaves PV when its estimate
    /// 2^-52 w^r exceeds 2^-36; refusals as before.
    gram_estimated: bool,
    /// Evaluate the same a priori estimate without acting on it: lanes where
    /// some box or triangle exceeds it are only recorded (`lane_estimate`).
    estimate_flags: bool,
    /// Per-subset results shared with other executors (binary64 only; see
    /// `super::shared`).
    shared: Option<Arc<SubsetStore>>,
    /// The same store for a double-double executor: its scalar masters, and
    /// where the store allows it (`SubsetStore::shares_dd_subsets`) its PV
    /// sub-integrals, Gram-free pentagons and moments.
    dd_masters: Option<Arc<SubsetStore>>,
    /// The current lane's geometry found such a box or triangle.
    estimate_tripped: bool,
    /// Whether the current geometry refused its lane on the heavy-line floor
    /// alone (huashengshao/TIRust#101): the Gram gate, the triangle floor and
    /// the relations passed.
    heavy_refused: bool,
    gram_top_active: bool,
    /// mu^2 of the current lane (keys of shared sub-integrals).
    lane_mu2: Option<C<T>>,
    /// Plan variant of the current lane.
    plan: Arc<DirectPlanData>,
    base_plan: Arc<DirectPlanData>,
    /// Variants keyed by their minimal degenerate subsets.
    variants: HashMap<
        (Vec<SubsetMask>, Vec<SubsetMask>, Vec<(SubsetMask, usize)>, Vec<SubsetMask>),
        (Arc<DirectPlanData>, Arc<Vec<T>>),
    >,
    lightlike_profile: Vec<SubsetMask>,
    base_constants: Arc<Vec<T>>,
    relation_profile: Vec<SubsetMask>,
    /// Linearly dependent subsets of the lane and their raised member.
    homogeneous_profile: Vec<(SubsetMask, usize)>,
    /// Subsets of six or more points whose external points span three
    /// dimensions: reduced by the identities of the profiles above, as no
    /// six-point coordinate system exists.
    flat_profile: Vec<SubsetMask>,
    prototype: T,
    zero: C<T>,
    one: C<T>,
    constants: Arc<Vec<T>>,
    evaluators: [Option<MasterEvaluator<T>>; 4],
    native: [Option<oneloop::NativeEvaluator<T>>; 4],
    /// How the workspace evaluates masters; a plan variant that needs a
    /// family its base plan has not gets that family's evaluator on first use.
    master_mode: DirectMasters,
    native_input: Vec<C<T>>,
    native_output: Vec<C<T>>,
    /// Key of the current double-double master in the shared store: family,
    /// arity and both limbs of every argument (reused buffer). Binary64
    /// masters use a fixed-size key of `MASTER_KEY_WORDS` words instead.
    master_key: Vec<u64>,
    master_inputs: [Vec<C<T>>; 4],
    /// Per lane, per family, per master: four Laurent slots.
    master_values: Vec<L4<T>>,
    master_errors: Vec<Option<String>>,
    master_offsets: [usize; 4],
    master_count: usize,
    values: Vec<L4<T>>,
    geometry: Vec<C<T>>,
    distances: Vec<C<T>>,
    /// Row layout of the plan's settings (shifts, supplied invariants,
    /// masses, scale).
    layout: InputLayout,
    /// The scale argument is mu^2 (`ScaleInput::MuSquared`), not mu.
    scale_squared: bool,
    /// The current lane's scale argument as given (mu or mu^2).
    lane_scale: C<T>,
    /// Precision (bits) of the inputs. The working precision unless set
    /// (`set_input_precision`).
    input_bits: u32,
    /// `2^-(p - LIGHTLIKE_MARGIN_BITS)`, `p` the inputs' precision in binary64
    /// and double-double and the working precision in MPFR (computed once).
    lightlike_tolerance: T,
    /// `8 * 2^-min(input_bits, p)`: the rounding the inputs carry, within
    /// which degenerate kinematics are decided exactly (linearly dependent
    /// propagators, equal masses, on-shell bubbles). It is `rounding` unless
    /// the inputs are less precise than the working precision, as binary64
    /// inputs in a rescue tier or binary128 ones at 256 bits are: those
    /// carry relations such as p_Q = p_Qbar, p^2 = m^2 only to their own
    /// rounding, and a test at the working precision's would refuse them.
    input_rounding: T,
    /// Width of each propagator's field in the packed IBP keys.
    ibp_bits: u32,
    shifts: Vec<[C<T>; 4]>,
    masses: Vec<C<T>>,
    /// `g_lambda` blocks, `lambda * stride + monomial`.
    g_buffer: Vec<L4<T>>,
    sparse_products: Vec<(u32, C<T>)>,
    /// `sparse_products` of real momenta (binary64, see `gather_with`).
    sparse_real: Vec<(u32, T)>,
    /// Recorded step-1 passes of `real_products` by zero pattern.
    product_schedules: Vec<ProductSchedule>,
    /// Distinct momenta (geometry offsets) of the products of a plan, and
    /// each product's index among them (`u16::MAX` for degree zero).
    product_momenta: Option<(Arc<DirectPlanData>, Vec<u32>, Vec<u16>)>,
    /// Zero pattern of the current pass and its recorded entries.
    schedule_key: Vec<u8>,
    schedule_slots: Vec<u32>,
    product_ranges: Vec<(u32, u32)>,
    /// Per local monomial of the product being built: its entry in
    /// `sparse_products`, or `NO_SLOT`.
    product_slot: Vec<u32>,
    /// Products some gather of this lane computes (moments sharing on).
    product_needed: Vec<bool>,
    qexp_constants: Vec<Vec<T>>,
    binomials: Vec<Vec<T>>,
    tpow: Vec<C<T>>,
    matrix: Vec<C<T>>,
    rhs: Vec<C<T>>,
    native_constants: NativeConstants<T>,
    output_flags: Vec<OutputFlags<T>>,
    /// Taylor orders `1..K` of values and geometry in the dotted squared mass.
    values_jet: Vec<Vec<L4<T>>>,
    geometry_jet: Vec<Vec<C<T>>>,
    /// Per-lane IBP memo of raised-power scalars, keyed by packed powers.
    ibp_memo: HashMap<u64, (L4<T>, T)>,
    /// Per-lane inverse modified Cayley matrices, keyed by subset mask.
    rinv_memo: HashMap<SubsetMask, Vec<C<T>>>,
    /// Per-lane members a six- or seven-point thin system drops (bit sets
    /// over the member positions), keyed by its weights' geometry offset:
    /// the jets of its weights solve the same system.
    hexagon_drops: HashMap<u32, u128>,
    /// `(-2)^h` of dimension-shifted gathers.
    gather_scale: T,
    /// The current lane's masters have no IR poles (two-slot kernels).
    ir_free: bool,
    /// Scalar-master evaluations of the most recent call.
    master_rows: usize,
    /// Minimal accepted relative determinant raised to its recursion depth.
    stability_threshold: T,
    /// Conditioning estimate of the most recent refused system (zero for an
    /// exactly singular pivot), for precision escalation by the caller.
    failed_condition: Option<f64>,
    /// Per lane of the most recent call: `failed_condition` of lanes refused
    /// on conditioning, `None` otherwise.
    lane_conditions: Vec<Option<f64>>,
    /// Per lane of the most recent call: some box or triangle was computed
    /// by the expansions or the alternative PV reduction.
    lane_gram: Vec<bool>,
    /// Per lane of the most recent call: some box or triangle exceeds the a
    /// priori estimate (`estimate_flags` only).
    lane_estimate: Vec<bool>,
    /// Per lane of the most recent call: the lane's plan variant reduces some
    /// subset by an affine relation (a constant identity or a partial
    /// fraction of linearly dependent propagators).
    lane_relation: Vec<bool>,
    /// Per lane of the most recent call: refused on the heavy-line floor
    /// alone (`heavy_refused`).
    lane_heavy: Vec<bool>,
    /// `8 * 2^-precision`: a squared distance below this multiple of its
    /// sum of squared components is zero within its own rounding.
    rounding: T,
    /// Binary64 and double-double: `2^-(p - TRIANGLE_KEPT_BITS)`, the least
    /// estimate of a triangle's Gram system alone the Gram gate accepts;
    /// `None` for MPFR.
    triangle_floor: Option<T>,
    /// Binary64 and double-double: `2^-(53 - HEAVY_KEPT_BITS)` or
    /// `2^-(106 - HEAVY_DOUBLE_DOUBLE_KEPT_BITS)`, the inverse of the largest
    /// heavy-line estimate of a PV subset the Gram gate accepts; `None` for
    /// MPFR.
    heavy_floor: Option<T>,
    /// Gate estimates of the subsets the current relation variant evaluates,
    /// for [`Self::amplified_estimates`] (huashengshao/TIRust#75), and
    /// whether the variant has relations to record them for.
    relation_estimates: Vec<(SubsetMask, T)>,
    track_relation_estimates: bool,
    /// Supplied invariants of the current lane: their largest distance from
    /// the invariants of its shifts, relative to each invariant's input size
    /// (`invariant_size`), where it exceeds `rounding`; `None` for inputs
    /// consistent to the working precision's rounding (and from shifts).
    input_mismatch: Option<T>,
    profiling: bool,
    profile: DirectProfile,
    /// Partial-rescue executor: only the top subset's coefficients are read,
    /// so lanes whose outputs are certainly finite stop after the
    /// coefficient program (see `top_outputs_finite`).
    coefficients_only: bool,
    /// Every lane starts from the base plan instead of the previous lane's
    /// variant (see [`Self::set_lane_independent`]); passed on to the
    /// partial-rescue and small-Gram executors at every use.
    pub(super) lane_independent: bool,
}

/// The stages whose stored refusals name their subset (see
/// [`DirectExecutor::shared_put`]), and the placeholder they name instead.
pub(super) const PARTIAL_RESCUE: &str = "partial rescue";
pub(super) const GRAM_EXPANSION: &str = "small-Gram expansion";
const STORED_MEMBERS: &str = "(the subset)";

/// Per-lane diagnostics, profile and master count of one call
/// ([`DirectExecutor::take_call`]).
pub(crate) struct CallRecord {
    conditions: Vec<Option<f64>>,
    gram: Vec<bool>,
    estimate: Vec<bool>,
    relation: Vec<bool>,
    heavy: Vec<bool>,
    profile: DirectProfile,
    master_rows: usize,
}

/// Per-output-moment conversion flags.
#[derive(Clone)]
struct OutputFlags<T> {
    /// UV power counting: no UV pole at this rank.
    uv_zero: bool,
    /// Odd rank (MadLoop sign).
    odd: bool,
    /// Multinomial weight, if requested.
    weight: Option<T>,
}

#[derive(Clone)]
struct NativeConstants<T> {
    a: T,
    a_half_squared_minus_b: T,
    normalization: C<T>,
}

impl<T: NativeFloat> DirectExecutor<T>
where
    Complex<T>: EvaluationDomain,
{
    pub fn new(
        plan: Arc<DirectPlanData>,
        prototype: T,
        masters: DirectMasters,
    ) -> Result<Self, ReductionError> {
        let _oem_license = crate::license::unlock();
        let zero = czero(&prototype);
        let one = C::new(prototype.one(), prototype.zero());
        let constants: Arc<Vec<T>> = Arc::new(
            plan.constants
                .iter()
                .map(|value| prototype.from_rational(value))
                .collect(),
        );
        let mut evaluators: [Option<MasterEvaluator<T>>; 4] = Default::default();
        let mut native: [Option<oneloop::NativeEvaluator<T>>; 4] = Default::default();
        for (family_index, family) in MASTER_FAMILIES.into_iter().enumerate() {
            if plan.masters[family_index].is_empty() {
                continue;
            }
            match masters {
                DirectMasters::Native => {
                    native[family_index] = Some(
                        native_evaluator(family_index, prototype.get_precision())
                            .map_err(ReductionError::Preparation)?,
                    );
                }
                DirectMasters::Policy(policy) => {
                    evaluators[family_index] = Some(
                        MasterEvaluator::new_with_policy(family, prototype.clone(), policy)
                            .map_err(|error| ReductionError::Preparation(error.to_string()))?,
                    );
                }
            }
        }
        let mut master_offsets = [0; 4];
        let mut master_count = 0;
        for family in 0..4 {
            master_offsets[family] = master_count;
            master_count += plan.masters[family].len();
        }
        let pi = prototype.pi();
        let a = prototype.euler() + &pi.log();
        let b = pi.clone() * &pi / &prototype.from_usize(12);
        let half = prototype.one() / &prototype.from_usize(2);
        let a_half_squared_minus_b = a.clone() * &a * &half - &b;
        let mut pi_power = prototype.one();
        for _ in 0..2 + i32::from(plan.settings.dimension_shift) {
            pi_power *= &pi;
        }
        let normalization = C::new(prototype.zero(), pi_power);
        let mut gather_scale = prototype.one();
        for _ in 0..plan.lambda_shift {
            gather_scale *= &prototype.from_i64(-2);
        }
        let jet_orders = plan.jet.as_ref().map_or(0, |jet| jet.len - 1);
        let gather_degree = plan.basis.len();
        let max_size = plan.subsets.iter().map(|s| s.members.len()).max().unwrap_or(1);
        let stability_threshold = prototype.from_rational(&symbolica::domains::rational::Rational::from((
            symbolica::domains::integer::Integer::from(1),
            symbolica::domains::integer::Integer::from(1_000_000_000_000i64),
        )));
        Ok(Self {
            partial: None,
            external: Vec::new(),
            gram: None,
            gram_external: Vec::new(),
            gram_top: None,
            gram_alt_only: false,
            gram_alt_direct: false,
            gram_alternative_first: None,
            gram_tables: Vec::new(),
            gram_pool: gram::CoefficientPool::default(),
            gram_extra_ranks: 0,
            gram_wanted_ranks: None,
            gram_final: false,
            gram_everywhere: false,
            gram_estimated: false,
            estimate_flags: false,
            lane_mu2: None,
            shared: None,
            estimate_tripped: false,
            heavy_refused: false,
            gram_top_active: false,
            values: vec![lzero(&zero); plan.value_count],
            geometry: vec![zero.clone(); plan.geometry_count.max(1)],
            distances: vec![zero.clone(); plan.settings.propagators * plan.settings.propagators],
            layout: InputLayout::of(&plan.settings),
            scale_squared: plan.settings.scale_input == ScaleInput::MuSquared,
            lane_scale: zero.clone(),
            input_bits: prototype.get_precision(),
            lightlike_tolerance: tolerance_at(&prototype, prototype.get_precision(), LIGHTLIKE_MARGIN_BITS),
            input_rounding: tolerance_at(&prototype, prototype.get_precision(), ROUNDING_MARGIN_BITS),
            triangle_floor: T::FIXED_BITS
                .map(|_| tolerance_at(&prototype, prototype.get_precision(), TRIANGLE_KEPT_BITS)),
            heavy_floor: T::FIXED_BITS.map(|_| {
                let kept = if prototype.get_precision() > 53 { HEAVY_DOUBLE_DOUBLE_KEPT_BITS } else { HEAVY_KEPT_BITS };
                tolerance_at(&prototype, prototype.get_precision(), kept)
            }),
            relation_estimates: Vec::new(),
            track_relation_estimates: false,
            ibp_bits: ibp_field_bits(plan.settings.propagators),
            shifts: vec![[zero.clone(), zero.clone(), zero.clone(), zero.clone()]; plan.settings.propagators],
            masses: vec![zero.clone(); plan.settings.propagators],
            g_buffer: vec![lzero(&zero); gather_degree * (usize::from(plan.settings.rank) / 2 + 1)],
            sparse_products: Vec::new(),
            sparse_real: Vec::new(),
            product_schedules: Vec::new(),
            product_momenta: None,
            schedule_key: Vec::new(),
            schedule_slots: Vec::new(),
            product_ranges: Vec::new(),
            product_slot: vec![NO_SLOT; gather_degree],
            product_needed: Vec::new(),
            qexp_constants: plan
                .monomials
                .qexp
                .iter()
                .map(|terms| terms.iter().map(|(_, _, c)| prototype.from_rational(c)).collect())
                .collect(),
            // Coefficient ranks may exceed the tensor rank (boosted pinches).
            binomials: (0..=usize::from(plan.settings.rank)
                .max(plan.subsets.iter().map(|subset| subset.coefficient_rank.max(0) as usize).max().unwrap_or(0)))
                // Pascal's rule in the working arithmetic: exact, no overflow.
                .scan(Vec::<T>::new(), |row: &mut Vec<T>, _| {
                    let mut next = Vec::with_capacity(row.len() + 1);
                    next.push(prototype.one());
                    for k in 1..row.len() {
                        next.push(row[k - 1].clone() + &row[k]);
                    }
                    if !row.is_empty() {
                        next.push(prototype.one());
                    }
                    *row = next.clone();
                    Some(next)
                })
                .collect(),
            tpow: vec![zero.clone(); usize::from(plan.settings.rank) + 1],
            matrix: vec![zero.clone(); max_size.max(5) * max_size.max(5)],
            rhs: vec![zero.clone(); 5 * 5],
            values_jet: vec![vec![lzero(&zero); plan.value_count]; jet_orders],
            geometry_jet: vec![vec![zero.clone(); plan.geometry_count.max(1)]; jet_orders],
            ibp_memo: HashMap::new(),
            rinv_memo: HashMap::new(),
            hexagon_drops: HashMap::new(),
            gather_scale,
            ir_free: false,
            master_rows: 0,
            native_input: vec![zero.clone(); 11],
            native_output: vec![zero.clone(); 3],
            master_key: Vec::with_capacity(25),
            native,
            master_mode: masters,
            master_inputs: Default::default(),
            master_values: Vec::new(),
            master_errors: Vec::new(),
            master_offsets,
            master_count,
            output_flags: {
                let settings = &plan.settings;
                let base = 4 + 2 * i32::from(settings.dimension_shift)
                    - 2 * settings.powers.iter().map(|&p| i32::from(p)).sum::<i32>();
                plan.basis
                    .iter()
                    .map(|monomial| {
                        let rank = monomial.rank() as i32;
                        OutputFlags {
                            uv_zero: base + rank < 0,
                            odd: rank % 2 == 1,
                            weight: (settings.tensor_weights == TensorWeights::Multinomial)
                                .then(|| multinomial_in(&prototype, monomial.0)),
                        }
                    })
                    .collect()
            },
            native_constants: NativeConstants {
                a,
                a_half_squared_minus_b,
                normalization,
            },
            stability_threshold,
            failed_condition: None,
            lane_conditions: Vec::new(),
            lane_gram: Vec::new(),
            lane_estimate: Vec::new(),
            lane_relation: Vec::new(),
            lane_heavy: Vec::new(),
            rounding: {
                let half = prototype.one() / &prototype.from_usize(2);
                (0..prototype.get_precision()).fold(prototype.from_usize(8), |acc, _| acc * &half)
            },
            input_mismatch: None,
            profiling: false,
            profile: DirectProfile::default(),
            coefficients_only: false,
            lane_independent: false,
            dd_masters: None,
            base_plan: plan.clone(),
            base_constants: constants.clone(),
            variants: HashMap::new(),
            relation_profile: Vec::new(),
            homogeneous_profile: Vec::new(),
            flat_profile: Vec::new(),
            lightlike_profile: Vec::new(),
            constants,
            evaluators,
            prototype,
            zero,
            one,
            plan,
        })
    }

    pub fn set_profiling(&mut self, enabled: bool) {
        self.profiling = enabled;
    }

    /// Start every lane from the base plan (`true`) instead of the plan
    /// variant the previous lane selected (`false`, the default). A lane
    /// whose kinematics satisfy a variant's relations only to its tolerance
    /// (a near-degenerate subset next to an exactly degenerate one) is
    /// otherwise reduced through that variant after such a lane and through
    /// the base plan alone, so its bits depend on the lanes and calls before
    /// it. With `true` each lane's result is a function of the lane and the
    /// executor's settings only.
    pub(crate) fn set_lane_independent(&mut self, enabled: bool) {
        self.lane_independent = enabled;
    }

    pub fn last_profile(&self) -> DirectProfile {
        self.profile
    }

    pub fn last_master_rows(&self) -> usize {
        self.master_rows
    }

    /// The plan this executor was built for (its base plan, not a lane's
    /// variant).
    pub(crate) fn base_plan(&self) -> &Arc<DirectPlanData> {
        &self.base_plan
    }

    /// Whether this executor injects externally computed boxes and
    /// triangles (partial rescue, small-Gram methods): the per-subset results
    /// worth sharing beyond the scalar masters.
    pub(crate) fn injects_subsets(&self) -> bool {
        self.partial.is_some() || self.gram.is_some()
    }

    /// The store this executor shares through (binary64: everything;
    /// double-double: scalar masters), if any.
    pub(crate) fn shared_subsets(&self) -> Option<Arc<SubsetStore>> {
        self.shared.clone().or_else(|| self.dd_masters.clone())
    }

    /// Reduce `batch` as a check pass (another propagator order of integrals
    /// a primary pass reduced): through the attached store's check view
    /// ([`SubsetStore::check_view`]: with a masters provider, TIRust's
    /// kernels and the store's rank floors, nothing shared), otherwise as
    /// [`Self::reduce_batch`].
    pub(crate) fn reduce_check_batch(&mut self, batch: &KinematicsBatch<T>) -> Result<BatchResult<T>, ReductionError> {
        let _oem_license = crate::license::unlock();
        let Some(view) = self.shared.as_ref().and_then(|store| store.check_view()) else {
            return self.reduce_batch(batch);
        };
        let attached = self.shared.replace(Arc::new(view));
        let result = self.reduce_batch(batch);
        self.shared = attached;
        result
    }

    /// Take the per-lane diagnostics, profile and master count of the most
    /// recent call (see [`Self::merge_call`]).
    pub(crate) fn take_call(&mut self) -> CallRecord {
        CallRecord {
            conditions: std::mem::take(&mut self.lane_conditions),
            gram: std::mem::take(&mut self.lane_gram),
            estimate: std::mem::take(&mut self.lane_estimate),
            relation: std::mem::take(&mut self.lane_relation),
            heavy: std::mem::take(&mut self.lane_heavy),
            profile: self.profile,
            master_rows: self.master_rows,
        }
    }

    /// After a second call: restore the first call's per-lane diagnostics
    /// and add its profile and master count to the second's.
    pub(crate) fn merge_call(&mut self, first: CallRecord) {
        self.lane_conditions = first.conditions;
        self.lane_gram = first.gram;
        self.lane_estimate = first.estimate;
        self.lane_relation = first.relation;
        self.lane_heavy = first.heavy;
        self.master_rows += first.master_rows;
        let (a, b) = (&mut self.profile, first.profile);
        a.geometry += b.geometry;
        a.masters += b.masters;
        a.recurrence += b.recurrence;
        a.gather += b.gather;
        a.output += b.output;
    }

    pub fn set_stability_threshold(&mut self, threshold: T) {
        self.stability_threshold = threshold;
    }

    pub fn set_input_precision(&mut self, bits: u32) {
        self.input_bits = bits;
        // A lightlike bubble takes its closed form at p^2 = 0 exactly: a model
        // error of up to the tolerance, which the gates do not see and which
        // a parent with a small Gram determinant amplifies (TIRust#85: a
        // triangle with nearly coincident shifts, 8e-3 off at rank 2 with
        // binary64's 2^-40 at 1024 bits). Binary64 and double-double keep the
        // inputs' tolerance: the bubbles of lightlike legs whose binary64 p^2
        // is only rounding (gluons against m_t^2) are too ill-conditioned for
        // them as given. MPFR evaluates such bubbles as given, at its working
        // precision's tolerance.
        let lightlike_bits = if T::FIXED_BITS.is_some() { bits } else { self.prototype.get_precision() };
        self.lightlike_tolerance = tolerance_at(&self.prototype, lightlike_bits, LIGHTLIKE_MARGIN_BITS);
        let bits = bits.min(self.prototype.get_precision());
        self.input_rounding = tolerance_at(&self.prototype, bits, ROUNDING_MARGIN_BITS);
    }

    pub fn last_conditions(&self) -> &[Option<f64>] {
        &self.lane_conditions
    }

    pub(crate) fn last_gram_lanes(&self) -> &[bool] {
        &self.lane_gram
    }

    pub(crate) fn last_estimate_lanes(&self) -> &[bool] {
        &self.lane_estimate
    }

    pub(crate) fn last_relation_lanes(&self) -> &[bool] {
        &self.lane_relation
    }

    pub(crate) fn last_heavy_lanes(&self) -> &[bool] {
        &self.lane_heavy
    }

    fn timer(&self) -> Option<Instant> {
        self.profiling.then(Instant::now)
    }

    fn read_lane(&mut self, batch: &KinematicsBatch<T>, row: usize) -> Result<(), String> {
        self.input_mismatch = None;
        let n = self.plan.settings.propagators;
        let width = self.layout.width();
        let values = &batch.values[row * width..(row + 1) * width];
        for (i, shift) in self.shifts.iter_mut().enumerate() {
            for a in 0..4 {
                shift[a] = values[4 * i + a].clone();
            }
        }
        let masses = self.layout.masses.start;
        for i in 0..n {
            self.masses[i] = values[masses + i].clone();
        }
        if values.iter().any(|value| !value.re.is_finite() || !value.im.is_finite()) {
            return Err("nonfinite kinematic input".into());
        }
        let scale = &values[self.layout.scale];
        if !scale.im.is_zero() || scale.re <= scale.re.zero() {
            return Err(if self.scale_squared {
                "mu^2 must be positive and real".into()
            } else {
                "mu must be positive and real".into()
            });
        }
        self.lane_scale = scale.clone();
        if self.masses.iter().any(|mass| mass.im > mass.im.zero()) {
            return Err("squared masses require nonpositive imaginary parts".into());
        }
        if let Some(supplied) = self.layout.scalar_products.clone() {
            // Supplied invariants are authoritative: read exactly, never
            // recomputed or snapped.
            let mut index = supplied.start;
            for i in 0..n {
                self.distances[i * n + i] = self.zero.clone();
                for j in i + 1..n {
                    let value = values[index].clone();
                    index += 1;
                    self.distances[j * n + i] = value.clone();
                    self.distances[i * n + j] = value;
                }
            }
            self.input_mismatch = self.supplied_mismatch();
            return Ok(());
        }
        // Upper triangle only: d(j, i) equals d(i, j) bit for bit (the
        // difference changes sign, which neither its square nor the error
        // bound below sees), and d(i, i) is the zero the tolerance test
        // below returns for it.
        for i in 0..n {
            self.distances[i * n + i] = self.zero.clone();
            for j in i + 1..n {
                let mut value = self.zero.clone();
                let mut size = self.prototype.zero();
                for a in 0..4 {
                    let delta = csub(&self.shifts[i][a], &self.shifts[j][a]);
                    let square = cmul(&delta, &delta);
                    size += cnorm2(&square).sqrt();
                    // The difference of two represented shifts carries their
                    // representation error u (|q_ia| + |q_ja|), which enters
                    // the square as 2 |delta| u (|q_ia| + |q_ja|).
                    let spread = cnorm2(&self.shifts[i][a]).sqrt() + cnorm2(&self.shifts[j][a]).sqrt();
                    size += cnorm2(&delta).sqrt() * &spread * &self.prototype.from_usize(2);
                    value = if a == 0 {
                        cadd(&value, &square)
                    } else {
                        csub(&value, &square)
                    };
                }
                // A (numerically lightlike) invariant within the rounding error
                // of its represented inputs is zero: replacing it perturbs the
                // inputs by no more than their working-precision representation
                // does, and it keeps scalar masters on their exact massless-leg
                // branches (the general ones cancel like m^2/p^2 there, and
                // oneloopmaster's binary64 D0 returns NaN for two opposite legs
                // at ~1e-10 against m^2 = 3e4).
                if cnorm2(&value).sqrt() <= size * &self.rounding {
                    value = self.zero.clone();
                }
                self.distances[j * n + i] = value.clone();
                self.distances[i * n + j] = value;
            }
        }
        Ok(())
    }

    /// mu^2 of `row`: the supplied value, or the square of the supplied mu.
    fn mu_squared(&self, batch: &KinematicsBatch<T>, row: usize) -> C<T> {
        // Written out, not through `squared_scale`: the call cost ~2 % on the
        // shortest binary64 rows (a 160 ns tadpole) in a paired timing A/B.
        let scale = &batch.values[row * self.layout.width() + self.layout.scale];
        if self.scale_squared {
            scale.clone()
        } else {
            cmul(scale, scale)
        }
    }

    /// mu^2 of a scale input in this plan's convention (mu or mu^2).
    fn squared_scale(&self, scale: &C<T>) -> C<T> {
        if self.scale_squared {
            scale.clone()
        } else {
            cmul(scale, scale)
        }
    }

    /// Settings of an auxiliary single-subset plan (partial rescue, small-Gram
    /// expansion): `size` unit-power propagators at `rank`, with this plan's
    /// input conventions (supplied invariants, scale).
    pub(super) fn subset_settings(&self, size: usize, rank: u16) -> ReductionSettings {
        let mut settings = ReductionSettings::new(size, rank);
        settings.invariants = self.base_plan.settings.invariants;
        settings.scale_input = self.base_plan.settings.scale_input;
        settings
    }

    /// The current lane's row of the auxiliary plan of `members` (see
    /// [`Self::subset_settings`]), its values mapped by `map`: their shifts,
    /// supplied invariants, masses and the scale as given.
    pub(super) fn subset_row<U: NativeFloat>(&self, members: &[usize], map: impl Fn(&C<T>) -> C<U>) -> Vec<C<U>> {
        let n = self.plan.settings.propagators;
        let size = members.len();
        let supplied = self.layout.scalar_products.is_some();
        let mut values = Vec::with_capacity(5 * size + 1 + if supplied { size * size / 2 } else { 0 });
        for &member in members {
            values.extend(self.shifts[member].iter().map(&map));
        }
        if supplied {
            for (a, &i) in members.iter().enumerate() {
                for &j in &members[a + 1..] {
                    values.push(map(&self.distances[i * n + j]));
                }
            }
        }
        values.extend(members.iter().map(|&member| map(&self.masses[member])));
        values.push(map(&self.lane_scale));
        values
    }

    #[inline(never)]
    fn evaluate_masters(&mut self, batch: &KinematicsBatch<T>) -> Result<(), ReductionError> {
        let n = self.plan.settings.propagators;
        let rows = batch.rows;
        for family in 0..4 {
            self.master_inputs[family].clear();
        }
        self.master_values.clear();
        self.master_values
            .resize(rows * self.master_count, lzero(&self.zero));
        self.master_errors.clear();
        self.master_errors.resize(rows, None);
        let plan = self.plan.clone();
        for row in 0..rows {
            if let Err(error) = self.read_lane(batch, row) {
                self.master_errors[row] = Some(error);
            }
            let mu2 = self.mu_squared(batch, row);
            for family in 0..4 {
                for &(subset, _) in &plan.masters[family] {
                    let members = &plan.subsets[subset].members;
                    let d = |i: usize, j: usize| self.distances[members[i] * n + members[j]].clone();
                    let input = &mut self.master_inputs[family];
                    match family {
                        0 => {}
                        1 => input.push(d(0, 1)),
                        2 => input.extend([d(0, 1), d(1, 2), d(0, 2)]),
                        _ => input.extend([d(0, 1), d(1, 2), d(2, 3), d(0, 3), d(0, 2), d(1, 3)]),
                    }
                    input.extend(members.iter().map(|&i| self.masses[i].clone()));
                    input.push(mu2.clone());
                }
            }
        }
        for family in 0..4 {
            let Some(evaluator) = self.evaluators[family].as_mut() else {
                continue;
            };
            let per_lane = plan.masters[family].len();
            let batch_rows = rows * per_lane;
            self.master_rows += batch_rows;
            let result = evaluator
                .evaluate_batch(&self.master_inputs[family], batch_rows)
                .map_err(|error| ReductionError::Evaluation(error.to_string()))?;
            for row in 0..rows {
                for (k, &(subset, _)) in plan.masters[family].iter().enumerate() {
                    let index = row * self.master_count + self.master_offsets[family] + k;
                    match result.lane(row * per_lane + k) {
                        Ok(lane) => {
                            let members = &plan.subsets[subset].members;
                            let mut value = [
                                lane.uv[0].clone(),
                                lane.ir[0].clone(),
                                lane.ir2[0].clone(),
                                lane.finite[0].clone(),
                            ];
                            // Physical pole slots, as in the symbolic planner.
                            match family {
                                0 => {
                                    value[0] = self.master_inputs[0][(row * per_lane + k) * 2].clone();
                                    value[1] = self.zero.clone();
                                    value[2] = self.zero.clone();
                                }
                                1 => value[0] = self.one.clone(),
                                _ => value[0] = self.zero.clone(),
                            }
                            let _ = members;
                            self.master_values[index] = value;
                        }
                        Err(error) => {
                            if self.master_errors[row].is_none() {
                                self.master_errors[row] = Some(format!("{error}"));
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Evaluate this lane's masters with the direct oneloopmaster kernels, writing
    /// the four native Laurent slots straight into the value array.
    fn native_masters(&mut self, plan: &DirectPlanData, mu2: &C<T>) -> Result<(), String> {
        let n = plan.settings.propagators;
        // Scalar masters shared with the other integrals of an amplitude,
        // keyed by family and arguments bit for bit (binary64).
        let store = self.shared.clone().filter(|store| store.enabled());
        // The embedder's binary64 masters on a miss (sharing on or off).
        let provider = self.shared.as_ref().filter(|store| store.provider().is_some()).cloned();
        for family in 0..4 {
            if plan.masters[family].is_empty() {
                continue;
            }
            if self.native[family].is_none() {
                // A plan variant (a relation variant or a Coulomb partial
                // fraction) can need a family its base plan has not: its
                // masters must be evaluated, never left at the previous
                // lane's values.
                if self.master_mode != DirectMasters::Native {
                    return Err(format!(
                        "no {:?} evaluator for this plan variant's masters",
                        MASTER_FAMILIES[family]
                    ));
                }
                self.native[family] = Some(native_evaluator(family, self.prototype.get_precision())?);
            }
            let Some(evaluator) = self.native[family].as_mut() else {
                continue;
            };
            for &(subset, index) in &plan.masters[family] {
                let members = &plan.subsets[subset].members;
                let d = |i: usize, j: usize| self.distances[members[i] * n + members[j]].clone();
                let input = &mut self.native_input;
                let arity = match family {
                    0 => {
                        input[0] = self.masses[members[0]].clone();
                        1
                    }
                    1 => {
                        input[0] = d(0, 1);
                        3
                    }
                    2 => {
                        input[0] = d(0, 1);
                        input[1] = d(1, 2);
                        input[2] = d(0, 2);
                        6
                    }
                    _ => {
                        input[0] = d(0, 1);
                        input[1] = d(1, 2);
                        input[2] = d(2, 3);
                        input[3] = d(0, 3);
                        input[4] = d(0, 2);
                        input[5] = d(1, 3);
                        10
                    }
                };
                let first_mass = arity - members.len();
                for (k, &member) in members.iter().enumerate() {
                    input[first_mass + k] = self.masses[member].clone();
                }
                input[arity] = mu2.clone();
                // The arguments bit for bit (the family fixes their number).
                let mut key = [0u64; MASTER_KEY_WORDS];
                let words = 2 * (arity + 1);
                let hit = store.as_ref().is_some_and(|store| {
                    for (k, z) in input[..arity + 1].iter().enumerate() {
                        key[2 * k] = z.re.to_f64().to_bits();
                        key[2 * k + 1] = z.im.to_f64().to_bits();
                    }
                    let Some(v) = store.master(family, &key[..words]) else { return false };
                    for k in 0..3 {
                        self.native_output[k] =
                            C::new(exact_f64(&self.prototype, v[2 * k]), exact_f64(&self.prototype, v[2 * k + 1]));
                    }
                    true
                });
                // Double-double: masters shared limb for limb (a stored value
                // is the kernels' output for exactly these arguments).
                let dd_store = self.dd_masters.as_ref().filter(|store| store.enabled());
                let dd_key = dd_store.is_some() && dd_master_key(&mut self.master_key, family, arity, &input[..arity + 1]);
                let dd_hit = dd_key
                    && dd_store.is_some_and(|store| {
                        let output = &mut self.native_output;
                        store.dd_master_with(&self.master_key, |stored| write_dd_master(output, stored))
                    });
                if !hit && !dd_hit {
                    // The embedder's master, if it serves this one.
                    let provided = provider.as_ref().is_some_and(|shared| {
                        provided_master(shared, family, &input[..arity + 1], &mut self.native_output, &self.prototype)
                    });
                    if !provided {
                        evaluator.evaluate(&input[..arity + 1], &mut self.native_output)?;
                    }
                    if let (true, Some(store)) = (dd_key, dd_store) {
                        if let Some(value) = read_dd_master(&self.native_output) {
                            store.put_dd_master(self.master_key.clone(), value);
                        }
                    }
                    if let Some(store) = store.as_ref() {
                        let o = &self.native_output;
                        let v = [o[0].re.to_f64(), o[0].im.to_f64(), o[1].re.to_f64(), o[1].im.to_f64(),
                            o[2].re.to_f64(), o[2].im.to_f64()];
                        store.put_master(family, &key[..words], v);
                    }
                }
                self.master_rows += 1;
                // The oneloopmaster order is [finite, total single, double]. The UV
                // residues are exact: A0 m^2, B0 one, C0/D0 zero.
                let uv = match family {
                    0 => self.native_input[0].clone(),
                    1 => self.one.clone(),
                    _ => self.zero.clone(),
                };
                let [finite, single, double] = [
                    self.native_output[0].clone(),
                    self.native_output[1].clone(),
                    self.native_output[2].clone(),
                ];
                self.values[index as usize] = [uv.clone(), csub(&single, &uv), double, finite];
            }
        }
        Ok(())
    }

    /// Enable the partial rescue (binary64 executors only) with the given
    /// double-double acceptance threshold.
    pub(crate) fn enable_partial_rescue(&mut self, threshold: f64) {
        let _oem_license = crate::license::unlock();
        if T::FIXED_BITS == Some(53) {
            self.partial = Some(Box::new(PartialRescue { executors: HashMap::new(), threshold }));
        }
    }

    pub(crate) fn disable_partial_rescue(&mut self) {
        self.partial = None;
    }

    /// Boxes refused by their Gram gate are computed by the small-Gram
    /// expansion from triangles `boost` ranks higher (binary64 lanes keep
    /// their precision; the caller checks the result a posteriori).
    pub(crate) fn enable_gram_expansion(&mut self, boost: u16) {
        let _oem_license = crate::license::unlock();
        self.gram = Some(Box::new(gram::GramRescue::new(boost)));
        self.set_alternative_first(self.gram_alternative_first);
    }

    /// Every box and triangle (refused or not) by the small-Gram expansions,
    /// else the alternative PV reduction; their own triangles gated at
    /// `aux_threshold`.
    pub(crate) fn enable_gram_expansion_everywhere(&mut self, boost: u16, aux_threshold: T) {
        let _oem_license = crate::license::unlock();
        self.gram = Some(Box::new(gram::GramRescue::everywhere(boost, aux_threshold)));
        self.set_alternative_first(self.gram_alternative_first);
        self.gram_everywhere = true;
    }

    /// COLLIER-style a priori method choice in this executor's own pass.
    pub(crate) fn enable_estimated_method_choice(&mut self, boost: u16, aux_threshold: T) {
        let _oem_license = crate::license::unlock();
        self.gram = Some(Box::new(gram::GramRescue::everywhere(boost, aux_threshold)));
        self.set_alternative_first(self.gram_alternative_first);
        self.gram_estimated = true;
    }

    pub(crate) fn set_alternative_first(&mut self, limit: Option<f64>) {
        self.gram_alternative_first = limit;
        if let Some(gram) = self.gram.as_mut() {
            gram.set_alternative_first(limit);
        }
    }

    /// Record, per lane, whether the a priori choice would leave PV for
    /// some box or triangle, while computing every one by PV.
    pub(crate) fn enable_estimate_flags(&mut self) {
        self.estimate_flags = true;
    }

    /// Refused boxes and triangles by the alternative PV reduction alone.
    pub(crate) fn enable_alternative_pv(&mut self) {
        let _oem_license = crate::license::unlock();
        self.gram = Some(Box::new(gram::GramRescue::alternative()));
    }

    /// Coefficient values of the top subset of the current lane's variant,
    /// when it is a PV subset.
    pub(crate) fn top_coefficients(&self) -> Option<Vec<L4<T>>> {
        let id = self.plan.subsets.len().checked_sub(1)?;
        let subset = &self.plan.subsets[id];
        if subset.kind != SubsetKind::Pv || subset.lightlike {
            return None;
        }
        let start = subset.master? as usize;
        let count = self.plan.coefficient_counts[id] as usize;
        Some(self.values[start..start + count].to_vec())
    }

    /// Share per-subset results (partial rescue, expansions) through `store`
    /// (binary64 executors; `None`: compute every one here). A double-double
    /// executor shares its scalar masters, keyed limb for limb, and where the
    /// store allows it ([`SubsetStore::set_dd_subsets`]) its PV sub-integrals,
    /// Gram-free pentagons and moments.
    pub(crate) fn set_shared_subsets(&mut self, store: Option<Arc<SubsetStore>>) {
        self.dd_masters = store.clone().filter(|_| T::FIXED_BITS == Some(106));
        self.shared = store.filter(|_| T::FIXED_BITS == Some(53));
    }

    /// Exact key of a shared per-subset result: what it is (`tag`), the
    /// subset's size, rank and value count, the method's settings, the
    /// subset's propagators bit for bit and the lane's mu^2 (whichever scale
    /// input the plan reads). `None` without a store.
    fn subset_key(&self, tag: u64, members: &[usize], rank: u16, count: usize, config: &[u64]) -> Option<Vec<u64>> {
        if !self.shared.as_ref()?.shares_subsets() {
            return None;
        }
        let mut key = Vec::new();
        let mu2 = self.squared_scale(&self.lane_scale);
        self.fill_subset_key(&mut key, tag, members, rank, count, config, &mu2);
        Some(key)
    }

    /// [`Self::subset_key`] into a reused buffer.
    #[allow(clippy::too_many_arguments)]
    fn fill_subset_key(&self, key: &mut Vec<u64>, tag: u64, members: &[usize], rank: u16, count: usize, config: &[u64], mu: &C<T>) {
        key.clear();
        key.extend([tag, members.len() as u64, u64::from(rank), count as u64, config.len() as u64]);
        key.extend_from_slice(config);
        for &member in members {
            for a in 0..4 {
                push_key_bits(key, &self.shifts[member][a]);
            }
            push_key_bits(key, &self.masses[member]);
        }
        if self.layout.scalar_products.is_some() {
            // Supplied invariants are inputs of their own.
            let n = self.plan.settings.propagators;
            for (a, &i) in members.iter().enumerate() {
                for &j in &members[a + 1..] {
                    push_key_bits(key, &self.distances[i * n + j]);
                }
            }
        }
        push_key_bits(key, mu);
    }

    /// The stored result for `key`, if any. A stored refusal of `stage`
    /// ("partial rescue", "small-Gram expansion") names its subset by a
    /// placeholder (see [`Self::shared_put`]): it is returned naming this
    /// lane's `members`, as this lane would have named them.
    fn shared_get(&self, key: Option<&Vec<u64>>, stage: &str, members: &[usize]) -> Option<SharedValue> {
        let value = self.shared.as_ref()?.get(key?)?;
        Some(value.map_err(|message| match message.strip_prefix(&format!("{stage} of {STORED_MEMBERS}: ")) {
            Some(rest) => format!("{stage} of {members:?}: {rest}"),
            None => message,
        }))
    }

    /// Coefficient rank at which an injected `size`-propagator subset needed
    /// at `rank` is computed (the amplitude's floor, see `super::shared`).
    fn injection_rank(&self, size: usize, rank: u16) -> u16 {
        self.shared.as_ref().map_or(rank, |store| store.rank_for(size, rank))
    }

    /// Store a computed result. Keys hold no propagator index (another
    /// integral may meet the same subset under other indices), so a refusal
    /// of `stage` that names this lane's `members` is stored naming a
    /// placeholder instead: a stored entry stays a pure function of its key,
    /// statuses included.
    fn shared_put(&self, key: Option<Vec<u64>>, outcome: &Result<Vec<[f64; 8]>, String>, stage: &str, members: &[usize]) {
        if let (Some(store), Some(key)) = (self.shared.as_ref(), key) {
            let outcome = outcome.clone().map_err(|message| match message.strip_prefix(&format!("{stage} of {members:?}: ")) {
                Some(rest) => format!("{stage} of {STORED_MEMBERS}: {rest}"),
                None => message,
            });
            store.put(key, outcome);
        }
    }

    /// Binary64 values of a computed subset, for the store.
    fn shared_values<U: NativeFloat>(values: &[L4<U>]) -> Vec<[f64; 8]> {
        values
            .iter()
            .map(|slots| std::array::from_fn(|k| if k % 2 == 0 { slots[k / 2].re.to_f64() } else { slots[k / 2].im.to_f64() }))
            .collect()
    }

    /// Write the leading `count` shared binary64 values (exact in this
    /// executor's binary64 domain).
    fn shared_write(&mut self, start: usize, count: usize, values: &[[f64; 8]]) -> Result<(), String> {
        if write_shared(&mut self.values[start..], &self.prototype, count, values) {
            Ok(())
        } else {
            Err("shared subset result: coefficient layouts differ".into())
        }
    }

    /// Laurent slots a gather computes: all four, or the UV and finite ones
    /// of an IR-free lane (the others are then zero times the scale).
    const fn gather_slots<const FULL: bool>() -> &'static [usize] {
        if FULL { &[0, 1, 2, 3] } else { &[0, 3] }
    }

    /// Exact key of a gather's Cartesian moments: everything the gather
    /// reads (the computed slots, the scale, rank, momenta and origin, and
    /// the coefficient values of those slots in the order they are summed).
    fn moment_key<const FULL: bool>(&self, gather: &Gather) -> Vec<u64> {
        let subset = &self.plan.subsets[gather.subset];
        let pv = subset.pv.unwrap();
        let rank = usize::from(gather.moment_rank);
        let momenta = subset.members.len() - 1;
        // Words per complex value: `re, im`, or both limbs of each.
        let words = if T::FIXED_BITS == Some(106) { 4 } else { 2 };
        let slots = Self::gather_slots::<FULL>();
        let used = gather.coefficient.iter().filter(|&&index| index != u32::MAX).count();
        let mut key = Vec::with_capacity(6 + 4 * words * (momenta + 1) + words * slots.len() * used);
        key.extend([5, u64::from(FULL), rank as u64, momenta as u64]);
        key.extend(real_key_words(&self.gather_scale));
        let p = pv.p as usize;
        for z in self.geometry[p..p + 4 * momenta].iter().chain(&self.geometry[pv.origin as usize..pv.origin as usize + 4]) {
            push_key_bits(&mut key, z);
        }
        let kappas = gather.kappas.len();
        for lambda in 0..=rank / 2 {
            let top = if momenta == 0 { 0 } else { rank - 2 * lambda };
            for (k, kappa) in gather.kappas.iter().enumerate() {
                if usize::from(kappa.degree) <= top {
                    let value = &self.values[gather.coefficient[lambda * kappas + k] as usize];
                    for &slot in slots {
                        push_key_bits(&mut key, &value[slot]);
                    }
                }
            }
        }
        debug_assert_eq!(key.len(), 6 + 4 * words * (momenta + 1) + words * slots.len() * used);
        key
    }

    /// Whether a lane's gather and output are certainly finite, from the
    /// top subset's coefficients and geometry alone: the lane's plan (base
    /// or variant) has a PV top subset whose gather is its only one, no jets
    /// and no moment recursions, every coefficient is finite and a bound on
    /// every output stays far below the overflow threshold. Then no output
    /// can overflow, and without an infinite operand none is NaN, so the
    /// lane's status after the full gather and output is `Success`.
    ///
    /// Bound (rank `r`, coefficients at most `c`, momenta of l1 norm at most
    /// `m`, origin components at most `o`): a product `prod_i (p_i.z)^k_i /
    /// k_i!` has coefficients of l1 norm at most `m^|k|`; `g_lambda` sums at
    /// most `(r + 1)(r + 2)/2` of them; the metric expansion multiplies by at
    /// most `r!` over at most `(r/2 + 1)^4` terms; the gather scale by `|s|`;
    /// each axis translation by at most `(1 + o)^r`; the output by at most
    /// `(1 + 2|a| + |a^2/2 - b|) (1 + |normalization|) 4^r` (multinomial
    /// weights). The product of these bounds is required below `2^990`.
    fn top_outputs_finite(&self, plan: &DirectPlanData) -> bool {
        let Some(id) = plan.subsets.len().checked_sub(1) else { return false };
        let subset = &plan.subsets[id];
        if subset.kind != SubsetKind::Pv
            || subset.lightlike
            || plan.jet.is_some()
            || !plan.moment_program.is_empty()
            || plan.gathers.len() != 1
            || plan.gathers[0].subset != id
        {
            return false;
        }
        let (Some(start), Some(pv)) = (subset.master, subset.pv) else { return false };
        let count = plan.coefficient_counts[id] as usize;
        let mut largest = 0.0f64;
        for value in &self.values[start as usize..start as usize + count] {
            for z in value {
                if !(z.re.is_finite() && z.im.is_finite()) {
                    return false;
                }
                largest = largest.max(z.re.to_f64().abs()).max(z.im.to_f64().abs());
            }
        }
        let size = |z: &C<T>| z.re.to_f64().abs() + z.im.to_f64().abs();
        let momenta = subset.members.len() - 1;
        let m = (0..momenta)
            .map(|i| (0..4).map(|a| size(&self.geometry[pv.p as usize + 4 * i + a])).sum::<f64>())
            .fold(0.0f64, f64::max);
        let o = (0..4).map(|a| size(&self.geometry[pv.origin as usize + a])).fold(0.0f64, f64::max);
        let constants = &self.native_constants;
        let output = (1.0 + 2.0 * constants.a.to_f64().abs() + constants.a_half_squared_minus_b.to_f64().abs())
            * (1.0 + size(&constants.normalization));
        let r = f64::from(plan.settings.rank);
        let terms = (1..=plan.settings.rank).map(|k| f64::from(k).log2()).sum::<f64>()
            + 4.0 * (r / 2.0 + 1.0).log2()
            + ((r + 1.0) * (r + 2.0) / 2.0).log2();
        let log2 = largest.max(f64::MIN_POSITIVE).log2()
            + terms
            + r * m.max(1.0).log2()
            + self.gather_scale.to_f64().abs().max(1.0).log2()
            + 4.0 * r * (1.0 + o).log2()
            + output.log2()
            + 2.0 * r;
        log2.is_finite() && log2 < 990.0
    }

    /// Evaluate every external subset of this lane in double-double and
    /// inject its rounded coefficients.
    fn inject_external(&mut self) -> Result<(), String> {
        use symbolica::domains::float::DoubleFloat;
        let plan = self.plan.clone();
        let external = self.external.clone();
        let mut partial = self.partial.take().ok_or("no partial rescue")?;
        let outcome = (|| -> Result<(), String> {
            for &id in &external {
                let subset = &plan.subsets[id];
                let size = subset.members.len();
                let rank = self.injection_rank(size, subset.coefficient_rank.max(0) as u16);
                let count = plan.coefficient_counts[id] as usize;
                let start = subset.master.ok_or("partial rescue: no master")? as usize;
                // Its settings: the acceptance threshold and the inputs'
                // precision (its lightlike tolerance).
                let key = self.subset_key(1, &subset.members, rank, 0, &[partial.threshold.to_bits(), u64::from(self.input_bits)]);
                if let Some(shared) = self.shared_get(key.as_ref(), PARTIAL_RESCUE, &subset.members) {
                    self.shared_write(start, count, &shared?)?;
                    continue;
                }
                let outcome = (|| -> Result<Vec<[f64; 8]>, String> {
                let executor = match partial.executors.entry((size, rank)) {
                    std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        let small = DirectPlanData::new(self.subset_settings(size, rank))
                            .map_err(|e| e.to_string())?;
                        let mut executor = DirectExecutor::<DoubleFloat>::new(Arc::new(small), DoubleFloat::from(0.0), DirectMasters::Native)
                            .map_err(|e| e.to_string())?;
                        // It evaluates this lane's inputs, at their precision.
                        executor.set_input_precision(self.input_bits);
                        executor.set_stability_threshold(DoubleFloat::from(partial.threshold));
                        executor.coefficients_only = true;
                        entry.insert(executor)
                    }
                };
                let values = self.subset_row(&subset.members, |z| {
                    Complex::new(DoubleFloat::from(z.re.to_f64()), DoubleFloat::from(z.im.to_f64()))
                });
                // Its scalar masters shared with the amplitude's other
                // double-double evaluations (limb-exact keys).
                executor.set_shared_subsets(self.shared.clone());
                executor.lane_independent = self.lane_independent;
                let result = executor
                    .reduce_batch(&KinematicsBatch { rows: 1, components: 1, values })
                    .map_err(|e| e.to_string())?;
                if result.statuses[0] != LaneStatus::Success {
                    return Err(format!("{PARTIAL_RESCUE} of {:?}: {:?}", subset.members, result.statuses[0]));
                }
                let coefficients = executor.top_coefficients().ok_or("partial rescue: no PV coefficients")?;
                if coefficients.len() < count {
                    return Err("partial rescue: coefficient layouts differ".into());
                }
                Ok(Self::shared_values(&coefficients))
                })();
                self.shared_put(key, &outcome, PARTIAL_RESCUE, &subset.members);
                self.shared_write(start, count, &outcome?)?;
            }
            Ok(())
        })();
        self.partial = Some(partial);
        outcome
    }

    /// `2^-bits` at working precision.
    fn binary_tolerance(&self, bits: u64) -> T {
        self.prototype.one() / &self.prototype.from_usize(2).pow(bits)
    }

    /// `2^-(p - margin)` for working precision `p` bits: a tolerance `margin`
    /// bits above the working precision's unit roundoff, the same at every
    /// precision relative to it (binary64: `2^-(53 - margin)`).
    fn precision_tolerance(&self, margin: i64) -> T {
        tolerance_at(&self.prototype, self.prototype.get_precision(), margin)
    }

    /// The constant-one identity `sum_i c_i D_i = 1` over `members`, if their
    /// external points are affinely dependent: `sum c_i = 0`, `sum c_i q_i = 0`
    /// and `sum c_i (q_i^2 - m_i^2) = 1`. `c` follows the member order. With
    /// `bound_identity`, an identity that holds only beyond the inputs'
    /// rounding is an error. Without it, the relation only locates its
    /// support: the identity used is that support's own.
    fn affine_relation(&self, members: &[usize], bound_identity: bool) -> Result<AffineRelation<T>, String> {
        let k = members.len();
        if k < 2 {
            return Err("a single propagator has no denominator identity".into());
        }
        let n = k - 1;
        let origin = members[0];
        let mut p = vec![self.zero.clone(); 4 * n];
        let mut norms = Vec::with_capacity(n);
        let mut scale = self.prototype.zero();
        for j in 0..n {
            let mut norm = self.prototype.zero();
            for a in 0..4 {
                let value = csub(&self.shifts[members[j + 1]][a], &self.shifts[origin][a]);
                norm += cnorm2(&value);
                p[a * n + j] = value;
            }
            let norm = norm.sqrt();
            if norm > scale {
                scale = norm.clone();
            }
            norms.push(norm);
        }
        let original = p.clone();
        // Complete pivoting, so the numerical rank is explicit.
        let tolerance = scale.clone() * &self.binary_tolerance(40);
        let mut columns: Vec<usize> = (0..n).collect();
        let mut rank = 0;
        for step in 0..n.min(4) {
            let mut best = self.prototype.zero();
            let mut pivot = (step, step);
            for row in step..4 {
                for column in step..n {
                    let candidate = cnorm2(&p[row * n + columns[column]]);
                    if candidate > best {
                        best = candidate;
                        pivot = (row, column);
                    }
                }
            }
            if best.sqrt() <= tolerance {
                break;
            }
            if pivot.0 != step {
                for column in 0..n {
                    p.swap(step * n + column, pivot.0 * n + column);
                }
            }
            columns.swap(step, pivot.1);
            let inverse = cinv(&p[step * n + columns[step]]);
            for row in step + 1..4 {
                let factor = cmul(&p[row * n + columns[step]], &inverse);
                for column in step..n {
                    let update = cmul(&factor, &p[step * n + columns[column]]);
                    p[row * n + columns[column]] = csub(&p[row * n + columns[column]], &update);
                }
            }
            rank += 1;
        }
        if rank == n {
            return Err(format!("external points of {members:?} are affinely independent"));
        }
        let mut v = vec![self.zero.clone(); n];
        v[columns[rank]] = self.one.clone();
        for step in (0..rank).rev() {
            let mut sum = self.zero.clone();
            for column in step + 1..n {
                cfma(&mut sum, &p[step * n + columns[column]], &v[columns[column]]);
            }
            v[columns[step]] = csub(&self.zero, &cmul(&sum, &cinv(&p[step * n + columns[step]])));
        }
        // Residual and normalization from the original coordinates.
        let mut bound = self.prototype.zero();
        for j in 0..n {
            bound += cnorm2(&v[j]).sqrt() * &norms[j];
        }
        let mut sum = self.zero.clone();
        for value in &v {
            sum = cadd(&sum, value);
        }
        // Linear dependence (below) must hold to the inputs' rounding,
        // `self.input_rounding` (8 units of 2^-p for inputs at the working
        // precision p) relative to the size of what each test reads: here,
        // component by component, sum_i |c_i| |q_ia| with the origin's
        // weight c_0 = -sum_j v_j. A component within that rounding of the
        // members' largest one may also be zero, as a lightlike invariant
        // within its inputs' rounding is: shifts are sums of momenta, so a
        // component that cancels to nearly zero carries the momenta's
        // rounding, not its own (an origin of 5e-35 in the z component of
        // binary128 shifts of 1.5-sized momenta, where the other members'
        // shifts are 1e-8). The relation holds if it does with such
        // components as given or with them zero; without them the two
        // residuals are the same.
        let largest = members
            .iter()
            .flat_map(|&member| self.shifts[member].iter())
            .map(cnorm2)
            .fold(self.prototype.zero(), |a, b| if b > a { b } else { a })
            .sqrt();
        let floor = largest.clone() * &self.input_rounding;
        // A component that cancels to a small nonzero value carries that
        // rounding too, not its own: it is the momenta's rounding plus
        // whatever survives. Where the members' components cancel below 2^-33
        // of their largest one (in the weighted size, against
        // sum_i |c_i| largest), the relation is held there to that largest
        // component's rounding, as `points_affinely_dependent`'s pivots are.
        // Two B_c of a 2 -> 2 process: the transverse components of a quark
        // and an antiquark of different bound states cancel to 1e-13 of
        // shifts of 350, and the relation of the four massless lines between
        // them holds to 1e-14 there in binary64 and to 2e-33 in binary128
        // (MadLoop's quadruple-precision momenta keep that 1e-13). A
        // component of its own size (a point moved by 1e-14 off a line along
        // a component of 0.5) keeps its own rounding.
        let mut weights = cnorm2(&sum).sqrt();
        for value in &v {
            weights += &cnorm2(value).sqrt();
        }
        let absolute = weights * &largest;
        let component = |member: usize, a: usize| {
            let value = &self.shifts[member][a];
            if cnorm2(value).sqrt() <= floor { self.zero.clone() } else { value.clone() }
        };
        let mut dependent = true;
        // |sum_j v_j p_j|^2, Euclidean over the components.
        let mut residual_norm = self.prototype.zero();
        // What the working precision resolves of it: the residual's rounding,
        // a unit 2^-p of each component's size.
        let mut resolution_norm = self.prototype.zero();
        let unit = self.precision_tolerance(0);
        for a in 0..4 {
            let mut residual = self.zero.clone();
            let mut rounded = self.zero.clone();
            let origin_component = component(origin, a);
            let mut size = cnorm2(&sum).sqrt() * &cnorm2(&self.shifts[origin][a]).sqrt();
            for j in 0..n {
                cfma(&mut residual, &v[j], &original[a * n + j]);
                cfma(&mut rounded, &v[j], &csub(&component(members[j + 1], a), &origin_component));
                size += cnorm2(&v[j]).sqrt() * &cnorm2(&self.shifts[members[j + 1]][a]).sqrt();
            }
            residual_norm += cnorm2(&residual);
            let residual = cnorm2(&residual).sqrt();
            if residual > bound.clone() * &self.binary_tolerance(33) {
                return Err(format!("no exact affine relation among {members:?}"));
            }
            let resolution = size.clone() * &unit;
            resolution_norm += resolution.clone() * &resolution;
            let cancelled = size.clone() <= absolute.clone() * &self.binary_tolerance(33);
            let tolerance = (if cancelled { absolute.clone() } else { size }) * &self.input_rounding;
            dependent &= residual <= tolerance || cnorm2(&rounded).sqrt() <= tolerance;
        }
        let nprop = self.plan.settings.propagators;
        let mut constant = self.zero.clone();
        let mut constant_bound = self.prototype.zero();
        let mut constant_size = self.prototype.zero();
        for j in 0..n {
            let member = members[j + 1];
            let f = cadd(
                &csub(&self.distances[origin * nprop + member], &self.masses[member]),
                &self.masses[origin],
            );
            constant_bound += (cnorm2(&v[j]) * &cnorm2(&f)).sqrt();
            cfma(&mut constant, &v[j], &f);
            // The size of f_j's inputs: d(0, j)'s and both masses.
            let size = self.invariant_size(origin, member)
                + &cnorm2(&self.masses[member]).sqrt()
                + &cnorm2(&self.masses[origin]).sqrt();
            constant_size += cnorm2(&v[j]).sqrt() * &size;
        }
        let magnitude = cnorm2(&constant).sqrt();
        if magnitude <= constant_bound * &self.binary_tolerance(33) {
            let mut c = Vec::with_capacity(k);
            c.push(csub(&self.zero, &sum));
            c.extend(v);
            // The propagators are linearly dependent (Coulomb exchange) only
            // when the shifts' relation and the constant vanish to the
            // inputs' rounding, and the on-shell bubbles their partial
            // fraction reaches are decided at that rounding too. Otherwise
            // they are nearly dependent: a nonzero relative velocity, whose
            // value is not the v = 0 one, refused as without Coulomb support.
            if dependent && magnitude <= constant_size * &self.input_rounding && self.bubbles_decided(members) {
                return Ok(AffineRelation::Homogeneous(c));
            }
            return Ok(AffineRelation::NearlyHomogeneous(c));
        }
        // The identity is off by 2 (l + q_0).r at the loop momentum l, with
        // r = sum_j v_j p_j / constant (huashengshao/TIRust#73). Relative to
        // the integral, that is about 2 |r| |p|, with |p| the members'
        // largest distance from the origin (an estimate: a rank-1 triangle's
        // tensor was 24 times that off, huashengshao/TIRust#78), and it is the
        // same at every precision. Like the homogeneous relation, the
        // identity must hold to the inputs' rounding: either the shifts are
        // dependent there (`dependent`), or this bound is within it. Points
        // dependent only beyond it fail the relation, for example points
        // 6e-13 of their size off a line with a constant that cancels to 1e-9
        // of its size (the bound is then 2e-2, and binary64 served the
        // triangle 1e-2 off as a success). The lane then goes to a precision
        // whose Gram system resolves the points. Where no precision does
        // (MadLoop's snapped invariants), it is refused.
        let identity_error = exact_f64(&self.prototype, 2.0) * &residual_norm.sqrt() * &scale / &magnitude;
        if bound_identity && !dependent && identity_error > self.input_rounding {
            return Err(format!(
                "the denominator identity of {members:?} holds only to {identity_error:e} (2 |r| |p|), beyond the inputs' rounding"
            ));
        }
        // Shifts dependent to the inputs' rounding (`dependent`) are held to
        // the estimate too (huashengshao/TIRust#78). Their r is of that
        // rounding over the constant, so the estimate is large where the
        // constant is small: a collinear triple rounded to binary64
        // (q2 = q0 + alpha (q1 - q0), alpha not dyadic) whose constant cancels
        // to 3.6e-10 of its size is 2.3e-3 off at rank 3 in binary64, and
        // 1.2e-4 at 256 bits. The working precision may not resolve r:
        // binary64 computes the residual of binary64 points 1/4 ulp off a line
        // as exactly zero. So r counts the residual's own rounding
        // (`resolution_norm`, a unit of 2^-p): in binary64 that is about the
        // identity's amplification of rounding (as for the amplification
        // floor of huashengshao/TIRust#75), while a tier that evaluates
        // binary64 inputs at a higher precision resolves their actual offset
        // (exactly representable collinear points, r = 0, keep the identity
        // there). The estimate does not shrink with the working precision p,
        // so the identity is held as a gate estimate, 2^-p / (2 |r| |p|),
        // against the stability threshold, and in binary64 and double-double
        // also against the triangle floor (2 |r| |p| at most
        // 2^-TRIANGLE_KEPT_BITS), whatever the threshold. A lane refused here
        // goes to a precision whose Gram system resolves the points as given.
        if bound_identity && dependent {
            let identity_bound =
                exact_f64(&self.prototype, 2.0) * &(residual_norm.sqrt() + &resolution_norm.sqrt()) * &scale / &magnitude;
            if let Some(floor) = &self.triangle_floor
                && identity_bound.clone() * floor > unit
            {
                return Err(format!(
                    "the denominator identity of {members:?} holds only to {identity_bound:e} (2 |r| |p|, with the residual's rounding), beyond the fixed-precision floor {:e}",
                    unit / floor
                ));
            }
            // An identity that holds to the inputs' rounding moves the result
            // no more than that rounding of the inputs does, so it is held to
            // the threshold only above it, as shifts that are not dependent
            // are (`identity_error`). A threshold that demands more than the
            // inputs carry (MadLoop's quadruple-precision gate, 2^-120 of the
            // result from binary128 inputs) would otherwise refuse every
            // relation that is not exact in binary128: the B_c momenta
            // (m_c / M) P of two bound states of unequal constituents hold
            // theirs to 2^-113.
            if identity_bound > self.input_rounding.clone() * &self.prototype.from_usize(16)
                && identity_bound.clone() * &self.stability_threshold > unit
            {
                return Err(format!(
                    "the denominator identity of {members:?} holds only to {identity_bound:e} (2 |r| |p|, with the residual's rounding): estimate {:e}, below the threshold {:e}",
                    unit / &identity_bound,
                    self.stability_threshold
                ));
            }
        }
        let inverse = cinv(&constant);
        let mut weights = Vec::with_capacity(k);
        weights.push(csub(&self.zero, &cmul(&sum, &inverse)));
        for value in &v {
            weights.push(cmul(value, &inverse));
        }
        Ok(AffineRelation::Constant(weights))
    }

    /// A scalar triangle or box at rank 0 has no Gram system, so nothing else
    /// stops its master from being evaluated at affinely dependent external
    /// points, where oneloopmaster's C0 and D0 are wrong: C0 with a vanishing
    /// Källén function and Cayley determinant (issue #36, 1e15 in binary64),
    /// and near it (1e-2 at a relative Cayley determinant of 1e-7); D0 even
    /// at 256 bits. Such a subset of a higher rank takes its denominator
    /// identity or partial fraction where its Gram system is singular at the
    /// working precision, and its partial fraction where the system is
    /// singular only at the inputs' rounding and its propagators are linearly
    /// dependent there (the v = 0 value of a Coulomb triple), else its
    /// reduction. This one fails as singular in the same two cases, its
    /// points dependent at 2^-(p - 13) of their spread (the lightlike margin)
    /// with p the working precision or the inputs' (at most it), and keeps
    /// its master otherwise: nearly dependent points that the working
    /// precision resolves (a Coulomb triple 1e-12 off its line at 256 bits)
    /// are evaluated as on main.
    ///
    /// The C0 master sees only the invariants, which can be degenerate while
    /// the points are not (issue #60): invariants that round onto the
    /// degenerate point, supplied ones (taken as given), or MadLoop's
    /// snapped ones. A triangle whose invariants put binary64 or
    /// double-double C0 where it is unreliable ([`Self::unreliable_fixed_c0`])
    /// fails as singular too, so that the facade evaluates it at a higher
    /// precision (MPFR reduces a vanishing Källén function exactly).
    fn ungated_scalar(&self, mask: SubsetMask, members: &[usize]) -> Result<(), GeometryFailure> {
        let margin = exact_f64(&self.prototype, 1024.0);
        let inputs = self.input_rounding.clone() * &margin;
        if self.points_affinely_dependent(members, &inputs) {
            let working = self.rounding.clone() * &margin;
            if working >= inputs
                || self.points_affinely_dependent(members, &working)
                || matches!(self.relation_support(mask), Ok((_, true)))
            {
                return Err(GeometryFailure::Singular(
                    mask,
                    format!("scalar integral {members:?} with affinely dependent external points"),
                ));
            }
        }
        if self.unreliable_fixed_c0(members) {
            return Err(GeometryFailure::Singular(
                mask,
                format!("scalar triangle {members:?} whose invariants have a vanishing Källén function"),
            ));
        }
        Ok(())
    }

    /// Whether binary64 or double-double C0 is unreliable at the invariants
    /// and masses of the triangle `members`, as its master receives them
    /// (issue #60). oneloopmaster's fixed-precision sector code takes the
    /// square root of the Källén function `lambda` of the invariants and loses
    /// its accuracy as `lambda` vanishes, the faster the smaller the modified
    /// Cayley determinant `det Y` (`Y_ij = (m_i + m_j - s_ij) / 2`):
    /// - `|lambda|` within 16 roundings of `(|s_01| + |s_12| + |s_02|)^2`
    ///   (unresolved): binary64 up to 1e-6 off at a generic `det Y`, 1e15 at
    ///   `det Y = 0` (issue #36's point);
    /// - `|lambda|` within `8 sqrt(u)` of that and `|det Y|` within 1024 times
    ///   `|lambda|`'s share of the product of `Y`'s row norms (binary64 up to
    ///   1e-4 off at a relative `lambda` of 1e-12 and `det Y` of 1e-13, and
    ///   falling about as their ratio grows: 1e-8 at 10 to 100, 3e-10 at 1e3).
    ///
    /// Not where an invariant is zero (a lightlike leg: its sectors are
    /// accurate), nor at a massless line between two legs on shell to 8
    /// roundings (soft: `det Y = 0` at every `lambda`, the near-forward and
    /// near-threshold Coulomb triangles, accurate), nor at MPFR, whose C0
    /// reduces `lambda = 0` exactly and has the bits elsewhere.
    fn unreliable_fixed_c0(&self, members: &[usize]) -> bool {
        if T::FIXED_BITS.is_none() || members.len() != 3 {
            return false;
        }
        let n = self.masses.len();
        let zero = self.prototype.zero();
        let leg = |i: usize, j: usize| &self.distances[members[i] * n + members[j]];
        let legs = [leg(0, 1), leg(1, 2), leg(0, 2)];
        if legs.iter().any(|s| !s.im.is_zero() || s.re.is_zero()) {
            return false;
        }
        let abs = |x: T| if x < zero { zero.clone() - &x } else { x };
        let (a, b, c) = (legs[0].re.clone(), legs[1].re.clone(), legs[2].re.clone());
        let difference = a.clone() - &b - &c;
        let lambda = abs(difference.clone() * &difference - exact_f64(&self.prototype, 4.0) * &b * &c);
        let size = abs(a) + &abs(b) + &abs(c);
        let scale = size.clone() * &size;
        // u = rounding / 8.
        let u = self.rounding.clone() / &exact_f64(&self.prototype, 8.0);
        let near = exact_f64(&self.prototype, 8.0) * &u.clone().sqrt() * &scale;
        if lambda > near {
            return false;
        }
        let mass = |k: usize| &self.masses[members[k]];
        let on_shell = |s: &C<T>, m: &C<T>| cnorm2(&csub(s, m)) <= self.rounding.clone() * &self.rounding * &cnorm2(m);
        for k in 0..3 {
            let (i, j) = ((k + 1) % 3, (k + 2) % 3);
            if cnorm2(mass(k)).is_zero() && on_shell(leg(k, i), mass(i)) && on_shell(leg(k, j), mass(j)) {
                return false;
            }
        }
        if lambda <= exact_f64(&self.prototype, 16.0) * &u * &scale {
            return true;
        }
        let half = exact_f64(&self.prototype, 0.5);
        let y = |i: usize, j: usize| -> C<T> {
            if i == j {
                mass(i).clone()
            } else {
                cscale(&csub(&cadd(mass(i), mass(j)), leg(i.min(j), i.max(j))), &half)
            }
        };
        let y: [[C<T>; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| y(i, j)));
        let minor = |r: usize, s: usize, t: usize, w: usize| csub(&cmul(&y[r][t], &y[s][w]), &cmul(&y[r][w], &y[s][t]));
        let determinant = cadd(
            &csub(&cmul(&y[0][0], &minor(1, 2, 1, 2)), &cmul(&y[0][1], &minor(1, 2, 0, 2))),
            &cmul(&y[0][2], &minor(1, 2, 0, 1)),
        );
        let mut rows = self.prototype.one();
        for row in &y {
            rows = rows * &(cnorm2(&row[0]) + &cnorm2(&row[1]) + &cnorm2(&row[2]));
        }
        // |det Y| <= 1024 (lambda / scale) prod |row|, squared.
        let bound = exact_f64(&self.prototype, 1024.0) * &lambda / &scale;
        cnorm2(&determinant) <= bound.clone() * &bound * &rows
    }

    /// Whether the three or four external points of `members` are affinely
    /// dependent at `tolerance`: [`Self::affine_relation`]'s rank test
    /// (complete pivoting of the shift differences, a pivot at most
    /// `tolerance` times the largest difference) without the relation or an
    /// allocation, run on every lane of an ungated scalar top.
    fn points_affinely_dependent(&self, members: &[usize], tolerance: &T) -> bool {
        let n = members.len() - 1;
        debug_assert!((2..=3).contains(&n));
        let origin = members[0];
        let mut p: [[C<T>; 3]; 4] = std::array::from_fn(|a| {
            std::array::from_fn(|j| {
                if j < n { csub(&self.shifts[members[j + 1]][a], &self.shifts[origin][a]) } else { self.zero.clone() }
            })
        });
        // Squared, as the pivots.
        let mut scale = self.prototype.zero();
        for j in 0..n {
            let mut norm = self.prototype.zero();
            for row in &p {
                norm += cnorm2(&row[j]);
            }
            if norm > scale {
                scale = norm;
            }
        }
        let tolerance = scale * &(tolerance.clone() * tolerance);
        let mut columns = [0usize, 1, 2];
        for step in 0..n {
            let mut best = self.prototype.zero();
            let mut pivot = (step, step);
            for (row, values) in p.iter().enumerate().skip(step) {
                for column in step..n {
                    let candidate = cnorm2(&values[columns[column]]);
                    if candidate > best {
                        best = candidate;
                        pivot = (row, column);
                    }
                }
            }
            if best <= tolerance {
                return true;
            }
            p.swap(step, pivot.0);
            columns.swap(step, pivot.1);
            let inverse = cinv(&p[step][columns[step]]);
            for row in step + 1..4 {
                let factor = cmul(&p[row][columns[step]], &inverse);
                for column in step..n {
                    let update = cmul(&factor, &p[step][columns[column]]);
                    p[row][columns[column]] = csub(&p[row][columns[column]], &update);
                }
            }
        }
        false
    }

    /// Whether a box or triangle that a small-Gram method would take (the
    /// expansions or the alternative PV, of `enable_gram_expansion`,
    /// `enable_estimated_method_choice` and the others) has external points
    /// affinely dependent at [`Self::affine_relation`]'s rank test (2^-40 of
    /// the largest shift difference). Without such a method, the Gram gate
    /// sends this subset to the lane loop's relation search, which takes a
    /// relation variant where the denominator identity holds and refuses the
    /// lane where it does not (huashengshao/TIRust#76, huashengshao/TIRust#78).
    /// The small-Gram methods do not see that geometry. On
    /// huashengshao/TIRust#79's triangle (two nearly coincident shifts next to
    /// lightlike legs, identity refused) the a priori method choice served
    /// rank 1 0.64 off and ranks 2 to 4 off by up to 9e13, as `Success`. Such
    /// a subset takes the gate and the relation search instead. The
    /// expansions' auxiliary executors (`gram_top`) are unchanged.
    fn relation_points(&self, members: &[usize]) -> bool {
        self.gram_top.is_none() && self.points_affinely_dependent(members, &self.binary_tolerance(40))
    }

    /// The Gram gate of a box or triangle whose a priori estimate would have
    /// sent it to a small-Gram method, kept on PV by [`Self::relation_points`]:
    /// `threshold`, or the default threshold of the working precision where
    /// that is stricter (1e-12 in binary64, `2^-(p - 53)` times that at `p`
    /// bits). A workspace with the method choice usually runs a looser gate
    /// (pyAmpliCol's and the facade's 1e-15): there, PV passed nearly
    /// coincident shifts next to a lightlike leg at rank 1 and served them up
    /// to 0.77 off, which binary64 refuses at its default threshold and the
    /// expansion had served within 1.7e-13 (review of huashengshao/TIRust#84).
    /// Refused at this gate, the subset takes the relation search, as at the
    /// default threshold: a relation variant where the identity holds, a
    /// refused lane where it does not.
    fn relation_gate(&self, threshold: &T) -> T {
        let mut default = self.prototype.from_rational(&symbolica::domains::rational::Rational::from((
            symbolica::domains::integer::Integer::from(1),
            symbolica::domains::integer::Integer::from(1_000_000_000_000i64),
        )));
        let bits = u64::from(self.prototype.get_precision());
        if bits > 53 {
            default *= &self.binary_tolerance(bits - 53);
        }
        if default > *threshold { default } else { threshold.clone() }
    }

    /// Minimal support of the affine relation of a singular subset.
    #[inline(never)]
    fn relation_support(&self, mask: SubsetMask) -> Result<(SubsetMask, bool), String> {
        let member_list: Vec<usize> = members(mask);
        let weights = match self.affine_relation(&member_list, false)? {
            AffineRelation::Constant(weights)
            | AffineRelation::Homogeneous(weights)
            | AffineRelation::NearlyHomogeneous(weights) => weights,
        };
        let largest = weights
            .iter()
            .map(cnorm2)
            .fold(self.prototype.zero(), |a, b| if b > a { b } else { a });
        let cut = largest * &self.binary_tolerance(80);
        let mut support: SubsetMask = 0;
        for (weight, &member) in weights.iter().zip(&member_list) {
            if cnorm2(weight) > cut {
                support |= 1 << member;
            }
        }
        let support_members: Vec<usize> = members(support);
        let homogeneous = match self.affine_relation(&support_members, true)? {
            AffineRelation::Constant(_) => false,
            AffineRelation::Homogeneous(_) => true,
            AffineRelation::NearlyHomogeneous(_) => {
                return Err(format!(
                    "propagators {support_members:?} are linearly dependent only beyond the inputs' rounding"
                ))
            }
        };
        Ok((support, homogeneous))
    }

    /// The supplied invariants' largest distance from those of the shifts,
    /// `|s_ij - (q_i - q_j)^2| / invariant_size(i, j)` over the pairs, where
    /// it exceeds the working precision's rounding (`self.rounding`, the
    /// tolerance within which the engine's own invariants of these shifts are
    /// zero); `None` otherwise. Supplied invariants within the inputs' rounding
    /// of the shifts give `None`. Invariants of momenta rounded to binary64,
    /// with exact on-shell entries, give their binary64 mismatch at a higher
    /// precision.
    fn supplied_mismatch(&self) -> Option<T> {
        let n = self.plan.settings.propagators;
        let mut worst = self.prototype.zero();
        for i in 0..n {
            for j in i + 1..n {
                let size = self.invariant_size(i, j);
                if size.is_zero() {
                    continue;
                }
                let mut value = self.zero.clone();
                for a in 0..4 {
                    let delta = csub(&self.shifts[i][a], &self.shifts[j][a]);
                    let square = cmul(&delta, &delta);
                    value = if a == 0 { cadd(&value, &square) } else { csub(&value, &square) };
                }
                let distance = cnorm2(&csub(&self.distances[i * n + j], &value)).sqrt() / &size;
                if distance > worst {
                    worst = distance;
                }
            }
        }
        (worst > self.rounding).then_some(worst)
    }

    /// Conditioning of the PV Gram system of `members` (its first `size >= 2`
    /// momenta) formed from the shifts instead of the supplied invariants,
    /// on the scale of `scale`: the measure the Gram gate applies, for lanes
    /// whose invariants are mismatched (`input_mismatch`). Where the shifts
    /// are (nearly) affinely dependent and the invariants are not, the
    /// invariants' Gram system is regular only through the mismatch, and its
    /// inverse applied to the shifts is wrong at O(1).
    fn shift_gram_condition(&self, members: &[usize], size: usize, scale: &T) -> T {
        let origin = members[0];
        let p: Vec<[C<T>; 4]> = (0..size)
            .map(|i| std::array::from_fn(|a| csub(&self.shifts[members[i + 1]][a], &self.shifts[origin][a])))
            .collect();
        let mut matrix = Vec::with_capacity(size * size);
        let mut rhs = Vec::with_capacity(size * size);
        for i in 0..size {
            for j in 0..size {
                let mut dot = self.zero.clone();
                for a in 0..4 {
                    let product = cmul(&p[i][a], &p[j][a]);
                    dot = if a == 0 { cadd(&dot, &product) } else { csub(&dot, &product) };
                }
                matrix.push(cadd(&dot, &dot));
                rhs.push(if i == j { self.one.clone() } else { self.zero.clone() });
            }
        }
        match solve_in_place(&mut matrix, &mut rhs, size, size) {
            Some(quality) => gram_condition(&quality, size, scale, &self.prototype),
            None => self.prototype.zero(),
        }
    }

    /// The size of the inputs of the invariant `d(i, j)`, as in the distances'
    /// rounding test: `sum_a |delta_a|^2 + 2 |delta_a| (|q_ia| + |q_ja|)`
    /// with `delta = q_i - q_j`. Their working-precision rounding moves
    /// `d(i, j)` by about `self.rounding` times this.
    fn invariant_size(&self, i: usize, j: usize) -> T {
        let two = self.prototype.from_usize(2);
        let mut size = self.prototype.zero();
        for a in 0..4 {
            let delta = cnorm2(&csub(&self.shifts[i][a], &self.shifts[j][a])).sqrt();
            let spread = cnorm2(&self.shifts[i][a]).sqrt() + cnorm2(&self.shifts[j][a]).sqrt();
            size += delta.clone() * &delta + delta * &spread * &two;
        }
        size
    }

    /// Whether every bubble {g, h} of a massless member g and a massive
    /// member h of `members` is either on shell to the inputs' rounding
    /// (`singular_ibp_base`'s test: |d(g, h) - m_h^2| within
    /// `self.input_rounding` of m_h^2 plus the size of d(g, h)'s inputs) or off
    /// shell by more than 2^-33 of that. The partial fraction of linearly
    /// dependent propagators doubles g and reaches these bubbles; one only
    /// nearly on shell would get neither the closed form nor a
    /// well-conditioned reduction. (The constant's test alone, against its
    /// larger input size, can pass while such a bubble's fails.)
    fn bubbles_decided(&self, members: &[usize]) -> bool {
        let n = self.plan.settings.propagators;
        let massless = |m: usize| self.masses[m].re.is_zero() && self.masses[m].im.is_zero();
        for &g in members.iter().filter(|&&m| massless(m)) {
            for &h in members.iter().filter(|&&m| !massless(m)) {
                let mass = &self.masses[h];
                let gap = cnorm2(&csub(&self.distances[g * n + h], mass)).sqrt();
                let scale = cnorm2(mass).sqrt() + &self.invariant_size(g, h);
                if gap > scale.clone() * &self.input_rounding && gap <= scale * &self.binary_tolerance(33) {
                    return false;
                }
            }
        }
        true
    }

    /// The member of a linearly dependent set whose power the partial
    /// fraction raises: a massless one (the Coulomb gluon), whose doubled
    /// propagator the master jets and their closed form handle. A set
    /// without one raises its first member: four heavy lines of equal mass
    /// with D_0 + D_1 = D_2 + D_3 (g g > onium onium: offsets 0, p_1 and
    /// (p_1 -+ p_2) / 2 of a closed quark loop, or a heavy line through it),
    /// whose integral is regular and whose pinches are not degenerate. The
    /// doubled line's jets are then the mass derivatives of those pinches.
    fn raised_member(&self, support: SubsetMask) -> Option<usize> {
        let massless = |member: usize| self.masses[member].re.is_zero() && self.masses[member].im.is_zero();
        // A dotted member is raised itself, massless or not (P-wave's doubled
        // Coulomb gluon, or a doubled heavy line): it is a jet variable
        // already.
        let powers = &self.base_plan.settings.powers;
        if let Some(d) = members(support).into_iter().find(|&d| powers[d] > 1) {
            return Some(d);
        }
        members(support).into_iter().find(|&member| massless(member)).or_else(|| members(support).into_iter().next())
    }

    /// The lane's linearly dependent sets with `support` added. When their
    /// own raised members differ, a member every set holds is raised
    /// instead, so that they share one jet variable: the dotted line if
    /// they share it, else the heavy line two Coulomb triples share (e+ e-
    /// > J/psi eta_c). Sets that share no member keep their own raised
    /// members, each a jet variable (two P-wave states).
    fn homogeneous_with(&self, support: SubsetMask, raised: usize) -> Vec<(SubsetMask, usize)> {
        let mut profile = self.homogeneous_profile.clone();
        profile.push((support, raised));
        if profile.iter().all(|&(_, r)| r == raised) {
            return profile;
        }
        let shared = profile.iter().fold(SubsetMask::MAX, |mask, &(h, _)| mask & h);
        let powers = &self.base_plan.settings.powers;
        let dotted = members(shared).into_iter().find(|&d| powers[d] > 1);
        match dotted.or_else(|| members(shared).into_iter().next()) {
            Some(common) => {
                for entry in &mut profile {
                    entry.1 = common;
                }
            }
            // Each set raises its own member again: a member made common to
            // the earlier sets may be massive, and is not shared by this one.
            None => {
                for entry in &mut profile {
                    if let Some(own) = self.raised_member(entry.0) {
                        entry.1 = own;
                    }
                }
            }
        }
        profile
    }

    /// Partial fraction of a linearly dependent subset (`PostOp::TaylorShift`):
    /// Taylor order `a + b` of the destination accumulates `g_a` times order
    /// `b + 1` of the source (the pinch with the doubled massless member), so
    /// the jet's last order is zero; the plan refuses partial fractions that
    /// would read it.
    fn taylor_shift<const FULL: bool>(&mut self, plan: &DirectPlanData, instruction: &Instruction, k_len: usize) {
        let mut acc = vec![lzero(&self.zero); k_len];
        for term in &plan.terms[instruction.terms.0 as usize..instruction.terms.1 as usize] {
            debug_assert_ne!(term.geometry, NO_GEOMETRY, "partial-fraction weights are geometry");
            let constant = &self.constants[term.constant as usize];
            let (g, src) = (term.geometry as usize, term.src as usize);
            for a in 0..k_len - 1 {
                let ga = if a == 0 { &self.geometry[g] } else { &self.geometry_jet[a - 1][g] };
                if ga.re.is_zero() && ga.im.is_zero() {
                    continue;
                }
                let factor = cscale(ga, constant);
                for b in 0..k_len - 1 - a {
                    lfma_slots::<T, FULL>(&mut acc[a + b], &factor, &self.values_jet[b][src]);
                }
            }
        }
        let dst = instruction.dst as usize;
        let mut acc = acc.into_iter();
        self.values[dst] = acc.next().unwrap();
        for (order, value) in acc.enumerate() {
            self.values_jet[order][dst] = value;
        }
    }

    /// [`Self::taylor_shift`] on a jet of several variables: order `c` of the
    /// destination accumulates the weights times order `c + e_v` of the
    /// pinches, `v` the raised member's variable, and, for each dotted member
    /// `i` other than the raised one (`own`), its weight times the
    /// destination's own order `c - e_i + e_v`, which `by_others` puts first.
    /// The orders whose `c + e_v` leaves the jet are zero, as the univariate
    /// jet's last order. The weights have no Taylor orders: the relation
    /// holds at the lane's masses for every power.
    fn taylor_shift_jet<const FULL: bool>(
        &mut self,
        plan: &DirectPlanData,
        instruction: &Instruction,
        variable: usize,
        own: (u32, u32),
    ) {
        let jet = plan.jet.as_ref().expect("a partial fraction has a Taylor jet");
        let raise = &jet.raise[variable];
        let dst = instruction.dst as usize;
        let terms = &plan.terms[instruction.terms.0 as usize..instruction.terms.1 as usize];
        let own = &plan.taylor_own[own.0 as usize..own.1 as usize];
        for &order in &jet.by_others[variable] {
            let c = order as usize;
            let mut acc = lzero(&self.zero);
            if raise[c] != Jet::NONE {
                let source = raise[c] as usize;
                for term in terms {
                    debug_assert_ne!(term.geometry, NO_GEOMETRY, "partial-fraction weights are geometry");
                    let factor = cscale(&self.geometry[term.geometry as usize], &self.constants[term.constant as usize]);
                    lfma_slots::<T, FULL>(&mut acc, &factor, &self.values_jet[source - 1][term.src as usize]);
                }
                for &(weight, member) in own {
                    let lower = jet.lower[usize::from(member)][c];
                    if lower == Jet::NONE || raise[lower as usize] == Jet::NONE {
                        continue;
                    }
                    let shifted = raise[lower as usize] as usize;
                    let value = if shifted == 0 { self.values[dst].clone() } else { self.values_jet[shifted - 1][dst].clone() };
                    let factor = self.geometry[weight as usize].clone();
                    lfma_slots::<T, FULL>(&mut acc, &factor, &value);
                }
            }
            if c == 0 {
                self.values[dst] = acc;
            } else {
                self.values_jet[c - 1][dst] = acc;
            }
        }
    }

    /// Switch the lane to the plan variant of `relation_profile`.
    fn select_variant(&mut self) -> Result<(), ReductionError> {
        let key = (
            self.relation_profile.clone(),
            self.lightlike_profile.clone(),
            self.homogeneous_profile.clone(),
            self.flat_profile.clone(),
        );
        if self.relation_profile.is_empty()
            && self.lightlike_profile.is_empty()
            && self.homogeneous_profile.is_empty()
            && self.flat_profile.is_empty()
        {
            self.plan = self.base_plan.clone();
            self.constants = self.base_constants.clone();
        } else if let Some((plan, constants)) = self.variants.get(&key) {
            self.plan = plan.clone();
            self.constants = constants.clone();
        } else {
            let plan = self.base_plan.flat_variant(
                &self.relation_profile,
                &self.lightlike_profile,
                &self.homogeneous_profile,
                &self.flat_profile,
            )?;
            let constants: Arc<Vec<T>> = Arc::new(
                plan.constants
                    .iter()
                    .map(|value| self.prototype.from_rational(value))
                    .collect(),
            );
            self.variants.insert(key, (plan.clone(), constants.clone()));
            self.plan = plan;
            self.constants = constants;
        }
        let plan = &self.plan;
        if self.values.len() < plan.value_count {
            self.values.resize(plan.value_count, lzero(&self.zero));
        }
        if self.geometry.len() < plan.geometry_count {
            self.geometry.resize(plan.geometry_count, self.zero.clone());
        }
        let (value_count, geometry_count) = (plan.value_count, plan.geometry_count);
        // A Coulomb-exchange variant carries jets its base plan has not.
        let orders = plan.jet.as_ref().map_or(0, |jet| jet.len - 1);
        while self.values_jet.len() < orders {
            self.values_jet.push(vec![lzero(&self.zero); value_count]);
        }
        while self.geometry_jet.len() < orders {
            self.geometry_jet.push(vec![self.zero.clone(); geometry_count.max(1)]);
        }
        for values in &mut self.values_jet {
            if values.len() < value_count {
                values.resize(value_count, lzero(&self.zero));
            }
        }
        for geometry in &mut self.geometry_jet {
            if geometry.len() < geometry_count {
                geometry.resize(geometry_count, self.zero.clone());
            }
        }
        Ok(())
    }

    /// Compute every subset's numeric geometry for the current variant.
    fn geometry(&mut self, plan: &DirectPlanData) -> Result<(), GeometryFailure> {
        self.failed_condition = None;
        self.external.clear();
        self.gram_external.clear();
        self.gram_top_active = false;
        self.estimate_tripped = false;
        self.heavy_refused = false;
        let n = plan.settings.propagators;
        let threshold = self.stability_threshold.clone();
        self.relation_estimates.clear();
        self.track_relation_estimates = !plan.relations.is_empty();
        let mut amplifications = Vec::with_capacity(plan.relations.len());
        for relation in &plan.relations {
            let weights = match self.affine_relation(&relation.members, true).map_err(GeometryFailure::Relation)? {
                AffineRelation::Constant(weights) => weights,
                AffineRelation::Homogeneous(_) | AffineRelation::NearlyHomogeneous(_) => {
                    return Err(GeometryFailure::Relation(format!(
                        "propagators {:?} are linearly dependent on this lane",
                        relation.members
                    )))
                }
            };
            let amplification = self.identity_amplification(&relation.members, &weights);
            // Binary64 and double-double: an identity that alone costs more
            // than p - TRIANGLE_KEPT_BITS bits, whatever the threshold (as the
            // triangle floor; huashengshao/TIRust#75).
            if let Some(floor) = &self.triangle_floor
                && amplification.clone() * floor > self.prototype.one()
            {
                self.failed_condition = Some((self.prototype.one() / &amplification).to_f64());
                return Err(GeometryFailure::Unstable(format!(
                    "the denominator identity of {:?} amplifies rounding by {amplification:e}, beyond the fixed-precision floor {floor:e}",
                    relation.members
                )));
            }
            amplifications.push(amplification);
            for (j, weight) in weights.into_iter().enumerate() {
                self.geometry[relation.weights as usize + j] = weight;
            }
        }
        for relation in &plan.homogeneous {
            let c = match self.affine_relation(&relation.members, true).map_err(GeometryFailure::Relation)? {
                AffineRelation::Homogeneous(c) => c,
                AffineRelation::Constant(_) => {
                    return Err(GeometryFailure::Relation(format!(
                        "propagators {:?} are not linearly dependent on this lane",
                        relation.members
                    )))
                }
                AffineRelation::NearlyHomogeneous(_) => {
                    return Err(GeometryFailure::Relation(format!(
                        "propagators {:?} are linearly dependent only beyond the working precision's rounding",
                        relation.members
                    )))
                }
            };
            let local = relation.members.iter().position(|&m| m == relation.raised).unwrap();
            // A variant reused from another lane (a rotated copy, another
            // labelling) may raise a member that is massive here; then the
            // lane picks its own variant. A massive member is the lane's own
            // choice when it is a dotted line, shared by every linearly
            // dependent set, or of a set without a massless member
            // (`raised_member`, `homogeneous_with`).
            let dotted = self.base_plan.settings.powers[relation.raised] > 1;
            let shared = plan.homogeneous.len() >= 2
                && plan.homogeneous.iter().all(|other| other.members.contains(&relation.raised));
            let massless = |m: usize| self.masses[m].re.is_zero() && self.masses[m].im.is_zero();
            let all_massive = !relation.members.iter().any(|&m| massless(m));
            if !massless(relation.raised) && !dotted && !shared && !all_massive {
                return Err(GeometryFailure::Relation(format!(
                    "propagator {} of the relation of {:?} is not massless on this lane",
                    relation.raised, relation.members
                )));
            }
            if cnorm2(&c[local]).is_zero() {
                return Err(GeometryFailure::Relation(format!(
                    "propagator {} has no weight in the relation of {:?}",
                    relation.raised, relation.members
                )));
            }
            let inverse = cinv(&c[local]);
            for (j, value) in c.iter().enumerate() {
                self.geometry[relation.weights as usize + j] = csub(&self.zero, &cmul(value, &inverse));
            }
        }
        let top_mask = plan.subsets.last().map(|subset| subset.mask);
        let partial = self.partial.is_some() && plan.jet.is_none() && plan.lambda_shift == 0;
        let gram = self.gram.is_some() && plan.jet.is_none() && plan.lambda_shift == 0;
        let flags = self.estimate_flags && plan.jet.is_none() && plan.lambda_shift == 0;
        for (subset_id, subset) in plan.subsets.iter().enumerate() {
            let members = &subset.members;
            let origin = members[0];
            let d = |i: usize, j: usize| &self.distances[i * n + j];
            match subset.kind {
                SubsetKind::Pv => {
                    let geometry = subset.pv.unwrap();
                    let momenta = geometry.n;
                    self.geometry[geometry.m0 as usize] = self.masses[origin].clone();
                    for i in 0..momenta {
                        let member = members[i + 1];
                        self.geometry[geometry.f as usize + i] = cadd(
                            &csub(d(origin, member), &self.masses[member]),
                            &self.masses[origin],
                        );
                        for a in 0..4 {
                            self.geometry[geometry.p as usize + 4 * i + a] =
                                csub(&self.shifts[member][a], &self.shifts[origin][a]);
                        }
                    }
                    for a in 0..4 {
                        self.geometry[geometry.origin as usize + a] = self.shifts[origin][a].clone();
                    }
                    if momenta >= 2 && subset.coefficient_rank < 1 && Some(subset.mask) == top_mask {
                        // A rank-0 triangle or box (issue #36). Conditioning
                        // zero, as an exactly singular Gram system: the facade
                        // sends a refused lane to higher precision, where the
                        // points may be resolved, not to the symbolic engine
                        // (whose relation search takes a Coulomb triple 1e-12
                        // off its line for the v = 0 one).
                        if let Err(failure) = self.ungated_scalar(subset.mask, members) {
                            self.failed_condition = Some(0.0);
                            return Err(failure);
                        }
                    }
                    if momenta == 1 && (subset.lightlike || subset.coefficient_rank >= 1) {
                        // Lightlike or coincident bubble: |p^2| negligible
                        // against its masses (or exactly scaleless).
                        let p2 = d(origin, members[1]);
                        let scale = [p2, &self.masses[origin], &self.masses[members[1]]]
                            .iter()
                            .map(|z| cnorm2(z).sqrt())
                            .fold(self.prototype.zero(), |a, b| if b > a { b } else { a });
                        // Precision-relative (`lightlike_tolerance`): 2^-40 in
                        // binary64 (13 bits above its roundoff) and for binary64
                        // inputs in double-double, 2^-93 for double-double
                        // inputs, 2^-(p-13) at p MPFR bits whatever the inputs.
                        let lightlike = cnorm2(p2).sqrt() <= scale * &self.lightlike_tolerance;
                        if subset.lightlike {
                            if !lightlike {
                                return Err(GeometryFailure::Relation(format!(
                                    "bubble {members:?} is not lightlike on this lane"
                                )));
                            }
                            continue;
                        }
                        if lightlike {
                            return Err(GeometryFailure::Lightlike(subset.mask));
                        }
                    }
                    if subset.coefficient_rank >= 1 && momenta > 0 {
                        let size = momenta;
                        let aux_top = self.gram_top.is_some() && Some(subset.mask) == top_mask;
                        let choose = gram && (self.gram_everywhere || self.gram_estimated);
                        let flag = flags && !self.estimate_tripped;
                        // Points of an affine relation that the a priori choice
                        // would have taken off PV (`relation_gate`).
                        let mut held = false;
                        if (choose || flag) && !aux_top && (2..=3).contains(&size) {
                            // COLLIER's per-box choice: off Passarino-Veltman
                            // where its estimate is worse (w > 2) and the
                            // adjugates do not vanish.
                            let zero = self.zero.clone();
                            let z: [[C<T>; 3]; 3] = std::array::from_fn(|i| {
                                std::array::from_fn(|j| {
                                    if i >= size || j >= size {
                                        return zero.clone();
                                    }
                                    let (mi, mj) = (members[i + 1], members[j + 1]);
                                    csub(&cadd(d(origin, mi), d(origin, mj)), d(mi, mj))
                                })
                            });
                            let f: [C<T>; 3] = std::array::from_fn(|i| {
                                if i < size { self.geometry[geometry.f as usize + i].clone() } else { zero.clone() }
                            });
                            let rank = subset.coefficient_rank.max(1);
                            let switch = |w: f64| if self.gram_everywhere {
                                w > 2.0
                            } else {
                                2f64.powi(-52) * w.powi(rank) > 2f64.powi(-36)
                            };
                            if gram::gram_indicator(&z, &f, size).is_some_and(switch) {
                                if !choose {
                                    self.estimate_tripped = true;
                                } else if !self.relation_points(members) {
                                    self.gram_external.push(subset_id);
                                    continue;
                                } else {
                                    // Points of an affine relation keep PV,
                                    // held to the default gate, as below.
                                    held = true;
                                }
                            }
                        }
                        if self.gram_top.is_some() && (2..=3).contains(&size) && Some(subset.mask) == top_mask {
                            // Auxiliary expansion executor: no Gram system.
                            self.gram_top_active = true;
                            continue;
                        }
                        // Kinematic scale of the recursion: Gram, f and m0^2.
                        let mut scale = cnorm2(&self.masses[origin]).sqrt();
                        // The largest |f_i|, for the heavy-line estimate
                        // (binary64 and double-double only).
                        let track_heavy = self.heavy_floor.is_some();
                        let mut heavy = self.prototype.zero();
                        for i in 0..size {
                            let value = cnorm2(&self.geometry[geometry.f as usize + i]).sqrt();
                            if track_heavy && value > heavy {
                                heavy = value.clone();
                            }
                            if value > scale {
                                scale = value;
                            }
                        }
                        for i in 0..size {
                            for j in 0..size {
                                let (mi, mj) = (members[i + 1], members[j + 1]);
                                self.matrix[i * size + j] =
                                    csub(&cadd(d(origin, mi), d(origin, mj)), d(mi, mj));
                                self.rhs[i * size + j] =
                                    if i == j { self.one.clone() } else { self.zero.clone() };
                            }
                        }
                        // Its largest entry, for the triangle estimate.
                        let mut gram_scale = self.prototype.zero();
                        for value in &self.matrix[..size * size] {
                            let value = cnorm2(value).sqrt();
                            if value > gram_scale {
                                gram_scale = value.clone();
                            }
                            if value > scale {
                                scale = value;
                            }
                        }
                        // The inputs' rounding moves the system's relative
                        // determinant by at most sum_i ||delta row_i|| / ||row_i||
                        // to first order, each entry's rounding that of its
                        // three invariants (as `cayley_inverse`'s floor).
                        let gram_floor = {
                            let mut floor = self.prototype.zero();
                            for i in 0..size {
                                let (mut row, mut delta) = (self.prototype.zero(), self.prototype.zero());
                                for j in 0..size {
                                    let (mi, mj) = (members[i + 1], members[j + 1]);
                                    row += &cnorm2(&self.matrix[i * size + j]);
                                    let mut entry = self.prototype.zero();
                                    for (a, b) in [(origin, mi), (origin, mj), (mi, mj)] {
                                        entry += &(cnorm2(d(a, b)).sqrt() + &self.invariant_size(a, b));
                                    }
                                    delta += &(entry.clone() * &entry);
                                }
                                if !row.is_zero() {
                                    floor += &(delta.sqrt() / &row.sqrt());
                                }
                            }
                            floor * &self.input_rounding
                        };
                        let quality = solve_in_place(
                            &mut self.matrix[..size * size],
                            &mut self.rhs[..size * size],
                            size,
                            size,
                        )
                        .ok_or_else(|| {
                            GeometryFailure::Singular(
                                subset.mask,
                                format!("singular Gram matrix for {members:?}"),
                            )
                        });
                        if quality.is_err() {
                            // Exactly singular pivot: conditioning zero.
                            self.failed_condition = Some(0.0);
                        }
                        let quality = quality?;
                        let power = subset.coefficient_rank as u64;
                        let mut condition = gram_condition(&quality, size, &scale, &self.prototype);
                        if size >= 2 && self.input_mismatch.is_some() {
                            // Mismatched supplied invariants (issue #40): the
                            // moments combine the coefficients with several
                            // shift momenta, so the system must be regular in
                            // the shifts too. A bubble's moments are p^mu
                            // times functions of the supplied p^2 alone, with
                            // nothing to cancel, whatever the shifts' own p^2
                            // (tests/lightlike_rule.rs supplies a
                            // near-lightlike p^2 for lightlike shifts).
                            // Consistent inputs never reach this.
                            let shifted = self.shift_gram_condition(members, size, &scale);
                            if shifted < condition {
                                condition = shifted;
                            }
                        }
                        let mut estimate = condition.clone().pow(power);
                        let mut short = false;
                        let threshold = if held { self.relation_gate(&threshold) } else { threshold.clone() };
                        // Whether the Gram gate's own measure refuses the system.
                        let gram_refuses = estimate < threshold;
                        // The triangle's Gram system alone, held against the fixed-precision floor.
                        let mut own_estimate = None;
                        if size == 2 && n == 3 && self.base_plan.settings.powers.iter().all(|&p| p == 1) {
                            // A triangle integral with unit powers
                            // (huashengshao/TIRust#62): the Hadamard ratio and
                            // |det Z|^(1/2) / scale miss the error growth where
                            // the Källén function vanishes. A triangle pinched
                            // from a larger integral keeps the gate it had:
                            // there this estimate of the triangle alone
                            // overstates the lane's error (measured with
                            // D^(1/2) at every rank: on MadLoop's traces 27,365
                            // of the 70,114 box to hexagon lanes it sent to the
                            // tiers had binary64 values within 1e-14, at 2.6
                            // times the Zggg cost). So does a
                            // dotted triangle, whose coefficient rank counts
                            // its raised powers (the two-P-wave lanes of
                            // tests/onia.rs keep 8.6e-10 in binary64).
                            let (triangle, own) = triangle_estimates(&quality, &scale, &gram_scale, power);
                            if triangle < estimate {
                                estimate = triangle;
                            }
                            short = self.triangle_floor.as_ref().is_some_and(|floor| own < *floor);
                            own_estimate = Some(own);
                        }
                        // Heavy lines against small invariants: the
                        // heavy-line estimate where it costs more than the
                        // fixed-precision floor allows. Not in the
                        // expansions' auxiliary executors, whose extra ranks
                        // enter only suppressed terms (their caller decides,
                        // as for their threshold). `(amplification,
                        // 1 / estimate)` of a subset the floor refuses; a NaN
                        // estimate (an overflow) refuses.
                        let heavy_refusal = match &self.heavy_floor {
                            Some(floor) if heavy > gram_scale.clone() + &gram_scale && self.gram_top.is_none() => {
                                let amplification = heavy_amplification(&self.rhs[..size * size], size, &heavy, &gram_scale);
                                let amplified = heavy_estimate(&amplification, size, power);
                                (!(amplified.clone() * floor <= self.prototype.one()))
                                    .then(|| (amplification, self.prototype.one() / &amplified))
                            }
                            _ => None,
                        };
                        let gram_or_floor = estimate < threshold || short;
                        if gram_or_floor || heavy_refusal.is_some() {
                            // The estimate reported for the lane (it picks
                            // the first precision tier): the Gram gate's, or
                            // the inverse heavy-line estimate where that is
                            // smaller. A tier admits a lane whose estimate
                            // reaches its limit; double-double's heavy-line
                            // floor lies beyond MadGraph's double-double
                            // limit, so a double-double pass never refuses
                            // this subset on its heavy-line estimate (it can
                            // refuse a subset this pass did not reach, or on
                            // its Gram threshold).
                            let reported = match &heavy_refusal {
                                Some((_, inverse)) if *inverse < estimate => inverse.to_f64(),
                                _ => estimate.to_f64(),
                            };
                            // Refused on the heavy-line floor alone: the Gram
                            // system is of ordinary size, which the small-Gram
                            // expansions do not target (their auxiliary
                            // executors keep no floor). With partial rescue (the
                            // default facade) a pinched triangle or box is
                            // computed in double-double below; otherwise the
                            // lane is Unstable (it goes to the precision tiers,
                            // or is refused), but for points affinely dependent
                            // to the inputs' rounding, which are Singular as
                            // before.
                            if gram && gram_or_floor && (2..=3).contains(&size) && !self.relation_points(members) {
                                // Small-Gram expansion (box or triangle), injected in the lane loop
                                // (with the a priori choice too: its retry covers refused lanes).
                                // Points of an affine relation are refused
                                // below, as without the expansion: the lane
                                // loop takes the relation, or refuses the lane
                                // (`relation_points`).
                                self.failed_condition =
                                    Some(self.failed_condition.map_or(reported, |f: f64| f.min(reported)));
                                self.gram_external.push(subset_id);
                                continue;
                            }
                            if partial && (2..=3).contains(&size) && Some(subset.mask) != top_mask {
                                // Computed in double-double and injected.
                                self.failed_condition =
                                    Some(self.failed_condition.map_or(reported, |f: f64| f.min(reported)));
                                self.external.push(subset_id);
                                continue;
                            }
                            self.failed_condition = Some(reported);
                            // The estimate that failed and what it failed against
                            // (the threshold, the fixed-precision floor or both).
                            let mut reason = if estimate < threshold {
                                format!("estimate {estimate:e} below the threshold {threshold:e}")
                            } else {
                                format!("estimate {estimate:e}, threshold {threshold:e}")
                            };
                            if let (true, Some(own), Some(floor)) = (short, &own_estimate, &self.triangle_floor) {
                                reason += &format!("; Gram system {own:e} below the fixed-precision floor {floor:e}");
                            }
                            if let (Some((amplification, inverse)), Some(floor)) = (&heavy_refusal, &self.heavy_floor) {
                                reason += &format!(
                                    "; heavy lines against small invariants: amplification {amplification:e} per rank, estimate {inverse:e} below the fixed-precision floor {floor:e}"
                                );
                            }
                            let message = format!(
                                "ill-conditioned Gram matrix for {members:?}: {reason} (conditioning {condition:e} at rank {power})"
                            );
                            // Points affinely dependent to the inputs' rounding
                            // make the Gram system singular there, so the gate
                            // refuses them at any threshold above that rounding's
                            // estimate, the default one included. At threshold 0
                            // no estimate is below it, so their dependence is
                            // tested here, on the shifts, which resolve it to that
                            // rounding. The invariants' Gram determinant resolves
                            // it only to its square root, which would also take
                            // points 1e-13 off a line (huashengshao/TIRust#73)
                            // as dependent (huashengshao/TIRust#74).
                            // A bubble, refused here only by the heavy-line
                            // floor, has no relation to take: Unstable.
                            if !gram_refuses && (size < 2 || !self.points_affinely_dependent(members, &self.input_rounding)) {
                                // Refused by the triangle estimate, its floor or
                                // the heavy-line floor alone, where the Gram
                                // gate passes: the PV recursion loses its
                                // accuracy, but the propagators are not
                                // dependent. Such a lane
                                // must not reach the relation variants: their
                                // rank test (2^-40 at every
                                // precision) takes shifts that coincide to about
                                // 1e-12 as dependent, and the denominator
                                // identity sum_i c_i D_i = 1 built on them
                                // (weights of 1e8 for equal masses) served the
                                // lane O(1) off as a success
                                // (huashengshao/TIRust#68). Unstable sends it
                                // to a higher precision instead.
                                self.heavy_refused = !gram_or_floor;
                                return Err(GeometryFailure::Unstable(message));
                            }
                            return Err(GeometryFailure::Singular(subset.mask, message));
                        }
                        if self.track_relation_estimates {
                            self.relation_estimates.push((subset.mask, estimate.clone()));
                        }
                        // Singular to the inputs' rounding, which the working
                        // precision's threshold admits: binary64 inputs at 512
                        // bits. If its propagators are linearly dependent at
                        // that rounding (a Coulomb triple at v = 0), the lane
                        // loop takes their partial fraction, as lower
                        // precisions do, instead of the reduction resolving the
                        // inputs' rounding (the off-threshold integral, 1/v
                        // enhanced). Otherwise the system is reduced as before
                        // (a Coulomb vertex 46 ulps above threshold is
                        // evaluated exactly). Binary64 inputs at binary64,
                        // under the default threshold, are refused first.
                        if size >= 2
                            && quality.relative_determinant <= gram_floor
                            && matches!(self.relation_support(subset.mask), Ok((_, true)))
                        {
                            return Err(GeometryFailure::Singular(subset.mask, format!(
                                "Gram matrix for {members:?} singular to the inputs' rounding: relative determinant {:e}",
                                quality.relative_determinant
                            )));
                        }
                        for j in 0..size {
                            let mut zs = self.zero.clone();
                            let mut zf = self.zero.clone();
                            for i in 0..size {
                                let value = self.rhs[j * size + i].clone();
                                zs = cadd(&zs, &value);
                                cfma(&mut zf, &value, &self.geometry[geometry.f as usize + i]);
                                self.geometry[geometry.zinv as usize + j * size + i] = value;
                            }
                            self.geometry[geometry.zs as usize + j] = zs;
                            self.geometry[geometry.zf as usize + j] = zf;
                        }
                    }
                }
                SubsetKind::Pentagon => self.geometry_pentagon(subset, n)?,
                SubsetKind::Relation(_) | SubsetKind::Homogeneous(_) => {}
                SubsetKind::Hexagon => self.geometry_hexagon(subset, n)?,
            }
        }
        if !amplifications.is_empty() {
            self.amplified_estimates(plan, &amplifications, &threshold)?;
        }
        Ok(())
    }

    /// How much the identity `sum_i c_i D_i = 1` of `members` (weights `c` in
    /// member order) amplifies the errors of the integrals it pinches:
    /// `sum_j |c_j| |f_j|`, with `f_j = s_0j - m_j^2 + m_0^2` for each member
    /// but the origin. That is the constant's bound over the constant itself
    /// (at least 1): about `1 / eps` for a constant that cancels to `eps` of
    /// its size, as next to a Coulomb triple `zeta` off threshold
    /// (huashengshao/TIRust#75).
    fn identity_amplification(&self, members: &[usize], weights: &[C<T>]) -> T {
        let n = self.plan.settings.propagators;
        let origin = members[0];
        let mut amplification = self.prototype.zero();
        for (j, &member) in members.iter().enumerate().skip(1) {
            let f = cadd(&csub(&self.distances[origin * n + member], &self.masses[member]), &self.masses[origin]);
            amplification += (cnorm2(&weights[j]) * &cnorm2(&f)).sqrt();
        }
        amplification
    }

    /// A subset below a relation subset reaches the result through that
    /// subset's denominator identity, its error multiplied by the identity's
    /// amplification ([`Self::identity_amplification`]). Each gate estimate
    /// recorded this lane, divided by the product of the amplifications of the
    /// distinct relations above its subset, must still reach the threshold
    /// (huashengshao/TIRust#75). Without that, binary64 served unit-power
    /// heptagons with two onia `zeta` off threshold `Success`, about `1e-8 /
    /// zeta` off at zeta from 1 to 1e-2 and up to 1e-2 below; double-double
    /// served them exactly.
    fn amplified_estimates(
        &mut self,
        plan: &DirectPlanData,
        amplifications: &[T],
        threshold: &T,
    ) -> Result<(), GeometryFailure> {
        let mut seen = vec![false; amplifications.len()];
        let mut worst: Option<(SubsetMask, T, T)> = None;
        for (mask, estimate) in &self.relation_estimates {
            seen.iter_mut().for_each(|s| *s = false);
            let mut amplification = self.prototype.one();
            let mut under = false;
            for above in &plan.subsets {
                if let SubsetKind::Relation(relation) = above.kind
                    && above.mask != *mask
                    && *mask & !above.mask == 0
                    && !seen[relation]
                {
                    seen[relation] = true;
                    under = true;
                    amplification = amplification * &amplifications[relation];
                }
            }
            if !under {
                continue;
            }
            let kept = estimate.clone() / &amplification;
            if worst.as_ref().is_none_or(|(_, least, _)| kept < *least) {
                worst = Some((*mask, kept, amplification));
            }
        }
        if let Some((mask, kept, amplification)) = worst
            && kept < *threshold
        {
            self.failed_condition = Some(kept.to_f64());
            return Err(GeometryFailure::Unstable(format!(
                "subset {mask:#b} below a denominator identity: estimate {kept:e} with the identities' amplification {amplification:e}, below the threshold {threshold:e}"
            )));
        }
        Ok(())
    }

    /// Scalar pentagon geometry of `subset` (the Cayley system, and the
    /// modified Cayley and Gram systems of its coefficients): out of line,
    /// as only five or more points reach it.
    #[inline(never)]
    fn geometry_pentagon(&mut self, subset: &Subset, n: usize) -> Result<(), GeometryFailure> {
        let threshold = self.stability_threshold.clone();
        let pentagon_calibration = self.binary_tolerance(7);
        let members = &subset.members;
        let origin = members[0];
        let d = |i: usize, j: usize| &self.distances[i * n + j];
        let geometry = subset.pentagon.unwrap();
        // b = R^-1 1 for the scalar pentagon.
        for i in 0..5 {
            for j in 0..5 {
                let (mi, mj) = (members[i], members[j]);
                self.matrix[i * 5 + j] = csub(
                    &csub(d(mi, mj), &self.masses[mi]),
                    &self.masses[mj],
                );
            }
            self.rhs[i] = self.one.clone();
        }
        // A singular Cayley matrix may come from linearly dependent
        // propagators (Coulomb exchange: both Gram and Cayley determinants
        // vanish), so it is `Singular`: the lane loop then looks for an exact
        // relation (a scalar pentagon has no box Gram check that would find
        // it first), and without one the lane stays unstable.
        let quality = solve_in_place(&mut self.matrix[..25], &mut self.rhs[..5], 5, 1)
            .ok_or_else(|| GeometryFailure::Singular(subset.mask, format!("singular Cayley matrix for {members:?}")));
        if quality.is_err() {
            // Exactly singular pivot: conditioning zero.
            self.failed_condition = Some(0.0);
        }
        let quality = quality?;
        if quality.relative_determinant < threshold {
            self.failed_condition = Some(quality.relative_determinant.to_f64());
            return Err(GeometryFailure::Singular(subset.mask, format!(
                "ill-conditioned Cayley matrix for {members:?}: relative determinant {:e}",
                quality.relative_determinant
            )));
        }
        if self.track_relation_estimates {
            self.relation_estimates.push((subset.mask, quality.relative_determinant.clone()));
        }
        for i in 0..5 {
            self.geometry[geometry.b as usize + i] = self.rhs[i].clone();
        }
        // The (D - 4) terms live at the doubled line's jet order only.
        if geometry.epsilon != NO_GEOMETRY {
            for i in 0..9 {
                self.geometry[geometry.epsilon as usize + i] = self.zero.clone();
            }
        }
        // A dotted massless line of this pentagon. The reduction
        // J5 = sum_i b_i J4^(i) + (4 - D) B J5^(D+2), B = sum_i b_i, drops its
        // last term, and the Gram-free coefficients drop (D - 4) times their
        // metric ones. In 6 - 2 eps dimensions a doubled massless line can
        // keep an IR pole: in a collinear pair, between two on-shell legs, or
        // next to an on-shell leg whose line is doubled too (power counting
        // below; without one these terms are of order eps). The dropped part
        // of the mass derivative is then of order B, not eps (a generic
        // collinear pentagon is 2.4e-4 off, a soft one 3.7e-2; two doubled
        // lines of g g > 3P2[8] 3P1[8] g up to 2e-3). With one doubled line
        // the plan keeps these terms (`PentagonGeometry::epsilon`). For other
        // jets (a tripled line, two jet variables) only a B that vanishes to
        // the inputs' rounding (a degenerate Gram determinant: the flat
        // pentagons of two onia in a 2 -> 2 process) lets it go; a massive
        // dotted line has no such pole.
        // (Quarkonium's pentagons at v = 0 take their exact denominator
        // identity instead.) With Y b = 1, the inputs' rounding moves
        // B = 1^T b by -b^T dY b to first order: at most the rounding times
        // sum_ij |b_i| |b_j| y_ij, y_ij the size of Y_ij's inputs
        // (`cayley_inverse`'s: the invariant's, its cancellation's and both
        // masses'). Held to sum_i |b_i| times the rounding instead, such
        // pentagons were refused once the Cayley system amplified it (g g >
        // chi_c0 chi_c0 9.7 degrees from the beam: up to 40 times for binary64
        // inputs, 2.1 for binary128 ones; B is at most 0.026 of this bound).
        let covered = geometry.epsilon != NO_GEOMETRY || geometry.terms;
        let exposed = (!covered && self.plan.jet.is_some()).then(|| self.pentagon_ir_exposed(members)).flatten();
        if let Some(dotted) = exposed {
            let b: Vec<C<T>> = self.rhs[..5].to_vec();
            if !self.pentagon_b_vanishes(members, &b) {
                return Err(GeometryFailure::Unstable(format!(
                    "massless line {dotted} of pentagon {members:?} is IR exposed at its jet's powers, \
                     and the pentagon has no Gram-free part to keep its (D - 4) terms"
                )));
            }
        }
        if geometry.dd_rank >= 1 {
            // Gram-free coefficients: momenta and origin for the
            // gather, X^-1 of X = [[2 m0^2, f^T], [f, Z]] and the
            // second adjugates Xtt_(kn)(0i) / det X.
            let pv = subset.pv.unwrap();
            for i in 0..4 {
                let member = members[i + 1];
                let f = cadd(&csub(d(origin, member), &self.masses[member]), &self.masses[origin]);
                self.matrix[i + 1] = f.clone();
                self.matrix[(i + 1) * 5] = f;
                for j in 0..4 {
                    let (mi, mj) = (members[i + 1], members[j + 1]);
                    self.matrix[(i + 1) * 5 + j + 1] =
                        csub(&cadd(d(origin, mi), d(origin, mj)), d(mi, mj));
                }
                for a in 0..4 {
                    self.geometry[pv.p as usize + 4 * i + a] =
                        csub(&self.shifts[member][a], &self.shifts[origin][a]);
                }
            }
            for a in 0..4 {
                self.geometry[pv.origin as usize + a] = self.shifts[origin][a].clone();
            }
            self.matrix[0] = cadd(&self.masses[origin], &self.masses[origin]);
            for i in 0..5 {
                for j in 0..5 {
                    self.rhs[i * 5 + j] = if i == j { self.one.clone() } else { self.zero.clone() };
                }
            }
            let quality = solve_in_place(&mut self.matrix[..25], &mut self.rhs[..25], 5, 5)
                .ok_or_else(|| GeometryFailure::Unstable(format!("singular modified Cayley matrix for {members:?}")));
            if quality.is_err() {
                self.failed_condition = Some(0.0);
            }
            let quality = quality?;
            if quality.relative_determinant < threshold {
                self.failed_condition = Some(quality.relative_determinant.to_f64());
                return Err(GeometryFailure::Unstable(format!(
                    "ill-conditioned modified Cayley matrix for {members:?}: relative determinant {:e}",
                    quality.relative_determinant
                )));
            }
            if self.track_relation_estimates {
                self.relation_estimates.push((subset.mask, quality.relative_determinant.clone()));
            }
            let xinv: Vec<C<T>> = self.rhs[..25].to_vec();
            for (i, value) in xinv.iter().enumerate() {
                self.geometry[geometry.xinv as usize + i] = value.clone();
            }
            let sums = geometry.sums as usize;
            let mut column = self.zero.clone();
            for m in 1..=4 {
                column = cadd(&column, &xinv[5 * m]);
            }
            self.geometry[sums] = column;
            for k in 1..=4 {
                let mut row = self.zero.clone();
                for m in 0..5 {
                    row = cadd(&row, &xinv[5 * k + m]);
                }
                self.geometry[sums + k] = row;
            }
            for k in 1..=4 {
                for i in 1..=4 {
                    let mut total = self.zero.clone();
                    for m in 1..=4 {
                        let value = csub(
                            &cmul(&xinv[m], &xinv[5 * i + k]),
                            &cmul(&xinv[5 * i + m], &xinv[k]),
                        );
                        if m != k {
                            total = cadd(&total, &value);
                        }
                        self.geometry[geometry.adjadj as usize + 16 * (k - 1) + 4 * (m - 1) + (i - 1)] = value;
                    }
                    self.geometry[sums + 5 + 4 * (k - 1) + (i - 1)] = total;
                }
            }
        }
        if subset.moment_rank > geometry.dd_rank.max(0) {
            let mut f = [self.zero.clone(), self.zero.clone(), self.zero.clone(), self.zero.clone()];
            for i in 0..4 {
                let member = members[i + 1];
                f[i] = cadd(&csub(d(origin, member), &self.masses[member]), &self.masses[origin]);
                for j in 0..4 {
                    let (mi, mj) = (members[i + 1], members[j + 1]);
                    self.matrix[i * 4 + j] =
                        csub(&cadd(d(origin, mi), d(origin, mj)), d(mi, mj));
                    self.rhs[i * 4 + j] =
                        if i == j { self.one.clone() } else { self.zero.clone() };
                }
            }
            // Row-sum norm of Z before the solve destroys it.
            let mut norm = self.prototype.zero();
            for i in 0..4 {
                let mut row = self.prototype.zero();
                for j in 0..4 {
                    row += cnorm2(&self.matrix[i * 4 + j]).sqrt();
                }
                if row > norm {
                    norm = row;
                }
            }
            let quality = solve_in_place(&mut self.matrix[..16], &mut self.rhs[..16], 4, 4)
                .ok_or_else(|| GeometryFailure::Singular(subset.mask, format!("singular pentagon Gram matrix for {members:?}")));
            if quality.is_err() {
                // Exactly singular pivot: conditioning zero.
                self.failed_condition = Some(0.0);
            }
            let _ = quality?;
            // The moment recursion applies Z^-1 once per rank, so
            // rounding grows like kappa^r with kappa the condition
            // number ||Z|| ||Z^-1|| (row sums; rhs now holds Z^-1).
            // On physical 2->3 points the binary64 error was within
            // ~50 kappa^r u (u = 2^-53); the Hadamard-relative
            // determinant missed this (accepted lanes with E/A
            // up to 3e-4), though kappa alone also overestimates
            // (an opening N6 row with kappa 60 is good to 2e-11).
            // This gate only removes hopeless lanes: 2^-7/kappa^r
            // against the threshold accepts kappa^r <= 8.6e9 in
            // binary64 (1e-12) and kappa^r <= 2^(bits-47) at a
            // rescue tier. The binary64 hybrid checks the
            // remaining N>=5 lanes a posteriori (loop rotation).
            let mut inverse_norm = self.prototype.zero();
            for i in 0..4 {
                let mut row = self.prototype.zero();
                for j in 0..4 {
                    row += cnorm2(&self.rhs[i * 4 + j]).sqrt();
                }
                if row > inverse_norm {
                    inverse_norm = row;
                }
            }
            let kappa = norm * &inverse_norm;
            let condition = if kappa.is_zero() || !kappa.is_finite() {
                self.prototype.zero()
            } else {
                pentagon_calibration.clone()
                    / &kappa.clone().pow((subset.moment_rank - geometry.dd_rank.max(0)) as u64)
            };
            if condition < threshold {
                self.failed_condition = Some(condition.to_f64());
                return Err(GeometryFailure::Singular(subset.mask, format!(
                    "ill-conditioned pentagon Gram matrix for {members:?}: condition number {:e}",
                    kappa
                )));
            }
            if self.track_relation_estimates {
                self.relation_estimates.push((subset.mask, condition.clone()));
            }
            if let Some(mismatch) = &self.input_mismatch {
                // Mismatched supplied invariants (issue #40): Z^-1 is applied
                // to the shifts, so the recursion amplifies their mismatch
                // like rounding, by kappa^p for its p ranks above the
                // Gram-free ones (measured on g g > H g g
                // pentagons tilted out of a plane: the error grows like
                // kappa at rank 6 and kappa^1.5 at rank 7, the same in every
                // precision). At an exactly planar point the shifts span
                // three dimensions, Z is singular but for the mismatch, and
                // the moments are wrong at O(1). Admitted: what the gate
                // admits for rounding (rounding 2^-7 / threshold) or 2^-33,
                // whichever is larger; a gate set for far finer rounding
                // than the inputs' would otherwise refuse every such lane.
                // Refused as singular, so an exactly planar lane takes its
                // affine relation (partial fractions into boxes).
                let power = (subset.moment_rank - geometry.dd_rank.max(0)) as u64;
                let amplified = mismatch.clone() * &kappa.clone().pow(power);
                let floor = self.binary_tolerance(33);
                let refused = if threshold.is_zero() {
                    false
                } else {
                    let admitted = self.rounding.clone() * &pentagon_calibration / &threshold;
                    let bound = if admitted > floor { admitted } else { floor };
                    !(amplified <= bound)
                };
                if refused {
                    self.failed_condition = Some((condition.clone() * &self.rounding / mismatch).to_f64());
                    return Err(GeometryFailure::Singular(subset.mask, format!(
                        "pentagon Gram matrix for {members:?} decided only by the supplied invariants' \
                         mismatch {:e} with the shifts: condition number {:e}",
                        mismatch, kappa
                    )));
                }
            }
            for mu in 0..4 {
                let mut a = csub(&self.zero, &self.shifts[origin][mu]);
                let mut s = self.zero.clone();
                for j in 0..4 {
                    let mut w = self.zero.clone();
                    for i in 0..4 {
                        let p = csub(&self.shifts[members[i + 1]][mu], &self.shifts[origin][mu]);
                        cfma(&mut w, &p, &self.rhs[i * 4 + j]);
                    }
                    let wf = cmul(&w, &f[j]);
                    a = csub(&a, &wf);
                    s = cadd(&s, &w);
                    self.geometry[geometry.w as usize + 4 * mu + j] = w;
                }
                self.geometry[geometry.a as usize + mu] = a;
                self.geometry[geometry.s as usize + mu] = s;
            }
        }
        Ok(())
    }

    /// Six-point coordinate system of `subset` (six or more points): out of
    /// line, as only six or more points reach it.
    #[inline(never)]
    fn geometry_hexagon(&mut self, subset: &Subset, n: usize) -> Result<(), GeometryFailure> {
        let threshold = self.stability_threshold.clone();
        let members = &subset.members;
        let d = |i: usize, j: usize| &self.distances[i * n + j];
        // Thin identity sum_i w_i D_i = 1 (column 0) or q^mu
        // (column mu+1) over six members: the 5x5 system of their
        // four momentum components and f row. A seven-point lane
        // drops the member whose remaining six give the best
        // conditioned system (its weight is zero); an N-point lane
        // drops the N - 6 members whose remaining six do.
        let weights = subset.hexagon.unwrap() as usize;
        let size = members.len();
        let half = self.prototype.one() / &self.prototype.from_usize(2);
        // Dropped members as bit sets over the member positions, every set of
        // size - 6 positions in increasing order (Gosper's next combination).
        let mut drops: Vec<u128> = Vec::new();
        let dropped_count = size.saturating_sub(6) as u32;
        let mut drop: u128 = (1u128 << dropped_count) - 1;
        while drop < (1u128 << size) {
            drops.push(drop);
            if drop == 0 {
                break;
            }
            let low = drop & drop.wrapping_neg();
            let ripple = drop + low;
            drop = (((ripple ^ drop) >> 2) / low) | ripple;
        }
        let mut best: Option<(T, Vec<C<T>>, u128, T)> = None;
        for drop in drops {
            let chosen: Vec<usize> = (0..size).filter(|&k| drop & (1 << k) == 0).collect();
            let origin = members[chosen[0]];
            for column in 0..5 {
                let member = members[chosen[column + 1]];
                for mu in 0..4 {
                    self.matrix[mu * 5 + column] =
                        csub(&self.shifts[member][mu], &self.shifts[origin][mu]);
                }
                self.matrix[4 * 5 + column] =
                    cadd(&csub(d(origin, member), &self.masses[member]), &self.masses[origin]);
            }
            for row in 0..5 {
                for column in 0..5 {
                    self.rhs[row * 5 + column] = if column == 0 {
                        if row == 4 { self.one.clone() } else { self.zero.clone() }
                    } else if row == 4 {
                        csub(&self.zero, &self.shifts[origin][column - 1])
                    } else if row == column - 1 {
                        let sign = if row == 0 { half.clone() } else { -half.clone() };
                        C::new(sign, self.prototype.zero())
                    } else {
                        self.zero.clone()
                    };
                }
            }
            // The inputs' rounding moves the relative determinant by at most
            // sum_i ||delta row_i|| / ||row_i|| to first order (as the Gram
            // floor): a momentum row's entries by that of both shifts'
            // components, the f row's by that of d(origin, j) and both
            // masses.
            let mut floor = self.prototype.zero();
            for row in 0..5 {
                let (mut norm, mut delta) = (self.prototype.zero(), self.prototype.zero());
                for column in 0..5 {
                    let member = members[chosen[column + 1]];
                    norm += &cnorm2(&self.matrix[row * 5 + column]);
                    let size = if row < 4 {
                        cnorm2(&self.shifts[member][row]).sqrt() + &cnorm2(&self.shifts[origin][row]).sqrt()
                    } else {
                        self.invariant_size(origin, member)
                            + &cnorm2(&self.masses[member]).sqrt()
                            + &cnorm2(&self.masses[origin]).sqrt()
                    };
                    delta += &(size.clone() * &size);
                }
                if !norm.is_zero() {
                    floor += delta.sqrt() / &norm.sqrt();
                }
            }
            let floor = floor * &self.input_rounding;
            let Some(quality) = solve_in_place(&mut self.matrix[..25], &mut self.rhs[..25], 5, 5) else {
                continue;
            };
            if best.as_ref().is_none_or(|(relative, _, _, _)| quality.relative_determinant > *relative) {
                best = Some((quality.relative_determinant, self.rhs[..25].to_vec(), drop, floor));
            }
        }
        // A singular system, to the working precision or to the inputs'
        // rounding, is `Singular`: six points spanning three dimensions (two
        // onia at p_Q = p_Qbar in a 2 -> 2 process) or linearly dependent
        // propagators. The lane loop then takes the identity of their
        // relation (`flat_profile`).
        let Some((relative, solution, drop, floor)) = best else {
            // Exactly singular pivot: conditioning zero.
            self.failed_condition = Some(0.0);
            return Err(GeometryFailure::Singular(
                subset.mask,
                format!("singular six-point coordinate system for {members:?}"),
            ));
        };
        if relative < threshold || relative <= floor {
            self.failed_condition = Some(relative.to_f64());
            return Err(GeometryFailure::Singular(
                subset.mask,
                format!("ill-conditioned six-point coordinate system for {members:?}: relative determinant {:e}", relative),
            ));
        }
        // Read by the jets' thin systems only (`hexagon_choice`).
        if self.plan.jet.is_some() {
            self.hexagon_drops.insert(weights as u32, drop);
        }
        if self.track_relation_estimates {
            self.relation_estimates.push((subset.mask, relative.clone()));
        }
        let chosen: Vec<usize> = (0..size).filter(|&k| drop & (1 << k) == 0).collect();
        for column in 0..5 {
            let mut sum = self.zero.clone();
            for i in 0..5 {
                let value = solution[i * 5 + column].clone();
                sum = cadd(&sum, &value);
                self.geometry[weights + size * column + chosen[i + 1]] = value;
            }
            self.geometry[weights + size * column + chosen[0]] = csub(&self.zero, &sum);
            for dropped in (0..size).filter(|&k| drop & (1 << k) != 0) {
                self.geometry[weights + size * column + dropped] = self.zero.clone();
            }
        }
        Ok(())
    }

    /// PV coefficients of every lightlike bubble of the current variant,
    /// from the Feynman-parameter representation at `p^2 = 0`:
    /// `C(lambda,k) = (-1)^k/(2^lambda lambda!) [I0/eps_UV + H_lambda I0 - I1]`,
    /// `I0 = int_0^1 x^k D^lambda`, `I1 = int_0^1 x^k D^lambda log(D/mu^2)`,
    /// `D(x) = m0^2 + x (m1^2 - m0^2)`. Scaleless bubbles keep their
    /// cancelling UV/IR poles at `lambda = 0` and vanish otherwise.
    #[inline(never)]
    fn lightlike_coefficients(&mut self, mu2: &C<T>) -> Result<(), String> {
        use oneloop::rust_codegen::runtime::primitives::log;
        let plan = self.plan.clone();
        // Scratch buffers, reused across subsets and entries.
        let (mut l_values, mut m_values, mut a_powers, mut b_powers): (Vec<C<T>>, Vec<C<T>>, Vec<C<T>>, Vec<C<T>>) =
            Default::default();
        for (subset, entries) in &plan.lightlike {
            let members = &plan.subsets[*subset].members;
            let a = self.masses[members[0]].clone();
            let b = csub(&self.masses[members[1]], &a);
            let max_k = entries.iter().map(|&(l, k, _)| usize::from(l + k)).max().unwrap_or(0);
            let a_zero = a.re.is_zero() && a.im.is_zero();
            let b_zero = b.re.is_zero() && b.im.is_zero();
            // m1^2 itself, not a + b, which cancels when m1 << m0.
            let end = self.masses[members[1]].clone();
            let end_zero = end.re.is_zero() && end.im.is_zero();
            let real_negative = |z: &C<T>| z.re < z.re.zero();
            if (!a_zero && real_negative(&a)) || (!end_zero && real_negative(&end)) {
                return Err("lightlike bubble with a negative real squared mass".into());
            }
            // L[n] = int_0^1 x^n log(a + b x) dx, n <= max_k.
            l_values.clear();
            l_values.resize(max_k + 1, self.zero.clone());
            if a_zero && b_zero {
                // Scaleless; L is not used.
            } else if b_zero {
                let log_a = log(&a);
                for (n, value) in l_values.iter_mut().enumerate() {
                    *value = cscale(&log_a, &(self.prototype.one() / &self.prototype.from_usize(n + 1)));
                }
            } else if end_zero {
                // m1 = 0: int x^n log(a (1-x)) = log(a)/(n+1) - H_(n+1)/(n+1).
                let log_a = log(&a);
                let mut harmonic = self.prototype.zero();
                for (n, value) in l_values.iter_mut().enumerate() {
                    let inverse = self.prototype.one() / &self.prototype.from_usize(n + 1);
                    harmonic += &inverse;
                    *value = csub(
                        &cscale(&log_a, &inverse),
                        &C::new(harmonic.clone() * &inverse, self.prototype.zero()),
                    );
                }
            } else if a_zero {
                let log_b = log(&b);
                for (n, value) in l_values.iter_mut().enumerate() {
                    let inverse = self.prototype.one() / &self.prototype.from_usize(n + 1);
                    *value = csub(&cscale(&log_b, &inverse), &C::new(inverse.clone() * &inverse, self.prototype.zero()));
                }
            } else {
                // M[k] = int_0^1 x^k / (a + b x) dx, k <= max_k + 1.
                m_values.clear();
                m_values.resize(max_k + 2, self.zero.clone());
                let inverse_a = cinv(&a);
                let ratio = cmul(&b, &inverse_a);
                if cnorm2(&ratio) <= self.prototype.one() / &self.prototype.from_usize(4) {
                    let minus_ratio = csub(&self.zero, &ratio);
                    // Truncated 7 bits below the working precision's roundoff
                    // (2^-60 in binary64). |ratio| <= 1/2, so the m-th term is
                    // at most 2^-m of the first and the tolerance is reached
                    // within p + 8 terms; the bound only stops a nonfinite sum.
                    let tolerance = self.precision_tolerance(-7);
                    let terms = self.prototype.get_precision() as usize + 64;
                    for (k, value) in m_values.iter_mut().enumerate() {
                        let mut sum = self.zero.clone();
                        let mut power = self.one.clone();
                        for m in 0..terms {
                            let term = cscale(&power, &(self.prototype.one() / &self.prototype.from_usize(k + m + 1)));
                            sum = cadd(&sum, &term);
                            if cnorm2(&term).sqrt() <= cnorm2(&sum).sqrt() * &tolerance {
                                break;
                            }
                            power = cmul(&power, &minus_ratio);
                        }
                        *value = cmul(&sum, &inverse_a);
                    }
                } else {
                    let inverse_b = cinv(&b);
                    m_values[0] = cmul(&csub(&log(&end), &log(&a)), &inverse_b);
                    for k in 1..m_values.len() {
                        let step = csub(
                            &C::new(self.prototype.one() / &self.prototype.from_usize(k), self.prototype.zero()),
                            &cmul(&a, &m_values[k - 1]),
                        );
                        m_values[k] = cmul(&step, &inverse_b);
                    }
                }
                let log_end = log(&end);
                for (n, value) in l_values.iter_mut().enumerate() {
                    let inverse = self.prototype.one() / &self.prototype.from_usize(n + 1);
                    *value = csub(&cscale(&log_end, &inverse), &cscale(&cmul(&b, &m_values[n + 1]), &inverse));
                }
            }
            let log_mu2 = log(mu2);
            for &(lambda, k, index) in entries {
                let mut value = lzero(&self.zero);
                if a_zero && b_zero {
                    if lambda == 0 {
                        let residue = self.prototype.one() / &self.prototype.from_usize(usize::from(k) + 1);
                        let residue = if k % 2 == 0 { residue } else { -residue };
                        value[0] = C::new(residue.clone(), self.prototype.zero());
                        value[1] = C::new(-residue, self.prototype.zero());
                    }
                } else {
                    let (mut i0, mut i1) = (self.zero.clone(), self.zero.clone());
                    // (a + b x)^lambda = sum_i binom(lambda,i) a^(lambda-i) b^i x^i.
                    a_powers.clear();
                    a_powers.resize(usize::from(lambda) + 1, self.one.clone());
                    b_powers.clear();
                    b_powers.resize(usize::from(lambda) + 1, self.one.clone());
                    for i in 1..=usize::from(lambda) {
                        a_powers[i] = cmul(&a_powers[i - 1], &a);
                        b_powers[i] = cmul(&b_powers[i - 1], &b);
                    }
                    for i in 0..=usize::from(lambda) {
                        let n = usize::from(k) + i;
                        let weight = cscale(
                            &cmul(&a_powers[usize::from(lambda) - i], &b_powers[i]),
                            &self.binomials[usize::from(lambda)][i],
                        );
                        let inverse = self.prototype.one() / &self.prototype.from_usize(n + 1);
                        i0 = cadd(&i0, &cscale(&weight, &inverse));
                        let log_term = csub(&l_values[n], &cscale(&log_mu2, &inverse));
                        i1 = cadd(&i1, &cmul(&weight, &log_term));
                    }
                    let mut harmonic = self.prototype.zero();
                    let mut normalization = self.prototype.one();
                    for i in 1..=usize::from(lambda) {
                        harmonic += &(self.prototype.one() / &self.prototype.from_usize(i));
                        normalization = normalization / &self.prototype.from_usize(2 * i);
                    }
                    if k % 2 == 1 {
                        normalization = -normalization;
                    }
                    value[0] = cscale(&i0, &normalization);
                    value[3] = cscale(&csub(&cscale(&i0, &harmonic), &i1), &normalization);
                }
                self.values[index as usize] = value;
            }
            // Taylor orders in the squared mass of the jet variable whose
            // propagator is a member. Mixed orders of two members (both
            // lines jet variables) have a closed form here when the bubble
            // is scaleless or both its lines are massive.
            if let Some(jet) = plan.jet.as_ref() {
                let inside: Vec<usize> =
                    (0..jet.variables.len()).filter(|&v| members.contains(&jet.variables[v].0)).collect();
                // Every order starts at zero: the master jets keep this
                // bubble's orders as written here, and one variable writes
                // only its own (the bubble does not depend on the others'
                // masses). Unwritten, they would keep an earlier lane's or
                // variant's values at these indices.
                if !inside.is_empty() {
                    for order in &mut self.values_jet[..jet.len - 1] {
                        for &(_, _, index) in entries {
                            order[index as usize] = lzero(&self.zero);
                        }
                    }
                }
                match inside[..] {
                    [] => {}
                    [v] => {
                        let (line, k_len) = jet.variables[v];
                        let local = members.iter().position(|&member| member == line).unwrap();
                        let mut targets = Vec::with_capacity(k_len - 1);
                        let mut order = 0;
                        for _ in 1..k_len {
                            order = jet.raise[v][order] as usize;
                            targets.push(order);
                        }
                        self.lightlike_jets(local, &targets, entries, [&a, &b, &end], &l_values, &log_mu2)?;
                    }
                    [v, u] if a_zero && b_zero => {
                        let by_member = if jet.variables[v].0 == members[0] { [v, u] } else { [u, v] };
                        self.scaleless_lightlike_jets(jet, by_member, entries);
                    }
                    [v, u] if !a_zero && !end_zero => {
                        let by_member = if jet.variables[v].0 == members[0] { [v, u] } else { [u, v] };
                        self.massive_lightlike_jets(jet, by_member, entries, [&a, &b, &end], &l_values, &log_mu2);
                    }
                    _ => {
                        return Err(format!(
                            "lightlike bubble {members:?} with a massless and a massive line, both differentiated (two jet variables)"
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Taylor orders `1..k_len` (the jet orders `targets`) in the dotted squared mass of a lightlike
    /// bubble's coefficients `C(lambda, k)` (`lightlike_coefficients`), with
    /// `D(x) = a + b x`, `end = a + b`, and member `local` (0 or 1) dotted:
    /// `m^2 -> m^2 + delta` adds `delta w(x)` to `D`, `w = 1 - x` or `x`.
    /// - Order `j` of `D^lambda` is `binom(lambda, j) D^(lambda-j) w^j`.
    /// - Order `j` of `D^lambda log D` is `binom(lambda, j) D^(lambda-j) w^j
    ///   (log D + H_lambda - H_(lambda-j))` for `j <= lambda`, and
    ///   `(-1)^(j-lambda-1) lambda! (j-lambda-1)!/j! w^j D^(lambda-j)` beyond,
    ///   which is UV finite.
    ///
    /// With a massive dotted line these integrals converge: `D` vanishes on
    /// `[0, 1]` only as `m_d^2 w`, when the partner is massless. With a
    /// massless one and a massive partner (`M^2`), the orders `j <= lambda`
    /// converge too, but beyond, in `4 - 2 eps` dimensions (powers
    /// `nu_d = 1 + j`, measure `x^(nu_1 - 1) (1-x)^(nu_0 - 1)`), the endpoint
    /// where `D` vanishes gives Beta functions with a soft pole. With `m =
    /// j - lambda` and `n = k + lambda + 1`:
    /// - member 1 dotted: `(-1)^k (k+j)! / (2^lambda j! n!) M^(-2m)
    ///   [1/eps_IR + H_n - ln(M^2/mu^2)]`;
    /// - member 0 dotted, `k >= m`: `(-1)^(k+j+lambda) (m-1)! (k-m)! /
    ///   (2^lambda n!) M^(-2m)` (finite);
    /// - member 0 dotted, `q = m - k >= 1`: `(m-1)! / (2^lambda (q-1)! n!)
    ///   M^(-2m) [1/eps_IR + H_(m-1) - H_(q-1) + H_n - ln(M^2/mu^2)]`.
    ///
    /// Both lines massless: scaleless, zero but for the logarithmically
    /// divergent `j = lambda`, whose cancelling poles `c (1/eps_UV -
    /// 1/eps_IR)` carry the massive case's UV residue `c`.
    fn lightlike_jets(
        &mut self,
        local: usize,
        targets: &[usize],
        entries: &[(u16, u16, u32)],
        [a, b, end]: [&C<T>; 3],
        l_values: &[C<T>],
        log_mu2: &C<T>,
    ) -> Result<(), String> {
        use oneloop::rust_codegen::runtime::primitives::log;
        // Univariate orders 1..k_len, stored at the jet orders `targets`.
        let k_len = targets.len() + 1;
        let is_zero = |z: &C<T>| z.re.is_zero() && z.im.is_zero();
        let (dotted_mass, partner_mass) = if local == 0 { (a, end) } else { (end, a) };
        let (dotted_massless, scaleless) = (is_zero(dotted_mass), is_zero(dotted_mass) && is_zero(partner_mass));
        // D = m_d^2 w exactly when the partner is massless.
        let proportional = is_zero(partner_mass);
        let max_k = entries.iter().map(|&(_, k, _)| usize::from(k)).max().unwrap_or(0);
        let moments = if proportional || dotted_massless {
            Vec::new()
        } else {
            self.inverse_power_moments(a, b, end, k_len - 1, max_k + k_len - 1)
        };
        // The massive partner of a massless dotted line: M^-2 and
        // ln(M^2/mu^2).
        let soft = (dotted_massless && !scaleless)
            .then(|| (cinv(partner_mass), csub(&log(partner_mass), log_mu2)));
        let (zero, unit, prototype) = (self.zero.clone(), self.one.clone(), self.prototype.clone());
        let one = prototype.one();
        let integer = |n: usize| prototype.from_usize(n);
        let harmonic = |n: usize| (1..=n).fold(prototype.zero(), |h, i| h + &(one.clone() / &integer(i)));
        let factorial = |n: usize| (1..=n).fold(one.clone(), |f, i| f * &integer(i));
        // Polynomials in x, ascending coefficients.
        let times_w = |p: &[C<T>]| -> Vec<C<T>> {
            let mut out = vec![zero.clone(); p.len() + 1];
            for (i, c) in p.iter().enumerate() {
                if local == 0 {
                    out[i] = cadd(&out[i], c);
                    out[i + 1] = csub(&out[i + 1], c);
                } else {
                    out[i + 1] = cadd(&out[i + 1], c);
                }
            }
            out
        };
        let times_d = |p: &[C<T>]| -> Vec<C<T>> {
            let mut out = vec![zero.clone(); p.len() + 1];
            for (i, c) in p.iter().enumerate() {
                out[i] = cadd(&out[i], &cmul(c, a));
                out[i + 1] = cadd(&out[i + 1], &cmul(c, b));
            }
            out
        };
        let mut jets = Vec::with_capacity(entries.len() * (k_len - 1));
        for &(lambda, k, index) in entries {
            let (lambda, k) = (usize::from(lambda), usize::from(k));
            let mut normalization = one.clone();
            for i in 1..=lambda {
                normalization = normalization / &integer(2 * i);
            }
            if k % 2 == 1 {
                normalization = -normalization;
            }
            let h_lambda = harmonic(lambda);
            for order in 1..k_len {
                let mut value = lzero(&zero);
                if scaleless {
                    if order == lambda {
                        // c = normalization int x^k w^lambda.
                        let mut poly = vec![unit.clone()];
                        for _ in 0..lambda {
                            poly = times_w(&poly);
                        }
                        let mut residue = zero.clone();
                        for (i, c) in poly.iter().enumerate() {
                            residue = cadd(&residue, &cscale(c, &(one.clone() / &integer(k + i + 1))));
                        }
                        let residue = cscale(&residue, &normalization);
                        value[1] = csub(&zero, &residue);
                        value[0] = residue;
                    }
                } else if order > lambda && dotted_massless {
                    let (inverse, logarithm) = soft.as_ref().unwrap();
                    let m = order - lambda;
                    let n = k + lambda + 1;
                    let mut power = unit.clone();
                    for _ in 0..m {
                        power = cmul(&power, inverse);
                    }
                    let mut two_lambda = one.clone();
                    for _ in 0..lambda {
                        two_lambda = two_lambda * &integer(2);
                    }
                    if local == 1 {
                        let mut residue = factorial(k + order) / &(factorial(order) * &factorial(n) * &two_lambda);
                        if k % 2 == 1 {
                            residue = -residue;
                        }
                        let residue = cscale(&power, &residue);
                        value[3] = cmul(&residue, &csub(&C::new(harmonic(n), prototype.zero()), logarithm));
                        value[1] = residue;
                    } else if k >= m {
                        let mut finite = factorial(m - 1) * &factorial(k - m) / &(factorial(n) * &two_lambda);
                        if (k + order + lambda) % 2 == 1 {
                            finite = -finite;
                        }
                        value[3] = cscale(&power, &finite);
                    } else {
                        let q = m - k;
                        let residue = factorial(m - 1) / &(factorial(q - 1) * &factorial(n) * &two_lambda);
                        let residue = cscale(&power, &residue);
                        let constant = harmonic(m - 1) - &harmonic(q - 1) + &harmonic(n);
                        value[3] = cmul(&residue, &csub(&C::new(constant, prototype.zero()), logarithm));
                        value[1] = residue;
                    }
                } else if order <= lambda {
                    // x^k D^(lambda-j) w^j against 1 and log(D/mu^2).
                    let mut poly = vec![unit.clone()];
                    for _ in 0..lambda - order {
                        poly = times_d(&poly);
                    }
                    for _ in 0..order {
                        poly = times_w(&poly);
                    }
                    let (mut s0, mut s1) = (zero.clone(), zero.clone());
                    for (i, c) in poly.iter().enumerate() {
                        let n = k + i;
                        let inverse = one.clone() / &integer(n + 1);
                        s0 = cadd(&s0, &cscale(c, &inverse));
                        s1 = cadd(&s1, &cmul(c, &csub(&l_values[n], &cscale(log_mu2, &inverse))));
                    }
                    let binomial = factorial(lambda) / &(factorial(order) * &factorial(lambda - order));
                    let shift = h_lambda.clone() - &harmonic(lambda - order);
                    let i0 = cscale(&s0, &binomial);
                    let i1 = cscale(&cadd(&s1, &cscale(&s0, &shift)), &binomial);
                    value[0] = cscale(&i0, &normalization);
                    value[3] = cscale(&csub(&cscale(&i0, &h_lambda), &i1), &normalization);
                } else {
                    let m = order - lambda;
                    let mut integral = zero.clone();
                    if proportional {
                        // x^k w^j D^-m = x^k w^lambda (m_d^2)^-m.
                        let mut poly = vec![unit.clone()];
                        for _ in 0..lambda {
                            poly = times_w(&poly);
                        }
                        for (i, c) in poly.iter().enumerate() {
                            integral = cadd(&integral, &cscale(c, &(one.clone() / &integer(k + i + 1))));
                        }
                        let inverse = cinv(dotted_mass);
                        for _ in 0..m {
                            integral = cmul(&integral, &inverse);
                        }
                    } else {
                        let mut poly = vec![unit.clone()];
                        for _ in 0..order {
                            poly = times_w(&poly);
                        }
                        for (i, c) in poly.iter().enumerate() {
                            integral = cadd(&integral, &cmul(c, &moments[m - 1][k + i]));
                        }
                    }
                    // Finite slot only: -normalization (-1)^(m-1) lambda! (m-1)!/j! integral.
                    let mut weight = factorial(lambda) * &factorial(m - 1) / &factorial(order) * &normalization;
                    if m % 2 == 1 {
                        weight = -weight;
                    }
                    value[3] = cscale(&integral, &weight);
                }
                jets.push((order, index, value));
            }
        }
        for (order, index, value) in jets {
            self.values_jet[targets[order - 1] - 1][index as usize] = value;
        }
        Ok(())
    }

    /// Every jet order of a scaleless lightlike bubble (both lines massless)
    /// whose two lines are jet variables, `variables[i]` holding member
    /// `i`'s line. The order `(j0, j1)` in those variables raises the lines
    /// to `1 + j0` and `1 + j1`. The bubble stays scaleless: it vanishes, but
    /// for the logarithmically divergent `j0 + j1 = lambda`, whose cancelling
    /// poles `c (1/eps_UV - 1/eps_IR)` carry the massive case's UV residue
    /// `c`, the order `(j0, j1)` of `C(lambda, k)`'s `normalization int x^k
    /// (D + delta0 (1 - x) + delta1 x)^lambda`:
    /// `c = (-1)^k (k + j1)! / (2^lambda j1! (k + lambda + 1)!)`
    /// (`lambda!/(j0! j1!) int x^(k + j1) (1 - x)^j0`). With one digit zero
    /// this is `lightlike_jets`' scaleless residue. Orders with a digit in
    /// another variable vanish: the bubble does not depend on that mass.
    fn scaleless_lightlike_jets(&mut self, jet: &Jet, variables: [usize; 2], entries: &[(u16, u16, u32)]) {
        let prototype = self.prototype.clone();
        let one = prototype.one();
        let integer = |n: usize| prototype.from_usize(n);
        let factorial = |n: usize| (1..=n).fold(one.clone(), |f, i| f * &integer(i));
        for order in 1..jet.len {
            let digits = jet.digits(order);
            let own = digits.iter().enumerate().all(|(u, &digit)| digit == 0 || variables.contains(&u));
            let (j0, j1) = (digits[variables[0]], digits[variables[1]]);
            for &(lambda, k, index) in entries {
                let (lambda, k) = (usize::from(lambda), usize::from(k));
                let mut value = lzero(&self.zero);
                if own && j0 + j1 == lambda {
                    let mut residue = factorial(k + j1) / &(factorial(j1) * &factorial(k + lambda + 1));
                    for _ in 0..lambda {
                        residue = residue / &integer(2);
                    }
                    if k % 2 == 1 {
                        residue = -residue;
                    }
                    value[1] = C::new(-residue.clone(), prototype.zero());
                    value[0] = C::new(residue, prototype.zero());
                }
                self.values_jet[order - 1][index as usize] = value;
            }
        }
    }

    /// Every jet order of a lightlike bubble whose two lines are massive jet
    /// variables, `variables[i]` holding member `i`'s line: two heavy lines
    /// doubled together (two P-wave states, whose doubled lines differ by a
    /// gluon momentum). Moving both squared masses moves `D = a + b x` by
    /// `delta0 (1 - x) + delta1 x`, so the order `(j0, j1)` of a function of
    /// `D` is its `j`-th derivative, `j = j0 + j1`, times `(1 - x)^j0 x^j1 /
    /// (j0! j1!)`: `lightlike_jets`' massive orders with `w^j / j!` so
    /// replaced, of `C(lambda, k) = normalization [I0/eps_UV + H_lambda I0 -
    /// I1]`:
    /// - `j <= lambda`: `lambda! / ((lambda - j)! j0! j1!) x^k D^(lambda - j)
    ///   (1 - x)^j0 x^j1` against 1 (`I0`) and `log(D/mu^2) + H_lambda -
    ///   H_(lambda - j)` (`I1`);
    /// - `j > lambda`, UV finite: `I1`'s order alone, `(-1)^(m-1) lambda!
    ///   (m-1)! / (j0! j1!) x^k (1 - x)^j0 x^j1 D^-m`, `m = j - lambda`
    ///   (`D` has no zero on `[0, 1]`: both masses are nonzero).
    /// With one digit zero this is `lightlike_jets`' order. Orders with a
    /// digit in another variable vanish: the bubble does not depend on that
    /// mass.
    fn massive_lightlike_jets(
        &mut self,
        jet: &Jet,
        variables: [usize; 2],
        entries: &[(u16, u16, u32)],
        [a, b, end]: [&C<T>; 3],
        l_values: &[C<T>],
        log_mu2: &C<T>,
    ) {
        let largest = variables.iter().map(|&v| jet.variables[v].1 - 1).sum::<usize>();
        let max_k = entries.iter().map(|&(_, k, _)| usize::from(k)).max().unwrap_or(0);
        let moments = self.inverse_power_moments(a, b, end, largest, max_k + largest);
        let (zero, unit, prototype) = (self.zero.clone(), self.one.clone(), self.prototype.clone());
        let one = prototype.one();
        let integer = |n: usize| prototype.from_usize(n);
        let harmonic = |n: usize| (1..=n).fold(prototype.zero(), |h, i| h + &(one.clone() / &integer(i)));
        let factorial = |n: usize| (1..=n).fold(one.clone(), |f, i| f * &integer(i));
        // Polynomials in x, ascending coefficients: times (1 - x), x and D.
        let times_w0 = |p: &[C<T>]| -> Vec<C<T>> {
            let mut out = vec![zero.clone(); p.len() + 1];
            for (i, c) in p.iter().enumerate() {
                out[i] = cadd(&out[i], c);
                out[i + 1] = csub(&out[i + 1], c);
            }
            out
        };
        let times_w1 = |p: &[C<T>]| -> Vec<C<T>> {
            let mut out = vec![zero.clone(); p.len() + 1];
            for (i, c) in p.iter().enumerate() {
                out[i + 1] = cadd(&out[i + 1], c);
            }
            out
        };
        let times_d = |p: &[C<T>]| -> Vec<C<T>> {
            let mut out = vec![zero.clone(); p.len() + 1];
            for (i, c) in p.iter().enumerate() {
                out[i] = cadd(&out[i], &cmul(c, a));
                out[i + 1] = cadd(&out[i + 1], &cmul(c, b));
            }
            out
        };
        for order in 1..jet.len {
            let digits = jet.digits(order);
            let own = digits.iter().enumerate().all(|(u, &digit)| digit == 0 || variables.contains(&u));
            let (j0, j1) = (digits[variables[0]], digits[variables[1]]);
            let j = j0 + j1;
            for &(lambda, k, index) in entries {
                let (lambda, k) = (usize::from(lambda), usize::from(k));
                let mut value = lzero(&zero);
                if own {
                    let mut normalization = one.clone();
                    for i in 1..=lambda {
                        normalization = normalization / &integer(2 * i);
                    }
                    if k % 2 == 1 {
                        normalization = -normalization;
                    }
                    // (1 - x)^j0 x^j1, times D^(lambda - j) below lambda.
                    let mut poly = vec![unit.clone()];
                    for _ in 0..j0 {
                        poly = times_w0(&poly);
                    }
                    for _ in 0..j1 {
                        poly = times_w1(&poly);
                    }
                    let multinomial = factorial(j0) * &factorial(j1);
                    if j <= lambda {
                        for _ in 0..lambda - j {
                            poly = times_d(&poly);
                        }
                        let (mut s0, mut s1) = (zero.clone(), zero.clone());
                        for (i, c) in poly.iter().enumerate() {
                            let n = k + i;
                            let inverse = one.clone() / &integer(n + 1);
                            s0 = cadd(&s0, &cscale(c, &inverse));
                            s1 = cadd(&s1, &cmul(c, &csub(&l_values[n], &cscale(log_mu2, &inverse))));
                        }
                        let coefficient = factorial(lambda) / &(factorial(lambda - j) * &multinomial);
                        let h_lambda = harmonic(lambda);
                        let shift = h_lambda.clone() - &harmonic(lambda - j);
                        let i0 = cscale(&s0, &coefficient);
                        let i1 = cscale(&cadd(&s1, &cscale(&s0, &shift)), &coefficient);
                        value[0] = cscale(&i0, &normalization);
                        value[3] = cscale(&csub(&cscale(&i0, &h_lambda), &i1), &normalization);
                    } else {
                        let m = j - lambda;
                        let mut integral = zero.clone();
                        for (i, c) in poly.iter().enumerate() {
                            integral = cadd(&integral, &cmul(c, &moments[m - 1][k + i]));
                        }
                        let mut weight = factorial(lambda) * &factorial(m - 1) / &multinomial * &normalization;
                        if m % 2 == 1 {
                            weight = -weight;
                        }
                        value[3] = cscale(&integral, &weight);
                    }
                }
                self.values_jet[order - 1][index as usize] = value;
            }
        }
    }

    /// `N[m - 1][n] = int_0^1 x^n (a + b x)^-m` for `1 <= m <= m_max` and
    /// `n <= n_max`, with `a` and `end = a + b` nonzero:
    /// - for `|b| <= |a|/2`, the series `a^-m sum_i binom(m+i-1, i) (-b/a)^i
    ///   / (n+i+1)`, truncated as `lightlike_coefficients` truncates `M[k]`;
    /// - else, from `x = (D - a)/b`, `N[m][n] = (N[m-1][n-1] - a N[m][n-1]) / b`,
    ///   starting from `N[0][n] = 1/(n+1)`, `N[1][0] = (log end - log a)/b`
    ///   and `N[m][0] = (a^(1-m) - end^(1-m)) / ((m-1) b)`.
    fn inverse_power_moments(&self, a: &C<T>, b: &C<T>, end: &C<T>, m_max: usize, n_max: usize) -> Vec<Vec<C<T>>> {
        use oneloop::rust_codegen::runtime::primitives::log;
        let one = self.prototype.one();
        let integer = |n: usize| self.prototype.from_usize(n);
        let inverse_a = cinv(a);
        let ratio = cmul(b, &inverse_a);
        let mut moments = Vec::with_capacity(m_max);
        if cnorm2(&ratio) <= one.clone() / &integer(4) {
            let minus_ratio = csub(&self.zero, &ratio);
            let tolerance = self.precision_tolerance(-7);
            // |b/a| <= 1/2: the terms' ratio tends to |b/a|; binom(m+i-1, i)
            // grows only polynomially.
            let terms = self.prototype.get_precision() as usize + 64 + 8 * m_max;
            let mut a_power = self.one.clone();
            for m in 1..=m_max {
                a_power = cmul(&a_power, &inverse_a);
                let mut row = Vec::with_capacity(n_max + 1);
                for n in 0..=n_max {
                    let mut sum = self.zero.clone();
                    let mut power = self.one.clone();
                    for i in 0..terms {
                        let term = cscale(&power, &(one.clone() / &integer(n + i + 1)));
                        sum = cadd(&sum, &term);
                        if cnorm2(&term).sqrt() <= cnorm2(&sum).sqrt() * &tolerance {
                            break;
                        }
                        power = cscale(&cmul(&power, &minus_ratio), &(integer(m + i) / &integer(i + 1)));
                    }
                    row.push(cmul(&sum, &a_power));
                }
                moments.push(row);
            }
        } else {
            let inverse_b = cinv(b);
            let inverse_end = cinv(end);
            let mut previous: Vec<C<T>> =
                (0..=n_max).map(|n| C::new(one.clone() / &integer(n + 1), self.prototype.zero())).collect();
            let (mut a_power, mut end_power) = (self.one.clone(), self.one.clone());
            for m in 1..=m_max {
                let mut row = Vec::with_capacity(n_max + 1);
                row.push(if m == 1 {
                    cmul(&csub(&log(end), &log(a)), &inverse_b)
                } else {
                    a_power = cmul(&a_power, &inverse_a);
                    end_power = cmul(&end_power, &inverse_end);
                    let scale = one.clone() / &integer(m - 1);
                    cscale(&cmul(&csub(&a_power, &end_power), &inverse_b), &scale)
                });
                for n in 1..=n_max {
                    let value = cmul(&csub(&previous[n - 1], &cmul(a, &row[n - 1])), &inverse_b);
                    row.push(value);
                }
                previous = row.clone();
                moments.push(row);
            }
        }
        moments
    }

    /// Member positions of the six members the current lane's thin system of
    /// the six- or seven-point subset with weights at `weights` chose, origin
    /// first ([`Self::geometry_hexagon`]).
    fn hexagon_choice(&self, weights: usize, size: usize) -> Vec<usize> {
        let drop = self.hexagon_drops.get(&(weights as u32)).copied().unwrap_or(0);
        (0..size).filter(|&k| drop & (1 << k) == 0).collect()
    }

    /// A massless member of a pentagon whose (D + 2)-dimensional integrals
    /// can be IR divergent at the plan's jet: power counting in 6 dimensions
    /// at the jet's highest powers nu (a jet line's Taylor length, 1 for other
    /// lines). A massless line a is collinear to a massless partner e across a
    /// vanishing invariant if nu_a + nu_e >= 3, and soft if 2 nu_a plus the
    /// powers of the lines b on shell to it ((r_a - r_b)^2 = m_b^2, a raised
    /// massive b too) reaches 6. Without one, the (D - 4) terms of its
    /// reduction vanish.
    fn pentagon_ir_exposed(&self, members: &[usize]) -> Option<usize> {
        let n = self.masses.len();
        let d = |i: usize, j: usize| &self.distances[i * n + j];
        let massless = |i: usize| self.masses[i].re.is_zero() && self.masses[i].im.is_zero();
        let power = |line: usize| -> usize {
            self.plan
                .jet
                .as_ref()
                .and_then(|jet| jet.variables.iter().find(|&&(l, _)| l == line))
                .map_or(1, |&(_, length)| length)
        };
        let lightlike = |a: usize, e: usize| cnorm2(d(a, e)).sqrt() <= self.invariant_size(a, e) * &self.input_rounding;
        let on_shell = |a: usize, b: usize| {
            let size = cnorm2(&self.masses[b]).sqrt() + &self.invariant_size(a, b);
            cnorm2(&csub(d(a, b), &self.masses[b])).sqrt() <= size * &self.input_rounding
        };
        members.iter().copied().find(|&a| {
            massless(a) && {
                let collinear =
                    members.iter().any(|&e| e != a && massless(e) && lightlike(a, e) && power(a) + power(e) >= 3);
                let soft: usize = members.iter().filter(|&&b| b != a && on_shell(a, b)).map(|&b| power(b)).sum();
                collinear || 2 * power(a) + soft >= 6
            }
        })
    }

    /// Whether a pentagon's B = sum_i b_i vanishes to its inputs' rounding
    /// (a degenerate Gram determinant: flat pentagons). With Y b = 1 the
    /// rounding moves B by -b^T dY b to first order: at most the rounding times
    /// sum_ij |b_i| |b_j| y_ij, y_ij the size of Y_ij's inputs (the invariant's,
    /// its cancellation's and both masses').
    fn pentagon_b_vanishes(&self, members: &[usize], b: &[C<T>]) -> bool {
        let n = self.masses.len();
        let mut sum = self.zero.clone();
        let mut bound = self.prototype.zero();
        for i in 0..5 {
            sum = cadd(&sum, &b[i]);
            let size = cnorm2(&b[i]).sqrt();
            for j in 0..5 {
                let (mi, mj) = (members[i], members[j]);
                let entry = cnorm2(&self.distances[mi * n + mj]).sqrt()
                    + &self.invariant_size(mi, mj)
                    + &cnorm2(&self.masses[mi]).sqrt()
                    + &cnorm2(&self.masses[mj]).sqrt();
                bound += size.clone() * &cnorm2(&b[j]).sqrt() * &entry;
            }
        }
        cnorm2(&sum).sqrt() <= bound * &self.input_rounding
    }

    /// The (D - 4) terms of a Gram-free pentagon at every order of a jet other
    /// than one doubled line ([`super::plan::PentagonTerms`]). With
    /// E(lambda, kappa) its coefficients and o the jet's orders, by degree:
    /// - true metric poles from momentum moments one order lower (Schwinger
    ///   parameters): E(lambda + 1, I)|_o = -E(lambda, I + e_a)|_(o - e_v) / (2 o_v),
    ///   v a raised massless line of o, a its member (at the origin
    ///   e_a = -(1 + sum_j e_j)); an order raising massive lines only has none;
    /// - the dropped terms (hep-ph/0509141 Eq. (6.10)): r dE(lambda, kappa)|_o
    ///   = 2 (D - 4) sum_k kappa_k sum_(o1 + o2 = o) X^-1_k0|_o1 E(lambda + 1,
    ///   kappa - e_k)|_o2, and Melrose's scalar 4 eps sum B|_o1 E(1, 0)|_o2;
    /// - for the next orders, the true D-dimensional poles of the momentum
    ///   coefficients: the Gram-free ones are exact in four dimensions only,
    ///   so their metric parts, expanded through g_4 = sum 2 Z^-1_jk p_j p_k,
    ///   are traded for the true ones.
    fn pentagon_terms(&mut self, plan: &DirectPlanData, block: usize) {
        let terms = &plan.pentagon_terms[block];
        let jet = plan.jet.as_ref().expect("a pentagon's terms need a jet");
        let subset = &plan.subsets[terms.subset];
        let members = subset.members.clone();
        let geometry = subset.pentagon.expect("a pentagon");
        let n = self.masses.len();
        let zero = self.zero.clone();
        let no_poles = lzero(&zero);
        let massless = |line: usize| self.masses[line].re.is_zero() && self.masses[line].im.is_zero();
        let mut orders: Vec<usize> = (1..jet.len)
            .filter(|&o| {
                jet.digits(o).iter().enumerate().all(|(v, &d)| d == 0 || terms.lines.iter().any(|&(w, _)| w == v))
            })
            .collect();
        orders.sort_by_key(|&o| (jet.digits(o).iter().sum::<usize>(), o));
        // The relation holds for any raised line; a massless one first.
        let raised: Vec<Option<(usize, usize, usize)>> = (0..jet.len)
            .map(|o| {
                let digits = jet.digits(o);
                let mut lines = terms.lines.iter().filter(|&&(v, _)| digits[v] >= 1);
                lines
                    .clone()
                    .find(|&&(v, _)| massless(jet.variables[v].0))
                    .or_else(|| lines.next())
                    .map(|&(v, local)| (v, local, digits[v]))
            })
            .collect();
        if self.pentagon_ir_exposed(&members).is_none() {
            return;
        }
        // A flat pentagon (B vanishing: a degenerate Gram determinant, the
        // two onia of a 2 -> 2 process) keeps its Gram-free value, as before
        // (checked against exact partial fractions in tests/onia.rs); its Gram
        // inverse below would not exist.
        let b0: Vec<C<T>> = (0..5).map(|i| self.geometry[geometry.b as usize + i].clone()).collect();
        if self.pentagon_b_vanishes(&members, &b0) {
            return;
        }
        // Z^-1 of the members' momenta (mass independent).
        let d = |i: usize, j: usize| self.distances[i * n + j].clone();
        let origin = members[0];
        for i in 0..4 {
            for j in 0..4 {
                let (mi, mj) = (members[i + 1], members[j + 1]);
                self.matrix[i * 4 + j] = csub(&cadd(&d(origin, mi), &d(origin, mj)), &d(mi, mj));
                self.rhs[i * 4 + j] = if i == j { self.one.clone() } else { zero.clone() };
            }
        }
        let zinv: Option<Vec<C<T>>> =
            solve_in_place(&mut self.matrix[..16], &mut self.rhs[..16], 4, 4).map(|_| self.rhs[..16].to_vec());
        let pole = |v: &L4<T>| -> L4<T> { [v[0].clone(), v[1].clone(), v[2].clone(), zero.clone()] };
        let axpy = |acc: &mut L4<T>, f: &C<T>, x: &L4<T>| {
            for slot in 0..3 {
                acc[slot] = cadd(&acc[slot], &cmul(f, &x[slot]));
            }
        };
        let plus = |kappa: &[u16; 4], a: usize| -> [u16; 4] {
            let mut k = *kappa;
            k[a] += 1;
            k
        };
        let mut metric: FastMap<(u16, [u16; 4], usize), L4<T>> = FastMap::default();
        let mut momentum: FastMap<([u16; 4], usize), L4<T>> = FastMap::default();
        for &o in &orders {
            // True metric poles at o.
            if let Some((v, local, digit)) = raised[o] {
                let lower = jet.lower[v][o] as usize;
                let scale = C::new(self.prototype.from_i64(-1) / &self.prototype.from_usize(2 * digit), self.prototype.zero());
                for &(lambda1, kappa) in &terms.metric {
                    let lambda = lambda1 - 1;
                    let truth = |exec: &Self, j: [u16; 4]| -> L4<T> {
                        if lower == 0 {
                            pole(&exec.values[terms.layout[&(lambda, j)] as usize])
                        } else if lambda >= 1 {
                            metric.get(&(lambda, j, lower)).cloned().unwrap_or_else(|| no_poles.clone())
                        } else {
                            momentum.get(&(j, lower)).cloned().unwrap_or_else(|| no_poles.clone())
                        }
                    };
                    let mut acc = no_poles.clone();
                    let one = C::new(self.prototype.one(), self.prototype.zero());
                    let minus = C::new(self.prototype.from_i64(-1), self.prototype.zero());
                    if local >= 1 {
                        axpy(&mut acc, &one, &truth(self, plus(&kappa, local - 1)));
                    } else {
                        axpy(&mut acc, &minus, &truth(self, kappa));
                        for j in 0..4 {
                            axpy(&mut acc, &minus, &truth(self, plus(&kappa, j)));
                        }
                    }
                    let mut value = no_poles.clone();
                    axpy(&mut value, &scale, &acc);
                    metric.insert((lambda1, kappa, o), value);
                }
            }
            // The dropped terms at o: sum over o1 + o2 = o with o2 != 0.
            let splits: Vec<(usize, usize)> = (0..jet.len)
                .flat_map(|a| jet.sums[a].iter().filter(|&&(b, c)| c as usize == o && b != 0).map(move |&(b, _)| (a, b as usize)))
                .collect();
            let geo = |exec: &Self, order: usize, g: usize| -> C<T> {
                if order == 0 { exec.geometry[g].clone() } else { exec.geometry_jet[order - 1][g].clone() }
            };
            let mut additions: Vec<(u32, L4<T>)> = Vec::new();
            for &(lambda, kappa) in &terms.results {
                let r = 2 * u64::from(lambda) + kappa.iter().map(|&x| u64::from(x)).sum::<u64>();
                let mut sum = no_poles.clone();
                for k in 0..4 {
                    if kappa[k] == 0 {
                        continue;
                    }
                    let mut rest = kappa;
                    rest[k] -= 1;
                    let weight = self.prototype.from_i64(-4 * i64::from(kappa[k])) / &self.prototype.from_usize(r as usize);
                    for &(o1, o2) in &splits {
                        if let Some(g) = metric.get(&(lambda + 1, rest, o2)) {
                            let x = cscale(&geo(self, o1, geometry.xinv as usize + 5 * (k + 1)), &weight);
                            axpy(&mut sum, &x, g);
                        }
                    }
                }
                additions.push((terms.layout[&(lambda, kappa)], sum));
            }
            let mut scalar = no_poles.clone();
            for &(o1, o2) in &splits {
                if let Some(g) = metric.get(&(1, [0; 4], o2)) {
                    let mut b = zero.clone();
                    for i in 0..5 {
                        b = cadd(&b, &geo(self, o1, geometry.b as usize + i));
                    }
                    axpy(&mut scalar, &cscale(&b, &self.prototype.from_i64(4)), g);
                }
            }
            additions.push((terms.layout[&(0, [0; 4])], scalar));
            for (index, p) in additions {
                // epsilon times p: the double pole to the single, the IR
                // single pole to the finite part. The UV poles' share is the
                // plan's (the UV remainders, at every order): only E(4, 0)'s
                // is nonzero at an order o2 != 0, linear in the masses.
                let target = &mut self.values_jet[o - 1][index as usize];
                target[1] = cadd(&target[1], &p[2]);
                target[3] = cadd(&target[3], &p[1]);
            }
            // True momentum poles at o, for the next orders.
            for kappa2 in &terms.momenta {
                momentum.insert((*kappa2, o), pole(&self.values_jet[o - 1][terms.layout[&(0, *kappa2)] as usize]));
            }
            if let Some(zinv) = &zinv {
                let two = self.prototype.from_usize(2);
                for (lambda, kappa, kappa2, labels, count) in &terms.expansion {
                    let mut factor = C::new(self.prototype.from_usize(*count as usize), self.prototype.zero());
                    for &(j, k) in labels {
                        factor = cmul(&factor, &cscale(&zinv[4 * j as usize + k as usize], &two));
                    }
                    let mut difference = pole(&self.values_jet[o - 1][terms.layout[&(*lambda, *kappa)] as usize]);
                    if let Some(g) = metric.get(&(*lambda, *kappa, o)) {
                        for slot in 0..3 {
                            difference[slot] = csub(&difference[slot], &g[slot]);
                        }
                    }
                    let entry = momentum.get_mut(&(*kappa2, o)).expect("a momentum coefficient");
                    axpy(entry, &factor, &difference);
                }
            }
        }
    }

    /// The UV pole of each rank-7 Gram-free pentagon's coefficient of `{g^4}`
    /// ([`super::plan::PentagonGeometry::uv`]), with its Taylor orders. From
    /// Feynman parameters, `(1/16) int A(x)` over the simplex, `A = sum_i x_i
    /// m_i^2 - sum_k x_k p_k^2 + P^2`, `P = sum_k x_k p_k`:
    /// `sum_i m_i^2 / 1920 - sum_k Z_kk / 5760 + sum_(k<l) Z_kl / 11520`, with
    /// `Z_kl = 2 p_k.p_l` (as `C_0000`'s `sum m^2 / 24 - (p1^2 + p2^2) / 48 +
    /// p1.p2 / 48`). Linear in the squared masses: a jet's first order in a
    /// member's is `1 / 1920` (the Schwinger relation gives the same from
    /// E_{3,e_a}'s pole), its other orders vanish.
    fn pentagon_uv_poles(&mut self, plan: &DirectPlanData) {
        // Only plans with a jet reach rank 7 Gram-free (`DD_PENTAGON_JET_RANK`).
        if plan.jet.is_none() {
            return;
        }
        let n = self.masses.len();
        for subset in &plan.subsets {
            let Some(geometry) = subset.pentagon else { continue };
            if geometry.uv == NO_GEOMETRY {
                continue;
            }
            let members = &subset.members;
            let origin = members[0];
            let d = |i: usize, j: usize| &self.distances[i * n + j];
            let mut masses = self.zero.clone();
            for &member in members {
                masses = cadd(&masses, &self.masses[member]);
            }
            let (mut diagonal, mut mixed) = (self.zero.clone(), self.zero.clone());
            for i in 0..4 {
                let mi = members[i + 1];
                diagonal = cadd(&diagonal, &cadd(d(origin, mi), d(origin, mi)));
                for j in i + 1..4 {
                    let mj = members[j + 1];
                    mixed = cadd(&mixed, &csub(&cadd(d(origin, mi), d(origin, mj)), d(mi, mj)));
                }
            }
            let over = |z: &C<T>, k: i64| cscale(z, &(self.prototype.one() / &self.prototype.from_i64(k)));
            let pole = cadd(&csub(&over(&masses, 1920), &over(&diagonal, 5760)), &over(&mixed, 11520));
            let index = geometry.uv as usize;
            self.values[index] = [self.zero.clone(), self.zero.clone(), self.zero.clone(), pole];
            if let Some(jet) = plan.jet.as_ref() {
                let slope = over(&self.one, 1920);
                for order in 1..jet.len {
                    let digits = jet.digits(order);
                    let first = digits.iter().sum::<usize>() == 1
                        && jet.variables.iter().zip(&digits).any(|(&(line, _), &d)| d == 1 && members.contains(&line));
                    let value = if first { slope.clone() } else { self.zero.clone() };
                    self.values_jet[order - 1][index] = [self.zero.clone(), self.zero.clone(), self.zero.clone(), value];
                }
            }
        }
    }

    /// Taylor orders of a Gram-free pentagon's entries in the jet's squared
    /// masses: the inverse `X^-1` of its modified Cayley matrix `X = [[2 m0^2,
    /// f^T], [f, Z]]`, the sums of its entries and the products `adjadj`.
    /// `X` is linear in each squared mass (`Z` holds none), `X(delta) = X0 +
    /// sum_v delta_v X_v` with `X_v` only in row and column 0, so
    /// `X^-1_o = -X0^-1 sum_v X_v X^-1_(o - e_v)`; the sums are linear in
    /// `X^-1` and the `adjadj` entries products of two of its entries.
    fn dd_pentagon_jets(&mut self, subset: &Subset, jet: &Jet) {
        let geometry = subset.pentagon.unwrap();
        if geometry.dd_rank < 0 {
            return;
        }
        let members = &subset.members;
        let origin = members[0];
        let xinv = geometry.xinv as usize;
        // X_v, 5x5, per variable (row and column 0 only).
        let derivatives: Vec<Vec<T>> = jet
            .variables
            .iter()
            .map(|&(line, _)| {
                let mut x = vec![self.prototype.zero(); 25];
                if origin == line {
                    x[0] = self.prototype.from_usize(2);
                }
                for i in 0..4 {
                    let df = self.f_derivative(origin, members[i + 1], line);
                    x[i + 1] = df.clone();
                    x[(i + 1) * 5] = df;
                }
                x
            })
            .collect();
        if derivatives.iter().flatten().all(|value| value.is_zero()) {
            return;
        }
        let order0: Vec<C<T>> = self.geometry[xinv..xinv + 25].to_vec();
        let mut orders: Vec<Vec<C<T>>> = vec![order0.clone()];
        for order in 1..jet.len {
            // m = sum_v X_v X^-1_(o - e_v).
            let mut m = vec![self.zero.clone(); 25];
            for (v, x) in derivatives.iter().enumerate() {
                let lower = jet.lower[v][order];
                if lower == Jet::NONE {
                    continue;
                }
                let previous = &orders[lower as usize];
                for i in 0..5 {
                    for j in 0..5 {
                        let mut value = m[i * 5 + j].clone();
                        for k in 0..5 {
                            if !x[i * 5 + k].is_zero() {
                                value = cadd(&value, &cscale(&previous[k * 5 + j], &x[i * 5 + k]));
                            }
                        }
                        m[i * 5 + j] = value;
                    }
                }
            }
            let mut next = vec![self.zero.clone(); 25];
            for i in 0..5 {
                for j in 0..5 {
                    let mut value = self.zero.clone();
                    for k in 0..5 {
                        value = csub(&value, &cmul(&order0[i * 5 + k], &m[k * 5 + j]));
                    }
                    next[i * 5 + j] = value;
                }
            }
            orders.push(next);
        }
        let sums = geometry.sums as usize;
        let adjadj = geometry.adjadj as usize;
        for order in 1..jet.len {
            let x = &orders[order];
            for (i, value) in x.iter().enumerate() {
                self.geometry_jet[order - 1][xinv + i] = value.clone();
            }
            let mut column = self.zero.clone();
            for m in 1..=4 {
                column = cadd(&column, &x[5 * m]);
            }
            self.geometry_jet[order - 1][sums] = column;
            for k in 1..=4 {
                let mut row = self.zero.clone();
                for m in 0..5 {
                    row = cadd(&row, &x[5 * k + m]);
                }
                self.geometry_jet[order - 1][sums + k] = row;
            }
            for slot in 0..64 {
                self.geometry_jet[order - 1][adjadj + slot] = self.zero.clone();
            }
        }
        // adjadj_(kmi) = X^-1_0m X^-1_ik - X^-1_im X^-1_0k, a product: order c
        // collects the orders (a, b) with a + b = c.
        for a in 0..jet.len {
            for &(b, c) in &jet.sums[a] {
                let c = c as usize;
                if c == 0 {
                    continue;
                }
                let (x, y) = (&orders[a], &orders[b as usize]);
                for k in 1..=4 {
                    for i in 1..=4 {
                        for m in 1..=4 {
                            let value = csub(&cmul(&x[m], &y[5 * i + k]), &cmul(&x[5 * i + m], &y[k]));
                            let index = adjadj + 16 * (k - 1) + 4 * (m - 1) + (i - 1);
                            self.geometry_jet[c - 1][index] = cadd(&self.geometry_jet[c - 1][index], &value);
                        }
                    }
                }
            }
        }
        for order in 1..jet.len {
            for k in 1..=4 {
                for i in 1..=4 {
                    let mut total = self.zero.clone();
                    for m in (1..=4).filter(|&m| m != k) {
                        total = cadd(&total, &self.geometry_jet[order - 1][adjadj + 16 * (k - 1) + 4 * (m - 1) + (i - 1)]);
                    }
                    self.geometry_jet[order - 1][sums + 5 + 4 * (k - 1) + (i - 1)] = total;
                }
            }
        }
    }

    /// `d f / d delta` of `f_member = d(origin, member) - m_member^2 + m_origin^2`.
    fn f_derivative(&self, origin: usize, member: usize, dotted: usize) -> T {
        let mut value = self.prototype.zero();
        if origin == dotted {
            value += &self.prototype.one();
        }
        if member == dotted {
            value -= &self.prototype.one();
        }
        value
    }

    /// Taylor orders `1..K` of every mass-dependent geometry entry. The
    /// dotted squared mass `m_d^2 + delta` enters `m0^2`, `f`, the Cayley
    /// matrices of pentagons, the six-point `f` row and relation constants.
    #[inline(never)]
    fn geometry_jets(&mut self) -> Result<(), String> {
        let plan = self.plan.clone();
        match plan.jet.as_ref() {
            None => Ok(()),
            Some(jet) => match jet.univariate() {
                Some(k_len) => self.geometry_jets_univariate(jet.variables[0].0, k_len),
                None => self.geometry_jets_multivariate(jet),
            },
        }
    }

    /// [`Self::geometry_jets`] for one variable, the squared mass of `dotted`.
    fn geometry_jets_univariate(&mut self, dotted: usize, k_len: usize) -> Result<(), String> {
        let plan = self.plan.clone();
        let n = plan.settings.propagators;
        for order in &mut self.geometry_jet {
            for value in order.iter_mut().take(plan.geometry_count) {
                *value = self.zero.clone();
            }
        }
        let real = |value: T| C::new(value, self.prototype.zero());
        for relation in &plan.relations {
            // w(delta) = w0 / (1 + t delta), t = sum_j w0_j df_j.
            let base = relation.weights as usize;
            let origin = relation.members[0];
            let mut t = self.zero.clone();
            for (j, &member) in relation.members.iter().enumerate().skip(1) {
                let df = self.f_derivative(origin, member, dotted);
                t = cadd(&t, &cscale(&self.geometry[base + j], &df));
            }
            let minus_t = csub(&self.zero, &t);
            for j in 0..relation.members.len() {
                let mut value = self.geometry[base + j].clone();
                for order in 0..k_len - 1 {
                    value = cmul(&value, &minus_t);
                    self.geometry_jet[order][base + j] = value.clone();
                }
            }
        }
        for subset in &plan.subsets {
            let members = &subset.members;
            let origin = members[0];
            match subset.kind {
                SubsetKind::Pv => {
                    let geometry = subset.pv.unwrap();
                    if origin == dotted {
                        self.geometry_jet[0][geometry.m0 as usize] = self.one.clone();
                    }
                    let mut df = Vec::with_capacity(geometry.n);
                    for i in 0..geometry.n {
                        let value = self.f_derivative(origin, members[i + 1], dotted);
                        self.geometry_jet[0][geometry.f as usize + i] = real(value.clone());
                        df.push(value);
                    }
                    // A lightlike bubble has no Gram inverse (its closed
                    // forms supply its jets).
                    if subset.coefficient_rank >= 1 && geometry.n > 0 && !subset.lightlike {
                        for j in 0..geometry.n {
                            let mut zf = self.zero.clone();
                            for i in 0..geometry.n {
                                let zinv = &self.geometry[geometry.zinv as usize + j * geometry.n + i];
                                zf = cadd(&zf, &cscale(zinv, &df[i]));
                            }
                            self.geometry_jet[0][geometry.zf as usize + j] = zf;
                        }
                    }
                }
                SubsetKind::Pentagon => {
                    let geometry = subset.pentagon.unwrap();
                    let local = members.iter().position(|&m| m == dotted);
                    // R(delta) = R0 - delta E, E_ij = [i=d] + [j=d]:
                    // b_k = R0^-1 E b_(k-1).
                    if let Some(local) = local {
                        let mut previous: Vec<C<T>> =
                            (0..5).map(|i| self.geometry[geometry.b as usize + i].clone()).collect();
                        for order in 0..k_len - 1 {
                            let mut sum = self.zero.clone();
                            for value in &previous {
                                sum = cadd(&sum, value);
                            }
                            for i in 0..5 {
                                for j in 0..5 {
                                    let (mi, mj) = (members[i], members[j]);
                                    self.matrix[i * 5 + j] = csub(
                                        &csub(&self.distances[mi * n + mj], &self.masses[mi]),
                                        &self.masses[mj],
                                    );
                                }
                                self.rhs[i] = previous[local].clone();
                                if i == local {
                                    self.rhs[i] = cadd(&self.rhs[i], &sum);
                                }
                            }
                            solve_in_place(&mut self.matrix[..25], &mut self.rhs[..5], 5, 1)
                                .ok_or_else(|| "singular pentagon Cayley jet system".to_string())?;
                            for i in 0..5 {
                                previous[i] = self.rhs[i].clone();
                                self.geometry_jet[order][geometry.b as usize + i] = previous[i].clone();
                            }
                        }
                    }
                    if geometry.epsilon != NO_GEOMETRY {
                        // The (D - 4) terms' weights (`PentagonGeometry::epsilon`),
                        // at the jet's one order: b_1 = R0^-1 E b = b_a b + B R0^-1 e_a
                        // gives 2 B R0^-1 e_a, and 2 X^-1_k0 from the Gram-free part.
                        // Without an IR-exposed member (`pentagon_ir_exposed`) the
                        // terms vanish (they would only add rounding).
                        let e = geometry.epsilon as usize;
                        for i in 0..9 {
                            self.geometry_jet[0][e + i] = self.zero.clone();
                        }
                        let exposed = self.pentagon_ir_exposed(&members).is_some();
                        if let (Some(local), 2, true) = (local, k_len, exposed) {
                            let ba = self.geometry[geometry.b as usize + local].clone();
                            for i in 0..5 {
                                let product = cmul(&ba, &self.geometry[geometry.b as usize + i]);
                                let value = csub(&self.geometry_jet[0][geometry.b as usize + i], &product);
                                self.geometry_jet[0][e + i] = cadd(&value, &value);
                            }
                            if geometry.dd_rank >= 1 {
                                for k in 1..=4 {
                                    let x = self.geometry[geometry.xinv as usize + 5 * k].clone();
                                    self.geometry_jet[0][e + 4 + k] = cadd(&x, &x);
                                }
                            }
                        }
                    }
                    if subset.moment_rank >= 1 {
                        for mu in 0..4 {
                            let mut a = self.zero.clone();
                            for j in 0..4 {
                                let df = self.f_derivative(origin, members[j + 1], dotted);
                                let w = &self.geometry[geometry.w as usize + 4 * mu + j];
                                a = csub(&a, &cscale(w, &df));
                            }
                            self.geometry_jet[0][geometry.a as usize + mu] = a;
                        }
                    }
                }
                SubsetKind::Hexagon => {
                    // A(delta) = A0 + delta A1, A1 only in the f row:
                    // X_k = -A0^-1 A1 X_(k-1) = y (-a1 . X_(k-1)), y = A0^-1 e_4,
                    // over the six members the lane's system chose (a
                    // seven-point lane's dropped member keeps weight zero).
                    let weights = subset.hexagon.unwrap() as usize;
                    let size = members.len();
                    let chosen = self.hexagon_choice(weights, size);
                    let origin = members[chosen[0]];
                    let slot = |column: usize, c: usize| weights + size * column + chosen[c];
                    let a1: Vec<T> = (0..5)
                        .map(|c| self.f_derivative(origin, members[chosen[c + 1]], dotted))
                        .collect();
                    if a1.iter().all(|value| value.is_zero()) {
                        continue;
                    }
                    for column in 0..5 {
                        let member = members[chosen[column + 1]];
                        for mu in 0..4 {
                            self.matrix[mu * 5 + column] =
                                csub(&self.shifts[member][mu], &self.shifts[origin][mu]);
                        }
                        self.matrix[4 * 5 + column] = cadd(
                            &csub(&self.distances[origin * n + member], &self.masses[member]),
                            &self.masses[origin],
                        );
                    }
                    for row in 0..5 {
                        self.rhs[row] = if row == 4 { self.one.clone() } else { self.zero.clone() };
                    }
                    solve_in_place(&mut self.matrix[..25], &mut self.rhs[..5], 5, 1)
                        .ok_or_else(|| "singular six-point jet system".to_string())?;
                    let y: Vec<C<T>> = self.rhs[..5].to_vec();
                    for order in 0..k_len - 1 {
                        for column in 0..5 {
                            let mut r = self.zero.clone();
                            for c in 0..5 {
                                let previous = if order == 0 {
                                    &self.geometry[slot(column, c + 1)]
                                } else {
                                    &self.geometry_jet[order - 1][slot(column, c + 1)]
                                };
                                r = csub(&r, &cscale(previous, &a1[c]));
                            }
                            let mut sum = self.zero.clone();
                            for i in 0..5 {
                                let value = cmul(&y[i], &r);
                                sum = cadd(&sum, &value);
                                self.geometry_jet[order][slot(column, i + 1)] = value;
                            }
                            self.geometry_jet[order][slot(column, 0)] = csub(&self.zero, &sum);
                        }
                    }
                }
                SubsetKind::Relation(_) | SubsetKind::Homogeneous(_) => {}
            }
        }
        let jet = plan.jet.as_ref().expect("a jet");
        for subset in plan.subsets.iter().filter(|subset| matches!(subset.kind, SubsetKind::Pentagon)) {
            self.dd_pentagon_jets(subset, jet);
        }
        Ok(())
    }

    /// [`Self::geometry_jets`] for several variables `v`, the squared masses
    /// of `line_v`. Every mass-dependent entry is linear in them, or solves a
    /// system linear in them, `(A0 + sum_v delta_v A_v) X = c`, whose orders
    /// are `X_o = -A0^-1 sum_v A_v X_(o - e_v)`: one variable's formulas of
    /// [`Self::geometry_jets_univariate`], summed over the variables an order
    /// lowers.
    fn geometry_jets_multivariate(&mut self, jet: &Jet) -> Result<(), String> {
        let plan = self.plan.clone();
        let n = plan.settings.propagators;
        let variables = jet.variables.len();
        for order in &mut self.geometry_jet {
            for value in order.iter_mut().take(plan.geometry_count) {
                *value = self.zero.clone();
            }
        }
        let real = |value: T| C::new(value, self.prototype.zero());
        // The order e_v of each variable.
        let first: Vec<usize> = (0..variables).map(|v| jet.raise[v][0] as usize).collect();
        for relation in &plan.relations {
            // w(delta) = w0 / (1 + sum_v t_v delta_v), t_v = sum_j w0_j df_j(v):
            // w_o = -sum_v t_v w_(o - e_v).
            let base = relation.weights as usize;
            let origin = relation.members[0];
            let t: Vec<C<T>> = jet
                .variables
                .iter()
                .map(|&(line, _)| {
                    let mut t = self.zero.clone();
                    for (j, &member) in relation.members.iter().enumerate().skip(1) {
                        let df = self.f_derivative(origin, member, line);
                        t = cadd(&t, &cscale(&self.geometry[base + j], &df));
                    }
                    t
                })
                .collect();
            for j in 0..relation.members.len() {
                for order in 1..jet.len {
                    let mut value = self.zero.clone();
                    for (v, t) in t.iter().enumerate() {
                        let lower = jet.lower[v][order];
                        if lower == Jet::NONE {
                            continue;
                        }
                        let previous =
                            if lower == 0 { &self.geometry[base + j] } else { &self.geometry_jet[lower as usize - 1][base + j] };
                        value = csub(&value, &cmul(previous, t));
                    }
                    self.geometry_jet[order - 1][base + j] = value;
                }
            }
        }
        for subset in &plan.subsets {
            let members = &subset.members;
            let origin = members[0];
            match subset.kind {
                SubsetKind::Pv => {
                    let geometry = subset.pv.unwrap();
                    for (v, &(line, _)) in jet.variables.iter().enumerate() {
                        let order = first[v] - 1;
                        if origin == line {
                            self.geometry_jet[order][geometry.m0 as usize] = self.one.clone();
                        }
                        let mut df = Vec::with_capacity(geometry.n);
                        for i in 0..geometry.n {
                            let value = self.f_derivative(origin, members[i + 1], line);
                            self.geometry_jet[order][geometry.f as usize + i] = real(value.clone());
                            df.push(value);
                        }
                        // A lightlike bubble has no Gram inverse (its closed
                        // forms supply its jets).
                        if subset.coefficient_rank >= 1 && geometry.n > 0 && !subset.lightlike {
                            for j in 0..geometry.n {
                                let mut zf = self.zero.clone();
                                for i in 0..geometry.n {
                                    let zinv = &self.geometry[geometry.zinv as usize + j * geometry.n + i];
                                    zf = cadd(&zf, &cscale(zinv, &df[i]));
                                }
                                self.geometry_jet[order][geometry.zf as usize + j] = zf;
                            }
                        }
                    }
                }
                SubsetKind::Pentagon => {
                    let geometry = subset.pentagon.unwrap();
                    let locals: Vec<Option<usize>> =
                        jet.variables.iter().map(|&(line, _)| members.iter().position(|&m| m == line)).collect();
                    // R(delta) = R0 - sum_v delta_v E_v, (E_v)_ij = [i=d_v] + [j=d_v]:
                    // b_o = R0^-1 sum_v E_v b_(o - e_v).
                    for order in 1..jet.len {
                        let mut contributes = false;
                        for i in 0..5 {
                            self.rhs[i] = self.zero.clone();
                        }
                        for (v, local) in locals.iter().enumerate() {
                            let (Some(local), lower) = (*local, jet.lower[v][order]) else {
                                continue;
                            };
                            if lower == Jet::NONE {
                                continue;
                            }
                            contributes = true;
                            let previous: Vec<C<T>> = (0..5)
                                .map(|i| {
                                    if lower == 0 {
                                        self.geometry[geometry.b as usize + i].clone()
                                    } else {
                                        self.geometry_jet[lower as usize - 1][geometry.b as usize + i].clone()
                                    }
                                })
                                .collect();
                            let mut sum = self.zero.clone();
                            for value in &previous {
                                sum = cadd(&sum, value);
                            }
                            for i in 0..5 {
                                let mut e = previous[local].clone();
                                if i == local {
                                    e = cadd(&e, &sum);
                                }
                                self.rhs[i] = cadd(&self.rhs[i], &e);
                            }
                        }
                        if !contributes {
                            continue;
                        }
                        for i in 0..5 {
                            for j in 0..5 {
                                let (mi, mj) = (members[i], members[j]);
                                self.matrix[i * 5 + j] =
                                    csub(&csub(&self.distances[mi * n + mj], &self.masses[mi]), &self.masses[mj]);
                            }
                        }
                        solve_in_place(&mut self.matrix[..25], &mut self.rhs[..5], 5, 1)
                            .ok_or_else(|| "singular pentagon Cayley jet system".to_string())?;
                        for i in 0..5 {
                            self.geometry_jet[order - 1][geometry.b as usize + i] = self.rhs[i].clone();
                        }
                    }
                    if subset.moment_rank >= 1 {
                        for (v, &(line, _)) in jet.variables.iter().enumerate() {
                            for mu in 0..4 {
                                let mut a = self.zero.clone();
                                for j in 0..4 {
                                    let df = self.f_derivative(origin, members[j + 1], line);
                                    let w = &self.geometry[geometry.w as usize + 4 * mu + j];
                                    a = csub(&a, &cscale(w, &df));
                                }
                                self.geometry_jet[first[v] - 1][geometry.a as usize + mu] = a;
                            }
                        }
                    }
                }
                SubsetKind::Hexagon => {
                    // A(delta) = A0 + sum_v delta_v A_v, A_v only in the f row:
                    // X_o = y (-sum_v a_v . X_(o - e_v)), y = A0^-1 e_4, over
                    // the lane's chosen six members (as the univariate case).
                    let weights = subset.hexagon.unwrap() as usize;
                    let size = members.len();
                    let chosen = self.hexagon_choice(weights, size);
                    let origin = members[chosen[0]];
                    let slot = |column: usize, c: usize| weights + size * column + chosen[c];
                    let a1: Vec<Vec<T>> = jet
                        .variables
                        .iter()
                        .map(|&(line, _)| (0..5).map(|c| self.f_derivative(origin, members[chosen[c + 1]], line)).collect())
                        .collect();
                    if a1.iter().flatten().all(|value| value.is_zero()) {
                        continue;
                    }
                    for column in 0..5 {
                        let member = members[chosen[column + 1]];
                        for mu in 0..4 {
                            self.matrix[mu * 5 + column] = csub(&self.shifts[member][mu], &self.shifts[origin][mu]);
                        }
                        self.matrix[4 * 5 + column] =
                            cadd(&csub(&self.distances[origin * n + member], &self.masses[member]), &self.masses[origin]);
                    }
                    for row in 0..5 {
                        self.rhs[row] = if row == 4 { self.one.clone() } else { self.zero.clone() };
                    }
                    solve_in_place(&mut self.matrix[..25], &mut self.rhs[..5], 5, 1)
                        .ok_or_else(|| "singular six-point jet system".to_string())?;
                    let y: Vec<C<T>> = self.rhs[..5].to_vec();
                    for order in 1..jet.len {
                        for column in 0..5 {
                            let mut r = self.zero.clone();
                            for (v, a1) in a1.iter().enumerate() {
                                let lower = jet.lower[v][order];
                                if lower == Jet::NONE {
                                    continue;
                                }
                                for c in 0..5 {
                                    let index = slot(column, c + 1);
                                    let previous = if lower == 0 {
                                        &self.geometry[index]
                                    } else {
                                        &self.geometry_jet[lower as usize - 1][index]
                                    };
                                    r = csub(&r, &cscale(previous, &a1[c]));
                                }
                            }
                            let mut sum = self.zero.clone();
                            for i in 0..5 {
                                let value = cmul(&y[i], &r);
                                sum = cadd(&sum, &value);
                                self.geometry_jet[order - 1][slot(column, i + 1)] = value;
                            }
                            self.geometry_jet[order - 1][slot(column, 0)] = csub(&self.zero, &sum);
                        }
                    }
                }
                SubsetKind::Relation(_) | SubsetKind::Homogeneous(_) => {}
            }
        }
        for subset in plan.subsets.iter().filter(|subset| matches!(subset.kind, SubsetKind::Pentagon)) {
            self.dd_pentagon_jets(subset, jet);
        }
        Ok(())
    }

    /// Inverse of the modified Cayley matrix `R_ij = d_ij - m_i^2 - m_j^2`.
    fn cayley_inverse(&mut self, mask: SubsetMask) -> Result<Vec<C<T>>, String> {
        if let Some(inverse) = self.rinv_memo.get(&mask) {
            return Ok(inverse.clone());
        }
        let n = self.plan.settings.propagators;
        let members: Vec<usize> = (0..n).filter(|&i| mask & (1 << i) != 0).collect();
        let size = members.len();
        let mut matrix = vec![self.zero.clone(); size * size];
        let mut inverse = vec![self.zero.clone(); size * size];
        for i in 0..size {
            for j in 0..size {
                matrix[i * size + j] = csub(
                    &csub(&self.distances[members[i] * n + members[j]], &self.masses[members[i]]),
                    &self.masses[members[j]],
                );
            }
            inverse[i * size + i] = self.one.clone();
        }
        // The inputs' rounding moves the relative determinant |det| /
        // prod_i ||row_i|| by at most sum_i ||delta row_i|| / ||row_i|| to
        // first order, with each entry's rounding taken as that of its
        // invariant (`invariant_size`, the cancellation of the shifts it
        // comes from) and of its masses.
        let mut floor = self.prototype.zero();
        for i in 0..size {
            let (mut row, mut delta) = (self.prototype.zero(), self.prototype.zero());
            for j in 0..size {
                let (a, b) = (members[i], members[j]);
                row += &cnorm2(&matrix[i * size + j]);
                let entry = cnorm2(&self.distances[a * n + b]).sqrt()
                    + &self.invariant_size(a, b)
                    + &cnorm2(&self.masses[a]).sqrt()
                    + &cnorm2(&self.masses[b]).sqrt();
                delta += &(entry.clone() * &entry);
            }
            if !row.is_zero() {
                floor += &(delta.sqrt() / &row.sqrt());
            }
        }
        let floor = floor * &self.input_rounding;
        let quality = solve_in_place(&mut matrix, &mut inverse, size, size)
            .ok_or_else(|| format!("singular Cayley matrix for {members:?}"));
        if quality.is_err() {
            // Exactly singular pivot: conditioning zero.
            self.failed_condition = Some(0.0);
        }
        let quality = quality?;
        if quality.relative_determinant < self.stability_threshold {
            self.failed_condition = Some(quality.relative_determinant.to_f64());
            return Err(format!(
                "ill-conditioned Cayley matrix for {members:?}: relative determinant {:e}",
                quality.relative_determinant
            ));
        }
        // Singular to the inputs' rounding (a threshold bubble from binary128
        // inputs at 256 bits, boosted or not): the inverse would resolve
        // their rounding, not their kinematics, whatever the stability
        // threshold.
        if quality.relative_determinant <= floor {
            self.failed_condition = Some(quality.relative_determinant.to_f64());
            return Err(format!(
                "Cayley matrix for {members:?} singular to the inputs' rounding: relative determinant {:e}",
                quality.relative_determinant
            ));
        }
        self.rinv_memo.insert(mask, inverse.clone());
        Ok(inverse)
    }

    /// Unit-dimension scalar with propagator powers `powers` (packed fields of
    /// `ibp_field_bits(n)` bits each, see `ibp_power`),
    /// reduced to the lane's masters by Eq. (19) of hep-ph/0303184, as in
    /// the validated symbolic `ibp.rs`:
    /// `(v_l - 1) J(v) = sum_i Rinv_li [-(5-|v|-2eps) J(w) + sum_j w_j J(w-e_i+e_j)]`,
    /// `w = v - e_l`. Every child has a smaller total power.
    ///
    /// Each value is memoized with a running estimate of its rounding error
    /// ([`Self::ibp_child`], in units of the working precision): the masters
    /// and closed forms carry their size, and each step adds its own
    /// rounding (the size of every product it sums) and its children's
    /// errors times their coefficients. `J(w)` enters every term of a Cayley
    /// step, so its error enters once, with the sum of its coefficients. The
    /// estimate over the value's size, the recursion's amplification of
    /// rounding, is held against the threshold (`ibp_gate`), as the other
    /// gates hold theirs: where the rows of the Cayley inverse are large and
    /// their terms cancel, the loss compounds with every dot. A line tripled
    /// in a collinear pair of a box, whose Cayley matrix holds its gate at a
    /// relative determinant of 4e-9, came back 9e-2 off in binary64; the
    /// estimate is 8e16 there (8e14 measured), 2e10 with the line doubled
    /// (3e8), and at most 1e8 for the Coulomb partial fractions of two onia
    /// at four dots (below 1e5).
    fn ibp(&mut self, powers: u64) -> Result<L4<T>, String> {
        self.ibp_child(powers).map(|(value, _)| value)
    }

    /// `ibp(powers)` and its estimated rounding error, in units of the
    /// working precision.
    fn ibp_child(&mut self, powers: u64) -> Result<(L4<T>, T), String> {
        if let Some(memo) = self.ibp_memo.get(&powers) {
            return Ok(memo.clone());
        }
        let n = self.plan.settings.propagators;
        let bits = self.ibp_bits;
        let power = |packed: u64, i: usize| ibp_power(packed, bits, i);
        let mask: SubsetMask = (0..n).filter(|&i| power(powers, i) > 0).fold(0, |m, i| m | (1 << i));
        if mask == 0 {
            return Ok((lzero(&self.zero), self.prototype.zero()));
        }
        let Some(l) = (0..n).find(|&i| power(powers, i) > 1) else {
            let subset = self
                .plan
                .subsets
                .iter()
                .find(|subset| subset.mask == mask && subset.master.is_some())
                .ok_or_else(|| format!("no master for subset {mask:#b}"))?;
            let value = self.values[subset.master.unwrap() as usize].clone();
            let error = lsize(&value);
            return Ok((value, error));
        };
        let total: u64 = (0..n).map(|i| power(powers, i)).sum();
        let active: Vec<usize> = (0..n).filter(|&i| power(powers, i) > 0).collect();
        // IR-singular bases with closed forms (Coulomb-exchange partial
        // fractions and dotted plans reach them) take precedence whenever
        // their own test holds. Their Cayley matrix is singular to the
        // inputs' rounding, so its inverse must not be used, whatever the
        // stability threshold (a threshold of zero would accept it).
        if let Some(value) = self.singular_ibp_base(&active, powers) {
            let error = lsize(&value);
            self.ibp_memo.insert(powers, (value.clone(), error.clone()));
            return Ok((value, error));
        }
        // A soft line k (massless, every other member on shell against it:
        // R_jk = d_jk - m_j^2 = 0 to the inputs' rounding) empties row k of
        // the Cayley matrix, and the IBP identity of (l + r_k) reads
        // [(D - |v|) - v_k] J(v) = sum_(j != k) v_j J(v + e_j - e_k):
        // it lowers v_k, so it ends at the pinch of k, with no inverse.
        // Its factor 4 - |v| - v_k - 2 eps vanishes at D = 4 only for a
        // bubble of total power 3 whose soft line is undotted, the on-shell
        // or scaleless closed forms above.
        if let Some(k) = self.soft_line(&active) {
            let c0 = 4 - total as i64 - power(powers, k) as i64;
            if c0 != 0 {
                let mut sum = lzero(&self.zero);
                let mut error = self.prototype.zero();
                for &j in active.iter().filter(|&&j| j != k) {
                    let child = powers + ibp_unit(bits, j) - ibp_unit(bits, k);
                    let (value, child_error) = self.ibp_child(child)?;
                    let weight = self.prototype.from_usize(power(powers, j) as usize);
                    error += &(weight.clone() * &(child_error + &lsize(&value)));
                    lfma(&mut sum, &C::new(weight, self.prototype.zero()), &value);
                }
                // 1 / (c0 - 2 eps) moves each slot by at most 1 + 2 / |c0|.
                let mut scale = self.prototype.one() / &self.prototype.from_i64(c0.abs());
                scale = scale.clone() + &(scale.clone() * &scale * &self.prototype.from_usize(2));
                let error = error * &scale;
                div_dimension(&mut sum, &(self.prototype.one() / &self.prototype.from_i64(c0)));
                self.ibp_gate(&active, powers, &sum, &error)?;
                self.ibp_memo.insert(powers, (sum.clone(), error.clone()));
                return Ok((sum, error));
            }
        }
        // A collinear pair a, b of a triangle (massless, lightlike to the
        // inputs' rounding): rows a and b of the Cayley matrix are
        // (0, 0, R_ac) and (0, 0, R_bc), so it is singular (`collinear_ibp`).
        if let Some(triple) = self.collinear_pair(&active) {
            if let Some(memo) = self.collinear_ibp(triple, l, powers)? {
                self.ibp_gate(&active, powers, &memo.0, &memo.1)?;
                self.ibp_memo.insert(powers, memo.clone());
                return Ok(memo);
            }
        }
        let inverse = self.cayley_inverse(mask)?;
        let local_l = active.iter().position(|&i| i == l).unwrap();
        let w = powers - ibp_unit(bits, l);
        let (base, base_error) = self.ibp_child(w)?;
        let a = self.prototype.from_i64(5 - total as i64);
        let mut common = base;
        mul_dimension(&mut common, &a);
        let common: L4<T> = std::array::from_fn(|slot| csub(&self.zero, &common[slot]));
        let common_size = lsize(&common);
        let mut result = lzero(&self.zero);
        let mut error = self.prototype.zero();
        // The coefficients of J(w) over the terms: sum_i Rinv_li (w_i - a),
        // and sum_i Rinv_li for its eps part.
        let (mut base_weight, mut eps_weight) = (self.zero.clone(), self.zero.clone());
        let size = active.len();
        for (local_i, &i) in active.iter().enumerate() {
            let coefficient = &inverse[local_l * size + local_i];
            let magnitude = cnorm2(coefficient).sqrt();
            let mut term = common.clone();
            let mut own = common_size.clone();
            let mut children = self.prototype.zero();
            for &j in &active {
                let wj = power(w, j);
                if wj == 0 {
                    continue;
                }
                let child = w - ibp_unit(bits, i) + ibp_unit(bits, j);
                let (value, child_error) = self.ibp_child(child)?;
                let weight = self.prototype.from_usize(wj as usize);
                own += &(weight.clone() * &lsize(&value));
                if j != i {
                    children += &(weight.clone() * &child_error);
                }
                lfma(&mut term, &C::new(weight, self.prototype.zero()), &value);
            }
            let wi = self.prototype.from_usize(power(w, i) as usize);
            base_weight = cadd(&base_weight, &cscale(coefficient, &(wi - &a)));
            eps_weight = cadd(&eps_weight, coefficient);
            error += &(magnitude * &(children + &own));
            lfma(&mut result, coefficient, &term);
        }
        let two = self.prototype.from_usize(2);
        error += &((cnorm2(&base_weight).sqrt() + &(cnorm2(&eps_weight).sqrt() * &two)) * &base_error);
        let divisor = self.prototype.one() / &self.prototype.from_usize(power(w, l) as usize);
        let result: L4<T> = std::array::from_fn(|slot| cscale(&result[slot], &divisor));
        let error = error * &divisor;
        self.ibp_gate(&active, powers, &result, &error)?;
        self.ibp_memo.insert(powers, (result.clone(), error.clone()));
        Ok((result, error))
    }

    /// Holds an IBP value's estimated rounding `error` (in units of the
    /// working precision) against the threshold: refused (`Unstable`) when
    /// its size over the error falls below it.
    fn ibp_gate(&mut self, active: &[usize], powers: u64, value: &L4<T>, error: &T) -> Result<(), String> {
        if error.is_zero() {
            return Ok(());
        }
        let estimate = lsize(value) / error;
        if estimate < self.stability_threshold {
            self.failed_condition = Some(estimate.to_f64());
            return Err(format!(
                "IBP recursion of {active:?} at powers {powers:#x} amplifies rounding by {:e} (estimate {estimate:e})",
                self.prototype.one() / &estimate
            ));
        }
        Ok(())
    }

    /// A soft line of `active` (two members at least): massless, with every
    /// other member on shell against it, `d_jk = m_j^2` to the inputs'
    /// rounding (`singular_ibp_base`'s on-shell test), so that row `k` of
    /// the Cayley matrix `R_jk = d_jk - m_j^2 - m_k^2` vanishes.
    fn soft_line(&self, active: &[usize]) -> Option<usize> {
        if active.len() < 2 {
            return None;
        }
        let n = self.plan.settings.propagators;
        let massless = |z: &C<T>| z.re.is_zero() && z.im.is_zero();
        active.iter().copied().find(|&k| {
            massless(&self.masses[k])
                && active.iter().filter(|&&j| j != k).all(|&j| {
                    let m2 = &self.masses[j];
                    let gap = cnorm2(&csub(&self.distances[j * n + k], m2)).sqrt();
                    gap <= (cnorm2(m2).sqrt() + &self.invariant_size(j, k)) * &self.input_rounding
                })
        })
    }

    /// Whether `a`, `b` form a threshold bubble: equal real positive squared
    /// masses and `d_ab = 4 m^2`, both to the inputs' rounding.
    fn threshold_pair(&self, a: usize, b: usize) -> bool {
        let n = self.plan.settings.propagators;
        let (ma, mb) = (&self.masses[a], &self.masses[b]);
        if !ma.im.is_zero() || !mb.im.is_zero() || !(ma.re > ma.re.zero()) {
            return false;
        }
        let scale = cnorm2(ma).sqrt() + &cnorm2(mb).sqrt();
        if cnorm2(&csub(ma, mb)).sqrt() > scale.clone() * &self.input_rounding {
            return false;
        }
        let four = cscale(ma, &self.prototype.from_usize(4));
        let gap = cnorm2(&csub(&self.distances[a * n + b], &four)).sqrt();
        gap <= (scale * &self.prototype.from_usize(2) + &self.invariant_size(a, b)) * &self.input_rounding
    }

    /// The masses `(m_a, m_b)` of a threshold bubble of unequal masses:
    /// real positive squared masses that differ beyond the inputs' rounding
    /// (equal ones are [`Self::threshold_pair`]'s), with
    /// `d_ab = (m_a + m_b)^2` to the inputs' rounding (two bound states of
    /// unequal constituents, such as a B_c pair, put each heavy-quark pair
    /// there). The tolerance is [`Self::threshold_pair`]'s: the rounding of
    /// `d_ab`'s inputs and of both squared masses, which moves
    /// `(m_a + m_b)^2 = m_a^2 + m_b^2 + 2 m_a m_b` by at most twice their sum.
    fn unequal_threshold_pair(&self, a: usize, b: usize) -> Option<(T, T)> {
        let n = self.plan.settings.propagators;
        let (ma, mb) = (&self.masses[a], &self.masses[b]);
        let zero = self.prototype.zero();
        if !ma.im.is_zero() || !mb.im.is_zero() || !(ma.re > zero) || !(mb.re > zero) {
            return None;
        }
        let scale = cnorm2(ma).sqrt() + &cnorm2(mb).sqrt();
        if cnorm2(&csub(ma, mb)).sqrt() <= scale.clone() * &self.input_rounding {
            return None;
        }
        let (ra, rb) = (ma.re.clone().sqrt(), mb.re.clone().sqrt());
        let sum = ra.clone() + &rb;
        let threshold = C::new(sum.clone() * &sum, zero);
        let gap = cnorm2(&csub(&self.distances[a * n + b], &threshold)).sqrt();
        let tolerance = (scale * &self.prototype.from_usize(2) + &self.invariant_size(a, b)) * &self.input_rounding;
        (gap <= tolerance).then_some((ra, rb))
    }

    /// A collinear pair of a triangle `active`: two massless members `a`, `b`
    /// whose invariant vanishes to the inputs' rounding, with the third line
    /// `c`, as `(a, b, c)`. (A soft line, which a massless triangle with two
    /// lightlike legs has, comes first.)
    fn collinear_pair(&self, active: &[usize]) -> Option<(usize, usize, usize)> {
        let &[x, y, w] = active else {
            return None;
        };
        let n = self.plan.settings.propagators;
        let massless = |z: &C<T>| z.re.is_zero() && z.im.is_zero();
        [(x, y, w), (x, w, y), (y, w, x)].into_iter().find(|&(a, b, _)| {
            massless(&self.masses[a])
                && massless(&self.masses[b])
                && cnorm2(&self.distances[a * n + b]).sqrt() <= self.invariant_size(a, b) * &self.input_rounding
        })
    }

    /// `J(v)` of a triangle with a collinear pair `(a, b)` and third line `c`
    /// (`collinear_pair`), `v_l >= 2`, or `None` when this relation does not
    /// determine it. With `mu = v - e_l`, `T = |v|` and `Y_i = mu_i J(mu + e_i)`,
    /// the IBP identity of `(l + r_k)` at `mu`, `sum_i R_ki Y_i = rhs_k =
    /// sum_i mu_i J(mu + e_i - e_k) - (D - |mu|) J(mu)`, gives `Y_c` from row
    /// `a` (or `b`) and `R_ca Y_a + R_cb Y_b = u = rhs_c - R_cc Y_c` from row
    /// `c`. The null vector `z = (R_cb, -R_ca, 0)`, `Z = R_cb - R_ca`, makes
    /// the identities' combination at `mu + e_a`
    /// `[(D - T) Z - z_a (mu_a + 1) - z_b mu_b] J(mu + e_a) = z_a (Y_b + Y_c) + z_b W`,
    /// `W = (mu_a + 1) J(mu + 2 e_a - e_b) + mu_c J(mu + e_a + e_c - e_b)`
    /// (a lower power of `b`, down to its pinch), so that
    /// `(Z / mu_a) (A - 2 eps) Y_a = u + R_cb Y_c - R_ca W`, with
    /// `A = [(4 - T) Z - R_cb (mu_a + 1) + R_ca (mu_a + mu_b)] / Z`
    /// (`-2` for a single dot). Symmetric legs (`Z = 0`) or `A = 0` leave it
    /// to the Cayley inverse, which refuses the singular matrix.
    fn collinear_ibp(
        &mut self,
        (a, b, c): (usize, usize, usize),
        l: usize,
        powers: u64,
    ) -> Result<Option<(L4<T>, T)>, String> {
        let n = self.plan.settings.propagators;
        let bits = self.ibp_bits;
        let power = |packed: u64, i: usize| ibp_power(packed, bits, i);
        let unit = |i: usize| ibp_unit(bits, i);
        let entry = |i: usize, j: usize| csub(&csub(&self.distances[i * n + j], &self.masses[i]), &self.masses[j]);
        let (r_ac, r_bc, r_ca, r_cb, r_cc) = (entry(a, c), entry(b, c), entry(c, a), entry(c, b), entry(c, c));
        let z = csub(&r_cb, &r_ca);
        let scale = cnorm2(&r_ca).sqrt() + &cnorm2(&r_cb).sqrt();
        if cnorm2(&z).sqrt() <= scale * &self.input_rounding {
            return Ok(None);
        }
        let mu = powers - unit(l);
        let (mu_a, mu_b, mu_c) = (power(mu, a), power(mu, b), power(mu, c));
        let total = (mu_a + mu_b + mu_c + 1) as i64;
        let prototype = self.prototype.clone();
        let real = move |x: i64| C::new(prototype.from_i64(x), prototype.zero());
        let numerator_a = csub(
            &csub(&cmul(&z, &real(4 - total)), &cmul(&r_cb, &real(mu_a as i64 + 1))),
            &cmul(&r_ca, &real(-((mu_a + mu_b) as i64))),
        );
        let coefficient = cmul(&numerator_a, &cinv(&z));
        if cnorm2(&coefficient).sqrt() <= self.input_rounding.clone() * &self.prototype.from_usize(64) {
            return Ok(None);
        }
        // Its own divisions are not estimated: the value carries its
        // children's largest relative error.
        // rhs_k for k = c and for the better row of a, b.
        let (mut dimension, dimension_error) = self.ibp_child(mu)?;
        let mut relative = relative_error(&dimension, &dimension_error, &self.prototype);
        mul_dimension(&mut dimension, &self.prototype.from_i64(5 - total));
        let row = if cnorm2(&r_ac) >= cnorm2(&r_bc) { a } else { b };
        let mut rhs = [lzero(&self.zero), lzero(&self.zero)];
        for (slot, k) in [row, c].into_iter().enumerate() {
            let mut acc: L4<T> = std::array::from_fn(|s| csub(&self.zero, &dimension[s]));
            for i in [a, b, c] {
                let (value, value_error) = self.ibp_child(mu + unit(i) - unit(k))?;
                relative = max_of(relative, relative_error(&value, &value_error, &self.prototype));
                lfma(&mut acc, &real(power(mu, i) as i64), &value);
            }
            rhs[slot] = acc;
        }
        let r_kc = if row == a { &r_ac } else { &r_bc };
        let mut y_c = lzero(&self.zero);
        lfma(&mut y_c, &cinv(r_kc), &rhs[0]);
        let mut u = rhs[1].clone();
        lfma(&mut u, &csub(&self.zero, &r_cc), &y_c);
        // W: a lower power of b.
        let mut w = lzero(&self.zero);
        let (k1, e1) = self.ibp_child(mu + 2 * unit(a) - unit(b))?;
        lfma(&mut w, &real(mu_a as i64 + 1), &k1);
        let (k2, e2) = self.ibp_child(mu + unit(a) + unit(c) - unit(b))?;
        relative = max_of(relative, relative_error(&k1, &e1, &self.prototype));
        relative = max_of(relative, relative_error(&k2, &e2, &self.prototype));
        lfma(&mut w, &real(mu_c as i64), &k2);
        let mut numerator = u.clone();
        lfma(&mut numerator, &r_cb, &y_c);
        lfma(&mut numerator, &csub(&self.zero, &r_ca), &w);
        // Y_a = (mu_a / Z) numerator / (A - 2 eps).
        let y_a = {
            let mut scaled = lzero(&self.zero);
            lfma(&mut scaled, &cmul(&real(mu_a as i64), &cinv(&z)), &numerator);
            div_dimension_complex(&scaled, &coefficient)
        };
        let mut y_b = u;
        lfma(&mut y_b, &csub(&self.zero, &r_ca), &y_a);
        let y_b: L4<T> = std::array::from_fn(|s| cmul(&y_b[s], &cinv(&r_cb)));
        let (y_l, mu_l) = if l == a {
            (y_a, mu_a)
        } else if l == b {
            (y_b, mu_b)
        } else {
            (y_c, mu_c)
        };
        let inverse = cinv(&real(mu_l as i64));
        let value: L4<T> = std::array::from_fn(|s| cmul(&y_l[s], &inverse));
        let error = max_of(relative, self.prototype.one()) * &lsize(&value);
        Ok(Some((value, error)))
    }

    /// Closed forms of the IR-singular IBP bases (singular Cayley matrix)
    /// that the Coulomb-exchange partial fractions reach, in OneLOop's
    /// normalization (slots `[uv, ir1, ir2, finite]`), first order only:
    /// - a doubled massless tadpole, `int 1/(l^2)^2 = 1/eps_UV - 1/eps_IR`
    ///   (scaleless), and its higher powers, zero;
    /// - a lightlike (or coincident) bubble of equal masses, total power
    ///   `nu >= 3`: at `p^2 = 0` the tadpole
    ///   `int 1/(l^2 - m^2)^nu = (-1)^nu (m^2)^(2 - nu) / ((nu - 1) (nu - 2))`
    ///   (finite, `-1/(2 m^2)` at `nu = 3`; zero for `m = 0`, scaleless);
    /// - a threshold bubble of equal masses, `p^2 = 4 m^2`, total power
    ///   `nu >= 3` (below);
    /// - the on-shell bubble `(q_a - q_b)^2 = m^2` (to the working
    ///   precision's rounding of the inputs, real `m^2 > 0`) with a massless
    ///   partner, from
    ///   `J(a, b) = int 1/((l^2)^a ((l + p)^2 - m^2)^b) = (-1)^(a+b)
    ///   (m^2)^(D/2-a-b) Gamma(a+b-D/2) Gamma(D-2a-b) / (Gamma(b)
    ///   Gamma(D-a-b))` times `(mu^2)^eps / r_Gamma`:
    ///   `J(2, 1) = -(1/eps_IR + ln(mu^2/m^2) - 2) / (2 m^2)` (massless line
    ///   doubled) and `J(1, 2) = (1/eps_IR + ln(mu^2/m^2)) / (2 m^2)`
    ///   (massive line doubled). Both are UV finite; their poles are soft.
    /// `None` for every other configuration.
    fn singular_ibp_base(&self, active: &[usize], powers: u64) -> Option<L4<T>> {
        use oneloop::rust_codegen::runtime::primitives::log;
        let n = self.plan.settings.propagators;
        let bits = self.ibp_bits;
        let power = |i: usize| ibp_power(powers, bits, i);
        let massless = |z: &C<T>| z.re.is_zero() && z.im.is_zero();
        let real = |x: T| C::new(x, self.prototype.zero());
        match active {
            &[d] if power(d) == 2 && massless(&self.masses[d]) => Some([
                self.one.clone(),
                csub(&self.zero, &self.one),
                self.zero.clone(),
                self.zero.clone(),
            ]),
            // Higher powers of a massless tadpole are scaleless without a
            // logarithmic divergence: zero.
            &[d] if massless(&self.masses[d]) => Some(lzero(&self.zero)),
            &[a, b] if power(a) + power(b) >= 3 && {
                // A lightlike (or coincident) bubble of equal masses: its
                // Cayley matrix is singular, and at p^2 = 0, where
                // Delta = m^2 for every Feynman parameter, it is the tadpole of
                // total power nu = nu_a + nu_b,
                // int 1/(l^2 - m^2)^nu = (-1)^nu Gamma(nu - 2 + eps) / Gamma(nu)
                // (m^2)^(2 - nu - eps), finite for nu >= 3:
                // (-1)^nu (m^2)^(2 - nu) / ((nu - 1) (nu - 2)), e.g. -1/(2 m^2)
                // = (1/2) d B0(0; m, m)/d m^2 at nu = 3 (scaleless, hence zero,
                // for m = 0). Equal masses to the inputs' rounding.
                let p2 = &self.distances[a * n + b];
                let scale = cnorm2(&self.masses[a]).sqrt();
                let equal = cnorm2(&csub(&self.masses[a], &self.masses[b])).sqrt()
                    <= (scale.clone() + &cnorm2(&self.masses[b]).sqrt()) * &self.input_rounding;
                equal && cnorm2(p2).sqrt() <= scale * &self.lightlike_tolerance
            } =>
            {
                if massless(&self.masses[a]) {
                    return Some(lzero(&self.zero));
                }
                let nu = (power(a) + power(b)) as usize;
                let inverse = cinv(&self.masses[a]);
                let mut value = inverse.clone();
                for _ in 3..nu {
                    value = cmul(&value, &inverse);
                }
                let mut weight = self.prototype.one() / &self.prototype.from_usize((nu - 1) * (nu - 2));
                if nu % 2 == 1 {
                    weight = self.prototype.zero() - &weight;
                }
                Some([self.zero.clone(), self.zero.clone(), self.zero.clone(), cscale(&value, &weight)])
            }
            // A threshold bubble of equal masses, p^2 = 4 m^2 to the inputs'
            // rounding, total power nu >= 3: Delta = m^2 (1 - 2x)^2, and with
            // x = (1 - t)/2 and P(t) = x^(nu_b - 1) (1 - x)^(nu_a - 1) =
            // sum_n c_n t^n, J = (-1)^nu Gamma(nu - 2 + eps) / (Gamma(nu_a)
            // Gamma(nu_b)) (m^2)^(2 - nu - eps) sum_(n even) c_n / (5 - 2 nu + n
            // - 2 eps). It is finite (5 - 2 nu + n is odd): dimensional
            // regularization removes the power-like Coulomb singularity of the
            // 4-dimensional mass derivative.
            &[a, b] if power(a) + power(b) >= 3 && self.threshold_pair(a, b) => {
                let (nu_a, nu_b) = (power(a) as usize, power(b) as usize);
                let nu = nu_a + nu_b;
                let one = self.prototype.one();
                let half = one.clone() / &self.prototype.from_usize(2);
                // P(t) as real coefficients, ascending.
                let mut poly = vec![one.clone()];
                for (count, sign) in [(nu_b - 1, -1i64), (nu_a - 1, 1)] {
                    for _ in 0..count {
                        let mut next = vec![self.prototype.zero(); poly.len() + 1];
                        for (i, c) in poly.iter().enumerate() {
                            next[i] += &(c.clone() * &half);
                            next[i + 1] += &(c.clone() * &half * &self.prototype.from_i64(sign));
                        }
                        poly = next;
                    }
                }
                let mut sum = self.prototype.zero();
                for (n, c) in poly.iter().enumerate().step_by(2) {
                    sum += &(c.clone() / &self.prototype.from_i64(5 - 2 * nu as i64 + n as i64));
                }
                let factorial = |k: usize| (1..=k).fold(one.clone(), |f, i| f * &self.prototype.from_usize(i));
                let mut value = sum * &factorial(nu - 3) / &(factorial(nu_a - 1) * &factorial(nu_b - 1));
                if nu % 2 == 1 {
                    value = -value;
                }
                let m2 = self.masses[a].re.clone();
                for _ in 0..nu - 2 {
                    value = value / &m2;
                }
                Some([self.zero.clone(), self.zero.clone(), self.zero.clone(), real(value)])
            }
            // A threshold bubble of unequal masses, p^2 = (m_a + m_b)^2 =: M^2
            // to the inputs' rounding, total power nu >= 3. With x the
            // Feynman parameter of line a, Delta = x m_a^2 + (1 - x) m_b^2 -
            // x (1 - x) p^2 = M^2 (x - x_0)^2, x_0 = m_b / M, and
            // J = (-1)^nu Gamma(nu - 2 + eps) / (Gamma(nu_a) Gamma(nu_b))
            // int_0^1 x^(nu_a - 1) (1 - x)^(nu_b - 1) Delta^(2 - nu - eps) dx.
            // With u = x - x_0 and P(u) = (x_0 + u)^(nu_a - 1) (y_0 - u)^(nu_b - 1)
            // = sum_n c_n u^n, y_0 = 1 - x_0 = m_a / M, each power integrates
            // to T_n = (y_0^k + (-1)^n x_0^k) / k, k = 5 - 2 nu + n - 2 eps.
            // Where k vanishes at eps = 0 (n = 2 nu - 5, odd: nu = 3 only),
            // T_n = (y_0^(-2 eps) - x_0^(-2 eps)) / (-2 eps) = ln(y_0 / x_0) =
            // ln(m_a / m_b); the other terms are finite, so J is finite and
            // its O(eps) factors drop at first order. At m_a = m_b this is the
            // equal-mass form above (x_0 = 1/2, the odd terms cancel).
            &[a, b] if power(a) + power(b) >= 3 && self.unequal_threshold_pair(a, b).is_some() => {
                let (ra, rb) = self.unequal_threshold_pair(a, b)?;
                let (nu_a, nu_b) = (power(a) as usize, power(b) as usize);
                let nu = nu_a + nu_b;
                let one = self.prototype.one();
                let total = ra.clone() + &rb;
                let x0 = rb / &total;
                let y0 = ra / &total;
                // P(u) as real coefficients, ascending.
                let mut poly = vec![one.clone()];
                for (count, constant, sign) in [(nu_a - 1, &x0, 1i64), (nu_b - 1, &y0, -1)] {
                    for _ in 0..count {
                        let mut next = vec![self.prototype.zero(); poly.len() + 1];
                        for (i, c) in poly.iter().enumerate() {
                            next[i] += &(c.clone() * constant);
                            next[i + 1] += &(c.clone() * &self.prototype.from_i64(sign));
                        }
                        poly = next;
                    }
                }
                let power_of = |base: &T, k: i64| {
                    let mut value = one.clone();
                    for _ in 0..k.unsigned_abs() {
                        value = value * base;
                    }
                    if k < 0 { one.clone() / &value } else { value }
                };
                let mut sum = self.prototype.zero();
                for (n, c) in poly.iter().enumerate() {
                    let k = 5 - 2 * nu as i64 + n as i64;
                    let term = if k == 0 {
                        debug_assert!(n % 2 == 1);
                        log(&real(y0.clone() / &x0)).re
                    } else {
                        let odd = power_of(&x0, k);
                        let even = power_of(&y0, k);
                        let numerator = if n % 2 == 0 { even + &odd } else { even - &odd };
                        numerator / &self.prototype.from_i64(k)
                    };
                    sum += &(c.clone() * &term);
                }
                let factorial = |k: usize| (1..=k).fold(one.clone(), |f, i| f * &self.prototype.from_usize(i));
                let mut value = sum * &factorial(nu - 3) / &(factorial(nu_a - 1) * &factorial(nu_b - 1));
                if nu % 2 == 1 {
                    value = -value;
                }
                let m2 = total.clone() * &total;
                for _ in 0..nu - 2 {
                    value = value / &m2;
                }
                Some([self.zero.clone(), self.zero.clone(), self.zero.clone(), real(value)])
            }
            &[a, b] => {
                let (g, h) = if massless(&self.masses[a]) { (a, b) } else { (b, a) };
                if !massless(&self.masses[g]) {
                    return None;
                }
                let m2 = &self.masses[h];
                if !m2.im.is_zero() || !(m2.re > m2.re.zero()) {
                    return None;
                }
                // On shell to the inputs' rounding (p^2's and m^2's).
                let gap = cnorm2(&csub(&self.distances[g * n + h], m2)).sqrt();
                if gap > (m2.re.clone() + &self.invariant_size(g, h)) * &self.input_rounding {
                    return None;
                }
                let mu2 = self.lane_mu2.as_ref()?;
                let inv = self.prototype.one() / &(m2.re.clone() * &self.prototype.from_usize(2));
                let logarithm = log(&cmul(mu2, &cinv(m2)));
                match (power(g), power(h)) {
                    (2, 1) => {
                        let minus_inv = self.prototype.zero() - &inv;
                        let two = real(self.prototype.from_usize(2));
                        Some([
                            self.zero.clone(),
                            real(minus_inv.clone()),
                            self.zero.clone(),
                            cscale(&csub(&logarithm, &two), &minus_inv),
                        ])
                    }
                    (1, 2) => Some([self.zero.clone(), real(inv.clone()), self.zero.clone(), cscale(&logarithm, &inv)]),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Taylor coefficients `J(1_S + o)` of every master `S` containing a jet
    /// variable's propagator, for the orders `o` whose variables all lie in
    /// `S` (the others vanish: `S` does not depend on those masses).
    fn master_jets(&mut self) -> Result<(), String> {
        let plan = self.plan.clone();
        let Some(jet) = plan.jet.as_ref() else {
            return Ok(());
        };
        self.ibp_memo.clear();
        self.rinv_memo.clear();
        let lines: SubsetMask = jet.variables.iter().fold(0, |mask, &(line, _)| mask | (1 << line));
        // `lightlike_coefficients` (which runs first) wrote the jets of the
        // lightlike bubbles containing a variable's propagator: keep them.
        let kept: Vec<(usize, usize, L4<T>)> = plan
            .lightlike
            .iter()
            .filter(|(subset, _)| plan.subsets[*subset].mask & lines != 0)
            .flat_map(|(_, entries)| entries.iter().map(|&(_, _, index)| index as usize))
            .flat_map(|index| (0..jet.len - 1).map(move |order| (order, index)))
            .map(|(order, index)| (order, index, self.values_jet[order][index].clone()))
            .collect();
        for order in &mut self.values_jet {
            for value in order.iter_mut().take(plan.value_count) {
                *value = lzero(&self.zero);
            }
        }
        for (order, index, value) in kept {
            self.values_jet[order][index] = value;
        }
        let bits = self.ibp_bits;
        for family in &plan.masters {
            for &(subset, index) in family {
                let mask = plan.subsets[subset].mask;
                if mask & lines == 0 {
                    continue;
                }
                let (mut unit, mut rest) = (0u64, mask);
                while rest != 0 {
                    unit += ibp_unit(bits, rest.trailing_zeros() as usize);
                    rest &= rest - 1;
                }
                for order in 1..jet.len {
                    let mut powers = unit;
                    let mut inside = true;
                    for (&(line, _), digit) in jet.variables.iter().zip(jet.digits(order)) {
                        if digit > 0 {
                            inside &= mask & (1 << line) != 0;
                            powers += digit as u64 * ibp_unit(bits, line);
                        }
                    }
                    if inside {
                        let value = self.ibp(powers)?;
                        self.values_jet[order - 1][index as usize] = value;
                    }
                }
            }
        }
        Ok(())
    }

    /// Recurrence program on Taylor jets of any shape: order `c` accumulates
    /// `sum_(a+b=c) geometry_a constant value_b` over the jet's box.
    #[inline(never)]
    fn run_program_jets(&mut self, plan: &DirectPlanData, program_is_moments: bool) {
        let jet = plan.jet.as_ref().expect("a jet program has a Taylor jet");
        let len = jet.len;
        let program = if program_is_moments {
            &plan.moment_program
        } else {
            &plan.coefficient_program
        };
        let mut accumulator = vec![lzero(&self.zero); len];
        let mut factors = vec![self.zero.clone(); len];
        for instruction in program {
            if let PostOp::PentagonTerms { block } = instruction.post {
                self.pentagon_terms(plan, block as usize);
                continue;
            }
            if let PostOp::TaylorShift { variable, own } = instruction.post {
                match jet.univariate() {
                    Some(k_len) => self.taylor_shift::<true>(plan, instruction, k_len),
                    None => self.taylor_shift_jet::<true>(plan, instruction, usize::from(variable), own),
                }
                continue;
            }
            for value in &mut accumulator {
                *value = lzero(&self.zero);
            }
            for term in &plan.terms[instruction.terms.0 as usize..instruction.terms.1 as usize] {
                let constant = &self.constants[term.constant as usize];
                let orders = if term.geometry == NO_GEOMETRY {
                    factors[0] = C::new(constant.clone(), self.prototype.zero());
                    1
                } else {
                    let g = term.geometry as usize;
                    factors[0] = cscale(&self.geometry[g], constant);
                    for a in 1..len {
                        factors[a] = cscale(&self.geometry_jet[a - 1][g], constant);
                    }
                    len
                };
                let src = term.src as usize;
                for a in 0..orders {
                    if factors[a].re.is_zero() && factors[a].im.is_zero() {
                        continue;
                    }
                    for &(b, c) in &jet.sums[a] {
                        let value = if b == 0 {
                            &self.values[src]
                        } else {
                            &self.values_jet[b as usize - 1][src]
                        };
                        lfma(&mut accumulator[c as usize], &factors[a], value);
                    }
                }
            }
            for value in &mut accumulator {
                if let PostOp::DivideDimension { inverse } = instruction.post {
                    div_dimension(value, &self.constants[inverse as usize]);
                }
                if let PostOp::TimesEpsilon = instruction.post {
                    times_epsilon(value);
                }
            }
            let dst = instruction.dst as usize;
            self.values[dst] = accumulator[0].clone();
            for order in 1..len {
                self.values_jet[order - 1][dst] = accumulator[order].clone();
            }
        }
    }

    /// Gather the Cartesian moments of Taylor order `order` (zero is the
    /// ordinary value array). The gather is linear and mass independent.
    fn gather_order(&mut self, plan: &Arc<DirectPlanData>, order: usize) {
        if order == 0 {
            self.gather(plan);
        } else {
            std::mem::swap(&mut self.values, &mut self.values_jet[order - 1]);
            self.gather(plan);
            std::mem::swap(&mut self.values, &mut self.values_jet[order - 1]);
        }
    }

    fn run_program(&mut self, plan: &DirectPlanData, program_is_moments: bool) {
        // One variable of length 2 to 5: the unrolled univariate jets.
        let shape = self.plan.jet.as_ref().map(Jet::univariate);
        match (shape, self.ir_free) {
            (Some(Some(2)), true) => self.run_program_jet::<false, 2>(plan, program_is_moments),
            (Some(Some(2)), false) => self.run_program_jet::<true, 2>(plan, program_is_moments),
            (Some(Some(3)), true) => self.run_program_jet::<false, 3>(plan, program_is_moments),
            (Some(Some(3)), false) => self.run_program_jet::<true, 3>(plan, program_is_moments),
            (Some(Some(4)), true) => self.run_program_jet::<false, 4>(plan, program_is_moments),
            (Some(Some(4)), false) => self.run_program_jet::<true, 4>(plan, program_is_moments),
            (Some(Some(5)), true) => self.run_program_jet::<false, 5>(plan, program_is_moments),
            (Some(Some(5)), false) => self.run_program_jet::<true, 5>(plan, program_is_moments),
            (Some(_), _) => self.run_program_jets(plan, program_is_moments),
            (None, true) => self.run_program_ordinary::<false>(plan, program_is_moments),
            (None, false) => self.run_program_ordinary::<true>(plan, program_is_moments),
        }
    }

    /// Whether every master (and closed-form) value of this lane has
    /// vanishing IR slots. Recurrences are linear and never move UV or
    /// finite parts into IR slots, so those slots then stay exactly zero.
    fn detect_ir_free(&mut self, plan: &DirectPlanData) {
        let zero = |z: &C<T>| z.re.is_zero() && z.im.is_zero();
        let mut free = true;
        for family in &plan.masters {
            for &(_, index) in family {
                let value = &self.values[index as usize];
                free &= zero(&value[1]) && zero(&value[2]);
                for order in self.values_jet.iter().take(plan.jet.as_ref().map_or(0, |jet| jet.len - 1)) {
                    let value = &order[index as usize];
                    free &= zero(&value[1]) && zero(&value[2]);
                }
            }
        }
        for (_, entries) in &plan.lightlike {
            for &(_, _, index) in entries {
                let value = &self.values[index as usize];
                free &= zero(&value[1]) && zero(&value[2]);
            }
        }
        self.ir_free = free;
    }

    /// Taylor length `K`: order `k` accumulates `sum_(a+b=k) g_a v_b`, skipping
    /// the vanishing orders of mass-independent geometry.
    #[inline(never)]
    fn run_program_jet<const FULL: bool, const K: usize>(&mut self, plan: &DirectPlanData, program_is_moments: bool) {
        let program = if program_is_moments {
            &plan.moment_program
        } else {
            &plan.coefficient_program
        };
        for instruction in program {
            if let PostOp::PentagonTerms { block } = instruction.post {
                self.pentagon_terms(plan, block as usize);
                continue;
            }
            if let PostOp::TaylorShift { .. } = instruction.post {
                self.taylor_shift::<FULL>(plan, instruction, K);
                continue;
            }
            let mut acc: [L4<T>; K] = std::array::from_fn(|_| lzero(&self.zero));
            for term in &plan.terms[instruction.terms.0 as usize..instruction.terms.1 as usize] {
                let constant = &self.constants[term.constant as usize];
                let src = term.src as usize;
                if term.geometry == NO_GEOMETRY {
                    let factor = C::new(constant.clone(), self.prototype.zero());
                    lfma_slots::<T, FULL>(&mut acc[0], &factor, &self.values[src]);
                    for b in 1..K {
                        lfma_slots::<T, FULL>(&mut acc[b], &factor, &self.values_jet[b - 1][src]);
                    }
                    continue;
                }
                let g = term.geometry as usize;
                for a in 0..K {
                    let ga = if a == 0 { &self.geometry[g] } else { &self.geometry_jet[a - 1][g] };
                    if ga.re.is_zero() && ga.im.is_zero() {
                        continue;
                    }
                    let factor = if term.constant == 0 { ga.clone() } else { cscale(ga, constant) };
                    lfma_slots::<T, FULL>(&mut acc[a], &factor, &self.values[src]);
                    for b in 1..K - a {
                        lfma_slots::<T, FULL>(&mut acc[a + b], &factor, &self.values_jet[b - 1][src]);
                    }
                }
            }
            if let PostOp::DivideDimension { inverse } = instruction.post {
                let inverse = &self.constants[inverse as usize];
                for value in &mut acc {
                    div_dimension(value, inverse);
                }
            }
            if let PostOp::TimesEpsilon = instruction.post {
                for value in &mut acc {
                    times_epsilon(value);
                }
            }
            let dst = instruction.dst as usize;
            self.values[dst] = acc[0].clone();
            for order in 1..K {
                self.values_jet[order - 1][dst] = acc[order].clone();
            }
        }
    }

    #[inline(never)]
    fn run_program_ordinary<const FULL: bool>(&mut self, plan: &DirectPlanData, program_is_moments: bool) {
        let program = if program_is_moments {
            &plan.moment_program
        } else {
            &plan.coefficient_program
        };
        if program.is_empty() {
            // Nothing to run, skip or share.
            return;
        }
        // Instructions of externally computed (injected) subsets are skipped.
        let skip: Vec<(u32, u32)> = if program_is_moments {
            Vec::new()
        } else {
            let top = (self.gram_top_active).then(|| plan.subsets.len() - 1);
            self.external
                .iter()
                .chain(&self.gram_external)
                .chain(top.iter())
                .map(|&id| plan.coefficient_ranges[id])
                .collect()
        };
        // Binary64 PV sub-integrals and Gram-free pentagons shared with the
        // other integrals of an amplitude: a stored subset is injected and
        // its instructions skipped, the others are stored after the program.
        // A subset's coefficients are fixed by its propagators and mu^2, the
        // executor's settings and the lane's IR-free flag, and its plan
        // signature (the ranks, kinds and lightlike flags of the subsets
        // beneath it, which decide their gates, injections and closed forms;
        // a lightlike flag holds exactly on the lanes whose kinematics make
        // the bubble lightlike, so plan variants share too).
        // Double-double executors of an amplitude share the same results in
        // double-double where the store allows it (limb-exact keys and values;
        // see `super::shared`), from shorter programs: their arithmetic costs
        // about ten times binary64's.
        let mut skip = skip;
        let mut computed: Vec<(usize, usize, Vec<u64>)> = Vec::new();
        let dd = T::FIXED_BITS == Some(106);
        let store = if dd {
            self.dd_masters.clone().filter(|store| store.shares_dd_subsets() && !program_is_moments)
        } else {
            self.shared.clone().filter(|store| store.shares_subsets() && !program_is_moments)
        };
        let min_terms = if dd { SHARED_MIN_TERMS_DD } else { SHARED_MIN_TERMS };
        if let (Some(store), Some(mu2)) = (store.as_ref(), self.lane_mu2.clone()) {
            if self.gram_top.is_none() {
                let gram = self.gram.as_ref();
                let [threshold, threshold_low] = real_key_words(&self.stability_threshold);
                let mut config = [
                    u64::from(FULL),
                    threshold,
                    self.partial.as_ref().map_or(u64::MAX, |partial| partial.threshold.to_bits()),
                    gram.map_or(u64::MAX, |gram| gram.signature()),
                    u64::from(self.gram_everywhere),
                    u64::from(self.gram_estimated),
                    u64::from(self.gram_alt_only),
                    u64::from(self.gram_alt_direct),
                    u64::from(self.gram_extra_ranks),
                    0,
                    threshold_low,
                ];
                let mut key = Vec::with_capacity(96);
                for (id, subset) in plan.subsets.iter().enumerate() {
                    let (a, b) = plan.coefficient_ranges[id];
                    if a == b || subset.kind != SubsetKind::Pv || subset.lightlike {
                        continue;
                    }
                    // A short program costs less than a lookup.
                    if plan.coefficient_terms[id] < min_terms {
                        continue;
                    }
                    if skip.iter().any(|&(x, y)| x == a && y == b) {
                        continue;
                    }
                    let Some(start) = subset.master.map(|m| m as usize) else { continue };
                    let count = plan.coefficient_counts[id] as usize;
                    let rank = subset.coefficient_rank.max(0) as u16;
                    config[9] = plan.subset_signatures[id];
                    self.fill_subset_key(&mut key, 3, &subset.members, rank, count, &config, &mu2);
                    let (values, prototype) = (&mut self.values[start..], &self.prototype);
                    let hit = if dd {
                        store.dd_values_with(&key, |stored| write_dd_values(values, count, stored))
                    } else {
                        store.get_with(&key, |stored| stored.as_ref().is_ok_and(|v| write_shared(values, prototype, count, v)))
                            == Some(true)
                    };
                    if hit {
                        skip.push((a, b));
                    } else {
                        computed.push((start, count, key.clone()));
                    }
                }
                // Gram-free pentagons: a pentagon integral and the hexagon
                // containing it compute the same pentagon from the same boxes.
                for (id, block) in plan.pentagon_blocks.iter().enumerate() {
                    let Some(block) = block else { continue };
                    let subset = &plan.subsets[id];
                    let (start, count) = (block.start as usize, block.count as usize);
                    let rank = subset.coefficient_rank.max(0) as u16;
                    config[9] = plan.subset_signatures[id];
                    self.fill_subset_key(&mut key, 6, &subset.members, rank, count, &config, &mu2);
                    let (values, prototype) = (&mut self.values[start..], &self.prototype);
                    let hit = if dd {
                        store.dd_values_with(&key, |stored| write_dd_values(values, count, stored))
                    } else {
                        store.get_with(&key, |stored| stored.as_ref().is_ok_and(|v| write_shared(values, prototype, count, v)))
                            == Some(true)
                    };
                    if hit {
                        skip.push(block.instructions);
                    } else {
                        computed.push((start, count, key.clone()));
                    }
                }
            }
        }
        // Disjoint borrows: the slices stay in registers across the loop
        // instead of being reloaded through `self` after every store.
        let constants: &[T] = &self.constants;
        let geometry: &[C<T>] = &self.geometry;
        let terms: &[Term] = &plan.terms;
        let zero = &self.zero;
        let real_zero = self.prototype.zero();
        let values = &mut self.values;
        // The instructions outside `skip`, in program order: the run before
        // each skipped range, then the rest.
        skip.sort_unstable();
        let (mut at, mut next) = (0usize, 0usize);
        loop {
            let end = skip.get(next).map_or(program.len(), |&(a, _)| (a as usize).min(program.len()));
            for instruction in program.get(at..end).unwrap_or(&[]) {
                let mut accumulator = lzero(zero);
                for term in &terms[instruction.terms.0 as usize..instruction.terms.1 as usize] {
                    let factor = if term.geometry == NO_GEOMETRY {
                        C::new(constants[term.constant as usize].clone(), real_zero.clone())
                    } else {
                        let geometry = &geometry[term.geometry as usize];
                        if geometry.re.is_zero() && geometry.im.is_zero() {
                            continue;
                        }
                        if term.constant == 0 {
                            geometry.clone()
                        } else {
                            cscale(geometry, &constants[term.constant as usize])
                        }
                    };
                    lfma_slots::<T, FULL>(&mut accumulator, &factor, &values[term.src as usize]);
                }
                match instruction.post {
                    PostOp::None => {}
                    PostOp::DivideDimension { inverse } => {
                        div_dimension(&mut accumulator, &constants[inverse as usize]);
                    }
                    // Only plans with a Taylor jet have partial fractions and
                    // the pentagons' (D - 4) terms (`run_program` sends them
                    // to the jet programs).
                    PostOp::TaylorShift { .. } | PostOp::TimesEpsilon | PostOp::PentagonTerms { .. } => {
                        unreachable!("a Taylor-jet operation in a plan without a jet")
                    }
                }
                values[instruction.dst as usize] = accumulator;
            }
            let Some(&(_, b)) = skip.get(next) else { break };
            at = at.max(b as usize);
            next += 1;
        }
        if let Some(store) = store {
            for (start, count, key) in computed {
                if dd {
                    if let Some(values) = read_dd_values(&self.values[start..start + count]) {
                        store.put_dd_values(key, values);
                    }
                } else {
                    store.put(key, Ok(Self::shared_values(&self.values[start..start + count])));
                }
            }
        }
    }

    /// Step 1 of [`Self::gather_with`]: the momentum products as sparse
    /// complex lists.
    fn complex_products(&mut self, plan: &DirectPlanData, skip_unneeded: bool) {
        let table = &plan.monomials;
        self.sparse_products.clear();
        self.product_ranges.clear();
        for (index, product) in plan.products.iter().enumerate() {
            let start = self.sparse_products.len();
            if skip_unneeded && !self.product_needed[index] {
                self.product_ranges.push((start as u32, start as u32));
                continue;
            }
            if product.degree == 0 {
                self.sparse_products.push((0, self.one.clone()));
                self.product_ranges.push((start as u32, start as u32 + 1));
                continue;
            }
            let block = table.block(usize::from(product.degree));
            let parent_block = table.block(usize::from(product.degree) - 1);
            let rows = &table.multiply[parent_block];
            let (from, to) = self.product_ranges[product.parent as usize];
            let inverse = self.prototype.one() / &self.prototype.from_usize(usize::from(product.divisor));
            let p = product.momentum as usize;
            let mut axes = [0usize; 4];
            let mut count = 0;
            for a in 0..4 {
                let component = &self.geometry[p + a];
                if !(component.re.is_zero() && component.im.is_zero()) {
                    axes[count] = a;
                    count += 1;
                }
            }
            let axes = &axes[..count];
            for entry in from as usize..to as usize {
                let (local, ref value) = self.sparse_products[entry];
                let value = cscale(value, &inverse);
                let row = &rows[local as usize];
                for &a in axes {
                    let target = row[a] as usize - block.start;
                    let mut slot = self.product_slot[target];
                    if slot == NO_SLOT {
                        // First reached: starts from zero.
                        slot = self.sparse_products.len() as u32;
                        self.product_slot[target] = slot;
                        self.sparse_products.push((target as u32, self.zero.clone()));
                    }
                    // slot + value * component (binary64: as written).
                    cfma(&mut self.sparse_products[slot as usize].1, &value, &self.geometry[p + a]);
                }
            }
            // Release the slots and drop exact zeros, keeping the order.
            let mut end = start;
            for index in start..self.sparse_products.len() {
                let (target, ref value) = self.sparse_products[index];
                self.product_slot[target as usize] = NO_SLOT;
                if !(value.re.is_zero() && value.im.is_zero()) {
                    if end != index {
                        self.sparse_products.swap(end, index);
                    }
                    end += 1;
                }
            }
            self.sparse_products.truncate(end);
            self.product_ranges.push((start as u32, end as u32));
        }
    }

    /// The number of distinct momenta of `plan`'s products (offsets into the
    /// geometry), recorded with each product's index among them.
    fn distinct_momenta(&mut self, plan: &Arc<DirectPlanData>) -> usize {
        if !self.product_momenta.as_ref().is_some_and(|(of, _, _)| Arc::ptr_eq(of, plan)) {
            let mut offsets: Vec<u32> = Vec::new();
            let momentum_of = plan
                .products
                .iter()
                .map(|product| {
                    if product.degree == 0 {
                        return u16::MAX;
                    }
                    let index = offsets.iter().position(|&offset| offset == product.momentum).unwrap_or_else(|| {
                        offsets.push(product.momentum);
                        offsets.len() - 1
                    });
                    index as u16
                })
                .collect();
            self.product_momenta = Some((plan.clone(), offsets, momentum_of));
        }
        self.product_momenta.as_ref().expect("set above").1.len()
    }

    /// Step 1 of [`Self::gather_with`] for binary64 with real momenta: the
    /// products as sparse real lists, in the order and with the values of
    /// [`Self::complex_products`] (their imaginary parts are +0). `false`,
    /// with nothing usable written, when a momentum is not real or a product
    /// is not finite.
    ///
    /// Where the lists go depends only on which momentum components are
    /// zero (and which products are needed) and on which sums cancel to an
    /// exact zero (dropped; massless momenta along an axis cancel exactly).
    /// A pass is recorded as a [`ProductSchedule`] for its zero pattern, and
    /// later passes with that pattern replay it, the same terms in the same
    /// order without finding the entries again, if their exact zeros are the
    /// recorded ones (otherwise this pass runs and replaces the record).
    fn real_products(&mut self, plan: &Arc<DirectPlanData>, skip_unneeded: bool) -> bool {
        let table = &plan.monomials;
        // The zero pattern: per distinct momentum of the products, its
        // nonzero components (bits 0-3); then, when products are skipped,
        // which ones are needed.
        self.distinct_momenta(plan);
        let (_, offsets, _) = self.product_momenta.as_ref().expect("set above");
        self.schedule_key.clear();
        for &offset in offsets {
            let mut mask = 0u8;
            for a in 0..4 {
                let component = &self.geometry[offset as usize + a];
                if !component.im.is_zero() {
                    return false;
                }
                if !component.re.is_zero() {
                    mask |= 1 << a;
                }
            }
            self.schedule_key.push(mask);
        }
        if skip_unneeded {
            self.schedule_key.push(u8::MAX);
            self.schedule_key.extend(self.product_needed.iter().map(|&needed| u8::from(needed)));
        }
        let found = self
            .product_schedules
            .iter()
            .position(|schedule| Arc::ptr_eq(&schedule.plan, plan) && schedule.key == self.schedule_key);
        if let Some(index) = found {
            if let Some(finite) = self.replay_products(plan, index) {
                return finite;
            }
        }
        self.sparse_real.clear();
        self.product_ranges.clear();
        self.schedule_slots.clear();
        let mut locals = Vec::new();
        let mut keep = Vec::new();
        let mut counts = Vec::with_capacity(plan.products.len());
        let mut finite = true;
        for (index, product) in plan.products.iter().enumerate() {
            let start = self.sparse_real.len();
            if skip_unneeded && !self.product_needed[index] {
                self.product_ranges.push((start as u32, start as u32));
                counts.push((0, 0));
                continue;
            }
            if product.degree == 0 {
                self.sparse_real.push((0, self.one.re.clone()));
                self.product_ranges.push((start as u32, start as u32 + 1));
                locals.push(0);
                keep.push(true);
                counts.push((1, 1));
                continue;
            }
            let block = table.block(usize::from(product.degree));
            let parent_block = table.block(usize::from(product.degree) - 1);
            let rows = &table.multiply[parent_block];
            let (from, to) = self.product_ranges[product.parent as usize];
            let inverse = self.prototype.one() / &self.prototype.from_usize(usize::from(product.divisor));
            let p = product.momentum as usize;
            let mut axes = [0usize; 4];
            let mut count = 0;
            for a in 0..4 {
                if !self.geometry[p + a].re.is_zero() {
                    axes[count] = a;
                    count += 1;
                }
            }
            let axes = &axes[..count];
            for entry in from as usize..to as usize {
                let (local, ref value) = self.sparse_real[entry];
                let value = value.clone() * &inverse;
                let row = &rows[local as usize];
                for &a in axes {
                    let target = row[a] as usize - block.start;
                    let mut slot = self.product_slot[target];
                    if slot == NO_SLOT {
                        slot = self.sparse_real.len() as u32;
                        self.product_slot[target] = slot;
                        self.sparse_real.push((target as u32, self.zero.re.clone()));
                    }
                    self.schedule_slots.push(slot - start as u32);
                    let total = &mut self.sparse_real[slot as usize].1;
                    *total = total.clone() + value.clone() * &self.geometry[p + a].re;
                }
            }
            // Release the slots and drop exact zeros, keeping the order.
            let mut end = start;
            for index in start..self.sparse_real.len() {
                let (target, ref value) = self.sparse_real[index];
                self.product_slot[target as usize] = NO_SLOT;
                finite &= value.to_f64().is_finite();
                let kept = !value.is_zero();
                locals.push(target);
                keep.push(kept);
                if kept {
                    if end != index {
                        self.sparse_real.swap(end, index);
                    }
                    end += 1;
                }
            }
            counts.push(((self.sparse_real.len() - start) as u32, (end - start) as u32));
            self.sparse_real.truncate(end);
            self.product_ranges.push((start as u32, end as u32));
        }
        if finite {
            let schedule = ProductSchedule {
                plan: plan.clone(),
                key: self.schedule_key.clone(),
                locals,
                keep,
                counts,
                slots: self.schedule_slots.clone(),
            };
            match found {
                // Its replay found other exact zeros: this pass replaces it.
                Some(index) => self.product_schedules[index] = schedule,
                None => {
                    if self.product_schedules.len() >= MAX_PRODUCT_SCHEDULES {
                        self.product_schedules.remove(0);
                    }
                    self.product_schedules.push(schedule);
                }
            }
        }
        finite
    }

    /// [`Self::real_products`] by its recorded schedule `index`: `None` when
    /// the exact zeros (dropped entries) are not the recorded ones.
    fn replay_products(&mut self, plan: &DirectPlanData, index: usize) -> Option<bool> {
        let slots = std::mem::take(&mut self.product_schedules[index].slots);
        let recorded = &self.product_schedules[index];
        let (_, _, momentum_of) = self.product_momenta.as_ref().expect("set by real_products");
        self.sparse_real.clear();
        self.product_ranges.clear();
        let mut cursor = 0;
        let mut at = 0;
        let mut same = true;
        'products: for (k, product) in plan.products.iter().enumerate() {
            let start = self.sparse_real.len();
            let (before, after) = (recorded.counts[k].0 as usize, recorded.counts[k].1 as usize);
            if before == 0 {
                self.product_ranges.push((start as u32, start as u32));
                continue;
            }
            if product.degree == 0 {
                self.sparse_real.push((0, self.one.re.clone()));
                self.product_ranges.push((start as u32, start as u32 + 1));
                at += 1;
                continue;
            }
            let zero = &self.zero.re;
            self.sparse_real.extend(recorded.locals[at..at + before].iter().map(|&local| (local, zero.clone())));
            let (from, to) = self.product_ranges[product.parent as usize];
            let inverse = self.prototype.one() / &self.prototype.from_usize(usize::from(product.divisor));
            let p = product.momentum as usize;
            let mask = self.schedule_key[usize::from(momentum_of[k])];
            let mut components: [T; 4] = std::array::from_fn(|_| self.zero.re.clone());
            let mut count = 0;
            for a in 0..4 {
                if mask & (1 << a) != 0 {
                    components[count] = self.geometry[p + a].re.clone();
                    count += 1;
                }
            }
            let components = &components[..count];
            let terms = (to - from) as usize * count;
            let product_slots = &slots[cursor..cursor + terms];
            cursor += terms;
            if count > 0 {
                // Parents precede the product's entries; each term adds to
                // one of them (slots from the product's first entry).
                let (parents, entries) = self.sparse_real.split_at_mut(start);
                let parents = &parents[from as usize..to as usize];
                for ((_, parent), terms) in parents.iter().zip(product_slots.chunks_exact(count)) {
                    let value = parent.clone() * &inverse;
                    for (&slot, component) in terms.iter().zip(components) {
                        let total = &mut entries[slot as usize].1;
                        *total = total.clone() + value.clone() * component;
                    }
                }
            }
            if after != before {
                // Drop the recorded exact zeros, which must be the only ones.
                let mut end = start;
                for (i, &kept) in recorded.keep[at..at + before].iter().enumerate() {
                    let index = start + i;
                    if !self.sparse_real[index].1.is_zero() != kept {
                        same = false;
                        break 'products;
                    }
                    if kept {
                        if end != index {
                            self.sparse_real.swap(end, index);
                        }
                        end += 1;
                    }
                }
                self.sparse_real.truncate(end);
            }
            at += before;
            self.product_ranges.push((start as u32, (start + after) as u32));
        }
        self.product_schedules[index].slots = slots;
        if !same {
            return None;
        }
        // No other exact zero; finite (the dropped zeros are).
        let mut finite = true;
        let mut zero = false;
        for (_, value) in &self.sparse_real {
            let x = value.to_f64();
            finite &= x.is_finite();
            zero |= x == 0.0;
        }
        (!zero).then_some(finite)
    }

    /// Cartesian moments of every gathered PV subset.
    ///
    /// 1. Momentum products `P_k(z) = prod_i (p_i.z)^(k_i)/k_i!`.
    /// 2. `g_lambda(f) = sum_(|k|=|f|) C(lambda, k) [z^f] P_k`.
    /// 3. Untranslated moments by the closed metric expansion
    ///    `L(e) = sum_a e! (-1)^(a1+a2+a3)/(2^|a| a!) g_|a|(e-2a)`.
    /// 4. Translation to the loop momentum, `M(e) = sum_f binom(e,f)
    ///    (-o)^(e-f) L(f)`, as separable 1-D binomial transforms along the
    ///    nonzero axes of the subset origin `o`.
    fn gather(&mut self, plan: &Arc<DirectPlanData>) {
        if self.ir_free {
            self.gather_with::<false>(plan, plan);
        } else {
            self.gather_with::<true>(plan, plan);
        }
    }

    #[inline(never)]
    fn gather_with<const FULL: bool>(&mut self, plan_arc: &Arc<DirectPlanData>, plan: &DirectPlanData) {
        let table = &plan.monomials;
        let stride = table.block(usize::from(plan.settings.rank)).end;
        // 0. Moments shared with the other integrals of an amplitude (binary64,
        //    and double-double where the store allows it; sizes and ranks the
        //    store shares): stored moments are
        //    written now and their gathers skipped; the others are stored
        //    once gathered. The key holds every input, so a stored entry is
        //    exactly what the gather computes.
        enum Moments {
            Stored,
            Store(Vec<u64>),
            Compute,
        }
        // Double-double executors of an amplitude: the same in double-double
        // where the store allows it (see `super::shared`).
        let dd = T::FIXED_BITS == Some(106);
        let store = if dd {
            self.dd_masters.clone().filter(|store| store.shares_dd_subsets())
        } else {
            self.shared.clone().filter(|store| store.shares_subsets())
        };
        let slots = Self::gather_slots::<FULL>();
        let mut moments: Vec<Moments> = Vec::new();
        if let Some(store) = store.as_ref() {
            // The slots a gather leaves: zero times the scale (step 3).
            let left = cscale(&lzero(&self.zero)[1], &self.gather_scale);
            self.product_needed.clear();
            self.product_needed.resize(plan.products.len(), false);
            for gather in &plan.gathers {
                let size = plan.subsets[gather.subset].members.len();
                if !store.shares_moments(size, gather.moment_rank) {
                    // Computed here and not stored.
                    for &product in &gather.products {
                        self.product_needed[product as usize] = true;
                    }
                    moments.push(Moments::Compute);
                    continue;
                }
                let key = self.moment_key::<FULL>(gather);
                let base = gather.moment_base as usize;
                let len = table.block(usize::from(gather.moment_rank)).end;
                let (values, prototype) = (&mut self.values, &self.prototype);
                let hit = if dd {
                    store.dd_moments_with(&key, |stored| {
                        if stored.len() != slots.len() * len {
                            return false;
                        }
                        for (e, v) in stored.chunks_exact(slots.len()).enumerate() {
                            let moment = &mut values[base + e];
                            if !FULL {
                                moment[1] = left.clone();
                                moment[2] = left.clone();
                            }
                            for (k, &slot) in slots.iter().enumerate() {
                                if !set_from_dd(&mut moment[slot], &v[k]) {
                                    return false;
                                }
                            }
                        }
                        true
                    })
                } else {
                    store.moments_with(&key, |stored| {
                    if stored.len() != 2 * slots.len() * len {
                        return false;
                    }
                    for (e, v) in stored.chunks_exact(2 * slots.len()).enumerate() {
                        let moment = &mut values[base + e];
                        if !FULL {
                            moment[1] = left.clone();
                            moment[2] = left.clone();
                        }
                        for (k, &slot) in slots.iter().enumerate() {
                            moment[slot] = C::new(exact_f64(prototype, v[2 * k]), exact_f64(prototype, v[2 * k + 1]));
                        }
                    }
                    true
                    })
                };
                if hit {
                    moments.push(Moments::Stored);
                } else {
                    for &product in &gather.products {
                        self.product_needed[product as usize] = true;
                    }
                    moments.push(Moments::Store(key));
                }
            }
        }
        // 1. Products as sparse (local monomial, value) lists, once for all
        //    gathers of an origin (only those a computed gather uses). Each
        //    list is in the order its monomials are first reached: that order
        //    fixes the order of every later sum, so it is kept exactly. A
        //    product's parent belongs to every gather using the product.
        //    Binary64 with real momenta (real kinematics) and finite
        //    coefficients: the products are real and kept as reals, and step
        //    2 multiplies by a real factor. Bit-identical: the complex
        //    arithmetic adds only the zero products of a zero imaginary part,
        //    and an accumulator started at +0 never becomes -0, so adding a
        //    zero leaves it unchanged; a non-finite product falls back. Only
        //    from two distinct momenta (triangles and up): the lists of
        //    tadpoles and bubbles are short, and recording and replaying them
        //    costs more than the real arithmetic saves (a tadpole, with no
        //    momentum, would also compare empty keys, whose dangling pointers
        //    cost glibc's memcmp about 200 cycles in its masked loads on AMD
        //    Zen 4).
        let mut finite = T::FIXED_BITS == Some(53) && self.distinct_momenta(plan_arc) >= REAL_PRODUCT_MOMENTA;
        'check: for (index, gather) in plan.gathers.iter().enumerate().filter(|_| finite) {
            if matches!(moments.get(index), Some(Moments::Stored)) {
                continue;
            }
            let rank = usize::from(gather.moment_rank);
            let momenta = plan.subsets[gather.subset].members.len() - 1;
            let kappas = gather.kappas.len();
            for lambda in 0..=rank / 2 {
                let top = if momenta == 0 { 0 } else { rank - 2 * lambda };
                for (k, kappa) in gather.kappas.iter().enumerate() {
                    if usize::from(kappa.degree) > top {
                        continue;
                    }
                    let value = &self.values[gather.coefficient[lambda * kappas + k] as usize];
                    let finite_slot =
                        |slot: usize| value[slot].re.to_f64().is_finite() && value[slot].im.to_f64().is_finite();
                    if !slots.iter().all(|&slot| finite_slot(slot)) {
                        finite = false;
                        break 'check;
                    }
                }
            }
        }
        let real = finite && self.real_products(plan_arc, store.is_some());
        if !real {
            self.complex_products(plan, store.is_some());
        }
        for (index, gather) in plan.gathers.iter().enumerate() {
            let key = match moments.get_mut(index).map(|m| std::mem::replace(m, Moments::Compute)) {
                Some(Moments::Stored) => continue,
                Some(Moments::Store(key)) => Some(key),
                Some(Moments::Compute) | None => None,
            };
            let subset = &plan.subsets[gather.subset];
            let geometry = subset.pv.unwrap();
            let rank = usize::from(gather.moment_rank);
            let momenta = subset.members.len() - 1;
            // 2. g_lambda blocks; without momenta only degree zero exists.
            let kappas = gather.kappas.len();
            for lambda in 0..=rank / 2 {
                let top = if momenta == 0 { 0 } else { rank - 2 * lambda };
                let base = lambda * stride;
                for slot in &mut self.g_buffer[base..base + table.block(top).end] {
                    *slot = lzero(&self.zero);
                }
                for (k, kappa) in gather.kappas.iter().enumerate() {
                    let degree = usize::from(kappa.degree);
                    if degree > top {
                        continue;
                    }
                    let coefficient = gather.coefficient[lambda * kappas + k];
                    let value = &self.values[coefficient as usize];
                    let block_start = base + table.block(degree).start;
                    let (from, to) = self.product_ranges[gather.products[k] as usize];
                    if real {
                        for (local, product) in &self.sparse_real[from as usize..to as usize] {
                            let total = &mut self.g_buffer[block_start + *local as usize];
                            real_lfma_slots::<T, FULL>(total, product, value);
                        }
                    } else {
                        for (local, product) in &self.sparse_products[from as usize..to as usize] {
                            lfma_slots::<T, FULL>(&mut self.g_buffer[block_start + *local as usize], product, value);
                        }
                    }
                }
            }
            // 3. Untranslated moments.
            let moment_base = gather.moment_base as usize;
            for e in 0..table.block(rank).end {
                let mut total = lzero(&self.zero);
                // One constant per term of `qexp[e]` (built from it, same length).
                for (&(src, lambda, _), constant) in table.qexp[e].iter().zip(&self.qexp_constants[e]) {
                    if momenta == 0 && src != 0 {
                        continue;
                    }
                    let value = &self.g_buffer[usize::from(lambda) * stride + src as usize];
                    for slot in if FULL { 0..4 } else { 0..1 } {
                        cfma_real(&mut total[slot], &value[slot], constant);
                    }
                    if !FULL {
                        cfma_real(&mut total[3], &value[3], constant);
                    }
                }
                for slot in &mut total {
                    *slot = cscale(slot, &self.gather_scale);
                }
                self.values[moment_base + e] = total;
            }
            // 4. Translation along the nonzero origin axes.
            let origin = geometry.origin as usize;
            for axis in 0..4 {
                let shift = &self.geometry[origin + axis];
                if shift.re.is_zero() && shift.im.is_zero() {
                    continue;
                }
                let t = csub(&self.zero, shift);
                self.tpow[0] = self.one.clone();
                for k in 1..=rank {
                    self.tpow[k] = cmul(&self.tpow[k - 1], &t);
                }
                for (others, line) in &table.lines[axis] {
                    let others = usize::from(*others);
                    if others > rank {
                        continue;
                    }
                    let length = rank - others;
                    for j in (1..=length).rev() {
                        let mut total = self.values[moment_base + line[j] as usize].clone();
                        for k in 0..j {
                            let factor = cscale(&self.tpow[j - k], &self.binomials[j][k]);
                            lfma_slots::<T, FULL>(&mut total, &factor, &self.values[moment_base + line[k] as usize]);
                        }
                        self.values[moment_base + line[j] as usize] = total;
                    }
                }
            }
            if let (Some(store), Some(key)) = (store.as_ref(), key) {
                let len = table.block(rank).end;
                if dd {
                    let stored: Option<Vec<_>> = self.values[moment_base..moment_base + len]
                        .iter()
                        .flat_map(|moment| slots.iter().map(move |&slot| to_dd(&moment[slot])))
                        .collect();
                    if let Some(stored) = stored {
                        store.put_dd_moments(key, stored);
                    }
                } else {
                    let mut stored = Vec::with_capacity(2 * slots.len() * len);
                    for moment in &self.values[moment_base..moment_base + len] {
                        for &slot in slots {
                            stored.extend([moment[slot].re.to_f64(), moment[slot].im.to_f64()]);
                        }
                    }
                    store.put_moments(key, stored);
                }
            }
        }
    }

    pub fn reduce_batch(
        &mut self,
        batch: &KinematicsBatch<T>,
    ) -> Result<BatchResult<T>, ReductionError> {
        let _oem_license = crate::license::unlock();
        if batch.components != 1 {
            return Err(ReductionError::Unsupported(
                "the direct engine evaluates ordinary numbers; use the generic workspace for Dual components".into(),
            ));
        }
        let width = self.layout.width();
        if batch.values.len() != batch.rows * width {
            return Err(ReductionError::InvalidInput(format!(
                "expected {} values per row",
                width
            )));
        }
        self.profile = DirectProfile::default();
        self.master_rows = 0;
        let batched_masters = self.evaluators.iter().any(Option::is_some);
        if batched_masters {
            let started = self.timer();
            self.evaluate_masters(batch)?;
            if let Some(started) = started {
                self.profile.masters += started.elapsed();
            }
        }
        let basis_len = self.base_plan.basis.len();
        let (convention, tensor_weights) = (self.base_plan.settings.convention, self.base_plan.settings.tensor_weights);
        let mut values = Vec::with_capacity(batch.rows * basis_len * 4);
        let mut statuses = Vec::with_capacity(batch.rows);
        self.lane_conditions.clear();
        self.lane_conditions.resize(batch.rows, None);
        self.lane_gram.clear();
        self.lane_gram.resize(batch.rows, false);
        self.lane_estimate.clear();
        self.lane_estimate.resize(batch.rows, false);
        self.lane_relation.clear();
        self.lane_relation.resize(batch.rows, false);
        self.lane_heavy.clear();
        self.lane_heavy.resize(batch.rows, false);
        for row in 0..batch.rows {
            let lane_values = values.len();
            values.resize(lane_values + basis_len * 4, self.zero.clone());
            if batched_masters {
                if let Some(error) = &self.master_errors[row] {
                    statuses.push(LaneStatus::MasterFailure(error.clone()));
                    continue;
                }
            }
            let started = self.timer();
            if let Err(error) = self.read_lane(batch, row) {
                statuses.push(LaneStatus::InvalidInput(error));
                continue;
            }
            // Reuse the previous lane's variant; on a relation that does not
            // hold here, restart from the base plan. Each affinely dependent
            // subset the geometry discovers switches to a relation variant.
            // Lane-independent executors restart from the base plan always.
            if self.lane_independent
                && !(self.relation_profile.is_empty()
                    && self.lightlike_profile.is_empty()
                    && self.homogeneous_profile.is_empty()
                    && self.flat_profile.is_empty()
                    && Arc::ptr_eq(&self.plan, &self.base_plan))
            {
                self.relation_profile.clear();
                self.lightlike_profile.clear();
                self.homogeneous_profile.clear();
                self.flat_profile.clear();
                self.select_variant()?;
            }
            let mut failure = None;
            // A relation that fails after the restart fails the lane: the
            // restart would repeat the same profile.
            let mut restarted = false;
            // The lane's plan, cloned once (an atomic increment and
            // decrement) and lent to every step below.
            let plan = loop {
                let plan = self.plan.clone();
                match self.geometry(&plan) {
                    Ok(()) => break plan,
                    Err(GeometryFailure::Relation(error)) => {
                        if restarted
                            || (self.relation_profile.is_empty()
                                && self.lightlike_profile.is_empty()
                                && self.homogeneous_profile.is_empty()
                                && self.flat_profile.is_empty())
                        {
                            failure = Some(error);
                            break plan;
                        }
                        restarted = true;
                        self.relation_profile.clear();
                        self.lightlike_profile.clear();
                        self.homogeneous_profile.clear();
                        self.flat_profile.clear();
                        self.select_variant()?;
                    }
                    Err(GeometryFailure::Lightlike(mask)) => {
                        // A lightlike bubble without the dotted propagator has
                        // vanishing jets (its geometry and masters do not
                        // depend on that mass); with it, `lightlike_jets`
                        // supplies them.
                        if self.lightlike_profile.contains(&mask) {
                            failure = Some(format!("lightlike bubble {mask:#b} reported twice"));
                            break plan;
                        }
                        self.lightlike_profile.push(mask);
                        self.lightlike_profile.sort_unstable();
                        self.select_variant()?;
                    }
                    Err(GeometryFailure::Unstable(error)) => {
                        self.lane_heavy[row] = self.heavy_refused;
                        failure = Some(error);
                        break plan;
                    }
                    Err(GeometryFailure::Singular(mask, error)) => {
                        // A flat subset of six or more points takes the
                        // identity of its relation, which may be one its
                        // pinches hold already.
                        let flat = mask.count_ones() >= 6 && !self.flat_profile.contains(&mask);
                        match self.relation_support(mask) {
                            Ok((support, false))
                                if (flat || !self.relation_profile.contains(&support))
                                    && !(batched_masters && support != 0) =>
                            {
                                if !self.relation_profile.contains(&support) {
                                    self.relation_profile.push(support);
                                    self.relation_profile.sort_unstable();
                                }
                                if flat {
                                    self.flat_profile.push(mask);
                                    self.flat_profile.sort_unstable();
                                }
                                self.select_variant()?;
                            }
                            Ok((support, true))
                                if !batched_masters
                                    && (flat || !self.homogeneous_profile.iter().any(|&(h, _)| h == support)) =>
                            {
                                // Linearly dependent propagators (Coulomb
                                // exchange, or four heavy lines of two onia):
                                // partial fractions with a raised member.
                                if !self.homogeneous_profile.iter().any(|&(h, _)| h == support) {
                                    let Some(raised) = self.raised_member(support) else {
                                        failure = Some(format!(
                                            "{error}; linearly dependent propagators {support:#b} without a member to raise"
                                        ));
                                        break plan;
                                    };
                                    self.homogeneous_profile = self.homogeneous_with(support, raised);
                                    self.homogeneous_profile.sort_unstable();
                                }
                                if flat {
                                    self.flat_profile.push(mask);
                                    self.flat_profile.sort_unstable();
                                }
                                if let Err(variant) = self.select_variant() {
                                    self.homogeneous_profile.clear();
                                    self.flat_profile.clear();
                                    failure = Some(format!("{error}; {variant}"));
                                    self.select_variant()?;
                                    break plan;
                                }
                            }
                            // Why the subset has no relation to reduce by, for
                            // example an identity that holds only beyond the
                            // inputs' rounding.
                            Err(reason) => {
                                failure = Some(format!("{error}; {reason}"));
                                break plan;
                            }
                            _ => {
                                failure = Some(error);
                                break plan;
                            }
                        }
                    }
                }
            };
            self.lane_estimate[row] = self.estimate_tripped;
            self.lane_relation[row] = !self.relation_profile.is_empty()
                || !self.homogeneous_profile.is_empty()
                || !self.flat_profile.is_empty();
            if let Some(error) = failure {
                self.lane_conditions[row] = self.failed_condition;
                statuses.push(LaneStatus::Unstable(error));
                continue;
            }
            if let Some(started) = started {
                self.profile.geometry += started.elapsed();
            }
            let started = self.timer();
            if batched_masters {
                for family in 0..4 {
                    for (k, &(_, index)) in plan.masters[family].iter().enumerate() {
                        self.values[index as usize] = self.master_values
                            [row * self.master_count + self.master_offsets[family] + k]
                            .clone();
                    }
                }
            } else {
                let mu2 = self.mu_squared(batch, row);
                self.lane_mu2 = Some(mu2.clone());
                if let Err(error) = self.native_masters(&plan, &mu2) {
                    statuses.push(LaneStatus::MasterFailure(error));
                    continue;
                }
            }
            if let Some(started) = started {
                self.profile.masters += started.elapsed();
            }
            if !self.plan.lightlike.is_empty() {
                let mu2 = self.mu_squared(batch, row);
                if let Err(error) = self.lightlike_coefficients(&mu2) {
                    statuses.push(LaneStatus::Unstable(error));
                    continue;
                }
            }
            if self.plan.jet.is_some() {
                let started = self.timer();
                if let Err(error) = self.geometry_jets() {
                    statuses.push(LaneStatus::Unstable(error));
                    continue;
                }
                self.failed_condition = None;
                if let Err(error) = self.master_jets() {
                    self.lane_conditions[row] = self.failed_condition;
                    statuses.push(LaneStatus::Unstable(error));
                    continue;
                }
                if let Some(started) = started {
                    self.profile.masters += started.elapsed();
                }
            }
            if !self.external.is_empty() {
                if let Err(error) = self.inject_external() {
                    self.lane_conditions[row] = self.failed_condition;
                    statuses.push(LaneStatus::Unstable(error));
                    continue;
                }
            }
            if !self.gram_external.is_empty() {
                self.lane_gram[row] = true;
                if let Err(error) = self.inject_gram() {
                    self.lane_conditions[row] = self.failed_condition;
                    statuses.push(LaneStatus::Unstable(error));
                    continue;
                }
            }
            if let Some(unit) = plan.unit_finite {
                self.values[unit as usize] = [self.zero.clone(), self.zero.clone(), self.zero.clone(), self.one.clone()];
            }
            self.pentagon_uv_poles(&plan);
            self.detect_ir_free(&plan);
            let started = self.timer();
            self.run_program(&plan, false);
            if let Some(started) = started {
                self.profile.recurrence += started.elapsed();
            }
            if let Some(target) = self.gram_top {
                // Auxiliary expansion executor: coefficients only.
                let outcome = if self.gram_top_active { self.expand_top(target) } else { Ok(()) };
                statuses.push(match outcome {
                    Ok(()) => LaneStatus::Success,
                    Err(error) => {
                        self.lane_conditions[row] = Some(0.0);
                        LaneStatus::Unstable(error)
                    }
                });
                continue;
            }
            if self.coefficients_only && self.top_outputs_finite(&plan) {
                // The gather and output would give finite values, hence
                // `Success`: the status is the one the full lane reports, and
                // the caller reads only the coefficients.
                statuses.push(LaneStatus::Success);
                continue;
            }
            let started = self.timer();
            let (jet_len, output_order) = (self.plan.jet.as_ref().map(|jet| jet.len), self.plan.output_order);
            match jet_len {
                None => self.gather(&plan),
                // Without moment recursions only the requested order is used.
                Some(_) if self.plan.moment_program.is_empty() => self.gather_order(&plan, output_order),
                Some(len) => {
                    for order in 0..len {
                        self.gather_order(&plan, order);
                    }
                }
            }
            if let Some(started) = started {
                self.profile.gather += started.elapsed();
            }
            let started = self.timer();
            self.run_program(&plan, true);
            if let Some(started) = started {
                self.profile.recurrence += started.elapsed();
            }
            let started = self.timer();
            let mut finite = true;
            let output_order = plan.output_order;
            let source = if output_order == 0 {
                &self.values
            } else {
                &self.values_jet[output_order - 1]
            };
            let constants = &self.native_constants;
            // The native normalization is purely imaginary, i pi^(2+h).
            let p = &constants.normalization.im;
            let lane_out = &mut values[lane_values..lane_values + 4 * basis_len];
            for (index, flags) in self.output_flags.iter().enumerate() {
                let v = &source[plan.output[index] as usize];
                let uv = if flags.uv_zero { self.zero.clone() } else { v[0].clone() };
                let mut out: L4<T> = match convention {
                    Convention::OneLoop => [uv, v[1].clone(), v[2].clone(), v[3].clone()],
                    Convention::MadLoop => {
                        let mut out = [uv, v[1].clone(), v[2].clone(), v[3].clone()];
                        if flags.odd {
                            for slot in &mut out {
                                *slot = csub(&self.zero, slot);
                            }
                        }
                        out
                    }
                    Convention::IregiNative => {
                        let single_ir = csub(&v[1], &cscale(&v[2], &constants.a));
                        let finite_part = cadd(
                            &csub(&v[3], &cscale(&cadd(&uv, &v[1]), &constants.a)),
                            &cscale(&v[2], &constants.a_half_squared_minus_b),
                        );
                        [uv, single_ir, v[2].clone(), finite_part]
                            .map(|z| C::new(-(z.im * p), z.re * p))
                    }
                };
                if let Some(weight) = &flags.weight {
                    for slot in &mut out {
                        *slot = cscale(slot, weight);
                    }
                }
                for (slot, entry) in out.into_iter().enumerate() {
                    finite &= entry.re.is_finite() && entry.im.is_finite();
                    lane_out[4 * index + slot] = entry;
                }
            }
            if let Some(started) = started {
                self.profile.output += started.elapsed();
            }
            statuses.push(if finite {
                LaneStatus::Success
            } else {
                // Overflow or a vanishing divisor at this precision: no
                // conditioning estimate, so report zero (a rescue starts high).
                self.lane_conditions[row] = Some(0.0);
                LaneStatus::Unstable("nonfinite direct-engine coefficient".into())
            });
        }
        let rows = batch.rows;
        let _ = cnorm2::<T>;
        Ok(BatchResult {
            basis: self.base_plan.basis.clone(),
            components: 1,
            metadata: ResultMetadata::new(convention, tensor_weights, None),
            values,
            statuses,
            fallback_used: filled(rows, false),
            analytic_used: filled(rows, false),
            primal_envelopes: std::iter::repeat_with(|| None).take(rows).collect(),
            primal_envelope_errors: std::iter::repeat_with(|| None).take(rows).collect(),
            estimated_errors: Vec::new(), best_effort: Vec::new(),
        })
    }
}

/// Subsets with fewer coefficient terms than this are computed even when
/// shared: a lookup builds, hashes and compares a key of about 50 words and
/// reads the stored values from memory, which costs about as many cycles as
/// recomputing a triangle (59 terms at rank 3, 108 at rank 4); boxes (287
/// terms at rank 4, 543 at rank 5) and pentagons (3441) are shared.
const SHARED_MIN_TERMS: u32 = 256;

/// The same for double-double executors (amplitude stores only, see
/// `super::shared`): their arithmetic costs about ten times binary64's, so
/// shorter programs are worth a lookup.
const SHARED_MIN_TERMS_DD: u32 = 32;

/// Write the leading `count` shared binary64 values into `out` (exact in
/// the executor's domain); false if fewer were stored.
fn write_shared<T: NativeFloat>(out: &mut [L4<T>], prototype: &T, count: usize, values: &[[f64; 8]]) -> bool {
    if values.len() < count {
        return false;
    }
    for (slot_values, v) in out[..count].iter_mut().zip(values) {
        *slot_values = std::array::from_fn(|slot| C::new(exact_f64(prototype, v[2 * slot]), exact_f64(prototype, v[2 * slot + 1])));
    }
    true
}

/// `z` into a store key: the bits of `re` and `im` in binary64, of both
/// limbs of each in double-double (keys of different values never meet).
#[inline(always)]
fn push_key_bits<T: NativeFloat>(key: &mut Vec<u64>, z: &C<T>) {
    if T::FIXED_BITS == Some(106) {
        if let Some(z) = (z as &dyn std::any::Any).downcast_ref::<C<symbolica::domains::float::DoubleFloat>>() {
            let (re, im) = (z.re.into_inner(), z.im.into_inner());
            key.extend([re.hi().to_bits(), re.lo().to_bits(), im.hi().to_bits(), im.lo().to_bits()]);
            return;
        }
    }
    key.extend([z.re.to_f64().to_bits(), z.im.to_f64().to_bits()]);
}

/// A real setting of the executor (a gate, the gather scale) in a store
/// key: the bits of its binary64 value and, in double-double, of its low
/// limb (zero otherwise). A double-double gate need not be a binary64 number
/// (a direct workspace's default 1e-12 is the exact rational), so both limbs
/// are keyed.
pub(crate) fn real_key_words<T: NativeFloat>(x: &T) -> [u64; 2] {
    let low = if T::FIXED_BITS == Some(106) {
        (x as &dyn std::any::Any)
            .downcast_ref::<symbolica::domains::float::DoubleFloat>()
            .map_or(0, |x| x.into_inner().lo().to_bits())
    } else {
        0
    };
    [x.to_f64().to_bits(), low]
}

/// `z` as a double-double value (`None`: `T` is not double-double).
fn to_dd<T: NativeFloat>(z: &C<T>) -> Option<C<symbolica::domains::float::DoubleFloat>> {
    (z as &dyn std::any::Any).downcast_ref::<C<symbolica::domains::float::DoubleFloat>>().cloned()
}

/// Write the double-double value `z` into `slot` (`false`: `T` is not
/// double-double).
fn set_from_dd<T: NativeFloat>(slot: &mut C<T>, z: &C<symbolica::domains::float::DoubleFloat>) -> bool {
    match (slot as &mut dyn std::any::Any).downcast_mut::<C<symbolica::domains::float::DoubleFloat>>() {
        Some(slot) => {
            *slot = z.clone();
            true
        }
        None => false,
    }
}

/// The leading `count` stored double-double coefficients into `out` (`false`:
/// fewer stored, or `T` is not double-double).
fn write_dd_values<T: NativeFloat>(out: &mut [L4<T>], count: usize, stored: &[[C<symbolica::domains::float::DoubleFloat>; 4]]) -> bool {
    if stored.len() < count || out.len() < count {
        return false;
    }
    for (slots, value) in out[..count].iter_mut().zip(stored) {
        for (slot, z) in slots.iter_mut().zip(value) {
            if !set_from_dd(slot, z) {
                return false;
            }
        }
    }
    true
}

/// Coefficients as double-double values to store (`None`: `T` is not
/// double-double).
fn read_dd_values<T: NativeFloat>(values: &[L4<T>]) -> Option<Vec<[C<symbolica::domains::float::DoubleFloat>; 4]>> {
    values
        .iter()
        .map(|slots| Some([to_dd(&slots[0])?, to_dd(&slots[1])?, to_dd(&slots[2])?, to_dd(&slots[3])?]))
        .collect()
}

/// Key of a double-double scalar master: family, arity and the limbs of
/// every argument bit for bit (`false`: `T` is not double-double).
fn dd_master_key<T: NativeFloat>(key: &mut Vec<u64>, family: usize, arity: usize, input: &[C<T>]) -> bool {
    use symbolica::domains::float::DoubleFloat;
    key.clear();
    key.extend([7, family as u64, arity as u64]);
    for z in input {
        let Some(z) = (z as &dyn std::any::Any).downcast_ref::<C<DoubleFloat>>() else { return false };
        let (re, im) = (z.re.into_inner(), z.im.into_inner());
        key.extend([re.hi().to_bits(), re.lo().to_bits(), im.hi().to_bits(), im.lo().to_bits()]);
    }
    true
}

/// The embedder's binary64 scalar master of `family` at `input` into
/// `output` (see [`crate::MasterProvider`]); `false` when it declines. Out
/// of line: the lane path without a provider stays as it was.
#[inline(never)]
fn provided_master<T: NativeFloat>(shared: &SubsetStore, family: usize, input: &[C<T>], output: &mut [C<T>], prototype: &T) -> bool {
    let Some(provider) = shared.provider() else { return false };
    let zero = Complex::new(0.0, 0.0);
    let mut arguments = [zero; MASTER_KEY_WORDS / 2];
    for (argument, z) in arguments.iter_mut().zip(input) {
        *argument = Complex::new(z.re.to_f64(), z.im.to_f64());
    }
    let family = crate::store::MasterFamily::of_index(family);
    let Some(value) = provider.master(family, &arguments[..input.len()]) else { return false };
    for (slot, z) in output.iter_mut().zip(&value) {
        *slot = C::new(exact_f64(prototype, z.re), exact_f64(prototype, z.im));
    }
    shared.count_provider_master();
    true
}

/// A stored double-double master into the kernels' output slots.
fn write_dd_master<T: NativeFloat>(output: &mut [C<T>], stored: &[C<symbolica::domains::float::DoubleFloat>; 3]) -> bool {
    for (slot, value) in output.iter_mut().zip(stored) {
        let Some(slot) = (slot as &mut dyn std::any::Any).downcast_mut::<C<symbolica::domains::float::DoubleFloat>>() else {
            return false;
        };
        *slot = value.clone();
    }
    true
}

/// The kernels' output as a double-double master to store.
fn read_dd_master<T: NativeFloat>(output: &[C<T>]) -> Option<[C<symbolica::domains::float::DoubleFloat>; 3]> {
    let read = |k: usize| (&output[k] as &dyn std::any::Any).downcast_ref::<C<symbolica::domains::float::DoubleFloat>>().cloned();
    Some([read(0)?, read(1)?, read(2)?])
}

/// The scalar-master families, in the order of `DirectPlanData::masters`.
const MASTER_FAMILIES: [ScalarIntegral; 4] =
    [ScalarIntegral::A0, ScalarIntegral::B0, ScalarIntegral::C0, ScalarIntegral::D0];

/// oneloopmaster's native evaluator of the master family with index `family`
/// at `bits` (C0 with the hand-written negative-Källén kernel,
/// huashengshao/TIRust#22).
fn native_evaluator<T: NativeFloat>(family: usize, bits: u32) -> Result<oneloop::NativeEvaluator<T>, String>
where
    Complex<T>: EvaluationDomain,
{
    let family = MASTER_FAMILIES[family];
    let mut evaluator = oneloop::NativeEvaluator::with_binary_precision(family, bits)?;
    if family == ScalarIntegral::C0 {
        evaluator.set_handwritten_negative_kallen_c0(true);
    }
    Ok(evaluator)
}

/// The PV Gram gate's conditioning of a solved `size x size` Gram system:
/// the smaller of its Hadamard-relative determinant and `|det Z|^(1/size)`
/// against the recursion's kinematic `scale`.
fn gram_condition<T: NativeFloat>(quality: &SolveQuality<T>, size: usize, scale: &T, prototype: &T) -> T {
    let mut scaled = quality.determinant.clone();
    for _ in 1..size {
        scaled = scaled.sqrt();
    }
    if size == 3 {
        scaled = quality.determinant.clone().powf(&(prototype.one() / &prototype.from_usize(3)));
    }
    let scaled = if scale.is_zero() { scale.clone() } else { scaled / scale };
    if scaled < quality.relative_determinant {
        scaled
    } else {
        quality.relative_determinant.clone()
    }
}

/// Conditioning estimates of a triangle integral's 2 x 2 PV Gram system `Z`, solved
/// with `quality`, at recursion depth `power` (huashengshao/TIRust#62). With
/// `D = |det Z| / max |Z_ij|^2` (`gram_scale` the largest entry), the row
/// balance `B = min(1, D / H)` (`H` the Hadamard ratio, so `B` is the product
/// of `Z`'s row norms over `max |Z_ij|^2`: about `D^(1/2)` next to a lightlike
/// leg, about 1 at collinear legs) and `G = |det Z|^(1/2) / scale` on the
/// recursion's kinematic `scale` (Gram, f and m0^2):
/// - the estimate `(G D^(1/2) B)^power`, times `D^(1/2)` at rank 1, held
///   against the threshold;
/// - the Gram system's own, `(D B)^power`, times `D^(1/2)` at rank 1 (`G` at
///   its largest, `D^(1/2)`), held against the fixed-precision floor
///   (`triangle_floor`). It leaves lanes whose `G` alone is small (small
///   momenta against heavy masses) to the threshold.
///
/// Each step solves `Z x = R` with `R` rounded on `scale`, not on `Z`'s rows,
/// so it amplifies that rounding by about `scale ||Z^-1|| = 1 / (G D^(1/2))`;
/// the Hadamard ratio and `G` (`gram_condition`) miss this where the Källén
/// function vanishes. Measured against 1024 bits near collinear legs: up to
/// `0.1 u D^-1.5` at rank 1 (C0's own loss, its sector formulas divide by
/// `lambda^(1/2)`) and `0.4 u D^-rank` above; next to a lightlike leg with the
/// other two invariants nearly equal, up to a further `D^(1/2)` per step
/// (rank 1 up to `D^-1`, rank 2 `D^-2.5`, rank 3 `D^-4`), which `B` carries.
fn triangle_estimates<T: NativeFloat>(quality: &SolveQuality<T>, scale: &T, gram_scale: &T, power: u64) -> (T, T) {
    if scale.is_zero() || gram_scale.is_zero() || quality.relative_determinant.is_zero() {
        return (scale.zero(), scale.zero());
    }
    let d = quality.determinant.clone() / &(gram_scale.clone() * gram_scale);
    let mut balance = d.clone() / &quality.relative_determinant;
    if balance > scale.one() {
        balance = scale.one();
    }
    let root = d.sqrt();
    let lost = root.clone() * &balance;
    let geometric = quality.determinant.clone().sqrt() / scale;
    let once = if power == 1 { root.clone() } else { scale.one() };
    let estimate = (geometric * &lost).pow(power) * &once;
    let own = (root * &lost).pow(power) * &once;
    (estimate, own)
}

/// Per-rank amplification of a PV step by heavy lines against small
/// invariants (huashengshao/TIRust#101): `(h - 2 g) ||Z^-1||_inf`, with `h`
/// the largest `|f_i| = |s_0i - m_i^2 + m_0^2|`, `g` the largest Gram entry
/// `|Z_ij|` (`h > 2 g`), and `inverse` the solved `size x size` system
/// `Z^-1`, row-major.
///
/// Each step solves `Z x = R` with `R` of the masses' size `h` (the `f_i`
/// times the coefficients below, and the pinched subsets' coefficients),
/// while the result stays of the size of those coefficients: it cancels,
/// and rounding is amplified by about `h ||Z^-1||`. The Gram gate holds
/// `min(H, |det Z|^(1/n) / scale)` (`H` the Hadamard ratio) to the
/// threshold: the smaller factor, where the loss is about their product
/// `(h / g) kappa(Z)`. Binary64 boxes with `s` of a few GeV^2 against
/// `m_t^2` were served 0.97 off at rank 3, about `1e4` per rank, every
/// master and both Gram determinants ordinary. [`heavy_estimate`] adds the
/// masters' allowance and the bubbles' weight.
///
/// Only the part of `h` beyond twice the Gram entries counts: where the
/// masses are at most a few times the invariants, the Gram gate's own
/// estimate stands, unchanged. An eight-point lane of masses 1 to 5 against
/// unit shifts keeps its binary64 value (its rank-5 box, `h = 4.5 g`, would
/// cost 28 bits with `h - g`); on the calibration scan `h - g` refused 59
/// more good lanes for 24 more bad ones caught. A heavy origin alone
/// (`m_0^2`, with the `f_i` of the invariants' size: equal heavy masses)
/// does not count either: on those boxes it changes nothing, and the
/// suites' lanes with it (closed heavy-quark loops of two onia, near-forward
/// g g > H H top boxes, a unit-mass triangle with small invariants, 1.4e-10
/// off at rank 3 where `m_0^2 ||Z^-1||` is 1e3) keep their measured accuracy
/// without it.
fn heavy_amplification<T: NativeFloat>(inverse: &[C<T>], size: usize, heavy: &T, gram_scale: &T) -> T {
    let mut norm = heavy.zero();
    for row in inverse.chunks(size) {
        let mut sum = heavy.zero();
        for value in row {
            sum += &cnorm2(value).sqrt();
        }
        if sum > norm {
            norm = sum;
        }
    }
    (heavy.clone() - gram_scale - gram_scale) * &norm
}

/// The heavy-line estimate of a PV subset of `size` momenta at coefficient
/// rank `power` (huashengshao/TIRust#101), from its per-rank amplification
/// `A` ([`heavy_amplification`]): `A^power` times an allowance for the
/// masters' accuracy, which the floor holds to `2^(p - kept)`. The
/// allowances and the bubble weight are empirical (see [`HEAVY_KEPT_BITS`]
/// for their calibration and held-out check).
///
/// - Triangle: `A^(power + 3/2)`; box (and larger): `A^(power + 1/2)`. The
///   subset's own binary64 master loses accuracy with the same kinematics:
///   on the calibration scan the C0 and D0 of subsets with `A` from `2^10`
///   to `2^16` were 10^3.1 to 10^5.4 units of `2^-53` off at the 90th
///   percentile (medians within a few units), and that error goes through
///   the same `A^power`: without an allowance the rank-1 boxes at `s` below
///   1e2 were served up to 4.1e-6 off (lane 6620: `A = 2^16`, box master
///   7.5e-11 off, 9.0e-7). At the same floor the triangle's `A^(3/2)`
///   catches 186 more bad lanes than `A` (40 more beyond 1e-8) for 214 more
///   good lanes refused, and the box's `A^(1/2)` refuses 262 fewer good
///   lanes than `A` for 30 fewer bad lanes caught.
/// - Bubble: `A^power / HEAVY_BUBBLE_WEIGHT` (16). Its masters (A0, B0) stay
///   within a few units of `2^-53`, and its coefficients reach the lane only
///   through the larger subsets' pinches: a lane refused on a bubble alone
///   (488 on the calibration scan) was `10^-1.89` (median) to `10^-0.51`
///   (90th percentile) of `2^-53 A^power` off, 2.9e-10 at the 90th
///   percentile at `2^23`. Binary64 refuses bubbles from `A^power = 2^23`
///   on.
fn heavy_estimate<T: NativeFloat>(amplification: &T, size: usize, power: u64) -> T {
    let estimate = amplification.clone().pow(power);
    match size {
        1 => estimate / &amplification.from_usize(HEAVY_BUBBLE_WEIGHT),
        2 => estimate * amplification * &amplification.clone().sqrt(),
        _ => estimate * &amplification.clone().sqrt(),
    }
}

/// `2^-(bits - margin)` in the domain of `prototype`.
fn tolerance_at<T: NativeFloat>(prototype: &T, bits: u32, margin: i64) -> T {
    let exponent = i64::from(bits) - margin;
    let two = prototype.from_usize(2);
    if exponent >= 0 {
        prototype.one() / &two.pow(exponent as u64)
    } else {
        two.pow((-exponent) as u64)
    }
}

/// The largest Laurent slot of `value`, in modulus.
fn lsize<T: NativeFloat>(value: &L4<T>) -> T {
    let mut size = cnorm2(&value[0]).sqrt();
    for z in &value[1..] {
        size = max_of(size, cnorm2(z).sqrt());
    }
    size
}

fn max_of<T: NativeFloat>(a: T, b: T) -> T {
    if b > a { b } else { a }
}

/// `error / |value|` (largest slot), zero for a value without error.
fn relative_error<T: NativeFloat>(value: &L4<T>, error: &T, prototype: &T) -> T {
    if error.is_zero() { prototype.zero() } else { error.clone() / &lsize(value) }
}

/// `value / (a - 2 eps)` through the finite term for complex `a != 0`: as
/// `div_dimension` (`1/a + 2 eps/a^2 + 4 eps^2/a^3`).
fn div_dimension_complex<T: NativeFloat>(value: &L4<T>, a: &C<T>) -> L4<T> {
    let inverse = cinv(a);
    let two = inverse.re.from_usize(2);
    let inverse2 = cscale(&cmul(&inverse, &inverse), &two);
    let inverse3 = cscale(&cmul(&inverse2, &inverse), &two);
    let [uv, ir1, ir2, finite] = value;
    [
        cmul(uv, &inverse),
        cadd(&cmul(ir1, &inverse), &cmul(ir2, &inverse2)),
        cmul(ir2, &inverse),
        cadd(&cadd(&cmul(finite, &inverse), &cmul(&cadd(uv, ir1), &inverse2)), &cmul(ir2, &inverse3)),
    ]
}

/// Width of each propagator's power field in the packed IBP keys of an
/// `n`-propagator plan: the 64 key bits shared equally (dotted plans have at
/// most six propagators, so at least 10 bits: powers up to 1023).
pub(crate) fn ibp_field_bits(n: usize) -> u32 {
    u64::BITS / n.max(1) as u32
}

/// Largest power a packed IBP field of `bits` bits holds.
pub(crate) fn ibp_field_max(bits: u32) -> u64 {
    if bits >= u64::BITS { u64::MAX } else { (1u64 << bits) - 1 }
}

/// One in field `i` of a packed IBP key.
fn ibp_unit(bits: u32, i: usize) -> u64 {
    1u64 << (bits as usize * i)
}

/// Power of propagator `i` in a packed IBP key.
fn ibp_power(packed: u64, bits: u32, i: usize) -> u64 {
    (packed >> (bits as usize * i)) & ibp_field_max(bits)
}

/// The binary64 value `x` exactly in the executor's number type.
fn exact_f64<T: NativeFloat>(prototype: &T, x: f64) -> T {
    match (&x as &dyn std::any::Any).downcast_ref::<T>() {
        Some(value) => value.clone(),
        None => symbolica::domains::float::Float::with_val(53, x)
            .try_to_rational()
            .map_or_else(|| prototype.zero(), |exact| prototype.from_rational(&exact)),
    }
}

/// `rank! / prod(e!)` in the carrier: exact integers at every rank,
/// converted once (correctly rounded where the carrier is narrower).
fn multinomial_in<T: NativeFloat>(prototype: &T, e: [u16; 4]) -> T {
    let binomial = |n: u64, k: u64| {
        (0..k).fold(symbolica::domains::integer::Integer::from(1), |acc, i| {
            acc * &symbolica::domains::integer::Integer::from(n - i) / &symbolica::domains::integer::Integer::from(i + 1)
        })
    };
    let mut total = 0u64;
    let mut value = symbolica::domains::integer::Integer::from(1);
    for &x in &e {
        total += u64::from(x);
        value = value * &binomial(total, u64::from(x));
    }
    // The former u64 path, bit for bit, wherever the value fits.
    match u64::try_from(value.clone()) {
        Ok(small) => prototype.from_usize(small as usize),
        Err(_) => prototype.from_rational(&symbolica::domains::rational::Rational::from(value)),
    }
}

#[cfg(test)]
mod tests {
    use symbolica::domains::float::DoubleFloat;

    use super::*;
    use crate::DirectReductionPlan;

    /// C0 arguments (p1², p2², p3², m1², m2², m3², mu²): three massive
    /// propagators, Källén function of the invariants (1, 2, 2.5) = -7.75.
    const NEGATIVE_KALLEN_C0: [f64; 7] = [1.0, 2.0, 2.5, 0.7, 1.3, 2.1, 1.0];

    /// The default direct workspace's C0 evaluator against oneloop's two
    /// kernels for this sector: bit for bit the hand-written one, and not
    /// the generated code (oneloop's default; huashengshao/TIRust#22).
    fn assert_native_c0_is_handwritten<T: NativeFloat>(prototype: T)
    where
        Complex<T>: EvaluationDomain,
    {
        let input: Vec<C<T>> = NEGATIVE_KALLEN_C0
            .iter()
            .map(|&x| C::new(exact_f64(&prototype, x), prototype.zero()))
            .collect();
        let evaluate = |evaluator: &mut oneloop::NativeEvaluator<T>| {
            let mut output = vec![czero(&prototype); 3];
            evaluator.evaluate(&input, &mut output).unwrap();
            output
        };
        let plan = DirectReductionPlan::new(ReductionSettings::new(3, 0)).unwrap();
        let mut workspace = plan.workspace(prototype.clone()).unwrap();
        let engine = evaluate(workspace.executor.native[2].as_mut().expect("a C0 evaluator"));
        let bits = prototype.get_precision();
        let mut handwritten = oneloop::NativeEvaluator::<T>::with_binary_precision(ScalarIntegral::C0, bits).unwrap();
        handwritten.set_handwritten_negative_kallen_c0(true);
        let mut generated = oneloop::NativeEvaluator::<T>::with_binary_precision(ScalarIntegral::C0, bits).unwrap();
        let (handwritten, generated) = (evaluate(&mut handwritten), evaluate(&mut generated));
        assert_ne!(handwritten, generated, "the point does not tell the two kernels apart at {bits} bits");
        assert_eq!(engine, handwritten, "{bits} bits");
    }

    /// Two Coulomb pentagons (tests/onia.rs) that differ only in the order of
    /// their propagators: the dependent triple D1 + D3 = 2 D2 sits at
    /// {1, 2, 3} (raised member 2) or at {0, 1, 2} (raised member 1). Their
    /// relation and lightlike profiles agree and their homogeneous profiles
    /// do not, so they need different plan variants. Neither one executor
    /// nor the variants that the executors of one plan share hand one lane
    /// the other's plan: every lane equals its value from a plan of its own.
    #[test]
    fn lanes_differing_only_in_their_homogeneous_profile_do_not_share_a_plan() {
        let (k, q1, q4) = ([5.0, 0.0, 0.0, 4.0], [1.0, 2.0, -1.0, 0.5], [-2.0, 1.0, 3.0, -1.0]);
        let along = |s: f64| -> [f64; 4] { std::array::from_fn(|i| q1[i] + s * k[i]) };
        let shifts = [[0.0; 4], q1, along(1.0), along(2.0), q4];
        let masses = [0.0, 9.0, 0.0, 9.0, 2.0];
        let lane = |order: [usize; 5]| -> Vec<C<f64>> {
            let mut values: Vec<C<f64>> =
                order.iter().flat_map(|&i| shifts[i].iter().map(|&x| C::new(x, 0.0))).collect();
            values.extend(order.iter().map(|&i| C::new(masses[i], 0.0)));
            values.push(C::new(3.0, 0.0));
            values
        };
        let (a, b) = (lane([0, 1, 2, 3, 4]), lane([1, 2, 3, 4, 0]));
        let batch = |lanes: &[&Vec<C<f64>>]| KinematicsBatch {
            rows: lanes.len(),
            components: 1,
            values: lanes.iter().flat_map(|lane| lane.iter().cloned()).collect(),
        };
        let bits = |result: &BatchResult<f64>, row: usize| -> Vec<u64> {
            result.lane(row).expect("an accepted lane").iter().flat_map(|z| [z.re.to_bits(), z.im.to_bits()]).collect()
        };
        for rank in [1u16, 2] {
            let plan = || DirectReductionPlan::new(ReductionSettings::new(5, rank)).unwrap();
            // Each lane alone, from a plan of its own, and its profiles.
            let alone = |values: &Vec<C<f64>>| {
                let mut workspace = plan().workspace(0.0f64).unwrap();
                let result = workspace.reduce_batch(&batch(&[values])).unwrap();
                let executor = &workspace.executor;
                let profiles = (
                    executor.relation_profile.clone(),
                    executor.lightlike_profile.clone(),
                    executor.homogeneous_profile.clone(),
                );
                (bits(&result, 0), profiles)
            };
            let ((a_bits, a_profiles), (b_bits, b_profiles)) = (alone(&a), alone(&b));
            assert_eq!((&a_profiles.0, &a_profiles.1), (&b_profiles.0, &b_profiles.1), "rank {rank}");
            assert_eq!(a_profiles.2, vec![(0b01110, 2)], "rank {rank}");
            assert_eq!(b_profiles.2, vec![(0b00111, 1)], "rank {rank}");
            // One plan: separate executors (sharing its variants) and one executor.
            let shared = plan();
            let mut first = shared.workspace(0.0f64).unwrap();
            assert_eq!(bits(&first.reduce_batch(&batch(&[&a])).unwrap(), 0), a_bits, "rank {rank}");
            // The plan holds two distinct variants, one per homogeneous
            // profile (checked before lane b runs: handed a's variant, b's
            // geometry would restart from the base plan without end).
            let base = first.executor.base_plan.clone();
            let a_variant = base.variant(&a_profiles.0, &a_profiles.1, &a_profiles.2).unwrap();
            let b_variant = base.variant(&b_profiles.0, &b_profiles.1, &b_profiles.2).unwrap();
            assert!(!Arc::ptr_eq(&a_variant, &b_variant), "rank {rank}");
            assert!(Arc::ptr_eq(&first.executor.plan, &a_variant), "rank {rank}");
            let mut second = shared.workspace(0.0f64).unwrap();
            assert_eq!(bits(&second.reduce_batch(&batch(&[&b])).unwrap(), 0), b_bits, "rank {rank}");
            // Each executor ran its own lane's variant of the shared plan.
            assert!(Arc::ptr_eq(&second.executor.base_plan, &base), "rank {rank}");
            assert!(Arc::ptr_eq(&second.executor.plan, &b_variant), "rank {rank}");
            let both = shared.workspace(0.0f64).unwrap().reduce_batch(&batch(&[&a, &b])).unwrap();
            assert_eq!((bits(&both, 0), bits(&both, 1)), (a_bits.clone(), b_bits.clone()), "rank {rank}");
            let both = shared.workspace(0.0f64).unwrap().reduce_batch(&batch(&[&b, &a])).unwrap();
            assert_eq!((bits(&both, 0), bits(&both, 1)), (b_bits, a_bits), "rank {rank}");
        }
    }

    #[test]
    fn double_double_key_bits_hold_both_limbs() {
        // Two double-double values equal in the high limb, different in the
        // low one: different keys (four words each); binary64 values take two.
        let a = C::new(DoubleFloat::from(1.0), DoubleFloat::from(-3.0));
        let b = C::new(DoubleFloat::from(1.0) + DoubleFloat::from(2f64.powi(-80)), DoubleFloat::from(-3.0));
        assert_eq!(a.re.into_inner().hi(), b.re.into_inner().hi());
        assert_ne!(a.re.into_inner().lo(), b.re.into_inner().lo());
        let (mut ka, mut kb) = (Vec::new(), Vec::new());
        push_key_bits(&mut ka, &a);
        push_key_bits(&mut kb, &b);
        assert_eq!((ka.len(), kb.len()), (4, 4));
        assert_ne!(ka, kb);
        let mut binary64 = Vec::new();
        push_key_bits(&mut binary64, &C::new(1.0f64, -3.0));
        assert_eq!(binary64, vec![1.0f64.to_bits(), (-3.0f64).to_bits()]);
        // Real settings: both limbs in double-double, a zero low word otherwise.
        assert_eq!(real_key_words(&DoubleFloat::from(1e-15)), [1e-15f64.to_bits(), 0.0f64.to_bits()]);
        assert_eq!(real_key_words(&1e-15f64), [1e-15f64.to_bits(), 0]);
        let gate = DoubleFloat::from(1e-12) + DoubleFloat::from(2f64.powi(-100));
        assert_ne!(real_key_words(&gate), real_key_words(&DoubleFloat::from(1e-12)));
    }

    #[test]
    fn double_double_moment_keys_hold_both_limbs_of_the_coefficients() {
        // A gather's moment key holds the coefficients it sums: coefficients
        // that differ in a low limb only give another key (a key of their
        // high limbs would hand the gather the moments of other
        // coefficients). Nudging an input cannot show this end to end: it
        // also moves the high limbs of rounding-level coefficients.
        let plan = DirectReductionPlan::new(ReductionSettings::new(5, 5)).unwrap();
        let mut workspace = plan.workspace(DoubleFloat::from(0.0)).unwrap();
        workspace.reduce_batch(&crate::direct::dd_sharing_tests::pentagon_lanes()).unwrap();
        let executor = &mut workspace.executor;
        let data = executor.plan.clone();
        let gather = data.gathers.iter().find(|gather| data.subsets[gather.subset].members.len() == 5).expect("a pentagon gather");
        let key = executor.moment_key::<true>(gather);
        assert_eq!(executor.moment_key::<true>(gather), key);
        // The first coefficient the key reads (lambda 0, the first kappa),
        // its finite slot's real part.
        assert!(gather.kappas[0].degree <= gather.moment_rank);
        let index = gather.coefficient[0];
        assert_ne!(index, u32::MAX);
        let value = &mut executor.values[index as usize][3].re;
        let hi = value.into_inner().hi();
        assert_ne!(hi, 0.0);
        let nudged = value.clone() + DoubleFloat::from(hi * 2f64.powi(-80));
        assert_eq!(nudged.into_inner().hi(), hi);
        assert_ne!(nudged.into_inner().lo(), value.into_inner().lo());
        *value = nudged;
        assert_ne!(executor.moment_key::<true>(gather), key, "the moment key ignores a coefficient's low limb");
    }

    #[test]
    fn native_c0_takes_the_handwritten_negative_kallen_kernel() {
        // Binary64 and the double-double rescue tier.
        assert_native_c0_is_handwritten(0.0f64);
        assert_native_c0_is_handwritten(DoubleFloat::from(0.0));
    }
}
