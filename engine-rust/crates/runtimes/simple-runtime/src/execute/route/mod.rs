//! Adaptive inpaint routing — decision layer, kept separate from the
//! reconstruction implementations (see docs/adaptive-inpaint-routing.md).
//!
//! P1 split: `selector` answers *which* path runs (windowed vs page pass,
//! window size, caps); `strategies` executes one path on a base image. The
//! model-free tiers still live in `execute/tiered_fill` (they were the shipped
//! cascade first); P2/P3 grow this module (auto mode, RouteReport diagnostics,
//! evaluation + escalation) without touching the model crates.

pub mod deghost;
pub mod evaluator;
pub mod selector;
pub mod strategies;
pub mod texture;

use serde::Serialize;

/// Summary of the P3 evaluator pass (auto mode only): what was measured,
/// what failed, what the escalation fixed. `None` = evaluator off (every
/// manual path).
#[derive(Serialize)]
pub struct EvalSummary {
    pub checked: usize,
    pub failed: usize,
    /// Failed regions the escalation re-ran the model on (dilated context).
    pub escalated: usize,
    /// Of those, how many now pass.
    pub resolved: usize,
    /// Residuals still failing that were force-filled with Telea.
    pub telea_filled: usize,
    /// Set when escalation was skipped for a pathological residual count.
    pub skipped: Option<String>,
    pub attempts: Vec<serde_json::Value>,
}

/// Why one inpaint call took the path it did (P2 routing diagnostics). The
/// pipeline path persists it as `<debug>/6_route.json`; every path logs one
/// `Route: {json}` INFO line so folder jobs stay greppable without debug
/// artifacts. P3 appends evaluation + fallback-attempt records here.
#[derive(Serialize)]
pub struct RouteReport {
    /// What was requested: "Auto" or the manual model name.
    pub requested: String,
    /// Model that actually ran (Auto resolves; manual passes through).
    pub model: String,
    pub auto: bool,
    /// Model-free tier results, when tiered_cleanup ran.
    pub tiered: Option<TieredCounts>,
    /// Which reconstruction ran: "model-free" | "windows" | "page-pass".
    pub path: String,
    /// Window plan as decided (count/area vs shrunk-page cost).
    pub windows: Option<WindowPlan>,
    /// Human-readable decision trail, one entry per choice made.
    pub why: Vec<String>,
    /// P3: evaluator pass result (auto mode; None on manual paths).
    pub evaluation: Option<EvalSummary>,
    /// P3.5: per-cell flat-fill de-ghost pass (auto mode; None on manual).
    pub deghost: Option<deghost::DeghostStats>,
}

#[derive(Serialize)]
pub struct TieredCounts {
    pub filled: usize,
    pub left: usize,
}

#[derive(Serialize)]
pub struct WindowPlan {
    pub count: usize,
    pub area: u64,
    pub page_cost: u64,
}

/// Cascade tunables. The defaults reproduce the shipped (a929c33) behavior
/// byte-for-byte — that is the P0→P1 md5 identity gate. Later phases expose
/// this as user/job config; nothing reads env knobs here on purpose (the
/// existing SUIREN_* switches stay at their current call sites).
#[derive(Clone, Debug)]
pub struct RouteConfig {
    /// Window-count cap for LaMa-family passes: more merged windows than this
    /// flip the page to the (shrunk) page pass. Known quality cliff — dense
    /// pages (73/270 components measured) hit it; the router must eventually
    /// replace this count gate with merge-aware clustering (P3+).
    pub max_model_windows: usize,
    /// Diffusion sidecars cost minutes per call — hard window cap.
    pub max_diffusion_windows: usize,
    /// Windows win even when their summed area exceeds the shrunk page cost,
    /// up to this factor (native scale is the point, not pixel budget).
    pub window_area_factor: f64,
    /// LaMa Large/MPE windows cap at the model's 512px training scale.
    pub lama_window_cap: u16,
    /// A page pass must shrink to stay in-distribution for LaMa.
    pub page_pass_cap: u16,
    /// P3: evaluate the model's work per hard component and locally
    /// re-reconstruct what fails. Off for manual paths (identity contract);
    /// on for `for_auto()`.
    pub evaluate: bool,
    /// P3.5: per-CELL flat-fill de-ghost after the model pass (auto only;
    /// SUIREN_FLATFILL=0 disables). Repairs ghosts the component-averaged
    /// evaluator dilutes away — see `deghost` module docs.
    pub flatfill: bool,
    /// Evaluator thresholds.
    pub eval: evaluator::EvalConfig,
    /// Escalation budget: total failed area beyond this fraction of the page
    /// is skipped (too many residuals = the evaluator disagrees with the
    /// whole page; re-painting specks one by one would thrash the GPU).
    pub escalation_max_page_factor: f64,
    /// P4 SPIKE ONLY (never nonzero in shipped configs): replaces the
    /// lama_dilated ladder rung with a texture reconstructor on condemned
    /// components, for A/B evaluation. 0=off, 1=shiftmap, 2=fsr_best,
    /// 3=fsr_fast, 4=patch-fill. Selected only via SUIREN_TEXTURE in auto.
    pub texture_mode: u8,
}

impl Default for RouteConfig {
    fn default() -> Self {
        Self {
            max_model_windows: 40,
            max_diffusion_windows: 8,
            window_area_factor: 12.0,
            lama_window_cap: 512,
            page_pass_cap: 1024,
            evaluate: false,
            flatfill: false,
            eval: evaluator::EvalConfig::default(),
            escalation_max_page_factor: 0.08,
            texture_mode: 0,
        }
    }
}

impl RouteConfig {
    /// The adaptive (auto-mode) policy. Differences from the shipped manual
    /// defaults are deliberate and measured (P0 corpus route reports):
    /// - window count cap 40 → 150: pages with dozens of merged components
    ///   (43/70/94 on the P0 corpus) only exceeded the COUNT cap while their
    ///   summed area stayed well inside the 12x cost budget; the shrunk page
    ///   pass they were sent to is the quality compromise windowing exists to
    ///   avoid. Ultra-dense pages (p33: 243 windows / 62 MP = 27x) still
    ///   fail the area cap and keep the page pass.
    /// - evaluation + local refinement on: manual picks keep byte-identical
    ///   behavior; auto pays one CPU measurement pass and only re-runs the
    ///   model where residuals were detected.
    pub fn for_auto() -> Self {
        let texture_mode = match std::env::var("SUIREN_TEXTURE").ok().as_deref() {
            // P4 spike knob; evaluation only, never set by callers.
            Some("shiftmap") => 1,
            Some("fsr_best") => 2,
            Some("fsr_fast") => 3,
            Some("patch") => 4,
            _ => 0,
        };
        Self {
            max_model_windows: 150,
            evaluate: true,
            // De-ghost flat-fill on by default in auto; kill switch for A/B.
            flatfill: std::env::var("SUIREN_FLATFILL").as_deref() != Ok("0"),
            texture_mode,
            ..Default::default()
        }
    }
}
