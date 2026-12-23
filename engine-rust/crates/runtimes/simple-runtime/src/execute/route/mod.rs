//! Adaptive inpaint routing — decision layer, kept separate from the
//! reconstruction implementations (see docs/adaptive-inpaint-routing.md).
//!
//! P1 split: `selector` answers *which* path runs (windowed vs page pass,
//! window size, caps); `strategies` executes one path on a base image. The
//! model-free tiers still live in `execute/tiered_fill` (they were the shipped
//! cascade first); P2/P3 grow this module (auto mode, RouteReport diagnostics,
//! evaluation + escalation) without touching the model crates.

pub mod selector;
pub mod strategies;

use serde::Serialize;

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
}

impl Default for RouteConfig {
    fn default() -> Self {
        Self {
            max_model_windows: 40,
            max_diffusion_windows: 8,
            window_area_factor: 12.0,
            lama_window_cap: 512,
            page_pass_cap: 1024,
        }
    }
}
