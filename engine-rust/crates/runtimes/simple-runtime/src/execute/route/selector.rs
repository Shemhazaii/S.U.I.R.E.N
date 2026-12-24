//! Routing decisions. Every function here is pure — they answer the exact
//! questions the shipped cascade asked inline (a929c33), which is what makes
//! the P1 refactor identity-testable. Unit tests pin today's decision matrix,
//! including the measured P0 corpus numbers.

use super::RouteConfig;
use crate::settings::{Inpainter, InpainterSettings};

/// Edit models (sd.cpp sidecars) that window internally and redraw whole
/// windows; they bypass LaMa's scale/cap rules.
pub fn is_diffusion(inpainter: Inpainter) -> bool {
    matches!(
        inpainter,
        Inpainter::QwenEdit | Inpainter::Flux2Klein | Inpainter::Flux3Klein
    )
}

/// Resolve a requested inpainter to the model that actually runs. Manual
/// picks pass through untouched (that is the P1 md5-identity contract);
/// `Auto` is the adaptive policy, pinned today to LaMa Large — the shipped
/// quality ceiling with the full cascade enabled. Per-region classification
/// and VRAM-aware resolution grow here in P3, not at the call sites.
pub fn resolve_model(requested: Inpainter) -> Inpainter {
    match requested {
        Inpainter::Auto => Inpainter::LamaLarge,
        m => m,
    }
}

/// Run the model in page-scale windows around the masked regions at all?
/// Diffusion picks stay on one pass over the mask crop unless the user opted
/// into Koharu-style edit windows (which need layout instances to clamp to).
pub fn want_windows(cfg: &InpainterSettings, diffusion: bool, places_present: bool) -> bool {
    cfg.windowed_inpaint && (!diffusion || (cfg.edit_windows && places_present))
}

/// Window side budget for the windowed pass, keyed on the RESOLVED model
/// (Auto behaves exactly like the model it resolved to). The
/// lama_large/lama_mpe weights are trained at 512px: fed native windows up
/// to 1024, screentone/hair features come in finer than the network learned
/// and Large pastes flat white through textured lettering (page-11
/// regression, 2212). AOT has no such cap.
pub fn window_size(model: Inpainter, inpainting_size: u16, route: &RouteConfig) -> u16 {
    match model {
        Inpainter::LamaLarge | Inpainter::LamaMpe => inpainting_size.min(route.lama_window_cap),
        _ => inpainting_size,
    }
}

/// Window-vs-page-pass gate. Windows exist for quality, not cost: they keep
/// the model at the page's own scale, while a page pass shrinks the whole
/// artwork. The caps only bound runaway fan-out (huge windows, tiny speckles).
pub fn windows_feasible(
    win_count: usize,
    sum_area: u64,
    page_cost: f64,
    diffusion: bool,
    route: &RouteConfig,
) -> bool {
    if win_count == 0 {
        return false;
    }
    let cap = if diffusion {
        route.max_diffusion_windows
    } else {
        route.max_model_windows
    };
    win_count <= cap && (sum_area as f64) <= page_cost * route.window_area_factor
}

/// LaMa's learned filters only reconstruct coherently at their training
/// scale (<=1024 in practice): a full-size page puts FFC's global spectrum far
/// out of distribution and the model flattens masked regions to paper white.
/// Diffusion edit models self-window, so they take the configured size.
pub fn page_pass_size(cfg: &InpainterSettings, diffusion: bool, route: &RouteConfig) -> u16 {
    if diffusion {
        cfg.inpainting_size
    } else {
        cfg.inpainting_size.min(route.page_pass_cap)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings(inpainter: Inpainter, size: u16) -> InpainterSettings {
        InpainterSettings {
            inpainter,
            inpainting_size: size,
            ..Default::default()
        }
    }

    #[test]
    fn p0_p12_dense_sfx_page_keeps_native_windows() {
        // journal: "27 window(s), 4152350 px vs 2292480 px page pass"
        assert!(windows_feasible(
            27,
            4_152_350,
            2_292_480.0,
            false,
            &RouteConfig::default()
        ));
    }

    #[test]
    fn p0_dense_pages_hit_the_count_cliff() {
        // measured hard-component counts 73 / 270 / 94: today they flip to the
        // shrunk page pass. Pinning the cliff so a future merge-aware router
        // change FAILS this test on purpose (see RouteConfig docs).
        let r = RouteConfig::default();
        assert!(!windows_feasible(73, 1_000_000, 2_292_480.0, false, &r));
        assert!(!windows_feasible(270, 3_000_000, 2_292_480.0, false, &r));
    }

    #[test]
    fn window_area_factor_bounds_runaway_fanout() {
        let r = RouteConfig::default();
        // exactly at the cap (40 windows) is fine; 41 is not
        assert!(windows_feasible(40, 0, 1.0, false, &r));
        assert!(!windows_feasible(41, 0, 1.0, false, &r));
        // area gate: 12x page cost passes, 12x+1 does not
        assert!(windows_feasible(10, 12_000_000, 1_000_000.0, false, &r));
        assert!(!windows_feasible(10, 12_000_001, 1_000_000.0, false, &r));
    }

    #[test]
    fn diffusion_has_tighter_window_cap() {
        let r = RouteConfig::default();
        assert!(windows_feasible(8, 0, 1.0, true, &r));
        assert!(!windows_feasible(9, 0, 1.0, true, &r));
    }

    #[test]
    fn empty_window_plan_rejected() {
        assert!(!windows_feasible(
            0,
            0,
            1_000_000.0,
            false,
            &RouteConfig::default()
        ));
    }

    #[test]
    fn lama_large_windows_capped_at_trained_scale() {
        let r = RouteConfig::default();
        assert_eq!(window_size(Inpainter::LamaLarge, 2048, &r), 512);
        assert_eq!(window_size(Inpainter::LamaMpe, 2048, &r), 512);
        assert_eq!(window_size(Inpainter::LamaAot, 2048, &r), 2048);
        // Auto behaves exactly like the model it resolved to
        assert_eq!(window_size(resolve_model(Inpainter::Auto), 2048, &r), 512);
    }

    #[test]
    fn page_pass_shrinks_lama_not_diffusion() {
        let r = RouteConfig::default();
        assert_eq!(
            page_pass_size(&settings(Inpainter::LamaLarge, 2048), false, &r),
            1024
        );
        assert_eq!(
            page_pass_size(&settings(Inpainter::LamaAot, 512), false, &r),
            512
        );
        assert_eq!(
            page_pass_size(&settings(Inpainter::QwenEdit, 2048), true, &r),
            2048
        );
    }

    #[test]
    fn manual_picks_pass_through_auto_resolves() {
        // P1/P2 contract: manual selections are untouched (identity runs);
        // Auto currently resolves to the best shipped model.
        for m in [
            Inpainter::LamaAot,
            Inpainter::LamaLarge,
            Inpainter::LamaMpe,
            Inpainter::QwenEdit,
            Inpainter::Flux2Klein,
            Inpainter::Flux3Klein,
        ] {
            assert_eq!(resolve_model(m), m);
        }
        assert_eq!(resolve_model(Inpainter::Auto), Inpainter::LamaLarge);
    }

    #[test]
    fn want_windows_matrix() {
        let mut s = settings(Inpainter::LamaAot, 2048);
        assert!(want_windows(&s, false, false)); // LaMa: windows regardless of places
        s.windowed_inpaint = false;
        assert!(!want_windows(&s, false, true));
        let mut d = settings(Inpainter::QwenEdit, 2048);
        assert!(!want_windows(&d, true, true)); // diffusion off unless edit_windows opted in
        d.edit_windows = true;
        assert!(!want_windows(&d, true, false)); // ...and needs layout instances
        assert!(want_windows(&d, true, true));
    }
}
