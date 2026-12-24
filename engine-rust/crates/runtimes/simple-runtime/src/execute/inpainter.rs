use interface_image::{Mask, RawImage};
use log::info;
use std::sync::atomic::{AtomicBool, Ordering};
use util::spawn_blocking;

use crate::{
    execute::{
        route::{self, RouteReport, TieredCounts, WindowPlan},
        tiered_fill::TieredPlan,
        windowed_inpaint, ImageProcessor,
    },
    settings::{self, InpainterSettings},
    setup::Models,
};

/// Batch Pass C keeps the sd.cpp context warm across the pages of one
/// stage chunk and releases once at chunk end — the same pattern the
/// translator uses for a translate chunk. Without this, every page of a
/// folder job pays the full multi-GB weight reload (~10 s), which showed
/// up as ~5 min of pure reload on a 33-page pass on an 8 GB card.
/// Only the folder-job inpaint loop sets this; editor fills and the
/// single-page wrapper keep releasing per call (the VRAM safety rule).
static CHUNK_HOLD: AtomicBool = AtomicBool::new(false);

pub fn set_chunk_hold(on: bool) {
    CHUNK_HOLD.store(on, Ordering::SeqCst);
}

impl Models {
    /// The single inpaint entry behind every path (pipeline stage, folder
    /// Pass C, single page, editor fills). The adaptive-routing P1 split
    /// made it classify (tiered_fill: model-free tiers) → decide
    /// (route::selector: windows vs page pass, sizes, caps) → reconstruct
    /// (route::strategies) with identical behavior. Thresholds live in
    /// route::RouteConfig; docs/adaptive-inpaint-routing.md tracks the plan.
    /// Returns the reconstruction plus the routing report (P2 diagnostics:
    /// what ran and why — persisted as `6_route.json` by the pipeline path).
    pub async fn run_inpainter(
        &self,
        img: &RawImage,
        original_mask: Mask,
        mask: Mask,
        config: &InpainterSettings,
        ip: &ImageProcessor,
        bubble_instances: &[Mask],
        panel_instances: &[Mask],
    ) -> anyhow::Result<(RawImage, Mask, RouteReport)> {
        info!("Run Inpainter: {:?}", config.inpainter);
        // P2 auto mode: manual picks run untouched; Auto resolves through
        // the router policy. Everything downstream keys on the RESOLVED
        // model, so an Auto run is byte-identical to the manual model it
        // picked under the same flags.
        let model = route::selector::resolve_model(config.inpainter);
        let auto = config.inpainter == settings::Inpainter::Auto;
        let mut why = vec![if auto {
            format!("auto → {model:?} (P2 policy: shipped quality ceiling; classifier/escalation in P3)")
        } else {
            format!("manual model selection ({model:?})")
        }];
        let mask_ = spawn_blocking!(|| match config.mask {
            settings::Mask::Mask => original_mask,
            settings::Mask::RefinedMask => mask.clone(),
            settings::Mask::Both => ip.mask_func(original_mask, mask.clone(), |f, s| {
                if f > 128 && s > 128 {
                    255
                } else {
                    0
                }
            }),
        })?;
        // Layout objects of this page (rfdetr instance masks): the cleanup
        // ring clips to its own balloon/panel and windows never cross a
        // panel border — Koharu's place-aware cascade. Editor fills pass
        // empty slices and keep the old unguided behaviour.
        let places = if bubble_instances.is_empty() && panel_instances.is_empty() {
            None
        } else {
            let b = bubble_instances.to_vec();
            let p = panel_instances.to_vec();
            let n = (img.width as usize) * (img.height as usize);
            Some(spawn_blocking!(move || {
                crate::execute::tiered_fill::Places::new(&b, &p, n)
            })?)
        };
        let plan = if config.tiered_cleanup
            && std::env::var("SUIREN_TIERED")
                .map(|v| v != "0")
                .unwrap_or(true)
        {
            let pl = places.as_ref();
            let p = spawn_blocking!(|| crate::execute::tiered_fill::plan_cleanup(img, &mask, pl))?;
            info!(
                "Tiered cleanup: {} region(s) filled without the model, {} left to it",
                p.easy, p.hard_count
            );
            why.push(format!(
                "tiered cleanup: {} region(s) filled model-free, {} left to the model",
                p.easy, p.hard_count
            ));
            Some(p)
        } else {
            None
        };
        let tiered_counts = plan.as_ref().map(|p| TieredCounts {
            filled: p.easy,
            left: p.hard_count,
        });

        // Split into: base image (original, or original with easy fills applied)
        // and the mask of pixels that still need the model.
        let (mut base, model_mask) = match plan {
            Some(TieredPlan {
                base,
                hard,
                hard_count,
                ..
            }) => {
                if hard_count == 0 {
                    let report = RouteReport {
                        requested: format!("{:?}", config.inpainter),
                        model: format!("{model:?}"),
                        auto,
                        tiered: tiered_counts,
                        path: "model-free".into(),
                        windows: None,
                        why,
                        evaluation: None,
                        deghost: None,
                    };
                    info!(
                        "Route: {}",
                        serde_json::to_string(&report).unwrap_or_default()
                    );
                    return Ok((base, mask_, report));
                }
                (base, hard)
            }
            None => (img.clone(), mask),
        };

        let route_cfg = if auto {
            route::RouteConfig::for_auto()
        } else {
            // Manual picks keep the shipped thresholds and skip evaluation:
            // the P0 md5-identity contract applies to them forever.
            route::RouteConfig::default()
        };
        let diffusion = route::selector::is_diffusion(model);
        // Diffusion sidecars cost minutes per call; by default stick to one
        // pass on the mask crop instead of per-window calls. `edit_windows`
        // opts into Koharu's generative-fill shape: the edit model redraws
        // each window whole, and the places clamp is what bounds the redraw.
        // The FFC LaMa variants (Large/MPE) used to be pinned to a single
        // shrunk page pass for speed (0.5.4 semantics). That pin is lifted:
        // with the slim pixel-accurate text mask, native-scale windows stay
        // affordable and they are the ONLY way the model can see fine
        // hatching/screentone well enough to continue it through the lettering
        // — a shrunk page pass erases it instead (B=0 reconstruction on
        // textured pages). A shrunk page pass remains the fallback when the
        // window fan-out exceeds the caps below.
        let mut windowed = false;
        let mut win_plan: Option<WindowPlan> = None;
        if route::selector::want_windows(config, diffusion, places.is_some()) {
            // The lama_large/lama_mpe weights are trained at 512px (the
            // `lama_large_512px` release). Fed native windows with sides up to
            // 1024, the screentone/hair features come in finer than the
            // network learned and Large pastes flat white through textured
            // lettering (page-11 regression, 2212; 512-side windows rebuild
            // the gradient+halftone+lines cleanly — verified same-mask A/B).
            // Component boxes bigger than the cap still pass through whole
            // (plan_windows only trims the context pad, never the component).
            let win_size = route::selector::window_size(model, config.inpainting_size, &route_cfg);
            let pl = places.as_ref();
            let windows =
                spawn_blocking!(|| windowed_inpaint::plan_windows(&model_mask, win_size, pl))?;
            // A page-sized pass is first shrunk to inpainting_size, so compare
            // the window area against that shrunk page, not the raw page pixels.
            let scale = (config.inpainting_size as f64 / img.width.max(img.height) as f64).min(1.0);
            let page_cost = (img.width as f64 * scale) * (img.height as f64 * scale);
            let sum_area: u64 = windows.iter().map(|w| w.area()).sum();
            // Windows exist for quality, not cost: they keep the model at the
            // page's own scale, while a page pass shrinks the whole artwork
            // (dense SFX pages shrink to ~0.5x and repaint soft). So windows
            // win even at several times the shrunk-page pixel cost; the caps
            // only bound runaway fan-out (huge windows, tiny speckles).
            let plan_ok = route::selector::windows_feasible(
                windows.len(),
                sum_area,
                page_cost,
                diffusion,
                &route_cfg,
            );
            win_plan = Some(WindowPlan {
                count: windows.len(),
                area: sum_area,
                page_cost: page_cost as u64,
            });
            if plan_ok {
                why.push(format!(
                    "windows: {} window(s) native-scale, {} px vs {} px shrunk page pass (caps {} / {}x cost)",
                    windows.len(),
                    sum_area,
                    page_cost as u64,
                    if diffusion { route_cfg.max_diffusion_windows } else { route_cfg.max_model_windows },
                    route_cfg.window_area_factor,
                ));
                windowed = true;
                info!(
                    "Windowed inpaint: {} window(s), {} px vs {} px page pass",
                    windows.len(),
                    sum_area,
                    page_cost as u64
                );
                route::strategies::run_windowed(
                    self,
                    model,
                    &mut base,
                    &model_mask,
                    &windows,
                    config,
                    diffusion,
                    ip,
                )
                .await?;
            } else {
                why.push(format!(
                    "window plan rejected ({} window(s), {} px vs {} px shrunk page pass) → page pass at the model's trained scale",
                    windows.len(),
                    sum_area,
                    page_cost as u64,
                ));
            }
        } else if !config.windowed_inpaint {
            why.push("windowed inpaint disabled by settings → page pass".into());
        }

        if !windowed {
            if config.windowed_inpaint {
                info!("Windowed inpaint: windows not cheaper than a page pass, using page pass");
            }
            // LaMa's learned filters only reconstruct coherently at their
            // training scale (~512 px, and <=1024 in practice): a full-size
            // 1800 px page puts FFC's global spectrum far out of distribution
            // and the model flattens masked regions to solid paper-white
            // (the white-patch-behind-onomatopoeia failure). Windows keep
            // native scale; a page pass must shrink to stay in distribution.
            let size = route::selector::page_pass_size(config, diffusion, &route_cfg);
            why.push(format!(
                "page pass: whole masked page in one model call at inpainting_size {size}"
            ));
            route::strategies::run_page_pass(self, model, &mut base, &model_mask, config, size, ip)
                .await?;
        }

        // P3 evaluator (auto only): measure every hard component the model
        // just painted against its background ring; condemn ghosts; escalate
        // locally (dilated-context model re-run → Telea). CPU measurement is
        // ring-capped and page-cheap; GPU only reruns condemned windows while
        // the session is still warm (before the release below).
        let evaluation = if route_cfg.evaluate {
            let (checked, failed) = spawn_blocking!(|| route::evaluator::find_residues(
                &base,
                &model_mask,
                &route_cfg.eval
            ))?;
            let mut summary = route::EvalSummary {
                checked,
                failed: failed.len(),
                escalated: 0,
                resolved: 0,
                telea_filled: 0,
                skipped: None,
                attempts: Vec::new(),
            };
            if failed.is_empty() {
                why.push(format!(
                    "evaluator: {checked} region(s) measured, no residuals"
                ));
            } else {
                let failed_area: u64 = failed.iter().map(|f| f.area as u64).sum();
                let budget = (img.width as u64 * img.height as u64) as f64
                    * route_cfg.escalation_max_page_factor;
                if failed_area as f64 > budget {
                    summary.skipped = Some(format!(
                        "{} region(s), {} px > {:.1}% of page area",
                        failed.len(),
                        failed_area,
                        route_cfg.escalation_max_page_factor * 100.0
                    ));
                    why.push(format!(
                        "evaluator: {} residual(s) flagged but local refinement skipped ({} px exceeds escalation budget)",
                        failed.len(),
                        failed_area
                    ));
                } else {
                    why.push(format!(
                        "evaluator: {}/{} region(s) condemned → local refinement",
                        failed.len(),
                        checked
                    ));
                    let oc = route::strategies::refine_residues(
                        self,
                        model,
                        &mut base,
                        &model_mask,
                        &failed,
                        config,
                        ip,
                        &route_cfg.eval,
                        route_cfg.texture_mode,
                    )
                    .await?;
                    summary.escalated = oc.escalated;
                    summary.resolved = oc.resolved;
                    summary.telea_filled = oc.telea_filled;
                    summary.attempts = oc.attempts;
                    why.push(format!(
                        "local refinement: {} escalated, {} resolved, {} telea-filled",
                        summary.escalated, summary.resolved, summary.telea_filled
                    ));
                }
            }
            Some(summary)
        } else {
            None
        };

        // P3.5 flat-fill de-ghost (auto only, LaMa family only): the
        // component-averaged evaluator dilutes small ghosts inside big flat
        // components ("checked:33 no residuals" while a visible wedge sat at
        // x1229 y320 — measured 2026-12-24). Per-cell dominant-colour fill
        // repairs them without widening the erase footprint. Diffusion models
        // redraw whole windows from their own prior; not their problem to own.
        let deghost = if route_cfg.flatfill && !diffusion {
            let st =
                spawn_blocking!(|| route::deghost::flat_fill_residue(&mut base, &model_mask))?;
            if st.filled_px > 0 {
                why.push(format!(
                    "de-ghost: {} cell(s), {} px repainted to local flat colour",
                    st.cells_filled, st.filled_px
                ));
            }
            Some(st)
        } else {
            None
        };

        // Hand VRAM back the moment inpaint is done. A resident sd.cpp
        // context (Qwen-Image ~6.5 GB / FLUX ~5 GB) starves every later
        // TRT/ORT session on an 8 GB card — observed as bfc_arena 276 MB
        // allocation failure in the NEXT job after an editor fill. This
        // function serves both the pipeline stage and inpaint_region, so
        // releasing here covers both. Reload costs seconds.
        // Batch Pass C defers this to chunk end (CHUNK_HOLD): the loop
        // calls release_inpainter_chunk() once before the next chunk.
        if !CHUNK_HOLD.load(Ordering::SeqCst) {
            self.get_inpainter(model).release_weights().await;
        }

        let report = RouteReport {
            requested: format!("{:?}", config.inpainter),
            model: format!("{model:?}"),
            auto,
            tiered: tiered_counts,
            path: if windowed {
                "windows".into()
            } else {
                "page-pass".into()
            },
            windows: win_plan,
            why,
            evaluation,
            deghost,
        };
        info!(
            "Route: {}",
            serde_json::to_string(&report).unwrap_or_default()
        );
        Ok((base, mask_, report))
    }

    /// Chunk-end release for the batch loop: hands the sd.cpp context
    /// back once per stage chunk, then re-arms the per-call rule.
    pub async fn release_inpainter_chunk(&self, config: &InpainterSettings) {
        CHUNK_HOLD.store(false, Ordering::SeqCst);
        self.get_inpainter(route::selector::resolve_model(config.inpainter))
            .release_weights()
            .await;
    }
}
