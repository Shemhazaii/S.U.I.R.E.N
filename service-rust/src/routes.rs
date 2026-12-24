use laravel::http::middleware::{HandleCors, LimitBody, LimitUploads, Timeout};
use laravel::prelude::*;
use laravel::time::ExactDuration;
use std::time::Duration;

/// Per-route request timeouts for the editor/engine round-trips. The
/// framework default (30s) aborts the request with 503 while the engine is
/// still working — and the engine happily finishes afterwards, so the UI
/// reports a failure that never happened. These budgets mirror the handler
/// `timeout(...)` waits (plus slack for WS dispatch).
fn route_secs(n: u64) -> ExactDuration {
    ExactDuration::from(Duration::from_secs(n))
}

use crate::handlers;
use crate::models;

pub fn routes(route: &mut Router) {
    // CORS for the native desktop build (the Tauri webview calls this service
    // directly instead of through the Next.js proxy). HandleCors defaults are
    // paths=api/*, any origin/method/header — auth is off by design. The
    // group wrapper is what makes the middleware actually attach to routes.
    route.middleware(HandleCors::default()).group(|route| {
        // registry-wide views (must come before the {jobId} param routes)
        route.get("/v1/translations/jobs", handlers::list_jobs);
        route.get("/v1/health", handlers::health);

        // offline model catalog + resumable downloads
        route.get("/v1/models", models::list_models);
        route.get("/v1/system/stats", models::system_stats);
        route.post("/v1/models/{id}/download", models::download_model);
        route.get("/v1/models/{id}/download", models::model_download_status);
        // background diffusion-weight prefetch (engine-side, fire-and-forget)
        route.post("/v1/models/prefetch-diffusion", handlers::prefetch_diffusion);

        // project import (extract only, no pipeline dispatch)
        route
            .post("/v1/translations/projects", handlers::create_project)
            .middleware(LimitUploads::megabytes(50));

        // single-image translation
        route
            .post("/v1/translations", handlers::submit_single)
            .middleware(LimitUploads::megabytes(50));
        route.get("/v1/translations/{jobId}", handlers::get_single_status);
        route.get(
            "/v1/translations/{jobId}/result",
            handlers::get_single_result,
        );
        // job-level actions (delete / retry / continue)
        route.delete("/v1/translations/{jobId}", handlers::delete_single);
        route.post("/v1/translations/{jobId}/retry", handlers::retry_single);

        // batch (ZIP/CBZ) translation
        route
            .post("/v1/translations/batch", handlers::submit_batch)
            .middleware(LimitUploads::megabytes(500));
        route.get("/v1/translations/batch/{jobId}", handlers::get_batch_status);
        route.delete("/v1/translations/batch/{jobId}", handlers::delete_batch);
        route.post(
            "/v1/translations/batch/{jobId}/retry",
            handlers::retry_batch,
        );
        route
            .post(
                "/v1/translations/batch/{jobId}/continue",
                handlers::continue_batch,
            )
            .middleware(Timeout::after(route_secs(950)));
        route.get(
            "/v1/translations/batch/{jobId}/result",
            handlers::get_batch_result,
        );
        route.get(
            "/v1/translations/batch/{jobId}/result.cbz",
            handlers::get_batch_result_cbz,
        );
        route.get("/v1/translations/batch/{jobId}/pages", handlers::list_pages);
        route.get(
            "/v1/translations/batch/{jobId}/pages/{*name}",
            handlers::get_page_file,
        );
        route.get(
            "/v1/translations/batch/{jobId}/originals",
            handlers::list_originals,
        );
        route.get(
            "/v1/translations/batch/{jobId}/originals/{*name}",
            handlers::get_original_file,
        );
        route.get(
            "/v1/translations/batch/{jobId}/blocks/{page}",
            handlers::page_blocks,
        );
        route.get(
            "/v1/translations/batch/{jobId}/background/{page}",
            handlers::page_background,
        );
        // manual pixel-edit layer (editor brush/eraser): engine never touches it
        route.get(
            "/v1/translations/batch/{jobId}/manual/{page}",
            handlers::page_manual,
        );
        route
            .put(
                "/v1/translations/batch/{jobId}/manual/{page}",
                handlers::put_page_manual,
            )
            .middleware(LimitBody::megabytes(32));
        // P5 routing overlay: engine persists routes/<page>.json per page;
        // the editor fetches it to draw region boxes + chosen strategy.
        route.get(
            "/v1/translations/batch/{jobId}/routes/{page}",
            handlers::page_route_report,
        );
        route
            .put(
                "/v1/translations/batch/{jobId}/background/{page}",
                handlers::put_page_background,
            )
            .middleware(LimitBody::megabytes(32));
        route
            .post(
                "/v1/translations/batch/{jobId}/render/{page}",
                handlers::render_page,
            )
            .middleware(LimitBody::megabytes(8))
            .middleware(Timeout::after(route_secs(200)));
        route
            .post(
                "/v1/translations/batch/{jobId}/bubbles/{page}",
                handlers::extract_bubbles,
            )
            .middleware(Timeout::after(route_secs(90)));
        route
            .post(
                "/v1/translations/batch/{jobId}/ocr/{page}",
                handlers::ocr_region,
            )
            .middleware(Timeout::after(route_secs(140)));
        route
            .post(
                "/v1/translations/batch/{jobId}/inpaint/{page}",
                handlers::inpaint_page,
            )
            .middleware(LimitBody::megabytes(16))
            .middleware(Timeout::after(route_secs(1_900)));
        route
            .post(
                "/v1/translations/batch/{jobId}/stage/{page}",
                handlers::stage_page,
            )
            .middleware(LimitBody::megabytes(4))
            .middleware(Timeout::after(route_secs(1_900)));
        route.post("/v1/translations/batch/{jobId}/abort", handlers::abort_stage);
        route
            .post(
                "/v1/translations/batch/{jobId}/retry/{page}",
                handlers::retry_page,
            )
            .middleware(Timeout::after(route_secs(650)));
        route
            .put(
                "/v1/translations/batch/{jobId}/translated/{page}",
                handlers::save_translated,
            )
            .middleware(LimitBody::megabytes(32));
        route
            .put(
                "/v1/translations/batch/{jobId}/blocks/{page}",
                handlers::put_page_blocks,
            )
            .middleware(LimitBody::megabytes(4));

        // Optional content tags (menu-triggered; never runs on its own).
        // GET = stored tags, POST = run the tagger/archive-meta parse.
        route.get("/v1/translations/{jobId}/tags", handlers::get_tags);
        route.post("/v1/translations/{jobId}/tags/external", handlers::external_tags);
        route.put("/v1/translations/{jobId}/tags", handlers::edit_tags);
        route.post("/v1/translations/{jobId}/tags/compare", handlers::compare_tags);
        route
            .post("/v1/translations/{jobId}/tags", handlers::autotag)
            .middleware(Timeout::after(route_secs(1_200)));
    });
}