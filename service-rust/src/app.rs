use std::sync::Arc;

use laravel::foundation::ApplicationBuilder;
use laravel::Application;

use crate::registry::Registry;
use crate::services::suiren::Suiren;
use crate::storage::Storage;
use crate::visual::VisualStore;

pub fn configure() -> ApplicationBuilder {
    let storage = Arc::new(Storage::from_env());
    // Job index lives next to uploads/ and results/ so the whole state of
    // the service is one folder (the Java version used Postgres for this).
    let registry = Arc::new(Registry::new(storage.root.join("jobs.json")));
    // Project reference library lives in the same folder tree (visual/<job>)
    // so one backup covers jobs + references + color profiles.
    let visual = Arc::new(VisualStore::new(&storage.root));
    let engine_ws = std::env::var("SUIREN_WS_URL")
        .unwrap_or_else(|_| "ws://localhost:30790".to_string());
    let suiren = Arc::new(Suiren::new(
        engine_ws,
        Arc::clone(&registry),
        Arc::clone(&storage),
    ));

    let boot_suiren = Arc::clone(&suiren);
    let (svc_storage, svc_registry, svc_suiren, svc_visual) = (
        Arc::clone(&storage),
        Arc::clone(&registry),
        Arc::clone(&suiren),
        Arc::clone(&visual),
    );
    Application::configure()
        // CORS: the default (paths=api/*, any origin/method/header) already
        // suits the desktop webview calling this service directly. Expose the
        // custom job-id / image-dimension headers so browser JS can read them.
        .with_config(|config, _env| {
            config.cors.exposed_headers = vec![
                http::HeaderName::from_static("x-translation-job-id"),
                http::HeaderName::from_static("x-translation-image-width"),
                http::HeaderName::from_static("x-translation-image-height"),
                http::HeaderName::from_static("x-blocks-version"),
            ];
            config.cors.max_age =
                Some(laravel::time::ExactDuration::from(std::time::Duration::from_secs(600)));
        })
        .with_services(move |app| {
            app.instance_as(svc_storage);
            app.instance_as(svc_registry);
            app.instance_as(svc_suiren);
            app.instance_as(svc_visual);
        })
        .with_routing(|routing, _| {
            routing.api(crate::routes::routes).health("/up");
        })
        .booted(move |_app| {
            let suiren = Arc::clone(&boot_suiren);
            async move {
                tokio::spawn(async move {
                    suiren.connect_loop().await;
                });
                Ok(())
            }
        })
}
