//! Entrypoint for Local Catalogue Desktop.

#![forbid(unsafe_code)]

mod backend;
mod i18n;
mod paths;
mod protocol;
mod state;
mod ui;

use std::sync::mpsc;
use std::time::Duration;

use rune::{App, AppSpec};
use serde_json::json;

use crate::backend::{BackendEvent, BackendProcess};
use crate::paths::resolve_backend_config;
use crate::protocol::{AskResult, IncomingFrame, IndexExampleResult, PingResult, ViewSourceResult};
use crate::state::DesktopState;
use crate::ui::{on_key, view};

fn run_bundled_smoke_check() -> Result<(), String> {
    let cfg = resolve_backend_config()?;
    let (tx, rx) = mpsc::channel::<BackendEvent>();
    let proc = BackendProcess::spawn(&cfg, move |event| {
        let _ = tx.send(event);
    })?;

    let recv_result = |expected_id: &str, timeout: Duration| -> Result<serde_json::Value, String> {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            let remaining = deadline
                .checked_duration_since(std::time::Instant::now())
                .ok_or_else(|| format!("Timed out waiting for response to {expected_id}"))?;
            match rx.recv_timeout(remaining) {
                Ok(BackendEvent::Frame(IncomingFrame::Progress { .. })) => continue,
                Ok(BackendEvent::Frame(IncomingFrame::Result { id, result, .. }))
                    if id == expected_id =>
                {
                    return Ok(result);
                }
                Ok(BackendEvent::Frame(IncomingFrame::Error { id, error, .. }))
                    if id == expected_id =>
                {
                    return Err(format!("Backend error [{}]: {}", error.code, error.message));
                }
                Ok(BackendEvent::Frame(_)) => continue,
                Ok(BackendEvent::ProtocolError(err)) => {
                    return Err(format!("Protocol error: {err}"));
                }
                Ok(BackendEvent::Exited { code, stderr_tail }) => {
                    return Err(format!(
                        "Backend exited prematurely (code={code:?}): {stderr_tail}"
                    ));
                }
                Err(err) => return Err(format!("Channel receive error: {err}")),
            }
        }
    };

    let ping_id = proc.send("ping", json!({}))?;
    let ping: PingResult = serde_json::from_value(recv_result(&ping_id, Duration::from_secs(30))?)
        .map_err(|e| format!("Invalid ping result: {e}"))?;

    let index_id = proc.send("index_example", json!({}))?;
    let indexed: IndexExampleResult =
        serde_json::from_value(recv_result(&index_id, Duration::from_secs(180))?)
            .map_err(|e| format!("Invalid index_example result: {e}"))?;
    if indexed.chunk_count == 0 {
        return Err("Expected at least 1 indexed chunk from data-example/".into());
    }

    let ask_id = proc.send(
        "ask",
        json!({ "question": "What figure is in the sample note?", "k": 3 }),
    )?;
    let asked: AskResult = serde_json::from_value(recv_result(&ask_id, Duration::from_secs(60))?)
        .map_err(|e| format!("Invalid ask result: {e}"))?;
    let first = asked
        .citations
        .first()
        .ok_or_else(|| "Expected at least one citation from data-example/".to_string())?;
    if !asked.answer.contains("17") && !first.chunk_text.contains("17") {
        return Err(format!(
            "Expected sample figure '17' in retrieval result, got: {}",
            asked.answer
        ));
    }

    let view_id = proc.send(
        "view_source",
        json!({
            "source_id": first.source_id,
            "locator": first.locator,
            "highlight": first.quote,
        }),
    )?;
    let viewed: ViewSourceResult =
        serde_json::from_value(recv_result(&view_id, Duration::from_secs(30))?)
            .map_err(|e| format!("Invalid view_source result: {e}"))?;
    let viewed_title = match viewed {
        ViewSourceResult::Text { title, .. } | ViewSourceResult::Pdf { title, .. } => title,
    };

    proc.shutdown();
    println!(
        "{}",
        json!({
            "ok": true,
            "bundled": cfg.bundled,
            "python": ping.python_version,
            "chunks": indexed.chunk_count,
            "answer": asked.answer,
            "viewed": viewed_title,
        })
    );
    Ok(())
}

fn main() {
    if std::env::args().any(|arg| arg == "--verify-bundled-backend") {
        match run_bundled_smoke_check() {
            Ok(()) => std::process::exit(0),
            Err(err) => {
                eprintln!("Bundled backend smoke check failed: {err}");
                std::process::exit(1);
            }
        }
    }

    rune::prewarm_gpu();

    let spec = AppSpec::<DesktopState> {
        scenes: &[
            ("demo", |s| s.populate_demo_notebook()),
            ("home", |s| s.populate_demo_home()),
            ("notebook", |s| s.populate_demo_notebook()),
            ("onboarding", |s| s.populate_demo_onboarding()),
            ("settings", |s| s.populate_demo_settings()),
        ],
        on_key: Some(on_key),
        ..AppSpec::new("Local Catalogue", (1240.0, 760.0), DesktopState::new, view)
    };
    let app = App::new(spec);
    let handle = app.handle();
    let handle_for_ready = handle.clone();
    let backend_cleanup = std::sync::Arc::new(std::sync::Mutex::new(None));
    let cleanup_ref = std::sync::Arc::clone(&backend_cleanup);

    let app = app.on_ready(move |_| {
        let h = handle_for_ready.clone();
        let cleanup = std::sync::Arc::clone(&cleanup_ref);
        handle_for_ready.update(move |s, _| {
            s.app_handle = Some(h);
            if let Ok(mut slot) = cleanup.lock() {
                *slot = Some(std::sync::Arc::clone(&s.backend));
            }
            s.start_backend();
        });
    });

    app.run();

    // Terminate only the Python child spawned by this app (never external user LLM servers).
    if let Ok(guard) = backend_cleanup.lock()
        && let Some(backend_arc) = guard.as_ref()
        && let Ok(mut proc_slot) = backend_arc.lock()
        && let Some(proc) = proc_slot.take()
    {
        proc.shutdown();
    }
}
