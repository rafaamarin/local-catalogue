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

use rune::{App, AppSpec, Titlebar};
use serde_json::json;

use crate::backend::{BackendEvent, BackendProcess};
use crate::paths::resolve_backend_config;
use crate::protocol::{
    AskResult, BootstrapResult, ChatReply, IncomingFrame, IndexExampleResult, NotebookSource,
    PingResult, ViewSourceResult,
};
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
                Ok(BackendEvent::Frame(IncomingFrame::Progress { stage, detail, .. })) => {
                    eprintln!("[e2e] {stage}: {detail}");
                    continue;
                }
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

fn run_packaged_e2e_check(require_bundled: bool) -> Result<(), String> {
    let cfg = resolve_backend_config()?;
    if require_bundled && !cfg.bundled {
        return Err(format!(
            "Expected bundled Python backend, resolved unbundled: {}",
            cfg.python_exe.display()
        ));
    }

    let example_dir = std::env::var("LOCAL_CATALOGUE_E2E_EXAMPLE_DIR").map_err(|_| {
        "LOCAL_CATALOGUE_E2E_EXAMPLE_DIR must be set for --e2e-packaged".to_string()
    })?;
    let mock_llm_url = std::env::var("LOCAL_CATALOGUE_MOCK_LLM_URL")
        .map_err(|_| "LOCAL_CATALOGUE_MOCK_LLM_URL must be set for --e2e-packaged".to_string())?;
    let mock_llm_model = std::env::var("LOCAL_CATALOGUE_MOCK_LLM_MODEL")
        .unwrap_or_else(|_| "mock-local-writer".to_string());
    let export_md = std::env::var("LOCAL_CATALOGUE_E2E_EXPORT_MD")
        .map_err(|_| "LOCAL_CATALOGUE_E2E_EXPORT_MD must be set for --e2e-packaged".to_string())?;

    let (tx, rx) = mpsc::channel::<BackendEvent>();
    let proc = BackendProcess::spawn(&cfg, move |event| {
        let _ = tx.send(event);
    })?;

    let recv_result = |step: &str,
                       expected_id: &str,
                       timeout: Duration|
     -> Result<serde_json::Value, String> {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            let remaining = deadline
                .checked_duration_since(std::time::Instant::now())
                .ok_or_else(|| {
                    format!("Timed out waiting for {step} ({expected_id}) after {timeout:?}")
                })?;
            match rx.recv_timeout(remaining) {
                Ok(BackendEvent::Frame(IncomingFrame::Progress { stage, detail, .. })) => {
                    eprintln!("[e2e] {stage}: {detail}");
                    continue;
                }
                Ok(BackendEvent::Frame(IncomingFrame::Result { id, result, .. }))
                    if id == expected_id =>
                {
                    eprintln!("[e2e] ok {step}");
                    return Ok(result);
                }
                Ok(BackendEvent::Frame(IncomingFrame::Error { id, error, .. }))
                    if id == expected_id =>
                {
                    return Err(format!(
                        "Backend error in {step} [{}]: {}",
                        error.code, error.message
                    ));
                }
                Ok(BackendEvent::Frame(_)) => continue,
                Ok(BackendEvent::ProtocolError(err)) => {
                    return Err(format!("Protocol error in {step}: {err}"));
                }
                Ok(BackendEvent::Exited { code, stderr_tail }) => {
                    return Err(format!(
                        "Backend exited prematurely during {step} (code={code:?}): {stderr_tail}"
                    ));
                }
                Err(err) => {
                    return Err(format!("Channel receive error during {step}: {err}"));
                }
            }
        }
    };

    // 1. Bootstrap
    eprintln!("[e2e] start bootstrap");
    let req_id = proc.send("bootstrap", json!({}))?;
    let boot: BootstrapResult =
        serde_json::from_value(recv_result("bootstrap", &req_id, Duration::from_secs(30))?)
            .map_err(|e| format!("Invalid bootstrap result: {e}"))?;

    // 2. Create notebook
    eprintln!("[e2e] start notebooks.create");
    let req_id = proc.send(
        "notebooks.create",
        json!({ "name": "Packaged E2E Notebook" }),
    )?;
    let created = recv_result("notebooks.create", &req_id, Duration::from_secs(30))?;
    let nb_id = created
        .get("notebook_id")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| "notebooks.create did not return notebook_id".to_string())?
        .to_string();

    // 3. Add data-example/ and reindex
    eprintln!("[e2e] start sources.add");
    let req_id = proc.send(
        "sources.add",
        json!({ "notebook_id": nb_id, "paths": [example_dir] }),
    )?;
    let _added = recv_result("sources.add", &req_id, Duration::from_secs(30))?;

    eprintln!("[e2e] start sources.reindex");
    let req_id = proc.send("sources.reindex", json!({ "notebook_id": nb_id }))?;
    let indexed = recv_result("sources.reindex", &req_id, Duration::from_secs(180))?;
    let chunk_count = indexed
        .get("chunk_count")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    if chunk_count == 0 {
        return Err("Expected at least 1 chunk after reindexing data-example/".into());
    }
    let sources: Vec<NotebookSource> =
        serde_json::from_value(indexed.get("sources").cloned().unwrap_or_else(|| json!([])))
            .map_err(|e| format!("Invalid sources array: {e}"))?;
    if sources.is_empty() {
        return Err("Expected at least 1 source after adding data-example/".into());
    }

    // 4. Configure mock local OpenAI-compatible server and test connection
    eprintln!("[e2e] start settings.update");
    let req_id = proc.send(
        "settings.update",
        json!({
            "settings": {
                "llm_url": mock_llm_url,
                "llm_model": mock_llm_model,
                "allow_lan_llm": false,
                "onboarding_complete": true,
            }
        }),
    )?;
    let _settings = recv_result("settings.update", &req_id, Duration::from_secs(30))?;

    eprintln!("[e2e] start models.test_writer");
    let req_id = proc.send(
        "models.test_writer",
        json!({
            "url": mock_llm_url,
            "model": mock_llm_model,
            "allow_lan": false,
        }),
    )?;
    let tested = recv_result("models.test_writer", &req_id, Duration::from_secs(30))?;
    if tested.get("ok").and_then(serde_json::Value::as_bool) != Some(true) {
        return Err(format!("models.test_writer failed: {tested}"));
    }

    // 5. Ask a grounded question through the mock server
    eprintln!("[e2e] start chat.ask");
    let req_id = proc.send(
        "chat.ask",
        json!({
            "notebook_id": nb_id,
            "session": "default",
            "question": "¿Qué cifra aparece en la nota de ejemplo?",
            "search_only": false,
        }),
    )?;
    let reply: ChatReply =
        serde_json::from_value(recv_result("chat.ask", &req_id, Duration::from_secs(60))?)
            .map_err(|e| format!("Invalid chat.ask reply: {e}"))?;
    let first = reply
        .citations
        .first()
        .ok_or_else(|| "Expected at least one citation in chat.ask reply".to_string())?;
    if !reply.answer.contains("17") {
        return Err(format!(
            "Expected grounded figure '17' in chat.ask answer, got: {}",
            reply.answer
        ));
    }

    // 6. Open cited passage in viewer
    eprintln!("[e2e] start viewer.open_citation");
    let req_id = proc.send(
        "viewer.open_citation",
        json!({
            "notebook_id": nb_id,
            "source_id": first.source_id,
            "locator": first.locator,
            "highlight": first.quote,
            "saved_snippet": first.passage,
        }),
    )?;
    let viewed: ViewSourceResult = serde_json::from_value(recv_result(
        "viewer.open_citation",
        &req_id,
        Duration::from_secs(30),
    )?)
    .map_err(|e| format!("Invalid viewer.open_citation result: {e}"))?;
    let viewed_title = match viewed {
        ViewSourceResult::Text { title, .. } | ViewSourceResult::Pdf { title, .. } => title,
    };

    // 7. Disable all sources -> verify backend blocks chat without calling mock server
    for src in &sources {
        let req_id = proc.send(
            "sources.set_enabled",
            json!({
                "notebook_id": nb_id,
                "source_id": src.source_id,
                "enabled": false,
            }),
        )?;
        let _ = recv_result("sources.set_enabled", &req_id, Duration::from_secs(30))?;
    }
    eprintln!("[e2e] start chat.ask (zero sources)");
    let req_id = proc.send(
        "chat.ask",
        json!({
            "notebook_id": nb_id,
            "session": "default",
            "question": "Should not reach model when 0 sources enabled",
            "search_only": false,
        }),
    )?;
    let blocked: ChatReply = serde_json::from_value(recv_result(
        "chat.ask (zero sources)",
        &req_id,
        Duration::from_secs(30),
    )?)
    .map_err(|e| format!("Invalid zero-sources chat reply: {e}"))?;
    let no_sources_blocked = blocked.kind == "no_sources"
        || blocked.kind == "no_sources_selected"
        || blocked.notices.iter().any(|n| {
            n.to_lowercase().contains("no indexed sources") || n.to_lowercase().contains("fuente")
        });
    if !no_sources_blocked {
        return Err(format!(
            "Expected no_sources_selected when all sources disabled, got kind={} notices={:?}",
            blocked.kind, blocked.notices
        ));
    }

    // 8. Save note and export Markdown
    eprintln!("[e2e] start notes.save");
    let req_id = proc.send(
        "notes.save",
        json!({
            "notebook_id": nb_id,
            "title": "Sample E2E Note",
            "content": reply.answer,
        }),
    )?;
    let _saved_note = recv_result("notes.save", &req_id, Duration::from_secs(30))?;

    eprintln!("[e2e] start notes.export_markdown");
    let req_id = proc.send(
        "notes.export_markdown",
        json!({
            "notebook_id": nb_id,
            "out_path": export_md,
        }),
    )?;
    let _exported = recv_result("notes.export_markdown", &req_id, Duration::from_secs(30))?;

    proc.shutdown();
    println!(
        "{}",
        json!({
            "ok": true,
            "bundled": cfg.bundled,
            "python": boot.python_version,
            "chunks": chunk_count,
            "citation_count": reply.citations.len(),
            "viewed": viewed_title,
            "no_sources_blocked": no_sources_blocked,
        })
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|arg| arg == "--verify-bundled-backend") {
        match run_bundled_smoke_check() {
            Ok(()) => std::process::exit(0),
            Err(err) => {
                eprintln!("Bundled backend smoke check failed: {err}");
                std::process::exit(1);
            }
        }
    }
    if args.iter().any(|arg| arg == "--e2e-packaged") {
        let require_bundled = args.iter().any(|arg| arg == "--require-bundled");
        match run_packaged_e2e_check(require_bundled) {
            Ok(()) => std::process::exit(0),
            Err(err) => {
                eprintln!("Packaged E2E check failed: {err}");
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
    let app = App::new(spec)
        .titlebar(Titlebar::new(52.0))
        .standard_menus();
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
