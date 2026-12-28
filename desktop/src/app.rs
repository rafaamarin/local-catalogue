//! Phase 1 risk-prototype Rune UI: launches bundled Python backend, indexes `data-example/`,
//! asks a question, and displays the cited page/passage in the right-hand viewer.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use base64::Engine as _;
use rune::{
    AppHandle, Color, Cx, El, Pixels, SurfaceFit, TextEdit, Tx, col, el, row, text, text_input,
};
use rune_kit::{Badge, BadgeVariant, Button, ButtonVariant, ControlSize, Kit};
use serde_json::json;

use crate::backend::{BackendEvent, BackendProcess};
use crate::paths::resolve_backend_config;
use crate::protocol::{
    AskResult, CitationItem, IncomingFrame, IndexExampleResult, PingResult, SourceSummary,
    ViewSourceResult,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendStatus {
    Idle,
    Starting,
    Ready {
        python_version: String,
        bundled: bool,
    },
    Crashed {
        detail: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PendingKind {
    Ping,
    IndexExample,
    Ask,
    ViewSource,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub enum ViewerState {
    Empty,
    Loading,
    Text {
        source_id: String,
        title: String,
        locator: String,
        passage_text: String,
        content: String,
        stale_notice: Option<String>,
    },
    Pdf {
        source_id: String,
        title: String,
        locator: String,
        page: u32,
        page_count: u32,
        zoom: f32,
        pixels: Pixels,
        passage_text: String,
        stale_notice: Option<String>,
    },
    Error(String),
}

pub struct PrototypeState {
    pub dark: bool,
    pub status: BackendStatus,
    pub progress_text: Option<String>,
    pub error_banner: Option<String>,
    pub sources: Vec<SourceSummary>,
    pub chunk_count: u32,
    pub model_name: String,
    pub question: TextEdit,
    pub last_answer: Option<AskResult>,
    pub selected_citation: Option<u32>,
    pub viewer: ViewerState,
    pub pending: HashMap<String, PendingKind>,
    pub backend: Arc<Mutex<Option<BackendProcess>>>,
    pub app_handle: Option<AppHandle<PrototypeState>>,
}

impl PrototypeState {
    pub fn new() -> Self {
        Self {
            dark: false,
            status: BackendStatus::Idle,
            progress_text: None,
            error_banner: None,
            sources: Vec::new(),
            chunk_count: 0,
            model_name: String::new(),
            question: TextEdit::new("What figure is in the sample note?"),
            last_answer: None,
            selected_citation: None,
            viewer: ViewerState::Empty,
            pending: HashMap::new(),
            backend: Arc::new(Mutex::new(None)),
            app_handle: None,
        }
    }

    /// Demo scene populated without requiring a live backend (used by `--scene demo`).
    pub fn populate_demo_scene(&mut self) {
        self.status = BackendStatus::Ready {
            python_version: "3.12.13".into(),
            bundled: true,
        };
        self.chunk_count = 2;
        self.model_name = "google/embeddinggemma-2".into();
        self.sources = vec![
            SourceSummary {
                source_id: "src-1".into(),
                path: "data-example/catalog-note.txt".into(),
                name: "catalog-note.txt".into(),
                modality: "text".into(),
                chunks: 1,
            },
            SourceSummary {
                source_id: "src-2".into(),
                path: "data-example/sample.txt".into(),
                name: "sample.txt".into(),
                modality: "text".into(),
                chunks: 1,
            },
        ];
        let citation = CitationItem {
            slot: 1,
            source_id: "src-2".into(),
            source_path: "data-example/sample.txt".into(),
            modality: "text".into(),
            locator: "lines:1-5".into(),
            page: None,
            similarity: 0.9124,
            quote: "The example figure is 17 percent, written here so a retrieval check can find it."
                .into(),
            chunk_text: "[text] data-example/sample.txt | lines:1-5\nSample note\nThe example figure is 17 percent, written here so a retrieval check can find it.".into(),
        };
        self.last_answer = Some(AskResult {
            question: "What figure is in the sample note?".into(),
            answer: "[1] \"The example figure is 17 percent, written here so a retrieval check can find it.\" (data-example/sample.txt, lines:1-5)".into(),
            sufficient: true,
            language: "en".into(),
            decision: "answer".into(),
            notice: String::new(),
            citations: vec![citation],
        });
        self.selected_citation = Some(1);
        self.viewer = ViewerState::Text {
            source_id: "src-2".into(),
            title: "sample.txt".into(),
            locator: "lines:1-5".into(),
            passage_text: "The example figure is 17 percent, written here so a retrieval check can find it.".into(),
            content: "   1 | Sample note\n   2 | \n   3 | A local catalog stores the files you place next to this tool.\n   4 | This sample sentence is the only passage in the example folder.\n   5 | The example figure is 17 percent, written here so a retrieval check can find it.".into(),
            stale_notice: None,
        };
    }

    pub fn start_backend(&mut self) {
        self.status = BackendStatus::Starting;
        self.error_banner = None;
        self.progress_text = Some("Starting Python backend...".into());
        let cfg = match resolve_backend_config() {
            Ok(cfg) => cfg,
            Err(err) => {
                self.status = BackendStatus::Crashed {
                    detail: err.clone(),
                };
                self.error_banner = Some(err);
                self.progress_text = None;
                return;
            }
        };
        let Some(handle) = self.app_handle.clone() else {
            return;
        };
        let proc = match BackendProcess::spawn(&cfg, move |event| {
            handle.update(move |state, _| state.on_backend_event(event));
        }) {
            Ok(p) => p,
            Err(err) => {
                self.status = BackendStatus::Crashed {
                    detail: err.clone(),
                };
                self.error_banner = Some(err);
                self.progress_text = None;
                return;
            }
        };
        let ping_req = proc.send("ping", json!({}));
        if let Ok(mut guard) = self.backend.lock() {
            *guard = Some(proc);
        }
        match ping_req {
            Ok(id) => {
                self.pending.insert(id, PendingKind::Ping);
            }
            Err(err) => {
                self.error_banner = Some(err);
            }
        }
    }

    pub fn request_index_example(&mut self) {
        self.error_banner = None;
        self.progress_text = Some("Indexing data-example/...".into());
        self.send_request("index_example", json!({}), PendingKind::IndexExample);
    }

    pub fn request_ask(&mut self) {
        let q = self.question.text.trim().to_string();
        if q.is_empty() {
            self.error_banner = Some("Enter a question first.".into());
            return;
        }
        self.error_banner = None;
        self.progress_text = Some("Searching catalog...".into());
        self.send_request("ask", json!({ "question": q, "k": 5 }), PendingKind::Ask);
    }

    pub fn request_view_citation(&mut self, citation: &CitationItem) {
        self.selected_citation = Some(citation.slot);
        self.viewer = ViewerState::Loading;
        self.send_request(
            "view_source",
            json!({
                "source_id": citation.source_id,
                "locator": citation.locator,
                "page": citation.page,
                "zoom": 1.5,
                "highlight": citation.quote,
            }),
            PendingKind::ViewSource,
        );
    }

    pub fn request_view_source(&mut self, source_id: &str) {
        self.selected_citation = None;
        self.viewer = ViewerState::Loading;
        self.send_request(
            "view_source",
            json!({
                "source_id": source_id,
                "locator": "",
                "zoom": 1.5,
            }),
            PendingKind::ViewSource,
        );
    }

    pub fn request_pdf_page(&mut self, source_id: &str, page: u32, zoom: f32) {
        self.viewer = ViewerState::Loading;
        self.send_request(
            "view_source",
            json!({
                "source_id": source_id,
                "locator": format!("p. {page}"),
                "page": page,
                "zoom": zoom.clamp(0.5, 4.0),
            }),
            PendingKind::ViewSource,
        );
    }

    fn send_request(&mut self, method: &str, params: serde_json::Value, kind: PendingKind) {
        let sent = {
            let guard = self.backend.lock();
            match guard {
                Ok(slot) => match slot.as_ref() {
                    Some(proc) => proc.send(method, params),
                    None => Err("Backend is not running. Click Restart backend.".into()),
                },
                Err(_) => Err("Backend lock poisoned.".into()),
            }
        };
        match sent {
            Ok(id) => {
                self.pending.insert(id, kind);
            }
            Err(err) => {
                self.error_banner = Some(err);
                self.progress_text = None;
            }
        }
    }

    pub fn on_backend_event(&mut self, event: BackendEvent) {
        match event {
            BackendEvent::Frame(frame) => self.handle_frame(frame),
            BackendEvent::ProtocolError(err) => {
                self.error_banner = Some(format!("Protocol error: {err}"));
                self.progress_text = None;
            }
            BackendEvent::Exited { code, stderr_tail } => {
                if let Ok(mut guard) = self.backend.lock() {
                    *guard = None;
                }
                self.pending.clear();
                self.progress_text = None;
                let detail = match code {
                    Some(c) if stderr_tail.is_empty() => format!("Backend exited with code {c}."),
                    Some(c) => format!("Backend exited with code {c}: {stderr_tail}"),
                    None if stderr_tail.is_empty() => "Backend terminated unexpectedly.".into(),
                    None => format!("Backend terminated: {stderr_tail}"),
                };
                self.status = BackendStatus::Crashed {
                    detail: detail.clone(),
                };
                self.error_banner = Some(detail);
            }
        }
    }

    fn handle_frame(&mut self, frame: IncomingFrame) {
        match frame {
            IncomingFrame::Progress {
                stage,
                detail,
                current,
                total,
                ..
            } => {
                let text = if total > 0 {
                    format!("{stage}: {detail} ({current}/{total})")
                } else {
                    format!("{stage}: {detail}")
                };
                self.progress_text = Some(text);
            }
            IncomingFrame::Error { id, error, .. } => {
                let kind = self.pending.remove(&id);
                self.progress_text = None;
                let msg = format!("[{}] {}", error.code, error.message);
                if kind == Some(PendingKind::ViewSource) {
                    self.viewer = ViewerState::Error(msg.clone());
                }
                self.error_banner = Some(msg);
            }
            IncomingFrame::Result { id, result, .. } => {
                let Some(kind) = self.pending.remove(&id) else {
                    return;
                };
                self.progress_text = None;
                match kind {
                    PendingKind::Ping => match serde_json::from_value::<PingResult>(result) {
                        Ok(ping) => {
                            let bundled = self
                                .backend
                                .lock()
                                .ok()
                                .and_then(|g| g.as_ref().map(BackendProcess::is_bundled))
                                .unwrap_or(false);
                            self.status = BackendStatus::Ready {
                                python_version: ping.python_version,
                                bundled,
                            };
                            self.model_name = ping.embed_model;
                        }
                        Err(e) => {
                            self.error_banner = Some(format!("Invalid ping payload: {e}"));
                        }
                    },
                    PendingKind::IndexExample => {
                        match serde_json::from_value::<IndexExampleResult>(result) {
                            Ok(indexed) => {
                                self.chunk_count = indexed.chunk_count;
                                self.model_name = indexed.model_name;
                                self.sources = indexed.sources;
                                self.error_banner = None;
                            }
                            Err(e) => {
                                self.error_banner = Some(format!("Invalid index payload: {e}"));
                            }
                        }
                    }
                    PendingKind::Ask => match serde_json::from_value::<AskResult>(result) {
                        Ok(answer) => {
                            let first = answer.citations.first().cloned();
                            self.last_answer = Some(answer);
                            if let Some(cit) = first {
                                self.request_view_citation(&cit);
                            }
                        }
                        Err(e) => {
                            self.error_banner = Some(format!("Invalid ask payload: {e}"));
                        }
                    },
                    PendingKind::ViewSource => {
                        match serde_json::from_value::<ViewSourceResult>(result) {
                            Ok(ViewSourceResult::Text {
                                source_id,
                                title,
                                locator,
                                content,
                                passage_text,
                                stale_notice,
                            }) => {
                                self.viewer = ViewerState::Text {
                                    source_id,
                                    title,
                                    locator,
                                    passage_text,
                                    content,
                                    stale_notice,
                                };
                            }
                            Ok(ViewSourceResult::Pdf {
                                source_id,
                                title,
                                locator,
                                page,
                                page_count,
                                width,
                                height,
                                rgba_b64,
                                passage_text,
                                stale_notice,
                                ..
                            }) => match base64::engine::general_purpose::STANDARD.decode(&rgba_b64)
                            {
                                Ok(rgba) => {
                                    let pixels = Pixels::from_rgba(width, height, rgba);
                                    self.viewer = ViewerState::Pdf {
                                        source_id,
                                        title,
                                        locator,
                                        page,
                                        page_count,
                                        zoom: 1.5,
                                        pixels,
                                        passage_text,
                                        stale_notice,
                                    };
                                }
                                Err(e) => {
                                    self.viewer =
                                        ViewerState::Error(format!("Invalid PDF image data: {e}"));
                                }
                            },
                            Err(e) => {
                                self.viewer =
                                    ViewerState::Error(format!("Invalid viewer payload: {e}"));
                            }
                        }
                    }
                }
            }
        }
    }
}

pub fn view(s: &PrototypeState, cx: &mut Cx<PrototypeState>) -> El {
    let k = Kit::neutral(s.dark || cx.system_dark());
    let c = &k.c;

    let status_badge = match &s.status {
        BackendStatus::Idle => Badge::new("Idle").variant(BadgeVariant::Neutral).build(&k),
        BackendStatus::Starting => Badge::new("Starting backend...")
            .variant(BadgeVariant::Neutral)
            .build(&k),
        BackendStatus::Ready {
            python_version,
            bundled,
        } => {
            let mode = if *bundled { "bundled" } else { "dev" };
            Badge::new(format!("Python {python_version} ({mode})"))
                .variant(BadgeVariant::Success)
                .build(&k)
        }
        BackendStatus::Crashed { .. } => Badge::new("Backend offline")
            .variant(BadgeVariant::Danger)
            .build(&k),
    };

    let mut header = row()
        .key("top-bar")
        .w_full()
        .h(52.0)
        .px(16.0)
        .gap(12.0)
        .items_center()
        .justify_between()
        .fill(c.layer_01)
        .border_sides([0.0, 0.0, 1.0, 0.0], c.border_weak)
        .child(
            row()
                .gap(10.0)
                .items_center()
                .child(
                    text("Local Catalogue")
                        .key("app-title")
                        .font(k.ty.body_medium)
                        .color(c.text_base),
                )
                .child(status_badge.key("backend-status")),
        );

    let mut controls = row().gap(8.0).items_center();
    if matches!(
        s.status,
        BackendStatus::Crashed { .. } | BackendStatus::Idle
    ) {
        controls = controls.child(
            Button::new("Restart backend")
                .variant(ButtonVariant::Outline)
                .control_size(ControlSize::Small)
                .on_press(|s: &mut PrototypeState| s.start_backend())
                .build(&k)
                .key("btn-restart"),
        );
    }
    controls = controls.child(
        Button::new("Index data-example")
            .variant(ButtonVariant::Contrast)
            .control_size(ControlSize::Small)
            .on_press(|s: &mut PrototypeState| s.request_index_example())
            .build(&k)
            .key("btn-index"),
    );
    header = header.child(controls);

    // Column 1: Sources
    let mut sources_col = col()
        .key("pane-sources")
        .w(240.0)
        .h_full()
        .min_h(0.0)
        .padding(14.0)
        .gap(10.0)
        .fill(c.layer_01)
        .border_sides([0.0, 1.0, 0.0, 0.0], c.border_weak)
        .child(
            row()
                .justify_between()
                .items_center()
                .child(text("Sources").font(k.ty.ui_medium).color(c.text_base))
                .child(
                    text(format!("{} chunks", s.chunk_count))
                        .key("chunk-count")
                        .font(k.ty.small)
                        .color(c.text_muted),
                ),
        );

    if s.sources.is_empty() {
        sources_col = sources_col.child(
            text("Click 'Index data-example' to index the bundled starter corpus.")
                .key("sources-empty")
                .font(k.ty.small)
                .color(c.text_muted)
                .wrap(),
        );
    } else {
        for src in &s.sources {
            let sid = src.source_id.clone();
            let card = col()
                .key(format!("source-{}", src.source_id))
                .role("button")
                .label(format!("Open source {}", src.name))
                .focusable(true)
                .w_full()
                .padding(10.0)
                .gap(4.0)
                .radius(k.radius.md)
                .fill(c.layer_02)
                .border(1.0, c.border_weak)
                .on_press(move |s: &mut PrototypeState| s.request_view_source(&sid))
                .child(
                    text(src.name.clone())
                        .font(k.ty.ui_medium)
                        .color(c.text_base),
                )
                .child(
                    text(format!("{} · {} chunks", src.modality, src.chunks))
                        .font(k.ty.small)
                        .color(c.text_muted),
                );
            sources_col = sources_col.child(card);
        }
    }

    // Column 2: Chat / Ask
    let mut chat_col = col()
        .key("pane-chat")
        .grow(1.0)
        .h_full()
        .min_h(0.0)
        .padding(16.0)
        .gap(12.0)
        .fill(c.bg_base);

    if let Some(err) = &s.error_banner {
        chat_col = chat_col.child(
            col()
                .key("error-banner")
                .w_full()
                .padding(10.0)
                .radius(k.radius.md)
                .fill(Color {
                    r: 0.78,
                    g: 0.20,
                    b: 0.20,
                    a: 0.14,
                })
                .border(
                    1.0,
                    Color {
                        r: 0.78,
                        g: 0.20,
                        b: 0.20,
                        a: 0.5,
                    },
                )
                .child(text(err.clone()).font(k.ty.small).color(c.text_base).wrap()),
        );
    }

    if let Some(prog) = &s.progress_text {
        chat_col = chat_col.child(
            text(prog.clone())
                .key("progress-status")
                .role("status")
                .font(k.ty.small)
                .color(c.text_muted),
        );
    }

    let question_bar = row()
        .key("question-bar")
        .w_full()
        .gap(8.0)
        .items_center()
        .child(
            el().grow(1.0)
                .h(36.0)
                .px(10.0)
                .radius(k.radius.md)
                .fill(c.layer_01)
                .border(1.0, c.border_weak)
                .center_y()
                .child(
                    text_input(&s.question, k.ty.body)
                        .key("question-input")
                        .label("Question")
                        .color(c.text_base)
                        .on_edit(|s: &mut PrototypeState| &mut s.question)
                        .on_submit(|s: &mut PrototypeState, _: &mut Tx| s.request_ask()),
                ),
        )
        .child(
            Button::new("Ask")
                .variant(ButtonVariant::Contrast)
                .control_size(ControlSize::Regular)
                .on_press(|s: &mut PrototypeState| s.request_ask())
                .build(&k)
                .key("btn-ask"),
        );
    chat_col = chat_col.child(question_bar);

    let mut answer_scroll = col()
        .key("answer-area")
        .grow(1.0)
        .w_full()
        .min_h(0.0)
        .gap(12.0)
        .scroll(rune::ScrollSpec::default());
    if let Some(ans) = &s.last_answer {
        if !ans.notice.is_empty() {
            answer_scroll = answer_scroll.child(
                Badge::new(ans.notice.clone())
                    .variant(BadgeVariant::Warning)
                    .build(&k)
                    .key("answer-notice"),
            );
        }
        answer_scroll = answer_scroll.child(
            col()
                .key("answer-card")
                .w_full()
                .padding(14.0)
                .gap(8.0)
                .radius(k.radius.lg)
                .fill(c.layer_01)
                .border(1.0, c.border_weak)
                .child(
                    text(ans.question.clone())
                        .font(k.ty.ui_medium)
                        .color(c.text_muted)
                        .wrap(),
                )
                .child(
                    text(ans.answer.clone())
                        .key("answer-text")
                        .font(k.ty.body)
                        .color(c.text_base)
                        .selectable(true)
                        .wrap(),
                ),
        );

        let mut cit_row = row().key("citation-pills").w_full().gap(8.0).flex_wrap();
        for cit in &ans.citations {
            let cit_clone = cit.clone();
            let active = s.selected_citation == Some(cit.slot);
            cit_row = cit_row.child(
                Button::new(format!(
                    "[{}] {} · {}",
                    cit.slot, cit.source_path, cit.locator
                ))
                .variant(if active {
                    ButtonVariant::Contrast
                } else {
                    ButtonVariant::Outline
                })
                .control_size(ControlSize::Small)
                .on_press(move |s: &mut PrototypeState| s.request_view_citation(&cit_clone))
                .build(&k)
                .key(format!("cite-{}", cit.slot)),
            );
        }
        answer_scroll = answer_scroll.child(cit_row);
    } else {
        answer_scroll = answer_scroll.child(
            text("Ask a question to retrieve cited passages from your indexed sources.")
                .key("answer-placeholder")
                .font(k.ty.body)
                .color(c.text_muted)
                .wrap(),
        );
    }
    chat_col = chat_col.child(answer_scroll);

    // Column 3: Document Viewer
    let mut viewer_col = col()
        .key("pane-viewer")
        .w(380.0)
        .h_full()
        .min_h(0.0)
        .padding(14.0)
        .gap(10.0)
        .fill(c.layer_01)
        .border_sides([0.0, 0.0, 0.0, 1.0], c.border_weak)
        .child(
            text("Citation Viewer")
                .font(k.ty.ui_medium)
                .color(c.text_base),
        );

    match &s.viewer {
        ViewerState::Empty => {
            viewer_col = viewer_col.child(
                text("Select a citation to inspect the exact page or passage.")
                    .key("viewer-empty")
                    .font(k.ty.small)
                    .color(c.text_muted)
                    .wrap(),
            );
        }
        ViewerState::Loading => {
            viewer_col = viewer_col.child(
                text("Rendering source...")
                    .key("viewer-loading")
                    .font(k.ty.small)
                    .color(c.text_muted),
            );
        }
        ViewerState::Error(msg) => {
            viewer_col = viewer_col.child(
                text(msg.clone())
                    .key("viewer-error")
                    .font(k.ty.small)
                    .color(c.text_base)
                    .wrap(),
            );
        }
        ViewerState::Text {
            title,
            locator,
            passage_text,
            content,
            stale_notice,
            ..
        } => {
            viewer_col = viewer_col.child(
                text(format!("{title} · {locator}"))
                    .key("viewer-heading")
                    .font(k.ty.ui_medium)
                    .color(c.text_base),
            );
            if let Some(note) = stale_notice {
                viewer_col = viewer_col.child(
                    Badge::new(note.clone())
                        .variant(BadgeVariant::Warning)
                        .build(&k)
                        .key("viewer-stale"),
                );
            }
            if !passage_text.is_empty() {
                viewer_col = viewer_col.child(
                    col()
                        .key("viewer-passage")
                        .w_full()
                        .padding(10.0)
                        .radius(k.radius.md)
                        .fill(c.layer_02)
                        .border(1.0, c.border_weak)
                        .child(
                            text(passage_text.clone())
                                .font(k.ty.small)
                                .color(c.text_base)
                                .selectable(true)
                                .wrap(),
                        ),
                );
            }
            viewer_col = viewer_col.child(
                col()
                    .key("viewer-text-body")
                    .grow(1.0)
                    .w_full()
                    .min_h(0.0)
                    .padding(10.0)
                    .radius(k.radius.md)
                    .fill(c.bg_base)
                    .scroll(rune::ScrollSpec::default())
                    .child(
                        text(content.clone())
                            .font(k.ty.mono)
                            .color(c.text_base)
                            .selectable(true)
                            .wrap(),
                    ),
            );
        }
        ViewerState::Pdf {
            source_id,
            title,
            page,
            page_count,
            zoom,
            pixels,
            passage_text,
            stale_notice,
            ..
        } => {
            let sid_prev = source_id.clone();
            let sid_next = source_id.clone();
            let sid_zin = source_id.clone();
            let sid_zout = source_id.clone();
            let cur_page = *page;
            let max_page = *page_count;
            let cur_zoom = *zoom;

            viewer_col = viewer_col.child(
                row()
                    .w_full()
                    .justify_between()
                    .items_center()
                    .child(
                        text(format!("{title} · p. {cur_page}/{max_page}"))
                            .key("viewer-heading")
                            .font(k.ty.ui_medium)
                            .color(c.text_base),
                    )
                    .child(
                        row()
                            .gap(4.0)
                            .child(
                                Button::new("<")
                                    .variant(ButtonVariant::Ghost)
                                    .control_size(ControlSize::Small)
                                    .on_press(move |s: &mut PrototypeState| {
                                        if cur_page > 1 {
                                            s.request_pdf_page(&sid_prev, cur_page - 1, cur_zoom);
                                        }
                                    })
                                    .build(&k)
                                    .key("pdf-prev"),
                            )
                            .child(
                                Button::new(">")
                                    .variant(ButtonVariant::Ghost)
                                    .control_size(ControlSize::Small)
                                    .on_press(move |s: &mut PrototypeState| {
                                        if cur_page < max_page {
                                            s.request_pdf_page(&sid_next, cur_page + 1, cur_zoom);
                                        }
                                    })
                                    .build(&k)
                                    .key("pdf-next"),
                            )
                            .child(
                                Button::new("-")
                                    .variant(ButtonVariant::Ghost)
                                    .control_size(ControlSize::Small)
                                    .on_press(move |s: &mut PrototypeState| {
                                        s.request_pdf_page(
                                            &sid_zout,
                                            cur_page,
                                            (cur_zoom - 0.25).max(0.75),
                                        );
                                    })
                                    .build(&k)
                                    .key("pdf-zoom-out"),
                            )
                            .child(
                                Button::new("+")
                                    .variant(ButtonVariant::Ghost)
                                    .control_size(ControlSize::Small)
                                    .on_press(move |s: &mut PrototypeState| {
                                        s.request_pdf_page(
                                            &sid_zin,
                                            cur_page,
                                            (cur_zoom + 0.25).min(3.0),
                                        );
                                    })
                                    .build(&k)
                                    .key("pdf-zoom-in"),
                            ),
                    ),
            );
            if let Some(note) = stale_notice {
                viewer_col = viewer_col.child(
                    Badge::new(note.clone())
                        .variant(BadgeVariant::Warning)
                        .build(&k)
                        .key("viewer-stale"),
                );
            }
            viewer_col = viewer_col.child(
                el().key("viewer-pdf-page")
                    .w_full()
                    .grow(1.0)
                    .min_h(220.0)
                    .radius(k.radius.md)
                    .fill(Color::WHITE)
                    .border(1.0, c.border_weak)
                    .pixels_fit(pixels, SurfaceFit::Fit),
            );
            if !passage_text.is_empty() {
                viewer_col = viewer_col.child(
                    col()
                        .key("viewer-passage")
                        .w_full()
                        .max_h(140.0)
                        .padding(8.0)
                        .radius(k.radius.md)
                        .fill(c.layer_02)
                        .scroll(rune::ScrollSpec::default())
                        .child(
                            text(passage_text.clone())
                                .font(k.ty.small)
                                .color(c.text_base)
                                .selectable(true)
                                .wrap(),
                        ),
                );
            }
        }
    }

    col()
        .key("root")
        .w_full()
        .h_full()
        .fill(c.bg_base)
        .child(header)
        .child(
            row()
                .key("workspace")
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .child(sources_col)
                .child(chat_col)
                .child(viewer_col),
        )
}

#[cfg(test)]
mod tests {
    use super::*;
    use rune::{Env, Runtime};

    #[test]
    fn headless_prototype_renders_three_columns_and_clicks_citation() {
        let mut state = PrototypeState::new();
        state.populate_demo_scene();
        let env = Env {
            system_dark: false,
            scale: 2.0,
        };
        let mut rt = Runtime::new(state, view, (1120.0, 680.0), env);
        rt.frame(0.0);

        assert!(rt.find("pane-sources").is_some());
        assert!(rt.find("pane-chat").is_some());
        assert!(rt.find("pane-viewer").is_some());
        assert!(rt.find("cite-1").is_some());
        assert!(rt.find("viewer-heading").is_some());

        let tree = rt.accessibility_tree();
        let has_ask = tree
            .nodes
            .iter()
            .any(|(_, n)| n.author_id() == Some("btn-ask"));
        assert!(has_ask, "Ask button must appear in accessibility tree");

        // Clicking Ask without a running backend surfaces a clear error banner without panicking.
        let (x, y) = rt.find("btn-ask").expect("btn-ask");
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(1.0 / 60.0);
        assert!(rt.state.error_banner.is_some());
    }
}
