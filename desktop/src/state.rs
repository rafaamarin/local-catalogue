//! Core application state machines, RPC dispatch, secure credentials, and demo fixtures.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use base64::Engine as _;
use rune::credentials::Credentials;
use rune::{AppHandle, Pixels, TextEdit};
use serde_json::{Value, json};

use crate::backend::{BackendEvent, BackendProcess};
use crate::i18n::Locale;
use crate::paths::resolve_backend_config;
use crate::protocol::{
    BootstrapResult, ChatCitation, ChatReply, DesktopSettings, DiscoveredWriter, IncomingFrame,
    ModelStatus, NoteItem, NotebookListItem, NotebookSource, StudyArtifactResult, ViewSourceResult,
};

const CRED_SERVICE_HF: &str = "io.github.rafaamarin.local-catalogue.hf-token";
const CRED_SERVICE_LLM: &str = "io.github.rafaamarin.local-catalogue.llm-api-key";
const CRED_ACCOUNT: &str = "default";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AppScreen {
    Onboarding,
    Home,
    Notebook { notebook_id: String },
}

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
pub enum RightTab {
    Viewer,
    Notes,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IndexJobState {
    Idle,
    Running {
        req_id: String,
        stage: String,
        detail: String,
        current: u32,
        total: u32,
    },
    Cancelling {
        req_id: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModalState {
    None,
    Settings,
    RenameNotebook { notebook_id: String },
    ConfirmDeleteNotebook { notebook_id: String, name: String },
    ConfirmRemoveSource { source_id: String, name: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NarrowDrawer {
    None,
    Sources,
    Right,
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
        page: u32,
        page_count: u32,
        zoom: f32,
        width: u32,
        height: u32,
        pixels: Pixels,
        passage_text: String,
        stale_notice: Option<String>,
    },
    Error(String),
}

#[derive(Debug, Clone)]
pub struct SessionItem {
    pub name: String,
    pub turns: u32,
}

#[derive(Debug, Clone)]
pub struct ChatTurn {
    pub question: String,
    pub answer: String,
    pub kind: String,
    pub notices: Vec<String>,
    pub citations: Vec<ChatCitation>,
}

#[derive(Debug, Clone)]
pub enum PendingRequest {
    Bootstrap,
    SettingsUpdate,
    ModelStatus,
    SetupEmbedding,
    ImportModelFolder,
    DiscoverWriters,
    TestWriter,
    ListNotebooks,
    CreateNotebook,
    RenameNotebook,
    DeleteNotebook,
    ImportCli,
    ListSources(String),
    AddSources(String),
    RemoveSource(String),
    SetSourceEnabled,
    Reindex(String),
    ListSessions(String),
    NewSession(String),
    ChatHistory(String),
    ChatAsk(String),
    StudyArtifact(String, String),
    ViewCitation,
    ListNotes(String),
    SaveNote(String),
    DeleteNote(String),
    ExportNotes,
}

pub struct DesktopState {
    pub screen: AppScreen,
    pub status: BackendStatus,
    pub settings: DesktopSettings,
    pub model_status: ModelStatus,
    pub discovered_writers: Vec<DiscoveredWriter>,
    pub writer_test_message: Option<String>,
    pub setup_message: Option<String>,
    pub error_banner: Option<String>,
    pub info_banner: Option<String>,

    // Home
    pub notebooks: Vec<NotebookListItem>,
    pub new_notebook_name: TextEdit,
    pub rename_input: TextEdit,

    // Active Notebook
    pub active_notebook_name: String,
    pub sources: Vec<NotebookSource>,
    pub chunk_count: u32,
    pub index_job: IndexJobState,
    pub drop_hover: bool,

    // Chat
    pub sessions: Vec<SessionItem>,
    pub active_session: String,
    pub turns: Vec<ChatTurn>,
    pub search_only: bool,
    pub question_input: TextEdit,
    pub chat_busy: Option<String>,
    pub selected_citation_key: Option<String>,

    // Viewer & Notes
    pub right_tab: RightTab,
    pub viewer: ViewerState,
    pub notes: Vec<NoteItem>,
    pub editing_note_id: Option<String>,
    pub note_title_input: TextEdit,
    pub note_body_input: TextEdit,

    // Responsive collapsible panes
    pub show_sources_pane: bool,
    pub show_right_pane: bool,
    pub narrow_drawer: NarrowDrawer,

    // Modals & settings inputs
    pub modal: ModalState,
    pub embed_model_input: TextEdit,
    pub hf_token_input: TextEdit,
    pub llm_url_input: TextEdit,
    pub llm_model_input: TextEdit,
    pub api_key_input: TextEdit,

    // Runtime plumbing
    pub pending: HashMap<String, PendingRequest>,
    pub backend: Arc<Mutex<Option<BackendProcess>>>,
    pub app_handle: Option<AppHandle<DesktopState>>,
    pub saved_hf_token: String,
    pub saved_llm_api_key: String,
}

impl DesktopState {
    pub fn new() -> Self {
        let default_settings = DesktopSettings {
            language: "es".into(),
            theme: "system".into(),
            embed_model: "google/embeddinggemma-2".into(),
            embed_local_dir: String::new(),
            llm_url: "http://127.0.0.1:8080/v1/chat/completions".into(),
            llm_model: String::new(),
            allow_lan_llm: false,
            verify_citations: false,
            send_images: false,
            profile: if cfg!(target_os = "macos") {
                "mac".into()
            } else {
                "cpu".into()
            },
            onboarding_complete: false,
            is_remote_lan: false,
        };
        let default_model = ModelStatus {
            embed_model: "google/embeddinggemma-2".into(),
            effective_embed_model: "google/embeddinggemma-2".into(),
            is_local_folder: false,
            embed_ready: false,
            embed_revision: String::new(),
            embed_disk_mb: 650,
            embed_error: String::new(),
            license_url: "https://huggingface.co/google/embeddinggemma-2".into(),
            is_remote_lan: false,
        };
        Self {
            screen: AppScreen::Home,
            status: BackendStatus::Idle,
            embed_model_input: TextEdit::new(&default_settings.embed_model),
            hf_token_input: TextEdit::new(""),
            llm_url_input: TextEdit::new(&default_settings.llm_url),
            llm_model_input: TextEdit::new(""),
            api_key_input: TextEdit::new(""),
            settings: default_settings,
            model_status: default_model,
            discovered_writers: Vec::new(),
            writer_test_message: None,
            setup_message: None,
            error_banner: None,
            info_banner: None,
            notebooks: Vec::new(),
            new_notebook_name: TextEdit::new(""),
            rename_input: TextEdit::new(""),
            active_notebook_name: String::new(),
            sources: Vec::new(),
            chunk_count: 0,
            index_job: IndexJobState::Idle,
            drop_hover: false,
            sessions: Vec::new(),
            active_session: "default".into(),
            turns: Vec::new(),
            search_only: false,
            question_input: TextEdit::new(""),
            chat_busy: None,
            selected_citation_key: None,
            right_tab: RightTab::Viewer,
            viewer: ViewerState::Empty,
            notes: Vec::new(),
            editing_note_id: None,
            note_title_input: TextEdit::new(""),
            note_body_input: TextEdit::new(""),
            show_sources_pane: true,
            show_right_pane: true,
            narrow_drawer: NarrowDrawer::None,
            modal: ModalState::None,
            pending: HashMap::new(),
            backend: Arc::new(Mutex::new(None)),
            app_handle: None,
            saved_hf_token: String::new(),
            saved_llm_api_key: String::new(),
        }
    }

    pub fn locale(&self) -> Locale {
        Locale::from_code(&self.settings.language)
    }

    pub fn is_dark(&self, system_dark: bool) -> bool {
        match self.settings.theme.as_str() {
            "dark" => true,
            "light" => false,
            _ => system_dark,
        }
    }

    pub fn active_notebook_id(&self) -> Option<&str> {
        match &self.screen {
            AppScreen::Notebook { notebook_id } => Some(notebook_id.as_str()),
            _ => None,
        }
    }

    // --- Demo Scenes for Headless Verification ---

    pub fn populate_demo_home(&mut self) {
        self.status = BackendStatus::Ready {
            python_version: "3.12.13".into(),
            bundled: true,
        };
        self.settings.onboarding_complete = true;
        self.model_status.embed_ready = true;
        self.screen = AppScreen::Home;
        self.notebooks = vec![
            NotebookListItem {
                notebook_id: "nb-000000000001".into(),
                name: "Investigación Hubble".into(),
                created_at: "2026-12-20T10:00:00Z".into(),
                updated_at: "2026-12-28T01:00:00Z".into(),
                source_count: 3,
                ready_count: 3,
                enabled_count: 2,
                chunk_count: 48,
                model_name: "google/embeddinggemma-2".into(),
            },
            NotebookListItem {
                notebook_id: "nb-000000000002".into(),
                name: "Notas financieras Q4".into(),
                created_at: "2026-12-21T10:00:00Z".into(),
                updated_at: "2026-12-27T18:30:00Z".into(),
                source_count: 2,
                ready_count: 2,
                enabled_count: 2,
                chunk_count: 19,
                model_name: "google/embeddinggemma-2".into(),
            },
        ];
    }

    pub fn populate_demo_notebook(&mut self) {
        self.populate_demo_home();
        self.screen = AppScreen::Notebook {
            notebook_id: "nb-000000000001".into(),
        };
        self.active_notebook_name = "Investigación Hubble".into();
        self.chunk_count = 48;
        self.sources = vec![
            NotebookSource {
                source_id: "src-000000000001".into(),
                name: "hst_overview.pdf".into(),
                original_path: "/docs/hst_overview.pdf".into(),
                rel_path: "sources/src-000000000001/hst_overview.pdf".into(),
                modality: "pdf".into(),
                enabled: true,
                status: "ready".into(),
                error: None,
                chunks: 32,
                bytes: 2_400_000,
                sha256: "abc".into(),
            },
            NotebookSource {
                source_id: "src-000000000002".into(),
                name: "metrics.csv".into(),
                original_path: "/docs/metrics.csv".into(),
                rel_path: "sources/src-000000000002/metrics.csv".into(),
                modality: "table".into(),
                enabled: true,
                status: "ready".into(),
                error: None,
                chunks: 16,
                bytes: 18_200,
                sha256: "def".into(),
            },
            NotebookSource {
                source_id: "src-000000000003".into(),
                name: "borrador_antiguo.txt".into(),
                original_path: "/docs/borrador_antiguo.txt".into(),
                rel_path: "sources/src-000000000003/borrador_antiguo.txt".into(),
                modality: "text".into(),
                enabled: false,
                status: "pending".into(),
                error: None,
                chunks: 0,
                bytes: 4_100,
                sha256: String::new(),
            },
        ];
        self.sessions = vec![
            SessionItem {
                name: "default".into(),
                turns: 1,
            },
            SessionItem {
                name: "orbita".into(),
                turns: 3,
            },
        ];
        self.turns = vec![ChatTurn {
            question: "¿Qué cifra aparece en la nota de ejemplo?".into(),
            answer: "La cifra de ejemplo registrada en el documento es 17 por ciento [1].".into(),
            kind: "cited".into(),
            notices: vec![],
            citations: vec![ChatCitation {
                slot: 1,
                source_id: "src-000000000002".into(),
                source_path: "sources/src-000000000002/metrics.csv".into(),
                title: "metrics.csv".into(),
                modality: "table".into(),
                locator: "rows:1-3".into(),
                span: "rows 1-3".into(),
                page: None,
                similarity: 0.93,
                quote: "The example figure is 17 percent.".into(),
                passage: "row 1 | sample | 17 percent".into(),
                source_sha256: "def".into(),
            }],
        }];
        self.selected_citation_key = Some("0:1".into());
        self.viewer = ViewerState::Text {
            source_id: "src-000000000002".into(),
            title: "metrics.csv".into(),
            locator: "rows:1-3".into(),
            passage_text: "row 1 | sample | 17 percent".into(),
            content: "row  | metric | value\n---------------------\n>   1 | sample | 17 percent\n>   2 | mirror | 2.4 meters\n    3 | orbit  | 540 km".into(),
            stale_notice: None,
        };
        self.notes = vec![NoteItem {
            note_id: "note-000000000001".into(),
            title: "Cifra de reserva".into(),
            content: "La cifra verificada es 17 por ciento [1].".into(),
            created_at: "2026-12-28T01:05:00Z".into(),
            updated_at: "2026-12-28T01:05:00Z".into(),
            citations: vec![],
        }];
    }

    pub fn populate_demo_onboarding(&mut self) {
        self.populate_demo_home();
        self.model_status.embed_ready = false;
        self.screen = AppScreen::Onboarding;
        self.discovered_writers = vec![DiscoveredWriter {
            name: "Ollama".into(),
            chat_url: "http://127.0.0.1:11434/v1/chat/completions".into(),
            models_url: "http://127.0.0.1:11434/v1/models".into(),
            models: vec!["gemma3:12b".into(), "llama3.2:latest".into()],
        }];
    }

    pub fn populate_demo_settings(&mut self) {
        self.populate_demo_notebook();
        self.modal = ModalState::Settings;
    }

    // --- System Credential Store (off UI thread) ---

    pub fn load_credentials_async(&self) {
        let Some(handle) = self.app_handle.clone() else {
            return;
        };
        std::thread::spawn(move || {
            let store = Credentials::system();
            let hf = store
                .read_account(CRED_SERVICE_HF, CRED_ACCOUNT)
                .ok()
                .flatten()
                .and_then(|c| String::from_utf8(c.secret().to_vec()).ok())
                .unwrap_or_default();
            let llm = store
                .read_account(CRED_SERVICE_LLM, CRED_ACCOUNT)
                .ok()
                .flatten()
                .and_then(|c| String::from_utf8(c.secret().to_vec()).ok())
                .unwrap_or_default();
            handle.update(move |s, _| {
                s.saved_hf_token = hf;
                s.saved_llm_api_key = llm;
            });
        });
    }

    pub fn save_secret_async(&mut self, service: &'static str, value: String) {
        if service == CRED_SERVICE_HF {
            self.saved_hf_token = value.clone();
        } else if service == CRED_SERVICE_LLM {
            self.saved_llm_api_key = value.clone();
        }
        std::thread::spawn(move || {
            let store = Credentials::system();
            if value.trim().is_empty() {
                let _ = store.delete_account(service, CRED_ACCOUNT);
            } else {
                let _ = store.write_account(service, CRED_ACCOUNT, value.trim().as_bytes());
            }
        });
    }

    // --- Backend Lifecycle & RPC ---

    pub fn start_backend(&mut self) {
        self.status = BackendStatus::Starting;
        self.error_banner = None;
        let cfg = match resolve_backend_config() {
            Ok(cfg) => cfg,
            Err(err) => {
                self.status = BackendStatus::Crashed {
                    detail: err.clone(),
                };
                self.error_banner = Some(err);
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
                return;
            }
        };
        let req = proc.send("bootstrap", json!({}));
        if let Ok(mut guard) = self.backend.lock() {
            *guard = Some(proc);
        }
        match req {
            Ok(id) => {
                self.pending.insert(id, PendingRequest::Bootstrap);
            }
            Err(err) => {
                self.error_banner = Some(err);
            }
        }
        self.load_credentials_async();
    }

    fn send(&mut self, method: &str, params: Value, tag: PendingRequest) -> Option<String> {
        let result = {
            let guard = self.backend.lock();
            match guard {
                Ok(slot) => match slot.as_ref() {
                    Some(proc) => proc.send(method, params),
                    None => Err("Backend is offline. Click Restart engine.".into()),
                },
                Err(_) => Err("Backend lock poisoned.".into()),
            }
        };
        match result {
            Ok(id) => {
                self.pending.insert(id.clone(), tag);
                Some(id)
            }
            Err(err) => {
                self.error_banner = Some(err);
                None
            }
        }
    }

    fn send_if_connected(&mut self, method: &str, params: Value, tag: PendingRequest) {
        let connected = self.backend.lock().ok().is_some_and(|slot| slot.is_some());
        if connected {
            self.send(method, params, tag);
        }
    }

    // --- User Actions ---

    pub fn toggle_language(&mut self) {
        let next = if self.settings.language == "es" {
            "en"
        } else {
            "es"
        };
        self.settings.language = next.into();
        self.send_if_connected(
            "settings.update",
            json!({ "settings": { "language": next } }),
            PendingRequest::SettingsUpdate,
        );
    }

    pub fn set_theme(&mut self, theme: &str) {
        self.settings.theme = theme.into();
        self.send_if_connected(
            "settings.update",
            json!({ "settings": { "theme": theme } }),
            PendingRequest::SettingsUpdate,
        );
    }

    pub fn save_settings_from_modal(&mut self) {
        let llm_url = self.llm_url_input.text.trim().to_string();
        let llm_model = self.llm_model_input.text.trim().to_string();
        let embed_model = self.embed_model_input.text.trim().to_string();
        let hf_tok = self.hf_token_input.text.trim().to_string();
        let api_key = self.api_key_input.text.trim().to_string();
        if !hf_tok.is_empty() {
            self.save_secret_async(CRED_SERVICE_HF, hf_tok);
            self.hf_token_input = TextEdit::new("");
        }
        if !api_key.is_empty() {
            self.save_secret_async(CRED_SERVICE_LLM, api_key);
            self.api_key_input = TextEdit::new("");
        }
        self.error_banner = None;
        self.send(
            "settings.update",
            json!({
                "settings": {
                    "language": self.settings.language,
                    "theme": self.settings.theme,
                    "embed_model": embed_model,
                    "llm_url": llm_url,
                    "llm_model": llm_model,
                    "allow_lan_llm": self.settings.allow_lan_llm,
                    "verify_citations": self.settings.verify_citations,
                    "send_images": self.settings.send_images,
                    "profile": self.settings.profile,
                }
            }),
            PendingRequest::SettingsUpdate,
        );
        self.modal = ModalState::None;
    }

    pub fn setup_embedding(&mut self) {
        let model = self.embed_model_input.text.trim().to_string();
        let hf_tok = if !self.hf_token_input.text.trim().is_empty() {
            let v = self.hf_token_input.text.trim().to_string();
            self.save_secret_async(CRED_SERVICE_HF, v.clone());
            self.hf_token_input = TextEdit::new("");
            v
        } else {
            self.saved_hf_token.clone()
        };
        self.setup_message = Some("Preparing embedding model...".into());
        self.error_banner = None;
        self.send(
            "models.setup_embedding",
            json!({ "model": model, "hf_token": hf_tok }),
            PendingRequest::SetupEmbedding,
        );
    }

    pub fn import_model_folder(&mut self, folder: PathBuf) {
        self.setup_message = Some("Importing local model folder...".into());
        self.error_banner = None;
        self.send(
            "models.import_folder",
            json!({ "path": folder.to_string_lossy(), "copy": true }),
            PendingRequest::ImportModelFolder,
        );
    }

    pub fn discover_writers(&mut self) {
        self.writer_test_message = Some("Scanning local servers...".into());
        self.send(
            "models.discover_writers",
            json!({}),
            PendingRequest::DiscoverWriters,
        );
    }

    pub fn test_writer(&mut self) {
        let url = self.llm_url_input.text.trim().to_string();
        let model = self.llm_model_input.text.trim().to_string();
        let api_key = if !self.api_key_input.text.trim().is_empty() {
            self.api_key_input.text.trim().to_string()
        } else {
            self.saved_llm_api_key.clone()
        };
        self.writer_test_message = Some("Testing connection...".into());
        self.send(
            "models.test_writer",
            json!({
                "url": url,
                "model": model,
                "allow_lan": self.settings.allow_lan_llm,
                "api_key": api_key,
            }),
            PendingRequest::TestWriter,
        );
    }

    pub fn finish_onboarding(&mut self) {
        self.settings.onboarding_complete = true;
        let llm_url = self.llm_url_input.text.trim().to_string();
        let llm_model = self.llm_model_input.text.trim().to_string();
        self.send(
            "settings.update",
            json!({
                "settings": {
                    "onboarding_complete": true,
                    "llm_url": llm_url,
                    "llm_model": llm_model,
                    "allow_lan_llm": self.settings.allow_lan_llm,
                }
            }),
            PendingRequest::SettingsUpdate,
        );
        self.screen = AppScreen::Home;
    }

    pub fn create_notebook(&mut self) {
        let name = self.new_notebook_name.text.trim().to_string();
        if name.is_empty() {
            return;
        }
        self.new_notebook_name = TextEdit::new("");
        self.error_banner = None;
        self.send(
            "notebooks.create",
            json!({ "name": name }),
            PendingRequest::CreateNotebook,
        );
    }

    pub fn open_notebook(&mut self, notebook_id: String, name: String) {
        self.screen = AppScreen::Notebook {
            notebook_id: notebook_id.clone(),
        };
        self.active_notebook_name = name;
        self.sources.clear();
        self.turns.clear();
        self.notes.clear();
        self.sessions.clear();
        self.active_session = "default".into();
        self.viewer = ViewerState::Empty;
        self.selected_citation_key = None;
        self.error_banner = None;
        self.send(
            "sources.list",
            json!({ "notebook_id": notebook_id }),
            PendingRequest::ListSources(notebook_id.clone()),
        );
        self.send(
            "chat.sessions",
            json!({ "notebook_id": notebook_id }),
            PendingRequest::ListSessions(notebook_id.clone()),
        );
        self.send(
            "chat.history",
            json!({ "notebook_id": notebook_id, "session": "default" }),
            PendingRequest::ChatHistory(notebook_id.clone()),
        );
        self.send(
            "notes.list",
            json!({ "notebook_id": notebook_id }),
            PendingRequest::ListNotes(notebook_id),
        );
    }

    pub fn confirm_rename_notebook(&mut self) {
        let ModalState::RenameNotebook { notebook_id } = self.modal.clone() else {
            return;
        };
        let name = self.rename_input.text.trim().to_string();
        if name.is_empty() {
            return;
        }
        self.modal = ModalState::None;
        self.send(
            "notebooks.rename",
            json!({ "notebook_id": notebook_id, "name": name }),
            PendingRequest::RenameNotebook,
        );
    }

    pub fn confirm_delete_notebook(&mut self) {
        let ModalState::ConfirmDeleteNotebook { notebook_id, .. } = self.modal.clone() else {
            return;
        };
        self.modal = ModalState::None;
        self.send(
            "notebooks.delete",
            json!({ "notebook_id": notebook_id }),
            PendingRequest::DeleteNotebook,
        );
    }

    pub fn import_cli_catalog(&mut self, folder: PathBuf) {
        self.error_banner = None;
        self.info_banner = Some("Copying CLI catalog...".into());
        self.send(
            "notebooks.import_cli",
            json!({ "path": folder.to_string_lossy() }),
            PendingRequest::ImportCli,
        );
    }

    pub fn add_source_paths(&mut self, paths: Vec<PathBuf>) {
        let Some(nb_id) = self.active_notebook_id().map(ToOwned::to_owned) else {
            return;
        };
        let path_strings: Vec<String> = paths
            .into_iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        if path_strings.is_empty() {
            return;
        }
        self.send(
            "sources.add",
            json!({ "notebook_id": nb_id, "paths": path_strings }),
            PendingRequest::AddSources(nb_id),
        );
    }

    pub fn confirm_remove_source(&mut self) {
        let ModalState::ConfirmRemoveSource { source_id, .. } = self.modal.clone() else {
            return;
        };
        self.modal = ModalState::None;
        let Some(nb_id) = self.active_notebook_id().map(ToOwned::to_owned) else {
            return;
        };
        self.send(
            "sources.remove",
            json!({ "notebook_id": nb_id, "source_id": source_id }),
            PendingRequest::RemoveSource(nb_id),
        );
    }

    pub fn toggle_source_enabled(&mut self, source_id: String, enabled: bool) {
        if let Some(src) = self.sources.iter_mut().find(|s| s.source_id == source_id) {
            src.enabled = enabled;
        }
        let Some(nb_id) = self.active_notebook_id().map(ToOwned::to_owned) else {
            return;
        };
        self.send(
            "sources.set_enabled",
            json!({ "notebook_id": nb_id, "source_id": source_id, "enabled": enabled }),
            PendingRequest::SetSourceEnabled,
        );
    }

    pub fn set_all_sources_enabled(&mut self, enabled: bool) {
        let ids: Vec<String> = self.sources.iter().map(|s| s.source_id.clone()).collect();
        for sid in ids {
            self.toggle_source_enabled(sid, enabled);
        }
    }

    pub fn start_reindex(&mut self) {
        let Some(nb_id) = self.active_notebook_id().map(ToOwned::to_owned) else {
            return;
        };
        self.error_banner = None;
        if let Some(req_id) = self.send(
            "sources.reindex",
            json!({ "notebook_id": nb_id }),
            PendingRequest::Reindex(nb_id),
        ) {
            self.index_job = IndexJobState::Running {
                req_id,
                stage: "index".into(),
                detail: "Indexing...".into(),
                current: 0,
                total: 0,
            };
        }
    }

    pub fn cancel_reindex(&mut self) {
        let IndexJobState::Running { req_id, .. } = self.index_job.clone() else {
            return;
        };
        self.index_job = IndexJobState::Cancelling {
            req_id: req_id.clone(),
        };
        if let Ok(guard) = self.backend.lock()
            && let Some(proc) = guard.as_ref()
        {
            let _ = proc.send("cancel", json!({ "target_id": req_id }));
        }
    }

    pub fn new_chat_session(&mut self) {
        let Some(nb_id) = self.active_notebook_id().map(ToOwned::to_owned) else {
            return;
        };
        self.send(
            "chat.new_session",
            json!({ "notebook_id": nb_id }),
            PendingRequest::NewSession(nb_id),
        );
    }

    pub fn switch_session(&mut self, session_name: String) {
        let Some(nb_id) = self.active_notebook_id().map(ToOwned::to_owned) else {
            return;
        };
        self.active_session = session_name.clone();
        self.send(
            "chat.history",
            json!({ "notebook_id": nb_id, "session": session_name }),
            PendingRequest::ChatHistory(nb_id),
        );
    }

    pub fn submit_question(&mut self) {
        let question = self.question_input.text.trim().to_string();
        if question.is_empty() {
            return;
        }
        let Some(nb_id) = self.active_notebook_id().map(ToOwned::to_owned) else {
            return;
        };
        self.question_input = TextEdit::new("");
        self.error_banner = None;
        self.chat_busy = Some("Searching...".into());
        let api_key = self.saved_llm_api_key.clone();
        self.send(
            "chat.ask",
            json!({
                "notebook_id": nb_id,
                "session": self.active_session,
                "question": question,
                "search_only": self.search_only,
                "api_key": api_key,
            }),
            PendingRequest::ChatAsk(nb_id),
        );
    }

    pub fn request_study_artifact(&mut self, kind: &'static str) {
        let Some(nb_id) = self.active_notebook_id().map(ToOwned::to_owned) else {
            return;
        };
        self.error_banner = None;
        self.chat_busy = Some(format!("Generating {kind}..."));
        let api_key = self.saved_llm_api_key.clone();
        let lang = self.settings.language.clone();
        self.send(
            "chat.study_artifact",
            json!({
                "notebook_id": nb_id,
                "kind": kind,
                "language": lang,
                "api_key": api_key,
            }),
            PendingRequest::StudyArtifact(nb_id, kind.into()),
        );
    }

    pub fn open_citation(&mut self, key: String, citation: &ChatCitation) {
        let Some(nb_id) = self.active_notebook_id().map(ToOwned::to_owned) else {
            return;
        };
        self.selected_citation_key = Some(key);
        self.right_tab = RightTab::Viewer;
        self.show_right_pane = true;
        self.viewer = ViewerState::Loading;
        self.send(
            "viewer.open_citation",
            json!({
                "notebook_id": nb_id,
                "source_id": citation.source_id,
                "title": citation.title,
                "locator": citation.locator,
                "page": citation.page,
                "zoom": 1.5,
                "highlight": if citation.quote.is_empty() { &citation.passage } else { &citation.quote },
                "passage": citation.passage,
                "source_sha256": citation.source_sha256,
            }),
            PendingRequest::ViewCitation,
        );
    }

    pub fn open_source_in_viewer(&mut self, src: &NotebookSource) {
        let Some(nb_id) = self.active_notebook_id().map(ToOwned::to_owned) else {
            return;
        };
        self.right_tab = RightTab::Viewer;
        self.show_right_pane = true;
        self.viewer = ViewerState::Loading;
        self.send(
            "viewer.open_citation",
            json!({
                "notebook_id": nb_id,
                "source_id": src.source_id,
                "title": src.name,
                "locator": "",
                "zoom": 1.5,
                "source_sha256": src.sha256,
            }),
            PendingRequest::ViewCitation,
        );
    }

    pub fn request_pdf_page(&mut self, source_id: String, page: u32, zoom: f32) {
        let Some(nb_id) = self.active_notebook_id().map(ToOwned::to_owned) else {
            return;
        };
        self.viewer = ViewerState::Loading;
        self.send(
            "viewer.render_page",
            json!({
                "notebook_id": nb_id,
                "source_id": source_id,
                "page": page,
                "zoom": zoom.clamp(0.5, 4.0),
            }),
            PendingRequest::ViewCitation,
        );
    }

    pub fn save_turn_as_note(&mut self, turn: &ChatTurn) {
        let Some(nb_id) = self.active_notebook_id().map(ToOwned::to_owned) else {
            return;
        };
        let title = turn.question.chars().take(80).collect::<String>();
        self.right_tab = RightTab::Notes;
        self.show_right_pane = true;
        self.send(
            "notes.save",
            json!({
                "notebook_id": nb_id,
                "title": title,
                "content": turn.answer,
                "citations": turn.citations,
            }),
            PendingRequest::SaveNote(nb_id),
        );
    }

    pub fn save_editor_note(&mut self) {
        let Some(nb_id) = self.active_notebook_id().map(ToOwned::to_owned) else {
            return;
        };
        let title = self.note_title_input.text.trim().to_string();
        let content = self.note_body_input.text.clone();
        if title.is_empty() && content.trim().is_empty() {
            return;
        }
        let note_id = self.editing_note_id.clone();
        self.send(
            "notes.save",
            json!({
                "notebook_id": nb_id,
                "note_id": note_id,
                "title": if title.is_empty() { "Note".into() } else { title },
                "content": content,
            }),
            PendingRequest::SaveNote(nb_id),
        );
        self.editing_note_id = None;
        self.note_title_input = TextEdit::new("");
        self.note_body_input = TextEdit::new("");
    }

    pub fn delete_note(&mut self, note_id: String) {
        let Some(nb_id) = self.active_notebook_id().map(ToOwned::to_owned) else {
            return;
        };
        self.send(
            "notes.delete",
            json!({ "notebook_id": nb_id, "note_id": note_id }),
            PendingRequest::DeleteNote(nb_id),
        );
    }

    pub fn export_notes_to_path(&mut self, out_path: PathBuf) {
        let Some(nb_id) = self.active_notebook_id().map(ToOwned::to_owned) else {
            return;
        };
        self.send(
            "notes.export_markdown",
            json!({ "notebook_id": nb_id, "out_path": out_path.to_string_lossy() }),
            PendingRequest::ExportNotes,
        );
    }

    // --- Event Handling ---

    pub fn on_backend_event(&mut self, event: BackendEvent) {
        match event {
            BackendEvent::Frame(frame) => self.handle_frame(frame),
            BackendEvent::ProtocolError(err) => {
                self.error_banner = Some(format!("Protocol error: {err}"));
                self.chat_busy = None;
            }
            BackendEvent::Exited { code, stderr_tail } => {
                if let Ok(mut guard) = self.backend.lock() {
                    *guard = None;
                }
                self.pending.clear();
                self.chat_busy = None;
                self.index_job = IndexJobState::Idle;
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
                id,
                stage,
                detail,
                current,
                total,
                ..
            } => {
                if matches!(self.pending.get(&id), Some(PendingRequest::Reindex(_))) {
                    self.index_job = IndexJobState::Running {
                        req_id: id,
                        stage,
                        detail,
                        current,
                        total,
                    };
                } else if matches!(
                    self.pending.get(&id),
                    Some(PendingRequest::ChatAsk(_) | PendingRequest::StudyArtifact(_, _))
                ) {
                    self.chat_busy = Some(format!("{stage}: {detail}"));
                } else if matches!(self.pending.get(&id), Some(PendingRequest::SetupEmbedding)) {
                    self.setup_message = Some(format!("{stage}: {detail}"));
                }
            }
            IncomingFrame::Error { id, error, .. } => {
                let kind = self.pending.remove(&id);
                let msg = format!("[{}] {}", error.code, error.message);
                match kind {
                    Some(PendingRequest::Reindex(_)) => {
                        self.index_job = IndexJobState::Idle;
                        self.error_banner = Some(msg);
                    }
                    Some(PendingRequest::ChatAsk(_) | PendingRequest::StudyArtifact(_, _)) => {
                        self.chat_busy = None;
                        self.error_banner = Some(msg);
                    }
                    Some(PendingRequest::ViewCitation) => {
                        self.viewer = ViewerState::Error(msg);
                    }
                    Some(PendingRequest::SetupEmbedding | PendingRequest::ImportModelFolder) => {
                        self.setup_message = Some(msg.clone());
                        self.error_banner = Some(msg);
                    }
                    Some(PendingRequest::TestWriter) => {
                        self.writer_test_message = Some(msg);
                    }
                    _ => {
                        self.error_banner = Some(msg);
                    }
                }
            }
            IncomingFrame::Result { id, result, .. } => {
                let Some(kind) = self.pending.remove(&id) else {
                    return;
                };
                self.handle_result(kind, result);
            }
        }
    }

    fn handle_result(&mut self, kind: PendingRequest, result: Value) {
        match kind {
            PendingRequest::Bootstrap => {
                if let Ok(boot) = serde_json::from_value::<BootstrapResult>(result) {
                    let bundled = self
                        .backend
                        .lock()
                        .ok()
                        .and_then(|g| g.as_ref().map(BackendProcess::is_bundled))
                        .unwrap_or(false);
                    self.status = BackendStatus::Ready {
                        python_version: boot.python_version,
                        bundled,
                    };
                    self.settings = boot.settings;
                    self.embed_model_input = TextEdit::new(&self.settings.embed_model);
                    self.llm_url_input = TextEdit::new(&self.settings.llm_url);
                    self.llm_model_input = TextEdit::new(&self.settings.llm_model);
                    self.model_status = boot.model_status;
                    self.notebooks = boot.notebooks;
                    if !self.settings.onboarding_complete {
                        self.screen = AppScreen::Onboarding;
                        self.discover_writers();
                    } else {
                        self.screen = AppScreen::Home;
                    }
                }
            }
            PendingRequest::SettingsUpdate => {
                if let Ok(updated) = serde_json::from_value::<DesktopSettings>(result) {
                    self.settings = updated;
                    self.embed_model_input = TextEdit::new(&self.settings.embed_model);
                    self.llm_url_input = TextEdit::new(&self.settings.llm_url);
                    self.llm_model_input = TextEdit::new(&self.settings.llm_model);
                }
            }
            PendingRequest::ModelStatus => {
                if let Ok(ms) = serde_json::from_value::<ModelStatus>(result) {
                    self.model_status = ms;
                }
            }
            PendingRequest::SetupEmbedding => {
                self.setup_message = Some("Embedding model ready.".into());
                self.send("models.status", json!({}), PendingRequest::ModelStatus);
            }
            PendingRequest::ImportModelFolder => {
                self.setup_message = Some("Offline model folder imported.".into());
                self.send("models.status", json!({}), PendingRequest::ModelStatus);
            }
            PendingRequest::DiscoverWriters => {
                if let Some(arr) = result.get("writers")
                    && let Ok(writers) =
                        serde_json::from_value::<Vec<DiscoveredWriter>>(arr.clone())
                {
                    let count = writers.len();
                    self.discovered_writers = writers;
                    self.writer_test_message = Some(format!("Detected {count} local server(s)."));
                }
            }
            PendingRequest::TestWriter => {
                let ok = result.get("ok").and_then(Value::as_bool).unwrap_or(false);
                let msg = result
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("Done")
                    .to_string();
                self.writer_test_message = Some(if ok {
                    format!("OK: {msg}")
                } else {
                    format!("Failed: {msg}")
                });
                if let Some(sel) = result.get("selected_model").and_then(Value::as_str)
                    && !sel.is_empty()
                    && self.llm_model_input.text.trim().is_empty()
                {
                    self.llm_model_input = TextEdit::new(sel);
                }
            }
            PendingRequest::ListNotebooks => {
                if let Some(arr) = result.get("notebooks")
                    && let Ok(list) = serde_json::from_value::<Vec<NotebookListItem>>(arr.clone())
                {
                    self.notebooks = list;
                }
            }
            PendingRequest::CreateNotebook => {
                let nb_id = result
                    .get("notebook_id")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                let name = result
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("Notebook")
                    .to_string();
                self.send("notebooks.list", json!({}), PendingRequest::ListNotebooks);
                if let Some(id) = nb_id {
                    self.open_notebook(id, name);
                }
            }
            PendingRequest::RenameNotebook | PendingRequest::DeleteNotebook => {
                self.send("notebooks.list", json!({}), PendingRequest::ListNotebooks);
            }
            PendingRequest::ImportCli => {
                self.info_banner = Some("CLI catalog imported (copy).".into());
                self.send("notebooks.list", json!({}), PendingRequest::ListNotebooks);
            }
            PendingRequest::ListSources(ref nb_id)
            | PendingRequest::AddSources(ref nb_id)
            | PendingRequest::RemoveSource(ref nb_id) => {
                if self.active_notebook_id() != Some(nb_id.as_str()) {
                    return;
                }
                if let Some(arr) = result.get("sources")
                    && let Ok(srcs) = serde_json::from_value::<Vec<NotebookSource>>(arr.clone())
                {
                    self.sources = srcs;
                }
                if let Some(cnt) = result.get("chunk_count").and_then(Value::as_u64) {
                    self.chunk_count = cnt as u32;
                }
                // Automatically index newly added sources in background.
                if matches!(kind, PendingRequest::AddSources(_))
                    && result
                        .get("added")
                        .and_then(Value::as_array)
                        .is_some_and(|a| !a.is_empty())
                {
                    self.start_reindex();
                }
            }
            PendingRequest::SetSourceEnabled => {}
            PendingRequest::Reindex(nb_id) => {
                self.index_job = IndexJobState::Idle;
                if self.active_notebook_id() == Some(nb_id.as_str()) {
                    if let Some(arr) = result.get("sources")
                        && let Ok(srcs) = serde_json::from_value::<Vec<NotebookSource>>(arr.clone())
                    {
                        self.sources = srcs;
                    }
                    if let Some(cnt) = result.get("chunk_count").and_then(Value::as_u64) {
                        self.chunk_count = cnt as u32;
                    }
                }
                if result.get("cancelled").and_then(Value::as_bool) == Some(true) {
                    self.info_banner =
                        Some("Indexing cancelled; previous valid index kept.".into());
                }
                self.send("notebooks.list", json!({}), PendingRequest::ListNotebooks);
            }
            PendingRequest::ListSessions(nb_id) => {
                if self.active_notebook_id() != Some(nb_id.as_str()) {
                    return;
                }
                if let Some(arr) = result.get("sessions").and_then(Value::as_array) {
                    self.sessions = arr
                        .iter()
                        .filter_map(|item| {
                            Some(SessionItem {
                                name: item.get("name")?.as_str()?.to_string(),
                                turns: item.get("turns").and_then(Value::as_u64).unwrap_or(0)
                                    as u32,
                            })
                        })
                        .collect();
                }
            }
            PendingRequest::NewSession(nb_id) => {
                if let Some(name) = result.get("session").and_then(Value::as_str) {
                    self.active_session = name.to_string();
                    self.turns.clear();
                    self.send(
                        "chat.sessions",
                        json!({ "notebook_id": nb_id }),
                        PendingRequest::ListSessions(nb_id),
                    );
                }
            }
            PendingRequest::ChatHistory(nb_id) => {
                if self.active_notebook_id() != Some(nb_id.as_str()) {
                    return;
                }
                if let Some(arr) = result.get("turns").and_then(Value::as_array) {
                    self.turns = arr
                        .iter()
                        .filter_map(|item| {
                            let citations = item
                                .get("citations")
                                .cloned()
                                .and_then(|v| serde_json::from_value::<Vec<ChatCitation>>(v).ok())
                                .unwrap_or_default();
                            Some(ChatTurn {
                                question: item.get("question")?.as_str()?.to_string(),
                                answer: item.get("answer")?.as_str()?.to_string(),
                                kind: item
                                    .get("kind")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string(),
                                notices: vec![],
                                citations,
                            })
                        })
                        .collect();
                }
            }
            PendingRequest::ChatAsk(nb_id) => {
                self.chat_busy = None;
                if let Ok(reply) = serde_json::from_value::<ChatReply>(result) {
                    let first = reply.citations.first().cloned();
                    let turn_idx = self.turns.len();
                    self.turns.push(ChatTurn {
                        question: reply.question,
                        answer: reply.answer,
                        kind: reply.kind,
                        notices: reply.notices,
                        citations: reply.citations,
                    });
                    if let Some(cit) = first {
                        self.open_citation(format!("{turn_idx}:{}", cit.slot), &cit);
                    }
                    self.send(
                        "chat.sessions",
                        json!({ "notebook_id": nb_id }),
                        PendingRequest::ListSessions(nb_id),
                    );
                }
            }
            PendingRequest::StudyArtifact(_nb_id, label) => {
                self.chat_busy = None;
                if let Ok(study) = serde_json::from_value::<StudyArtifactResult>(result) {
                    let title = match label.as_str() {
                        "summary" => "Resumen / Summary",
                        "faq" => "FAQ",
                        _ => "Study Guide",
                    };
                    self.turns.push(ChatTurn {
                        question: title.into(),
                        answer: study.content,
                        kind: study.reply_kind,
                        notices: study.notices,
                        citations: study.citations,
                    });
                }
            }
            PendingRequest::ViewCitation => {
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
                        page,
                        page_count,
                        zoom,
                        width,
                        height,
                        rgba_b64,
                        passage_text,
                        stale_notice,
                        ..
                    }) => match base64::engine::general_purpose::STANDARD.decode(&rgba_b64) {
                        Ok(rgba) => {
                            self.viewer = ViewerState::Pdf {
                                source_id,
                                title,
                                page,
                                page_count,
                                zoom,
                                width,
                                height,
                                pixels: Pixels::from_rgba(width, height, rgba),
                                passage_text,
                                stale_notice,
                            };
                        }
                        Err(e) => {
                            self.viewer = ViewerState::Error(format!("Invalid PDF pixels: {e}"));
                        }
                    },
                    Err(e) => {
                        self.viewer = ViewerState::Error(format!("Invalid viewer response: {e}"));
                    }
                }
            }
            PendingRequest::ListNotes(nb_id) => {
                if self.active_notebook_id() != Some(nb_id.as_str()) {
                    return;
                }
                if let Some(arr) = result.get("notes")
                    && let Ok(list) = serde_json::from_value::<Vec<NoteItem>>(arr.clone())
                {
                    self.notes = list;
                }
            }
            PendingRequest::SaveNote(nb_id) | PendingRequest::DeleteNote(nb_id) => {
                self.send(
                    "notes.list",
                    json!({ "notebook_id": nb_id }),
                    PendingRequest::ListNotes(nb_id),
                );
            }
            PendingRequest::ExportNotes => {
                if let Some(path) = result.get("written_path").and_then(Value::as_str) {
                    self.info_banner = Some(format!("Exported Markdown to {path}"));
                }
            }
        }
    }
}
