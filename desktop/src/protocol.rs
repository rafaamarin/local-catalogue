//! Versioned JSON-lines protocol types and validation shared across the Rust <-> Python boundary.

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const PROTOCOL_VERSION: u32 = 1;
pub const MAX_FRAME_BYTES: usize = 32 * 1024 * 1024; // 32 MiB (accommodates rendered PDF RGBA frames)

#[derive(Debug, Clone, Serialize)]
pub struct RequestFrame {
    pub v: u32,
    pub id: String,
    pub method: String,
    pub params: Value,
}

impl RequestFrame {
    pub fn new(id: impl Into<String>, method: impl Into<String>, params: Value) -> Self {
        Self {
            v: PROTOCOL_VERSION,
            id: id.into(),
            method: method.into(),
            params,
        }
    }

    pub fn to_json_line(&self) -> Result<String, String> {
        if self.id.trim().is_empty() {
            return Err("request id must not be empty".into());
        }
        if self.method.trim().is_empty() {
            return Err("request method must not be empty".into());
        }
        serde_json::to_string(self).map_err(|e| format!("failed to serialize request: {e}"))
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[allow(dead_code)]
pub enum IncomingFrame {
    Progress {
        v: u32,
        id: String,
        stage: String,
        detail: String,
        #[serde(default)]
        current: u32,
        #[serde(default)]
        total: u32,
    },
    Result {
        v: u32,
        id: String,
        result: Value,
    },
    Error {
        v: u32,
        id: String,
        error: RemoteError,
    },
}

#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct RemoteError {
    pub code: String,
    pub message: String,
}

pub fn parse_incoming_frame(line: &str) -> Result<IncomingFrame, String> {
    if line.len() > MAX_FRAME_BYTES {
        return Err("incoming frame exceeds maximum allowed size".into());
    }
    let frame: IncomingFrame =
        serde_json::from_str(line).map_err(|e| format!("malformed protocol frame: {e}"))?;
    let v = match &frame {
        IncomingFrame::Progress { v, .. }
        | IncomingFrame::Result { v, .. }
        | IncomingFrame::Error { v, .. } => *v,
    };
    if v != PROTOCOL_VERSION {
        return Err(format!(
            "unsupported protocol version {v}; expected {PROTOCOL_VERSION}"
        ));
    }
    Ok(frame)
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct PingResult {
    pub protocol_version: u32,
    pub python_version: String,
    pub platform: String,
    pub data_root: String,
    pub example_dir: String,
    pub embed_model: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[allow(dead_code)]
pub struct DesktopSettings {
    pub language: String,
    pub theme: String,
    pub embed_model: String,
    #[serde(default)]
    pub embed_local_dir: String,
    pub llm_url: String,
    #[serde(default)]
    pub llm_model: String,
    #[serde(default)]
    pub allow_lan_llm: bool,
    #[serde(default)]
    pub verify_citations: bool,
    #[serde(default)]
    pub send_images: bool,
    pub profile: String,
    #[serde(default)]
    pub onboarding_complete: bool,
    #[serde(default)]
    pub is_remote_lan: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct ModelStatus {
    pub embed_model: String,
    pub effective_embed_model: String,
    pub is_local_folder: bool,
    pub embed_ready: bool,
    #[serde(default)]
    pub embed_revision: String,
    pub embed_disk_mb: u32,
    #[serde(default)]
    pub embed_error: String,
    #[serde(default)]
    pub license_url: String,
    #[serde(default)]
    pub is_remote_lan: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct DiscoveredWriter {
    pub name: String,
    pub chat_url: String,
    pub models_url: String,
    pub models: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct NotebookListItem {
    pub notebook_id: String,
    pub name: String,
    pub created_at: String,
    pub updated_at: String,
    pub source_count: u32,
    pub ready_count: u32,
    pub enabled_count: u32,
    pub chunk_count: u32,
    #[serde(default)]
    pub model_name: String,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct NotebookSource {
    pub source_id: String,
    pub name: String,
    pub original_path: String,
    pub rel_path: String,
    pub modality: String,
    pub enabled: bool,
    pub status: String,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub chunks: u32,
    #[serde(default)]
    pub bytes: u64,
    #[serde(default)]
    pub sha256: String,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct BootstrapResult {
    pub protocol_version: u32,
    pub python_version: String,
    pub platform: String,
    pub data_root: String,
    pub example_dir: String,
    pub settings: DesktopSettings,
    pub notebooks: Vec<NotebookListItem>,
    pub model_status: ModelStatus,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(dead_code)]
pub struct ChatCitation {
    pub slot: u32,
    #[serde(default)]
    pub source_id: String,
    pub source_path: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub modality: String,
    pub locator: String,
    #[serde(default)]
    pub span: String,
    #[serde(default)]
    pub page: Option<u32>,
    #[serde(default)]
    pub similarity: f64,
    #[serde(default)]
    pub quote: String,
    #[serde(default)]
    pub passage: String,
    #[serde(default)]
    pub source_sha256: String,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct ChatReply {
    #[serde(default)]
    pub session: String,
    pub question: String,
    pub answer: String,
    pub kind: String,
    pub sufficient: bool,
    pub language: String,
    #[serde(default)]
    pub notices: Vec<String>,
    #[serde(default)]
    pub citations: Vec<ChatCitation>,
    #[serde(default)]
    pub used_writer: bool,
    #[serde(default)]
    pub is_remote_lan: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct StudyArtifactResult {
    pub kind: String,
    #[serde(default)]
    pub language: String,
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub reply_kind: String,
    #[serde(default)]
    pub notices: Vec<String>,
    #[serde(default)]
    pub citations: Vec<ChatCitation>,
    #[serde(default)]
    pub is_remote_lan: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct NoteItem {
    pub note_id: String,
    pub title: String,
    pub content: String,
    pub created_at: String,
    pub updated_at: String,
    #[serde(default)]
    pub citations: Vec<ChatCitation>,
}

// Phase 1 compatibility payloads
#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct SourceSummary {
    pub source_id: String,
    pub path: String,
    pub name: String,
    pub modality: String,
    pub chunks: u32,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct IndexExampleResult {
    pub chunk_count: u32,
    pub model_name: String,
    pub snapshot_id: String,
    pub sources: Vec<SourceSummary>,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct CitationItem {
    pub slot: u32,
    pub source_id: String,
    pub source_path: String,
    pub modality: String,
    pub locator: String,
    pub page: Option<u32>,
    pub similarity: f64,
    pub quote: String,
    pub chunk_text: String,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct AskResult {
    pub question: String,
    pub answer: String,
    pub sufficient: bool,
    pub language: String,
    pub decision: String,
    #[serde(default)]
    pub notice: String,
    pub citations: Vec<CitationItem>,
}

fn default_pdf_zoom() -> f32 {
    1.5
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[allow(dead_code)]
pub enum ViewSourceResult {
    Text {
        source_id: String,
        title: String,
        locator: String,
        content: String,
        #[serde(default)]
        passage_text: String,
        #[serde(default)]
        stale_notice: Option<String>,
    },
    Pdf {
        source_id: String,
        title: String,
        locator: String,
        page: u32,
        page_count: u32,
        #[serde(default = "default_pdf_zoom")]
        zoom: f32,
        width: u32,
        height: u32,
        rgba_b64: String,
        #[serde(default)]
        highlighted: bool,
        #[serde(default)]
        passage_text: String,
        #[serde(default)]
        page_text: String,
        #[serde(default)]
        stale_notice: Option<String>,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_protocol_version_and_frame_types() {
        let ok = parse_incoming_frame(
            r#"{"v":1,"id":"req-1","type":"progress","stage":"index","detail":"ok","current":1,"total":2}"#,
        )
        .expect("valid progress frame");
        assert!(matches!(
            ok,
            IncomingFrame::Progress {
                current: 1,
                total: 2,
                ..
            }
        ));

        let bad_ver = parse_incoming_frame(r#"{"v":99,"id":"req-1","type":"result","result":{}}"#);
        assert!(bad_ver.is_err());

        let bad_json = parse_incoming_frame("not json");
        assert!(bad_json.is_err());
    }

    #[test]
    fn deserializes_phase2_bootstrap_and_chat_reply() {
        let raw_reply = r#"{
            "session":"default",
            "question":"What is Mars reserve?",
            "answer":"Mars reserve is 42 percent [1].",
            "kind":"cited",
            "sufficient":true,
            "language":"en",
            "notices":["Low confidence"],
            "citations":[{
                "slot":1,
                "source_id":"src-1234567890ab",
                "source_path":"sources/src-1234567890ab/alpha.txt",
                "title":"alpha.txt",
                "modality":"text",
                "locator":"lines:1-2",
                "span":"lines 1-2",
                "page":null,
                "similarity":0.95,
                "quote":"Mars reserve is 42 percent",
                "passage":"Mars reserve is 42 percent",
                "source_sha256":"abc"
            }],
            "used_writer":true,
            "is_remote_lan":false
        }"#;
        let parsed: ChatReply = serde_json::from_str(raw_reply).expect("valid ChatReply");
        assert_eq!(parsed.kind, "cited");
        assert_eq!(parsed.citations.len(), 1);
        assert_eq!(parsed.citations[0].source_id, "src-1234567890ab");
    }
}
