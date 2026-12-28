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
        width: u32,
        height: u32,
        rgba_b64: String,
        #[serde(default)]
        highlighted: bool,
        #[serde(default)]
        passage_text: String,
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
}
