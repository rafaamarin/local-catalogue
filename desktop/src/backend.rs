//! Single-child Python worker supervisor communicating via JSON lines on stdin/stdout.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;

use serde_json::Value;

use crate::paths::{BackendLaunchConfig, build_pythonpath};
use crate::protocol::{IncomingFrame, RequestFrame, parse_incoming_frame};

/// Events pushed from the background backend reader thread to the UI.
#[derive(Debug, Clone)]
pub enum BackendEvent {
    Frame(IncomingFrame),
    ProtocolError(String),
    Exited {
        code: Option<i32>,
        stderr_tail: String,
    },
}

/// Manages the lifecycle of a single Python worker child process.
/// Terminates only the process it spawned when dropped.
pub struct BackendProcess {
    child: Arc<Mutex<Option<Child>>>,
    writer: mpsc::Sender<String>,
    next_id: AtomicU64,
    bundled: bool,
}

impl BackendProcess {
    pub fn spawn(
        cfg: &BackendLaunchConfig,
        on_event: impl Fn(BackendEvent) + Send + Sync + 'static,
    ) -> Result<Self, String> {
        let mut cmd = Command::new(&cfg.python_exe);
        cmd.arg("-s")
            .arg("-u")
            .arg("-m")
            .arg("src.rag.desktop_backend")
            .current_dir(&cfg.app_dir)
            .env("PYTHONPATH", build_pythonpath(cfg))
            .env("PYTHONNOUSERSITE", "1")
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .env("PYTHONUTF8", "1")
            .env("LOCAL_CATALOGUE_EXAMPLE_DIR", &cfg.example_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let mut child = cmd.spawn().map_err(|e| {
            format!(
                "Failed to spawn Python backend ({}): {e}",
                cfg.python_exe.display()
            )
        })?;

        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| "Failed to attach backend stdin".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "Failed to attach backend stdout".to_string())?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| "Failed to attach backend stderr".to_string())?;

        let child_slot = Arc::new(Mutex::new(Some(child)));
        let stderr_tail = Arc::new(Mutex::new(Vec::<String>::new()));

        // Writer thread: serializes outgoing JSON lines onto stdin.
        let (tx, rx) = mpsc::channel::<String>();
        thread::Builder::new()
            .name("backend-stdin".into())
            .spawn(move || {
                while let Ok(line) = rx.recv() {
                    if writeln!(stdin, "{line}").is_err() || stdin.flush().is_err() {
                        break;
                    }
                }
            })
            .map_err(|e| format!("Failed to spawn backend stdin thread: {e}"))?;

        // Stderr thread: forwards backend diagnostics to stderr and keeps a short tail for crash reports.
        let tail_for_stderr = Arc::clone(&stderr_tail);
        thread::Builder::new()
            .name("backend-stderr".into())
            .spawn(move || {
                let reader = BufReader::new(stderr);
                for line in reader.lines().map_while(Result::ok) {
                    eprintln!("{line}");
                    if let Ok(mut buf) = tail_for_stderr.lock() {
                        if buf.len() >= 12 {
                            buf.remove(0);
                        }
                        buf.push(line);
                    }
                }
            })
            .map_err(|e| format!("Failed to spawn backend stderr thread: {e}"))?;

        // Stdout thread: strictly decodes protocol JSON lines and notifies UI callback.
        let child_for_wait = Arc::clone(&child_slot);
        let tail_for_exit = Arc::clone(&stderr_tail);
        let callback = Arc::new(on_event);
        thread::Builder::new()
            .name("backend-stdout".into())
            .spawn(move || {
                let reader = BufReader::new(stdout);
                for line in reader.lines() {
                    match line {
                        Ok(raw) => {
                            let trimmed = raw.trim();
                            if trimmed.is_empty() {
                                continue;
                            }
                            match parse_incoming_frame(trimmed) {
                                Ok(frame) => callback(BackendEvent::Frame(frame)),
                                Err(err) => callback(BackendEvent::ProtocolError(err)),
                            }
                        }
                        Err(_) => break,
                    }
                }
                let code = child_for_wait
                    .lock()
                    .ok()
                    .and_then(|mut guard| guard.as_mut().and_then(|c| c.wait().ok()))
                    .and_then(|status| status.code());
                let detail = tail_for_exit
                    .lock()
                    .map(|buf| buf.join("\n"))
                    .unwrap_or_default();
                callback(BackendEvent::Exited {
                    code,
                    stderr_tail: detail,
                });
            })
            .map_err(|e| format!("Failed to spawn backend stdout thread: {e}"))?;

        Ok(Self {
            child: child_slot,
            writer: tx,
            next_id: AtomicU64::new(1),
            bundled: cfg.bundled,
        })
    }

    pub fn is_bundled(&self) -> bool {
        self.bundled
    }

    pub fn send(&self, method: &str, params: Value) -> Result<String, String> {
        let id = format!("req-{}", self.next_id.fetch_add(1, Ordering::Relaxed));
        let frame = RequestFrame::new(&id, method, params);
        let line = frame.to_json_line()?;
        self.writer
            .send(line)
            .map_err(|_| "Backend stdin channel closed".to_string())?;
        Ok(id)
    }

    pub fn shutdown(&self) {
        let _ = self.send("shutdown", serde_json::json!({}));
        if let Ok(mut guard) = self.child.lock()
            && let Some(mut child) = guard.take()
        {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for BackendProcess {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn detects_unexpected_backend_crash_and_emits_exit_event() {
        // Spawn our own test executable with Python flags (`-s -u -m ...`):
        // Rust's test harness rejects them and exits immediately on macOS, Windows, and Linux.
        let cfg = BackendLaunchConfig {
            python_exe: std::env::current_exe().expect("current test exe"),
            site_packages: None,
            app_dir: std::env::temp_dir(),
            example_dir: std::env::temp_dir(),
            bundled: false,
        };
        let (tx, rx) = mpsc::channel::<BackendEvent>();
        let proc = BackendProcess::spawn(&cfg, move |ev| {
            let _ = tx.send(ev);
        })
        .expect("spawn child");

        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let mut saw_exit = false;
        while std::time::Instant::now() < deadline {
            if let Ok(BackendEvent::Exited { code, .. }) =
                rx.recv_timeout(Duration::from_millis(200))
            {
                assert_ne!(code, Some(0), "crashed child should report non-zero exit");
                saw_exit = true;
                break;
            }
        }
        drop(proc);
        assert!(saw_exit, "BackendProcess must notify UI when child crashes");
    }
}
