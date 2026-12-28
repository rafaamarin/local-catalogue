//! Resolve the bundled Python backend and user data directories relative to the installed app.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;

/// Launch configuration for the Python backend worker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendLaunchConfig {
    pub python_exe: PathBuf,
    pub site_packages: Option<PathBuf>,
    pub app_dir: PathBuf,
    pub example_dir: PathBuf,
    pub bundled: bool,
}

#[derive(Debug, Deserialize)]
struct BackendManifest {
    python_rel: String,
    site_packages_rel: String,
    app_rel: String,
    example_dir_rel: String,
}

/// Returns candidate directories where the packaged `backend/` resource may live
/// relative to `exe_path`:
/// - macOS `.app`: `Contents/MacOS/<bin>` -> `../Resources/backend`
/// - Linux `.deb` / `.AppImage`: `usr/bin/<bin>` -> `../share/local-catalogue-desktop/backend`
/// - Windows `.zip` / `.msix`: `<dir>/<bin>.exe` -> `./backend`
pub fn bundled_backend_candidates(exe_path: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(explicit) = env::var("LOCAL_CATALOGUE_BACKEND_DIR") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            out.push(PathBuf::from(trimmed));
        }
    }
    if let Some(exe_dir) = exe_path.parent() {
        // Windows portable / MSIX: sibling `backend/`
        out.push(exe_dir.join("backend"));
        if let Some(parent) = exe_dir.parent() {
            // macOS `.app`: `Contents/Resources/backend`
            out.push(parent.join("Resources").join("backend"));
            // Linux FHS `.deb` / `.AppImage`: `usr/share/local-catalogue-desktop/backend`
            out.push(
                parent
                    .join("share")
                    .join("local-catalogue-desktop")
                    .join("backend"),
            );
        }
    }
    out
}

/// Attempts to load a staged/bundled backend layout from `backend_dir`.
pub fn load_bundled_backend(backend_dir: &Path) -> Option<BackendLaunchConfig> {
    let manifest_path = backend_dir.join("backend-manifest.json");
    let raw = fs::read_to_string(&manifest_path).ok()?;
    let manifest: BackendManifest = serde_json::from_str(&raw).ok()?;
    let python_exe = backend_dir.join(&manifest.python_rel);
    let site_packages = backend_dir.join(&manifest.site_packages_rel);
    let app_dir = backend_dir.join(&manifest.app_rel);
    let example_dir = backend_dir.join(&manifest.example_dir_rel);
    if !python_exe.is_file() || !app_dir.is_dir() {
        return None;
    }
    Some(BackendLaunchConfig {
        python_exe,
        site_packages: site_packages.is_dir().then_some(site_packages),
        app_dir,
        example_dir,
        bundled: true,
    })
}

/// Resolves the backend launch config: packaged bundle resource first, then local dev repo `.venv`.
pub fn resolve_backend_config() -> Result<BackendLaunchConfig, String> {
    let exe_path = env::current_exe().map_err(|e| format!("Failed to locate executable: {e}"))?;
    for candidate in bundled_backend_candidates(&exe_path) {
        if let Some(cfg) = load_bundled_backend(&candidate) {
            return Ok(cfg);
        }
    }

    // Development fallback: locate repository root containing `src/rag/desktop_backend.py`.
    if let Some(repo_root) = find_dev_repo_root(&exe_path) {
        let venv_python = if cfg!(windows) {
            repo_root.join(".venv").join("Scripts").join("python.exe")
        } else {
            repo_root.join(".venv").join("bin").join("python")
        };
        if venv_python.is_file() {
            return Ok(BackendLaunchConfig {
                python_exe: venv_python,
                site_packages: None,
                app_dir: repo_root.clone(),
                example_dir: repo_root.join("data-example"),
                bundled: false,
            });
        }
    }

    Err(
        "Bundled Python backend not found. Stage it with `scripts/stage_python_backend.py` \
         or run from a workspace with `.venv`."
            .to_string(),
    )
}

fn find_dev_repo_root(exe_path: &Path) -> Option<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(cwd) = env::current_dir() {
        roots.push(cwd);
    }
    if let Some(dir) = exe_path.parent() {
        roots.push(dir.to_path_buf());
    }
    for start in roots {
        let mut cur = Some(start.as_path());
        while let Some(dir) = cur {
            if dir
                .join("src")
                .join("rag")
                .join("desktop_backend.py")
                .is_file()
            {
                return Some(dir.to_path_buf());
            }
            cur = dir.parent();
        }
    }
    None
}

/// Builds the `PYTHONPATH` environment string for launching the backend.
pub fn build_pythonpath(cfg: &BackendLaunchConfig) -> String {
    let mut parts = vec![cfg.app_dir.as_os_str().to_os_string()];
    if let Some(site) = &cfg.site_packages {
        parts.push(site.as_os_str().to_os_string());
    }
    env::join_paths(parts)
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|_| cfg.app_dir.to_string_lossy().into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidates_cover_macos_linux_and_windows_layouts() {
        let mac_exe =
            Path::new("/Applications/Local Catalogue.app/Contents/MacOS/local-catalogue-desktop");
        let mac_cands = bundled_backend_candidates(mac_exe);
        assert!(mac_cands.contains(&PathBuf::from(
            "/Applications/Local Catalogue.app/Contents/Resources/backend"
        )));

        let linux_exe = Path::new("/usr/bin/local-catalogue-desktop");
        let linux_cands = bundled_backend_candidates(linux_exe);
        assert!(linux_cands.contains(&PathBuf::from("/usr/share/local-catalogue-desktop/backend")));

        let win_exe = Path::new("/opt/app/local-catalogue-desktop.exe");
        let win_cands = bundled_backend_candidates(win_exe);
        assert!(win_cands.contains(&PathBuf::from("/opt/app/backend")));
    }
}
