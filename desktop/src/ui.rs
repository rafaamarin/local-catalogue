//! Native Rune + rune-kit UI for Local Catalogue Desktop.
//!
//! Original clean design inspired by three-column document notebooks (no Google branding),
//! with Spanish & English localization, Light & Dark themes, keyboard shortcuts, accessibility
//! semantics, drag-and-drop source ingestion, collapsible narrow-window panels, PDF page viewer,
//! notes editor, guided first-run model setup, and Settings modal.

use rune::{
    Color, Cx, El, FileDialogOptions, Key, KeyEvent, ScrollSpec, SurfaceFit, TextEdit, Tx, col, el,
    oklch, row, text, text_input,
};
use rune_kit::{
    Badge, BadgeVariant, Button, ButtonVariant, Callout, Checkbox, ControlSize, Kit, Switch,
};

use crate::i18n::{Strings, tr};
use crate::state::{
    AppScreen, BackendStatus, DesktopState, IndexJobState, ModalState, NarrowDrawer, RightTab,
    ViewerState,
};

const NARROW_WIDTH: f32 = 940.0;

fn app_kit(dark: bool) -> Kit {
    // Original calm palette with deep teal accent in OKLab (no Google brand colors or logos).
    let mut k = Kit::neutral(dark);
    k.c.bg_accent = if dark {
        oklch(0.62, 0.12, 200.0)
    } else {
        oklch(0.46, 0.11, 200.0)
    };
    k
}

fn brand_mark(k: &Kit) -> El {
    // Minimal geometric catalog glyph (two stacked index cards).
    row()
        .key("brand-mark")
        .size(22.0, 22.0)
        .radius(6.0)
        .fill(k.c.bg_accent)
        .center()
        .child(
            text("LC")
                .font(k.ty.small_medium)
                .color(Color::WHITE)
                .a11y_hidden(),
        )
}

fn text_field_box(k: &Kit, key: &'static str, label: &str, input: El) -> El {
    let c = &k.c;
    col()
        .key(key)
        .w_full()
        .gap(4.0)
        .child(text(label.to_owned()).font(k.ty.small).color(c.text_muted))
        .child(
            row()
                .w_full()
                .h(36.0)
                .px(10.0)
                .radius(k.radius.md)
                .fill(c.bg_base)
                .border(1.0, c.border_base)
                .items_center()
                .child(input.grow(1.0).w_full()),
        )
}

pub fn on_key(s: &mut DesktopState, ev: &KeyEvent, _: &mut Tx) -> bool {
    if ev.key == Key::Escape && s.modal != ModalState::None {
        s.modal = ModalState::None;
        return true;
    }
    if ev.is_command(',') {
        s.modal = if s.modal == ModalState::Settings {
            ModalState::None
        } else {
            ModalState::Settings
        };
        return true;
    }
    if ev.is_command('b') && matches!(s.screen, AppScreen::Notebook { .. }) {
        s.show_sources_pane = !s.show_sources_pane;
        return true;
    }
    if ev.is_command('i') && matches!(s.screen, AppScreen::Notebook { .. }) {
        s.show_right_pane = !s.show_right_pane;
        return true;
    }
    false
}

pub fn view(s: &DesktopState, cx: &mut Cx<DesktopState>) -> El {
    let dark = s.is_dark(cx.system_dark());
    let k = app_kit(dark);
    let c = &k.c;
    let t = tr(s.locale());
    let narrow = cx.window_width() < NARROW_WIDTH;
    let chrome = cx.chrome_insets();
    let leading_inset = chrome.leading.max(cx.titlebar_inset());
    let trailing_inset = chrome.trailing;
    let top_inset = chrome.top.max(cx.full_screen_top_inset());

    let mut page = col()
        .key("app-root")
        .w_full()
        .h_full()
        .fill(c.bg_base)
        .child(top_bar(
            s,
            &k,
            t,
            narrow,
            leading_inset,
            trailing_inset,
            top_inset,
        ));

    if s.settings.is_remote_lan {
        page = page.child(
            Callout::warning()
                .banner()
                .title(format!("{} {}", t.lan_warning_prefix, s.settings.llm_url))
                .build(&k)
                .key("lan-warning-banner"),
        );
    }

    if let Some(err) = &s.error_banner {
        page = page.child(
            Callout::danger()
                .banner()
                .title(err.clone())
                .closable()
                .on_close(|s: &mut DesktopState| s.error_banner = None)
                .build(&k)
                .key("error-banner"),
        );
    } else if let Some(info) = &s.info_banner {
        page = page.child(
            Callout::info()
                .banner()
                .title(info.clone())
                .closable()
                .on_close(|s: &mut DesktopState| s.info_banner = None)
                .build(&k)
                .key("info-banner"),
        );
    }

    let body = match &s.screen {
        AppScreen::Onboarding => onboarding_view(s, &k, t),
        AppScreen::Home => home_view(s, &k, t),
        AppScreen::Notebook { .. } => notebook_view(s, &k, t, narrow),
    };
    page = page.child(body);

    if s.modal != ModalState::None {
        page = page.child(modal_overlay(s, &k, t));
    }

    page
}

fn top_bar(
    s: &DesktopState,
    k: &Kit,
    t: &Strings,
    narrow: bool,
    leading_inset: f32,
    trailing_inset: f32,
    top_inset: f32,
) -> El {
    let c = &k.c;

    let status_badge = match &s.status {
        BackendStatus::Idle | BackendStatus::Starting => Badge::new(t.backend_starting)
            .variant(BadgeVariant::Neutral)
            .build(k),
        BackendStatus::Ready {
            python_version,
            bundled,
        } => {
            let tag = if *bundled { "local" } else { "dev" };
            Badge::new(format!("Py {python_version} · {tag}"))
                .variant(BadgeVariant::Success)
                .build(k)
        }
        BackendStatus::Crashed { .. } => Badge::new(t.backend_offline)
            .variant(BadgeVariant::Danger)
            .build(k),
    };

    let mut left = row().gap(10.0).items_center().child(brand_mark(k));

    if matches!(s.screen, AppScreen::Notebook { .. }) {
        left = left
            .child(
                Button::new(t.back_home)
                    .variant(ButtonVariant::Ghost)
                    .control_size(ControlSize::Small)
                    .on_press(|s: &mut DesktopState| {
                        s.screen = AppScreen::Home;
                    })
                    .build(k)
                    .key("btn-back-home"),
            )
            .child(
                text(s.active_notebook_name.clone())
                    .key("active-notebook-title")
                    .font(k.ty.body_medium)
                    .color(c.text_base),
            );
    } else {
        left = left.child(
            text(t.app_name)
                .key("app-title")
                .font(k.ty.body_medium)
                .color(c.text_base),
        );
    }
    if !narrow {
        left = left.child(status_badge.key("backend-status"));
    }

    let mut right = row().gap(6.0).items_center();

    if matches!(s.screen, AppScreen::Notebook { .. }) {
        let sources_active = if narrow {
            s.narrow_drawer == NarrowDrawer::Sources
        } else {
            s.show_sources_pane
        };
        let right_active = if narrow {
            s.narrow_drawer == NarrowDrawer::Right
        } else {
            s.show_right_pane
        };
        right = right
            .child(
                Button::new(t.toggle_sources)
                    .variant(if sources_active {
                        ButtonVariant::Neutral
                    } else {
                        ButtonVariant::Outline
                    })
                    .control_size(ControlSize::Small)
                    .on_press(move |s: &mut DesktopState| {
                        if narrow {
                            s.narrow_drawer = if s.narrow_drawer == NarrowDrawer::Sources {
                                NarrowDrawer::None
                            } else {
                                NarrowDrawer::Sources
                            };
                        } else {
                            s.show_sources_pane = !s.show_sources_pane;
                        }
                    })
                    .build(k)
                    .key("btn-toggle-sources"),
            )
            .child(
                Button::new(t.toggle_viewer)
                    .variant(if right_active {
                        ButtonVariant::Neutral
                    } else {
                        ButtonVariant::Outline
                    })
                    .control_size(ControlSize::Small)
                    .on_press(move |s: &mut DesktopState| {
                        if narrow {
                            s.narrow_drawer = if s.narrow_drawer == NarrowDrawer::Right {
                                NarrowDrawer::None
                            } else {
                                NarrowDrawer::Right
                            };
                        } else {
                            s.show_right_pane = !s.show_right_pane;
                        }
                    })
                    .build(k)
                    .key("btn-toggle-right"),
            );
    }

    if matches!(
        s.status,
        BackendStatus::Crashed { .. } | BackendStatus::Idle
    ) {
        right = right.child(
            Button::new(t.restart_backend)
                .variant(ButtonVariant::Danger)
                .control_size(ControlSize::Small)
                .on_press(|s: &mut DesktopState| s.start_backend())
                .build(k)
                .key("btn-restart-backend"),
        );
    }

    right = right
        .child(
            Button::new(if s.settings.language == "es" {
                "ES"
            } else {
                "EN"
            })
            .variant(ButtonVariant::Ghost)
            .control_size(ControlSize::Small)
            .on_press(|s: &mut DesktopState| s.toggle_language())
            .build(k)
            .key("btn-locale"),
        )
        .child(
            Button::new(t.setup_wizard)
                .variant(ButtonVariant::Ghost)
                .control_size(ControlSize::Small)
                .on_press(|s: &mut DesktopState| {
                    s.screen = AppScreen::Onboarding;
                    s.discover_writers();
                })
                .build(k)
                .key("btn-onboarding"),
        )
        .child(
            Button::new(t.settings)
                .variant(ButtonVariant::Outline)
                .control_size(ControlSize::Small)
                .on_press(|s: &mut DesktopState| {
                    s.modal = ModalState::Settings;
                })
                .build(k)
                .key("btn-settings"),
        );

    let pad_left = if leading_inset > 0.0 {
        leading_inset + 12.0
    } else {
        16.0
    };
    let pad_right = if trailing_inset > 0.0 {
        trailing_inset + 12.0
    } else {
        16.0
    };

    row()
        .key("top-bar")
        .w_full()
        .h(52.0 + top_inset)
        .pt(top_inset)
        .pl(pad_left)
        .pr(pad_right)
        .gap(12.0)
        .items_center()
        .justify_between()
        .fill(c.layer_01)
        .border_sides([0.0, 0.0, 1.0, 0.0], c.border_weak)
        .window_drag()
        .child(left)
        .child(right)
}

// ---------------------------------------------------------------------------
// Guided First-Run Setup (Onboarding)
// ---------------------------------------------------------------------------

fn onboarding_view(s: &DesktopState, k: &Kit, t: &Strings) -> El {
    let c = &k.c;

    let embed_badge = if s.model_status.embed_ready {
        Badge::new("Ready").variant(BadgeVariant::Success).build(k)
    } else {
        Badge::new(format!("~{} MB", s.model_status.embed_disk_mb))
            .variant(BadgeVariant::Warning)
            .build(k)
    };

    let mut step1 = col()
        .key("onboarding-step-1")
        .w_full()
        .padding(18.0)
        .gap(12.0)
        .radius(k.radius.lg)
        .fill(c.layer_01)
        .border(1.0, c.border_weak)
        .child(
            row()
                .justify_between()
                .items_center()
                .child(
                    text(t.onboarding_step1_title)
                        .font(k.ty.body_medium)
                        .color(c.text_base),
                )
                .child(embed_badge),
        )
        .child(
            text(t.onboarding_step1_desc)
                .font(k.ty.small)
                .color(c.text_muted)
                .wrap(),
        )
        .child(text_field_box(
            k,
            "onb-embed-model",
            "Embedding model ID",
            text_input(&s.embed_model_input, k.ty.body)
                .key("onb-embed-input")
                .label("Embedding model ID")
                .color(c.text_base)
                .on_edit(|s: &mut DesktopState| &mut s.embed_model_input),
        ))
        .child(text_field_box(
            k,
            "onb-hf-token",
            t.hf_token_label,
            text_input(&s.hf_token_input, k.ty.body)
                .key("onb-hf-token-input")
                .label(t.hf_token_label)
                .secure()
                .color(c.text_base)
                .on_edit(|s: &mut DesktopState| &mut s.hf_token_input),
        ))
        .child(
            row()
                .gap(8.0)
                .flex_wrap()
                .child(
                    Button::new(t.onboarding_download_embed)
                        .variant(ButtonVariant::Contrast)
                        .control_size(ControlSize::Regular)
                        .on_press(|s: &mut DesktopState| s.setup_embedding())
                        .build(k)
                        .key("btn-setup-embed"),
                )
                .child(
                    Button::new(t.onboarding_import_folder)
                        .variant(ButtonVariant::Outline)
                        .control_size(ControlSize::Regular)
                        .on_press(|_: &mut DesktopState, tx: &mut Tx| {
                            let opts = FileDialogOptions {
                                title: "Select local model folder".into(),
                                ..Default::default()
                            };
                            tx.open_folder(opts, |s: &mut DesktopState, res, _| {
                                if let Ok(Some(folder)) = res {
                                    s.import_model_folder(folder);
                                }
                            });
                        })
                        .build(k)
                        .key("btn-import-model-folder"),
                ),
        );

    if let Some(msg) = &s.setup_message {
        step1 = step1.child(
            text(msg.clone())
                .key("setup-status-msg")
                .role("status")
                .font(k.ty.small)
                .color(c.text_muted)
                .wrap(),
        );
    }

    let mut step2 = col()
        .key("onboarding-step-2")
        .w_full()
        .padding(18.0)
        .gap(12.0)
        .radius(k.radius.lg)
        .fill(c.layer_01)
        .border(1.0, c.border_weak)
        .child(
            text(t.onboarding_step2_title)
                .font(k.ty.body_medium)
                .color(c.text_base),
        )
        .child(
            text(t.onboarding_step2_desc)
                .font(k.ty.small)
                .color(c.text_muted)
                .wrap(),
        )
        .child(
            row()
                .gap(8.0)
                .child(
                    Button::new(t.onboarding_detect_local)
                        .variant(ButtonVariant::Outline)
                        .control_size(ControlSize::Small)
                        .on_press(|s: &mut DesktopState| s.discover_writers())
                        .build(k)
                        .key("btn-detect-writers"),
                )
                .child(
                    Button::new(t.onboarding_test_conn)
                        .variant(ButtonVariant::Outline)
                        .control_size(ControlSize::Small)
                        .on_press(|s: &mut DesktopState| s.test_writer())
                        .build(k)
                        .key("btn-test-writer"),
                ),
        );

    if !s.discovered_writers.is_empty() {
        let mut list = row().gap(8.0).flex_wrap();
        for (idx, writer) in s.discovered_writers.iter().enumerate() {
            let url = writer.chat_url.clone();
            let first_model = writer.models.first().cloned().unwrap_or_default();
            let label = if first_model.is_empty() {
                writer.name.clone()
            } else {
                format!("{} ({first_model})", writer.name)
            };
            list = list.child(
                Button::new(label)
                    .variant(ButtonVariant::Neutral)
                    .control_size(ControlSize::Small)
                    .on_press(move |s: &mut DesktopState| {
                        s.llm_url_input = TextEdit::new(&url);
                        if !first_model.is_empty() {
                            s.llm_model_input = TextEdit::new(&first_model);
                        }
                    })
                    .build(k)
                    .key(format!("detected-writer-{idx}")),
            );
        }
        step2 = step2.child(list);
    }

    step2 = step2
        .child(text_field_box(
            k,
            "onb-llm-url",
            t.llm_url_label,
            text_input(&s.llm_url_input, k.ty.body)
                .key("onb-llm-url-input")
                .label(t.llm_url_label)
                .color(c.text_base)
                .on_edit(|s: &mut DesktopState| &mut s.llm_url_input),
        ))
        .child(text_field_box(
            k,
            "onb-llm-model",
            t.llm_model_label,
            text_input(&s.llm_model_input, k.ty.body)
                .key("onb-llm-model-input")
                .label(t.llm_model_label)
                .placeholder("gemma3:12b", c.text_muted)
                .color(c.text_base)
                .on_edit(|s: &mut DesktopState| &mut s.llm_model_input),
        ))
        .child(
            Switch::new(s.settings.allow_lan_llm)
                .label(t.allow_lan_label)
                .on_toggle(|s: &mut DesktopState| {
                    s.settings.allow_lan_llm = !s.settings.allow_lan_llm;
                })
                .build(k)
                .key("onb-allow-lan"),
        );

    if let Some(msg) = &s.writer_test_message {
        step2 = step2.child(
            text(msg.clone())
                .key("writer-test-msg")
                .role("status")
                .font(k.ty.small)
                .color(c.text_muted)
                .wrap(),
        );
    }

    col()
        .key("screen-onboarding")
        .grow(1.0)
        .w_full()
        .min_h(0.0)
        .padding(24.0)
        .items_center()
        .scroll(ScrollSpec::default())
        .child(
            col()
                .w_full()
                .max_w(720.0)
                .gap(16.0)
                .child(
                    text(t.onboarding_title)
                        .font(k.ty.body_medium)
                        .color(c.text_base),
                )
                .child(step1)
                .child(step2)
                .child(
                    row().w_full().justify_end().child(
                        Button::new(t.onboarding_finish)
                            .variant(ButtonVariant::Contrast)
                            .control_size(ControlSize::Regular)
                            .on_press(|s: &mut DesktopState| s.finish_onboarding())
                            .build(k)
                            .key("btn-finish-onboarding"),
                    ),
                ),
        )
}

// ---------------------------------------------------------------------------
// Home Screen (Notebooks)
// ---------------------------------------------------------------------------

fn home_view(s: &DesktopState, k: &Kit, t: &Strings) -> El {
    let c = &k.c;

    let create_row = row()
        .key("home-create-bar")
        .w_full()
        .gap(8.0)
        .items_center()
        .child(
            row()
                .grow(1.0)
                .h(38.0)
                .px(12.0)
                .radius(k.radius.md)
                .fill(c.layer_01)
                .border(1.0, c.border_base)
                .items_center()
                .child(
                    text_input(&s.new_notebook_name, k.ty.body)
                        .key("new-notebook-input")
                        .grow(1.0)
                        .w_full()
                        .label(t.notebook_name_placeholder)
                        .placeholder(t.notebook_name_placeholder, c.text_muted)
                        .color(c.text_base)
                        .on_edit(|s: &mut DesktopState| &mut s.new_notebook_name)
                        .on_submit(|s: &mut DesktopState, _: &mut Tx| s.create_notebook()),
                ),
        )
        .child(
            Button::new(t.create_notebook)
                .variant(ButtonVariant::Contrast)
                .control_size(ControlSize::Regular)
                .on_press(|s: &mut DesktopState| s.create_notebook())
                .build(k)
                .key("btn-create-notebook"),
        )
        .child(
            Button::new(t.import_cli)
                .variant(ButtonVariant::Outline)
                .control_size(ControlSize::Regular)
                .on_press(|_: &mut DesktopState, tx: &mut Tx| {
                    let opts = FileDialogOptions {
                        title: "Select existing CLI catalog folder".into(),
                        ..Default::default()
                    };
                    tx.open_folder(opts, |s: &mut DesktopState, res, _| {
                        if let Ok(Some(folder)) = res {
                            s.import_cli_catalog(folder);
                        }
                    });
                })
                .build(k)
                .key("btn-import-cli"),
        );

    let mut list = col().key("notebooks-list").w_full().gap(10.0);
    if s.notebooks.is_empty() {
        list = list.child(
            col()
                .key("notebooks-empty")
                .w_full()
                .padding(24.0)
                .radius(k.radius.lg)
                .fill(c.layer_01)
                .border(1.0, c.border_weak)
                .child(
                    text(t.no_notebooks)
                        .font(k.ty.body)
                        .color(c.text_muted)
                        .wrap(),
                ),
        );
    } else {
        for nb in &s.notebooks {
            let open_id = nb.notebook_id.clone();
            let open_name = nb.name.clone();
            let ren_id = nb.notebook_id.clone();
            let ren_name = nb.name.clone();
            let del_id = nb.notebook_id.clone();
            let del_name = nb.name.clone();

            let card = row()
                .key(format!("nb-card-{}", nb.notebook_id))
                .w_full()
                .padding(16.0)
                .gap(12.0)
                .items_center()
                .justify_between()
                .radius(k.radius.lg)
                .fill(c.layer_01)
                .border(1.0, c.border_weak)
                .child(
                    col()
                        .grow(1.0)
                        .gap(4.0)
                        .child(
                            text(nb.name.clone())
                                .font(k.ty.body_medium)
                                .color(c.text_base),
                        )
                        .child(
                            text(format!(
                                "{} {} · {} chunks · {}",
                                nb.source_count,
                                t.sources.to_lowercase(),
                                nb.chunk_count,
                                nb.updated_at
                            ))
                            .font(k.ty.small)
                            .color(c.text_muted),
                        ),
                )
                .child(
                    row()
                        .gap(6.0)
                        .child(
                            Button::new(t.open)
                                .variant(ButtonVariant::Contrast)
                                .control_size(ControlSize::Small)
                                .on_press(move |s: &mut DesktopState| {
                                    s.open_notebook(open_id.clone(), open_name.clone());
                                })
                                .build(k)
                                .key(format!("btn-open-{}", nb.notebook_id)),
                        )
                        .child(
                            Button::new(t.rename)
                                .variant(ButtonVariant::Outline)
                                .control_size(ControlSize::Small)
                                .on_press(move |s: &mut DesktopState| {
                                    s.rename_input = TextEdit::new(&ren_name);
                                    s.modal = ModalState::RenameNotebook {
                                        notebook_id: ren_id.clone(),
                                    };
                                })
                                .build(k)
                                .key(format!("btn-rename-{}", nb.notebook_id)),
                        )
                        .child(
                            Button::new(t.delete)
                                .variant(ButtonVariant::Ghost)
                                .control_size(ControlSize::Small)
                                .on_press(move |s: &mut DesktopState| {
                                    s.modal = ModalState::ConfirmDeleteNotebook {
                                        notebook_id: del_id.clone(),
                                        name: del_name.clone(),
                                    };
                                })
                                .build(k)
                                .key(format!("btn-delete-{}", nb.notebook_id)),
                        ),
                );
            list = list.child(card);
        }
    }

    col()
        .key("screen-home")
        .grow(1.0)
        .w_full()
        .min_h(0.0)
        .padding(28.0)
        .items_center()
        .scroll(ScrollSpec::default())
        .child(
            col()
                .w_full()
                .max_w(880.0)
                .gap(18.0)
                .child(
                    col()
                        .gap(4.0)
                        .child(text(t.app_name).font(k.ty.body_medium).color(c.text_base))
                        .child(
                            text(t.subtitle_home)
                                .font(k.ty.small)
                                .color(c.text_muted)
                                .wrap(),
                        ),
                )
                .child(create_row)
                .child(list),
        )
}

// ---------------------------------------------------------------------------
// Notebook 3-Column Workspace (Sources | Chat | Viewer & Notes)
// ---------------------------------------------------------------------------

fn notebook_view(s: &DesktopState, k: &Kit, t: &Strings, narrow: bool) -> El {
    let show_left = if narrow {
        s.narrow_drawer == NarrowDrawer::Sources
    } else {
        s.show_sources_pane
    };
    let show_right = if narrow {
        s.narrow_drawer == NarrowDrawer::Right
    } else {
        s.show_right_pane
    };

    let mut workspace = row().key("screen-notebook").w_full().grow(1.0).min_h(0.0);

    if show_left {
        workspace = workspace.child(sources_pane(s, k, t));
    }
    workspace = workspace.child(chat_pane(s, k, t));
    if show_right {
        workspace = workspace.child(right_pane(s, k, t));
    }
    workspace
}

fn sources_pane(s: &DesktopState, k: &Kit, t: &Strings) -> El {
    let c = &k.c;
    let indexing = !matches!(s.index_job, IndexJobState::Idle);

    let mut actions = row()
        .w_full()
        .gap(6.0)
        .flex_wrap()
        .child(
            Button::new(t.add_files)
                .variant(ButtonVariant::Outline)
                .control_size(ControlSize::Small)
                .on_press(|_: &mut DesktopState, tx: &mut Tx| {
                    let opts = FileDialogOptions {
                        title: "Add source files".into(),
                        ..Default::default()
                    };
                    tx.open_files(opts, |s: &mut DesktopState, res, _| {
                        if let Ok(Some(files)) = res {
                            s.add_source_paths(files);
                        }
                    });
                })
                .build(k)
                .key("btn-add-files"),
        )
        .child(
            Button::new(t.add_folder)
                .variant(ButtonVariant::Outline)
                .control_size(ControlSize::Small)
                .on_press(|_: &mut DesktopState, tx: &mut Tx| {
                    let opts = FileDialogOptions {
                        title: "Add folder of documents".into(),
                        ..Default::default()
                    };
                    tx.open_folder(opts, |s: &mut DesktopState, res, _| {
                        if let Ok(Some(folder)) = res {
                            s.add_source_paths(vec![folder]);
                        }
                    });
                })
                .build(k)
                .key("btn-add-folder"),
        );

    if indexing {
        actions = actions.child(
            Button::new(t.cancel_index)
                .variant(ButtonVariant::Danger)
                .control_size(ControlSize::Small)
                .on_press(|s: &mut DesktopState| s.cancel_reindex())
                .build(k)
                .key("btn-cancel-index"),
        );
    } else {
        actions = actions.child(
            Button::new(t.reindex)
                .variant(ButtonVariant::Contrast)
                .control_size(ControlSize::Small)
                .on_press(|s: &mut DesktopState| s.start_reindex())
                .build(k)
                .key("btn-reindex"),
        );
    }

    let mut pane = col()
        .key("pane-sources")
        .w(272.0)
        .h_full()
        .min_h(0.0)
        .padding(14.0)
        .gap(10.0)
        .fill(if s.drop_hover { c.layer_02 } else { c.layer_01 })
        .border_sides([0.0, 1.0, 0.0, 0.0], c.border_weak)
        .on_drop_hover(|s: &mut DesktopState, over, _| s.drop_hover = over)
        .on_drop_files(|s: &mut DesktopState, files, _| {
            s.drop_hover = false;
            s.add_source_paths(files.to_vec());
        })
        .child(
            row()
                .justify_between()
                .items_center()
                .child(text(t.sources).font(k.ty.ui_medium).color(c.text_base))
                .child(
                    text(format!("{} chunks", s.chunk_count))
                        .key("chunk-count")
                        .font(k.ty.small)
                        .color(c.text_muted),
                ),
        )
        .child(actions)
        .child(
            row()
                .gap(6.0)
                .child(
                    Button::new(t.select_all)
                        .variant(ButtonVariant::Ghost)
                        .control_size(ControlSize::Small)
                        .on_press(|s: &mut DesktopState| s.set_all_sources_enabled(true))
                        .build(k)
                        .key("btn-select-all"),
                )
                .child(
                    Button::new(t.select_none)
                        .variant(ButtonVariant::Ghost)
                        .control_size(ControlSize::Small)
                        .on_press(|s: &mut DesktopState| s.set_all_sources_enabled(false))
                        .build(k)
                        .key("btn-select-none"),
                ),
        );

    if let IndexJobState::Running {
        stage,
        detail,
        current,
        total,
        ..
    } = &s.index_job
    {
        let label = if *total > 0 {
            format!("{stage}: {detail} ({current}/{total})")
        } else {
            format!("{stage}: {detail}")
        };
        pane = pane.child(
            Badge::new(label)
                .variant(BadgeVariant::Accent)
                .build(k)
                .key("index-progress"),
        );
    } else if matches!(s.index_job, IndexJobState::Cancelling { .. }) {
        pane = pane.child(
            Badge::new("Cancelling...")
                .variant(BadgeVariant::Warning)
                .build(k)
                .key("index-progress"),
        );
    }

    let mut list = col()
        .key("sources-list")
        .grow(1.0)
        .w_full()
        .min_h(0.0)
        .gap(8.0)
        .scroll(ScrollSpec::default());

    if s.sources.is_empty() {
        list = list.child(
            col()
                .key("sources-drop-empty")
                .w_full()
                .padding(14.0)
                .radius(k.radius.md)
                .fill(c.bg_base)
                .border(1.0, c.border_weak)
                .child(
                    text(t.drop_hint)
                        .font(k.ty.small)
                        .color(c.text_muted)
                        .wrap(),
                ),
        );
    } else {
        for src in &s.sources {
            let sid_toggle = src.source_id.clone();
            let next_enabled = !src.enabled;
            let src_view = src.clone();
            let sid_del = src.source_id.clone();
            let name_del = src.name.clone();

            let (status_label, status_variant) = match src.status.as_str() {
                "ready" => (t.status_ready, BadgeVariant::Success),
                "indexing" => (t.status_indexing, BadgeVariant::Accent),
                "error" => (t.status_error, BadgeVariant::Danger),
                _ => (t.status_pending, BadgeVariant::Neutral),
            };

            let mut item = col()
                .key(format!("source-row-{}", src.source_id))
                .w_full()
                .padding(10.0)
                .gap(6.0)
                .radius(k.radius.md)
                .fill(c.bg_base)
                .border(1.0, c.border_weak)
                .child(
                    row()
                        .w_full()
                        .items_center()
                        .justify_between()
                        .gap(6.0)
                        .child(
                            Checkbox::new(src.enabled)
                                .label(src.name.clone())
                                .on_toggle(move |s: &mut DesktopState| {
                                    s.toggle_source_enabled(sid_toggle.clone(), next_enabled);
                                })
                                .build(k)
                                .key(format!("source-check-{}", src.source_id)),
                        )
                        .child(
                            Button::new("×")
                                .variant(ButtonVariant::Ghost)
                                .control_size(ControlSize::Small)
                                .on_press(move |s: &mut DesktopState| {
                                    s.modal = ModalState::ConfirmRemoveSource {
                                        source_id: sid_del.clone(),
                                        name: name_del.clone(),
                                    };
                                })
                                .build(k)
                                .key(format!("source-remove-{}", src.source_id)),
                        ),
                )
                .child(
                    row()
                        .w_full()
                        .items_center()
                        .justify_between()
                        .child(Badge::new(status_label).variant(status_variant).build(k))
                        .child(
                            Button::new(format!("{} · {} ch", src.modality, src.chunks))
                                .variant(ButtonVariant::Ghost)
                                .control_size(ControlSize::Small)
                                .on_press(move |s: &mut DesktopState| {
                                    s.open_source_in_viewer(&src_view);
                                })
                                .build(k)
                                .key(format!("source-open-{}", src.source_id)),
                        ),
                );
            if let Some(err) = &src.error {
                item = item.child(
                    text(err.clone())
                        .font(k.ty.small)
                        .color(c.text_muted)
                        .wrap(),
                );
            }
            list = list.child(item);
        }
    }

    pane.child(list)
}

fn chat_pane(s: &DesktopState, k: &Kit, t: &Strings) -> El {
    let c = &k.c;

    // Session bar + search-only switch
    let mut sessions_row = row()
        .key("chat-session-bar")
        .w_full()
        .gap(6.0)
        .items_center()
        .flex_wrap()
        .child(
            Button::new(t.new_chat)
                .variant(ButtonVariant::Outline)
                .control_size(ControlSize::Small)
                .on_press(|s: &mut DesktopState| s.new_chat_session())
                .build(k)
                .key("btn-new-chat"),
        );

    for sess in s.sessions.iter().take(6) {
        let name = sess.name.clone();
        let active = s.active_session == sess.name;
        sessions_row = sessions_row.child(
            Button::new(format!("{} ({})", sess.name, sess.turns))
                .variant(if active {
                    ButtonVariant::Neutral
                } else {
                    ButtonVariant::Ghost
                })
                .control_size(ControlSize::Small)
                .on_press(move |s: &mut DesktopState| s.switch_session(name.clone()))
                .build(k)
                .key(format!("session-{}", sess.name)),
        );
    }

    // Study artifacts bar + search-only toggle
    let tools_bar = row()
        .key("study-tools-bar")
        .w_full()
        .items_center()
        .justify_between()
        .gap(8.0)
        .flex_wrap()
        .child(
            row()
                .gap(6.0)
                .flex_wrap()
                .child(
                    Button::new(t.study_summary)
                        .variant(ButtonVariant::Outline)
                        .control_size(ControlSize::Small)
                        .on_press(|s: &mut DesktopState| s.request_study_artifact("summary"))
                        .build(k)
                        .key("btn-study-summary"),
                )
                .child(
                    Button::new(t.study_faq)
                        .variant(ButtonVariant::Outline)
                        .control_size(ControlSize::Small)
                        .on_press(|s: &mut DesktopState| s.request_study_artifact("faq"))
                        .build(k)
                        .key("btn-study-faq"),
                )
                .child(
                    Button::new(t.study_guide)
                        .variant(ButtonVariant::Outline)
                        .control_size(ControlSize::Small)
                        .on_press(|s: &mut DesktopState| s.request_study_artifact("study_guide"))
                        .build(k)
                        .key("btn-study-guide"),
                ),
        )
        .child(
            Switch::new(s.search_only)
                .label(t.search_only)
                .on_toggle(|s: &mut DesktopState| s.search_only = !s.search_only)
                .build(k)
                .key("toggle-search-only"),
        );

    let mut transcript = col()
        .key("chat-transcript")
        .label(t.chat)
        .grow(1.0)
        .w_full()
        .min_h(0.0)
        .gap(12.0)
        .scroll(ScrollSpec::default());

    if s.turns.is_empty() {
        transcript = transcript.child(
            text(t.ask_placeholder)
                .key("chat-empty")
                .font(k.ty.body)
                .color(c.text_muted)
                .wrap(),
        );
    } else {
        for (turn_idx, turn) in s.turns.iter().enumerate() {
            let turn_for_note = turn.clone();
            let mut header = row()
                .w_full()
                .justify_between()
                .items_center()
                .gap(8.0)
                .child(
                    text(turn.question.clone())
                        .font(k.ty.ui_medium)
                        .color(c.text_muted)
                        .wrap(),
                );
            if turn.kind == "search_only" {
                header = header.child(
                    Badge::new(t.search_only)
                        .variant(BadgeVariant::Neutral)
                        .build(k)
                        .key(format!("turn-kind-{turn_idx}")),
                );
            }
            header = header.child(
                Button::new(t.save_as_note)
                    .variant(ButtonVariant::Ghost)
                    .control_size(ControlSize::Small)
                    .on_press(move |s: &mut DesktopState| {
                        s.save_turn_as_note(&turn_for_note);
                    })
                    .build(k)
                    .key(format!("btn-save-note-{turn_idx}")),
            );
            let mut card = col()
                .key(format!("turn-{turn_idx}"))
                .w_full()
                .padding(14.0)
                .gap(8.0)
                .radius(k.radius.lg)
                .fill(c.layer_01)
                .border(1.0, c.border_weak)
                .child(header);

            for (n_idx, notice) in turn.notices.iter().enumerate() {
                card = card.child(
                    Badge::new(notice.clone())
                        .variant(BadgeVariant::Warning)
                        .build(k)
                        .key(format!("turn-{turn_idx}-notice-{n_idx}")),
                );
            }

            card = card.child(
                text(turn.answer.clone())
                    .key(format!("turn-answer-{turn_idx}"))
                    .font(k.ty.body)
                    .color(c.text_base)
                    .selectable(true)
                    .wrap(),
            );

            if !turn.citations.is_empty() {
                let mut pills = row().w_full().gap(6.0).flex_wrap();
                for cit in &turn.citations {
                    let cit_clone = cit.clone();
                    let cite_key = format!("{turn_idx}:{}", cit.slot);
                    let active = s.selected_citation_key.as_deref() == Some(cite_key.as_str());
                    let label = format!("[{}] {} · {}", cit.slot, cit.title, cit.locator);
                    pills = pills.child(
                        Button::new(label)
                            .variant(if active {
                                ButtonVariant::Contrast
                            } else {
                                ButtonVariant::Outline
                            })
                            .control_size(ControlSize::Small)
                            .on_press(move |s: &mut DesktopState| {
                                s.open_citation(cite_key.clone(), &cit_clone);
                            })
                            .build(k)
                            .key(format!("cite-{turn_idx}-{}", cit.slot)),
                    );
                }
                card = card.child(pills);
            }
            transcript = transcript.child(card);
        }
    }

    if let Some(busy) = &s.chat_busy {
        transcript = transcript.child(
            text(busy.clone())
                .key("chat-busy")
                .role("status")
                .font(k.ty.small)
                .color(c.text_muted),
        );
    }

    let composer = row()
        .key("chat-composer")
        .w_full()
        .gap(8.0)
        .items_center()
        .child(
            row()
                .grow(1.0)
                .h(38.0)
                .px(12.0)
                .radius(k.radius.md)
                .fill(c.layer_01)
                .border(1.0, c.border_base)
                .items_center()
                .child(
                    text_input(&s.question_input, k.ty.body)
                        .key("chat-question-input")
                        .grow(1.0)
                        .w_full()
                        .label(t.ask_placeholder)
                        .placeholder(t.ask_placeholder, c.text_muted)
                        .color(c.text_base)
                        .on_edit(|s: &mut DesktopState| &mut s.question_input)
                        .on_submit(|s: &mut DesktopState, _: &mut Tx| s.submit_question()),
                ),
        )
        .child(
            Button::new(t.send)
                .variant(ButtonVariant::Contrast)
                .control_size(ControlSize::Regular)
                .on_press(|s: &mut DesktopState| s.submit_question())
                .build(k)
                .key("btn-send-chat"),
        );

    col()
        .key("pane-chat")
        .grow(1.0)
        .h_full()
        .min_h(0.0)
        .padding(16.0)
        .gap(10.0)
        .fill(c.bg_base)
        .child(sessions_row)
        .child(tools_bar)
        .child(transcript)
        .child(composer)
}

fn right_pane(s: &DesktopState, k: &Kit, t: &Strings) -> El {
    let c = &k.c;

    let tab_bar = row()
        .key("right-tabs")
        .w_full()
        .gap(6.0)
        .child(
            Button::new(t.viewer)
                .variant(if s.right_tab == RightTab::Viewer {
                    ButtonVariant::Contrast
                } else {
                    ButtonVariant::Ghost
                })
                .control_size(ControlSize::Small)
                .on_press(|s: &mut DesktopState| s.right_tab = RightTab::Viewer)
                .build(k)
                .key("tab-viewer"),
        )
        .child(
            Button::new(format!("{} ({})", t.notes, s.notes.len()))
                .variant(if s.right_tab == RightTab::Notes {
                    ButtonVariant::Contrast
                } else {
                    ButtonVariant::Ghost
                })
                .control_size(ControlSize::Small)
                .on_press(|s: &mut DesktopState| s.right_tab = RightTab::Notes)
                .build(k)
                .key("tab-notes"),
        );

    let content = match s.right_tab {
        RightTab::Viewer => viewer_body(s, k, t),
        RightTab::Notes => notes_body(s, k, t),
    };

    col()
        .key("pane-right")
        .w(380.0)
        .h_full()
        .min_h(0.0)
        .padding(14.0)
        .gap(10.0)
        .fill(c.layer_01)
        .border_sides([0.0, 0.0, 0.0, 1.0], c.border_weak)
        .child(tab_bar)
        .child(content)
}

fn viewer_body(s: &DesktopState, k: &Kit, t: &Strings) -> El {
    let c = &k.c;
    let mut wrap = col()
        .key("viewer-body")
        .grow(1.0)
        .w_full()
        .min_h(0.0)
        .gap(10.0);

    match &s.viewer {
        ViewerState::Empty => {
            wrap = wrap.child(
                text(t.viewer_empty)
                    .key("viewer-empty")
                    .font(k.ty.small)
                    .color(c.text_muted)
                    .wrap(),
            );
        }
        ViewerState::Loading => {
            wrap = wrap.child(
                text(t.viewer_loading)
                    .key("viewer-loading")
                    .font(k.ty.small)
                    .color(c.text_muted),
            );
        }
        ViewerState::Error(msg) => {
            wrap = wrap.child(
                Callout::danger()
                    .title(msg.clone())
                    .build(k)
                    .key("viewer-error"),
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
            wrap = wrap.child(
                text(format!("{title} · {locator}"))
                    .key("viewer-heading")
                    .font(k.ty.ui_medium)
                    .color(c.text_base),
            );
            if let Some(stale) = stale_notice {
                wrap = wrap.child(
                    Callout::warning()
                        .title(stale.clone())
                        .build(k)
                        .key("viewer-stale"),
                );
            }
            if !passage_text.is_empty() {
                wrap = wrap.child(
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
            wrap = wrap.child(
                col()
                    .key("viewer-text-scroll")
                    .grow(1.0)
                    .w_full()
                    .min_h(0.0)
                    .padding(10.0)
                    .radius(k.radius.md)
                    .fill(c.bg_base)
                    .scroll(ScrollSpec::default())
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
            width,
            height,
            pixels,
            passage_text,
            stale_notice,
        } => {
            let sid_prev = source_id.clone();
            let sid_next = source_id.clone();
            let sid_zout = source_id.clone();
            let sid_zin = source_id.clone();
            let cur = *page;
            let max_p = *page_count;
            let z = *zoom;

            wrap = wrap.child(
                row()
                    .w_full()
                    .justify_between()
                    .items_center()
                    .child(
                        text(format!("{title} · p. {cur}/{max_p}"))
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
                                    .on_press(move |s: &mut DesktopState| {
                                        if cur > 1 {
                                            s.request_pdf_page(sid_prev.clone(), cur - 1, z);
                                        }
                                    })
                                    .build(k)
                                    .key("pdf-prev"),
                            )
                            .child(
                                Button::new(">")
                                    .variant(ButtonVariant::Ghost)
                                    .control_size(ControlSize::Small)
                                    .on_press(move |s: &mut DesktopState| {
                                        if cur < max_p {
                                            s.request_pdf_page(sid_next.clone(), cur + 1, z);
                                        }
                                    })
                                    .build(k)
                                    .key("pdf-next"),
                            )
                            .child(
                                Button::new("-")
                                    .variant(ButtonVariant::Ghost)
                                    .control_size(ControlSize::Small)
                                    .on_press(move |s: &mut DesktopState| {
                                        s.request_pdf_page(
                                            sid_zout.clone(),
                                            cur,
                                            (z - 0.25).max(0.75),
                                        );
                                    })
                                    .build(k)
                                    .key("pdf-zoom-out"),
                            )
                            .child(
                                Button::new("+")
                                    .variant(ButtonVariant::Ghost)
                                    .control_size(ControlSize::Small)
                                    .on_press(move |s: &mut DesktopState| {
                                        s.request_pdf_page(
                                            sid_zin.clone(),
                                            cur,
                                            (z + 0.25).min(3.0),
                                        );
                                    })
                                    .build(k)
                                    .key("pdf-zoom-in"),
                            ),
                    ),
            );
            if let Some(stale) = stale_notice {
                wrap = wrap.child(
                    Callout::warning()
                        .title(stale.clone())
                        .build(k)
                        .key("viewer-stale"),
                );
            }
            let base_w = 340.0 * (*zoom / 1.5).clamp(0.5, 2.5);
            let aspect = if *width > 0 {
                *height as f32 / *width as f32
            } else {
                1.294
            };
            let display_h = (base_w * aspect).max(220.0);
            wrap = wrap.child(
                col()
                    .key("viewer-pdf-scroll")
                    .w_full()
                    .grow(1.0)
                    .min_h(220.0)
                    .radius(k.radius.md)
                    .fill(c.layer_02)
                    .border(1.0, c.border_weak)
                    .scroll(ScrollSpec::default())
                    .child(
                        el().key("viewer-pdf-image")
                            .w(base_w)
                            .h(display_h)
                            .fill(Color::WHITE)
                            .pixels_fit(pixels, SurfaceFit::Fit),
                    ),
            );
            if !passage_text.is_empty() {
                wrap = wrap.child(
                    col()
                        .key("viewer-passage")
                        .w_full()
                        .max_h(130.0)
                        .padding(8.0)
                        .radius(k.radius.md)
                        .fill(c.layer_02)
                        .scroll(ScrollSpec::default())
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
    wrap
}

fn notes_body(s: &DesktopState, k: &Kit, t: &Strings) -> El {
    let c = &k.c;

    let actions = row()
        .w_full()
        .justify_between()
        .child(
            Button::new(t.new_note)
                .variant(ButtonVariant::Outline)
                .control_size(ControlSize::Small)
                .on_press(|s: &mut DesktopState| {
                    s.editing_note_id = None;
                    s.note_title_input = TextEdit::new("");
                    s.note_body_input = TextEdit::new("");
                })
                .build(k)
                .key("btn-new-note"),
        )
        .child(
            Button::new(t.export_md)
                .variant(ButtonVariant::Outline)
                .control_size(ControlSize::Small)
                .on_press(|_: &mut DesktopState, tx: &mut Tx| {
                    let opts = FileDialogOptions {
                        title: "Export notes as Markdown".into(),
                        ..Default::default()
                    };
                    tx.save_file(opts, |s: &mut DesktopState, res, _| {
                        if let Ok(Some(path)) = res {
                            s.export_notes_to_path(path);
                        }
                    });
                })
                .build(k)
                .key("btn-export-notes"),
        );

    let editor = col()
        .key("note-editor")
        .w_full()
        .padding(10.0)
        .gap(8.0)
        .radius(k.radius.md)
        .fill(c.bg_base)
        .border(1.0, c.border_weak)
        .child(
            row()
                .w_full()
                .h(32.0)
                .px(8.0)
                .radius(k.radius.sm)
                .fill(c.layer_01)
                .items_center()
                .child(
                    text_input(&s.note_title_input, k.ty.ui)
                        .key("note-title-input")
                        .grow(1.0)
                        .w_full()
                        .label(t.note_title_placeholder)
                        .placeholder(t.note_title_placeholder, c.text_muted)
                        .color(c.text_base)
                        .on_edit(|s: &mut DesktopState| &mut s.note_title_input),
                ),
        )
        .child(
            el().w_full()
                .min_h(88.0)
                .padding(8.0)
                .radius(k.radius.sm)
                .fill(c.layer_01)
                .child(
                    text_input(&s.note_body_input, k.ty.small)
                        .key("note-body-input")
                        .w_full()
                        .min_h(72.0)
                        .label(t.note_body_placeholder)
                        .placeholder(t.note_body_placeholder, c.text_muted)
                        .return_inserts_newline(true)
                        .color(c.text_base)
                        .on_edit(|s: &mut DesktopState| &mut s.note_body_input),
                ),
        )
        .child(
            Button::new(t.save)
                .variant(ButtonVariant::Contrast)
                .control_size(ControlSize::Small)
                .on_press(|s: &mut DesktopState| s.save_editor_note())
                .build(k)
                .key("btn-save-note-editor"),
        );

    let mut list = col()
        .key("notes-list")
        .grow(1.0)
        .w_full()
        .min_h(0.0)
        .gap(8.0)
        .scroll(ScrollSpec::default());

    if s.notes.is_empty() {
        list = list.child(
            text(t.notes_empty)
                .key("notes-empty")
                .font(k.ty.small)
                .color(c.text_muted)
                .wrap(),
        );
    } else {
        for note in &s.notes {
            let edit_note = note.clone();
            let del_id = note.note_id.clone();
            let card = col()
                .key(format!("note-{}", note.note_id))
                .w_full()
                .padding(10.0)
                .gap(4.0)
                .radius(k.radius.md)
                .fill(c.bg_base)
                .border(1.0, c.border_weak)
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .items_center()
                        .child(
                            text(note.title.clone())
                                .font(k.ty.ui_medium)
                                .color(c.text_base),
                        )
                        .child(
                            row()
                                .gap(4.0)
                                .child(
                                    Button::new(t.open)
                                        .variant(ButtonVariant::Ghost)
                                        .control_size(ControlSize::Small)
                                        .on_press(move |s: &mut DesktopState| {
                                            s.editing_note_id = Some(edit_note.note_id.clone());
                                            s.note_title_input = TextEdit::new(&edit_note.title);
                                            s.note_body_input = TextEdit::new(&edit_note.content);
                                        })
                                        .build(k)
                                        .key(format!("note-edit-{}", note.note_id)),
                                )
                                .child(
                                    Button::new("×")
                                        .variant(ButtonVariant::Ghost)
                                        .control_size(ControlSize::Small)
                                        .on_press(move |s: &mut DesktopState| {
                                            s.delete_note(del_id.clone());
                                        })
                                        .build(k)
                                        .key(format!("note-del-{}", note.note_id)),
                                ),
                        ),
                )
                .child(
                    text(note.content.clone())
                        .font(k.ty.small)
                        .color(c.text_muted)
                        .selectable(true)
                        .wrap(),
                );
            list = list.child(card);
        }
    }

    col()
        .key("notes-body")
        .grow(1.0)
        .w_full()
        .min_h(0.0)
        .gap(10.0)
        .child(actions)
        .child(editor)
        .child(list)
}

// ---------------------------------------------------------------------------
// Modals (Settings, Rename, Delete Confirmations)
// ---------------------------------------------------------------------------

fn modal_overlay(s: &DesktopState, k: &Kit, t: &Strings) -> El {
    let c = &k.c;
    let dialog = match &s.modal {
        ModalState::None => el(),
        ModalState::Settings => settings_dialog(s, k, t),
        ModalState::RenameNotebook { .. } => col()
            .key("modal-rename")
            .w(420.0)
            .padding(20.0)
            .gap(12.0)
            .radius(k.radius.lg)
            .fill(c.layer_01)
            .border(1.0, c.border_base)
            .child(text(t.rename).font(k.ty.body_medium).color(c.text_base))
            .child(text_field_box(
                k,
                "rename-field",
                t.notebook_name_placeholder,
                text_input(&s.rename_input, k.ty.body)
                    .key("rename-notebook-input")
                    .label(t.notebook_name_placeholder)
                    .color(c.text_base)
                    .on_edit(|s: &mut DesktopState| &mut s.rename_input)
                    .on_submit(|s: &mut DesktopState, _: &mut Tx| s.confirm_rename_notebook()),
            ))
            .child(
                row()
                    .w_full()
                    .justify_end()
                    .gap(8.0)
                    .child(
                        Button::new(t.cancel)
                            .variant(ButtonVariant::Outline)
                            .on_press(|s: &mut DesktopState| s.modal = ModalState::None)
                            .build(k)
                            .key("btn-modal-cancel"),
                    )
                    .child(
                        Button::new(t.save)
                            .variant(ButtonVariant::Contrast)
                            .on_press(|s: &mut DesktopState| s.confirm_rename_notebook())
                            .build(k)
                            .key("btn-modal-confirm"),
                    ),
            ),
        ModalState::ConfirmDeleteNotebook { name, .. } => col()
            .key("modal-confirm-delete-nb")
            .w(440.0)
            .padding(20.0)
            .gap(12.0)
            .radius(k.radius.lg)
            .fill(c.layer_01)
            .border(1.0, c.border_base)
            .child(
                text(format!("{} ({name})", t.confirm_delete_notebook_title))
                    .font(k.ty.body_medium)
                    .color(c.text_base)
                    .wrap(),
            )
            .child(
                text(t.confirm_delete_notebook_body)
                    .font(k.ty.small)
                    .color(c.text_muted)
                    .wrap(),
            )
            .child(
                row()
                    .w_full()
                    .justify_end()
                    .gap(8.0)
                    .child(
                        Button::new(t.cancel)
                            .variant(ButtonVariant::Outline)
                            .on_press(|s: &mut DesktopState| s.modal = ModalState::None)
                            .build(k)
                            .key("btn-modal-cancel"),
                    )
                    .child(
                        Button::new(t.delete)
                            .variant(ButtonVariant::Danger)
                            .on_press(|s: &mut DesktopState| s.confirm_delete_notebook())
                            .build(k)
                            .key("btn-modal-confirm"),
                    ),
            ),
        ModalState::ConfirmRemoveSource { name, .. } => col()
            .key("modal-confirm-remove-src")
            .w(440.0)
            .padding(20.0)
            .gap(12.0)
            .radius(k.radius.lg)
            .fill(c.layer_01)
            .border(1.0, c.border_base)
            .child(
                text(format!("{} ({name})", t.confirm_remove_source_title))
                    .font(k.ty.body_medium)
                    .color(c.text_base)
                    .wrap(),
            )
            .child(
                text(t.confirm_remove_source_body)
                    .font(k.ty.small)
                    .color(c.text_muted)
                    .wrap(),
            )
            .child(
                row()
                    .w_full()
                    .justify_end()
                    .gap(8.0)
                    .child(
                        Button::new(t.cancel)
                            .variant(ButtonVariant::Outline)
                            .on_press(|s: &mut DesktopState| s.modal = ModalState::None)
                            .build(k)
                            .key("btn-modal-cancel"),
                    )
                    .child(
                        Button::new(t.confirm)
                            .variant(ButtonVariant::Danger)
                            .on_press(|s: &mut DesktopState| s.confirm_remove_source())
                            .build(k)
                            .key("btn-modal-confirm"),
                    ),
            ),
    };

    col()
        .key("modal-backdrop")
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .center()
        .fill(Color {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: 0.45,
        })
        .modal(true, |s: &mut DesktopState| s.modal = ModalState::None)
        .child(dialog)
}

fn settings_dialog(s: &DesktopState, k: &Kit, t: &Strings) -> El {
    let c = &k.c;
    col()
        .key("modal-settings")
        .w(560.0)
        .max_h(620.0)
        .padding(22.0)
        .gap(14.0)
        .radius(k.radius.lg)
        .fill(c.layer_01)
        .border(1.0, c.border_base)
        .scroll(ScrollSpec::default())
        .child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .child(text(t.settings).font(k.ty.body_medium).color(c.text_base))
                .child(
                    Button::new(t.close)
                        .variant(ButtonVariant::Ghost)
                        .control_size(ControlSize::Small)
                        .on_press(|s: &mut DesktopState| s.modal = ModalState::None)
                        .build(k)
                        .key("btn-settings-close"),
                ),
        )
        .child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .child(text(t.language_label).font(k.ty.small).color(c.text_muted))
                .child(
                    row()
                        .gap(6.0)
                        .child(
                            Button::new("Español")
                                .variant(if s.settings.language == "es" {
                                    ButtonVariant::Contrast
                                } else {
                                    ButtonVariant::Outline
                                })
                                .control_size(ControlSize::Small)
                                .on_press(|s: &mut DesktopState| s.settings.language = "es".into())
                                .build(k)
                                .key("set-lang-es"),
                        )
                        .child(
                            Button::new("English")
                                .variant(if s.settings.language == "en" {
                                    ButtonVariant::Contrast
                                } else {
                                    ButtonVariant::Outline
                                })
                                .control_size(ControlSize::Small)
                                .on_press(|s: &mut DesktopState| s.settings.language = "en".into())
                                .build(k)
                                .key("set-lang-en"),
                        ),
                ),
        )
        .child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .child(text(t.theme_label).font(k.ty.small).color(c.text_muted))
                .child(
                    row()
                        .gap(6.0)
                        .child(
                            Button::new(t.theme_light)
                                .variant(if s.settings.theme == "light" {
                                    ButtonVariant::Contrast
                                } else {
                                    ButtonVariant::Outline
                                })
                                .control_size(ControlSize::Small)
                                .on_press(|s: &mut DesktopState| s.set_theme("light"))
                                .build(k)
                                .key("set-theme-light"),
                        )
                        .child(
                            Button::new(t.theme_dark)
                                .variant(if s.settings.theme == "dark" {
                                    ButtonVariant::Contrast
                                } else {
                                    ButtonVariant::Outline
                                })
                                .control_size(ControlSize::Small)
                                .on_press(|s: &mut DesktopState| s.set_theme("dark"))
                                .build(k)
                                .key("set-theme-dark"),
                        )
                        .child(
                            Button::new(t.theme_system)
                                .variant(if s.settings.theme == "system" {
                                    ButtonVariant::Contrast
                                } else {
                                    ButtonVariant::Outline
                                })
                                .control_size(ControlSize::Small)
                                .on_press(|s: &mut DesktopState| s.set_theme("system"))
                                .build(k)
                                .key("set-theme-system"),
                        ),
                ),
        )
        .child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .child(text(t.profile_label).font(k.ty.small).color(c.text_muted))
                .child(
                    row()
                        .gap(6.0)
                        .child(
                            Button::new("Mac / 32k")
                                .variant(if s.settings.profile == "mac" {
                                    ButtonVariant::Contrast
                                } else {
                                    ButtonVariant::Outline
                                })
                                .control_size(ControlSize::Small)
                                .on_press(|s: &mut DesktopState| s.settings.profile = "mac".into())
                                .build(k)
                                .key("set-profile-mac"),
                        )
                        .child(
                            Button::new("CPU / 8k")
                                .variant(if s.settings.profile == "cpu" {
                                    ButtonVariant::Contrast
                                } else {
                                    ButtonVariant::Outline
                                })
                                .control_size(ControlSize::Small)
                                .on_press(|s: &mut DesktopState| s.settings.profile = "cpu".into())
                                .build(k)
                                .key("set-profile-cpu"),
                        ),
                ),
        )
        .child(text_field_box(
            k,
            "set-llm-url",
            t.llm_url_label,
            text_input(&s.llm_url_input, k.ty.body)
                .key("set-llm-url-input")
                .label(t.llm_url_label)
                .color(c.text_base)
                .on_edit(|s: &mut DesktopState| &mut s.llm_url_input),
        ))
        .child(text_field_box(
            k,
            "set-llm-model",
            t.llm_model_label,
            text_input(&s.llm_model_input, k.ty.body)
                .key("set-llm-model-input")
                .label(t.llm_model_label)
                .color(c.text_base)
                .on_edit(|s: &mut DesktopState| &mut s.llm_model_input),
        ))
        .child(text_field_box(
            k,
            "set-api-key",
            t.api_key_label,
            text_input(&s.api_key_input, k.ty.body)
                .key("set-api-key-input")
                .label(t.api_key_label)
                .secure()
                .color(c.text_base)
                .on_edit(|s: &mut DesktopState| &mut s.api_key_input),
        ))
        .child(
            Switch::new(s.settings.allow_lan_llm)
                .label(t.allow_lan_label)
                .on_toggle(|s: &mut DesktopState| {
                    s.settings.allow_lan_llm = !s.settings.allow_lan_llm;
                })
                .build(k)
                .key("set-allow-lan"),
        )
        .child(
            Switch::new(s.settings.verify_citations)
                .label(t.verify_citations_label)
                .on_toggle(|s: &mut DesktopState| {
                    s.settings.verify_citations = !s.settings.verify_citations;
                })
                .build(k)
                .key("set-verify-citations"),
        )
        .child(
            Switch::new(s.settings.send_images)
                .label(t.send_images_label)
                .on_toggle(|s: &mut DesktopState| {
                    s.settings.send_images = !s.settings.send_images;
                })
                .build(k)
                .key("set-send-images"),
        )
        .child(
            row()
                .w_full()
                .justify_end()
                .gap(8.0)
                .child(
                    Button::new(t.cancel)
                        .variant(ButtonVariant::Outline)
                        .on_press(|s: &mut DesktopState| s.modal = ModalState::None)
                        .build(k)
                        .key("btn-settings-cancel"),
                )
                .child(
                    Button::new(t.save)
                        .variant(ButtonVariant::Contrast)
                        .on_press(|s: &mut DesktopState| s.save_settings_from_modal())
                        .build(k)
                        .key("btn-settings-save"),
                ),
        )
}

#[cfg(test)]
mod tests {
    use super::*;
    use rune::{Env, Mods, Runtime};

    fn click(rt: &mut Runtime<DesktopState>, key: &str) {
        let (x, y) = rt
            .find(key)
            .unwrap_or_else(|| panic!("expected element key `{key}` in layout"));
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(1.0 / 60.0);
    }

    #[test]
    fn headless_notebook_three_columns_citations_notes_and_locale_switch() {
        let mut state = DesktopState::new();
        state.populate_demo_notebook();
        let env = Env {
            system_dark: false,
            scale: 2.0,
        };
        let mut rt = Runtime::new(state, view, (1240.0, 740.0), env);
        rt.frame(0.0);

        // Verify all 3 columns mount and accessibility tree exposes controls
        assert!(rt.find("pane-sources").is_some());
        assert!(rt.find("pane-chat").is_some());
        assert!(rt.find("pane-right").is_some());
        assert!(rt.find("cite-0-1").is_some());
        assert!(rt.find("viewer-heading").is_some());

        // Switch right pane to Notes tab via real pointer click
        click(&mut rt, "tab-notes");
        assert_eq!(rt.state.right_tab, RightTab::Notes);
        assert!(rt.find("note-editor").is_some());

        // Toggle language ES -> EN via real pointer click
        assert_eq!(rt.state.settings.language, "es");
        click(&mut rt, "btn-locale");
        assert_eq!(rt.state.settings.language, "en");

        // Toggle Search-only switch
        assert!(!rt.state.search_only);
        click(&mut rt, "toggle-search-only");
        assert!(rt.state.search_only);

        // Open Settings modal and verify verify_citations and send_images default OFF
        click(&mut rt, "btn-settings");
        assert_eq!(rt.state.modal, ModalState::Settings);
        assert!(!rt.state.settings.verify_citations);
        assert!(!rt.state.settings.send_images);
        assert!(rt.find("modal-settings").is_some());

        // Escape dismisses modal via keyboard
        rt.key(KeyEvent {
            key: Key::Escape,
            mods: Mods::default(),
        });
        rt.frame(2.0 / 60.0);
        assert_eq!(rt.state.modal, ModalState::None);
    }

    #[test]
    fn headless_home_delete_requires_confirmation_and_narrow_window_collapses_panels() {
        let mut state = DesktopState::new();
        state.populate_demo_home();
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(state, view, (1120.0, 680.0), env);
        rt.frame(0.0);

        click(&mut rt, "btn-delete-nb-000000000001");
        assert!(matches!(
            rt.state.modal,
            ModalState::ConfirmDeleteNotebook { .. }
        ));
        assert!(rt.find("modal-confirm-delete-nb").is_some());
        click(&mut rt, "btn-modal-cancel");
        assert_eq!(rt.state.modal, ModalState::None);

        // Narrow window automatically collapses side panels so Chat stays usable
        let mut narrow_state = DesktopState::new();
        narrow_state.populate_demo_notebook();
        let mut narrow_rt = Runtime::new(narrow_state, view, (760.0, 640.0), env);
        narrow_rt.frame(0.0);
        assert!(narrow_rt.find("pane-chat").is_some());
        assert!(narrow_rt.find("pane-sources").is_none());
        assert!(narrow_rt.find("pane-right").is_none());
        assert!(narrow_rt.find("btn-toggle-sources").is_some());
        assert!(narrow_rt.find("btn-toggle-right").is_some());

        // Clicking Sources opens Sources (not Right), clicking Viewer/Notes opens Right
        click(&mut narrow_rt, "btn-toggle-sources");
        assert!(narrow_rt.find("pane-sources").is_some());
        assert!(narrow_rt.find("pane-right").is_none());
        click(&mut narrow_rt, "btn-toggle-right");
        assert!(narrow_rt.find("pane-right").is_some());
        assert!(narrow_rt.find("pane-sources").is_none());
    }

    #[test]
    fn headless_onboarding_exposes_model_setup_and_lan_warning() {
        let mut state = DesktopState::new();
        state.populate_demo_onboarding();
        state.settings.is_remote_lan = true;
        state.settings.llm_url = "http://192.168.1.40:8080/v1/chat/completions".into();
        let env = Env {
            system_dark: false,
            scale: 2.0,
        };
        let mut rt = Runtime::new(state, view, (1120.0, 720.0), env);
        rt.frame(0.0);

        assert!(rt.find("lan-warning-banner").is_some());
        assert!(rt.find("btn-setup-embed").is_some());
        assert!(rt.find("btn-import-model-folder").is_some());
        assert!(rt.find("detected-writer-0").is_some());

        let tree = rt.accessibility_tree();
        assert!(
            tree.nodes
                .iter()
                .any(|(_, n)| n.author_id() == Some("btn-finish-onboarding")),
            "Finish onboarding button must appear in accessibility tree"
        );
    }

    #[test]
    fn headless_top_bar_clears_macos_traffic_lights_and_windows_captions() {
        let mut state = DesktopState::new();
        state.populate_demo_home();
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(state, view, (1200.0, 740.0), env);
        let mut insets = rune::ChromeInsets::default();
        insets.leading = 78.0;
        insets.trailing = 138.0;
        insets.height = 52.0;
        rt.set_chrome_insets(insets);
        rt.frame(0.0);

        let (brand_x, _) = rt.find("app-title").expect("app-title present");
        assert!(
            brand_x > 78.0,
            "app-title center ({brand_x}) must clear macOS traffic lights (78pt)"
        );
        let (settings_x, _) = rt.find("btn-settings").expect("btn-settings present");
        assert!(
            settings_x < 1200.0 - 138.0,
            "btn-settings center ({settings_x}) must clear Windows caption buttons (138pt)"
        );
    }
}
