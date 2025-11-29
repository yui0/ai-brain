// ©2025 Yuichiro Nakada
use eframe::egui;
use eframe::egui::{Align, Layout, RichText, Style, Visuals, Color32, FontDefinitions, FontFamily};
use whisper_rs::{WhisperContext, WhisperContextParameters, FullParams, SamplingStrategy};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::Duration;
use symphonia::core::{
    audio::SampleBuffer,
    codecs::{DecoderOptions, CODEC_TYPE_NULL},
    errors::Error as SymphoniaError,
    formats::FormatOptions,
    io::{MediaSourceStream, MediaSourceStreamOptions},
    meta::MetadataOptions,
    probe::Hint,
};
use std::path::{Path, PathBuf};
use rubato::{FftFixedIn, Resampler};
use tinyfiledialogs as tfd;

const WHISPER_SAMPLE_RATE: u32 = 16000;

// ──────────────────────────────────────────────────
// 日本語フォント設定
// ──────────────────────────────────────────────────
fn get_font_paths() -> Vec<String> {
    if cfg!(windows) {
        vec![
            "C:/Windows/Fonts/yugothib.ttf".to_owned(),
            "C:/Windows/Fonts/meiryo.ttc".to_owned(),
            "C:/Windows/Fonts/msgothic.ttc".to_owned(),
        ]
    } else if cfg!(target_os = "macos") {
        vec![
            "/System/Library/Fonts/Supplemental/HiraKakuProN-W3.otf".to_owned(),
            "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc".to_owned(),
            "/System/Library/Fonts/AppleGothic.ttf".to_owned(),
        ]
    } else if cfg!(unix) {
        let mut paths = Vec::new();
        if let Some(home) = dirs::home_dir() {
            paths.push(format!("{}/.fonts/NotoSansJP-Regular.otf", home.to_string_lossy()));
            paths.push(format!("{}/.local/share/fonts/NotoSansJP-Regular.otf", home.to_string_lossy()));
        }
        paths.extend(vec![
            "/usr/share/fonts/ja/TrueType/NotoSansCJKjp-Regular.otf".to_owned(),
            "/usr/share/fonts/truetype/noto/NotoSansCJKjp-Regular.otf".to_owned(),
            "/usr/share/fonts/opentype/noto/NotoSansCJKjp-Regular.otf".to_owned(),
            "/usr/share/fonts/truetype/takao-gothic/TakaoPGothic.ttf".to_owned(),
        ]);
        paths
    } else {
        Vec::new()
    }
}

fn try_load_font_data() -> Option<egui::FontData> {
    for path in get_font_paths() {
        if let Ok(data) = std::fs::read(&path) {
            println!("成功: 日本語フォントをロード: {}", path);
            return Some(egui::FontData::from_owned(data));
        }
    }
    eprintln!("警告: 日本語フォントが見つかりません");
    None
}

// ──────────────────────────────────────────────────
// オーディオデコード
// ──────────────────────────────────────────────────
fn load_and_decode_audio(path: &Path) -> Result<Vec<f32>, String> {
    let file = std::fs::File::open(path).map_err(|e| format!("開けません: {}", e))?;
    let mss = MediaSourceStream::new(Box::new(file), MediaSourceStreamOptions::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())
        .map_err(|e| format!("フォーマット検出失敗: {:?}", e))?;

    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or("オーディオトラックが見つかりません")?
        .clone();

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| format!("デコーダー作成失敗: {}", e))?;

    let mut samples = Vec::new();
    let mut resampler: Option<FftFixedIn<f32>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(format!("パケット読み込みエラー: {:?}", e)),
        };

        if packet.track_id() != track.id { continue; }

        if let Ok(audio_buf) = decoder.decode(&packet) {
            let spec = *audio_buf.spec();
            let duration = audio_buf.capacity() as u64;
            let mut sample_buf = SampleBuffer::<f32>::new(duration, spec);
            sample_buf.copy_interleaved_ref(audio_buf);

            let channels = spec.channels.count();
            let mut channel_vecs: Vec<Vec<f32>> = (0..channels).map(|_| Vec::new()).collect();
            for frame in sample_buf.samples().chunks(channels) {
                for (ch, &s) in frame.iter().enumerate() {
                    channel_vecs[ch].push(s);
                }
            }

            if resampler.is_none() {
                if let Some(rate) = track.codec_params.sample_rate {
                    if rate != WHISPER_SAMPLE_RATE {
                        resampler = Some(FftFixedIn::<f32>::new(
                            rate as usize,
                            WHISPER_SAMPLE_RATE as usize,
                            1024, 2, channels,
                        ).map_err(|e| format!("リサンプラー作成失敗: {:?}", e))?);
                    }
                }
            }

            let processed = if let Some(r) = resampler.as_mut() {
                let input: Vec<&[f32]> = channel_vecs.iter().map(|v| v.as_slice()).collect();
                let mut output = vec![vec![0.0f32; input[0].len()]; channels];
                r.process_into_buffer(&input, &mut output, None)
                    .map_err(|e| format!("リサンプリング失敗: {:?}", e))?;
                output
            } else {
                channel_vecs
            };

            for i in 0..processed[0].len() {
                let sum: f32 = processed.iter().map(|ch| ch[i]).sum();
                samples.push(sum / processed.len() as f32);
            }
        }
    }
    Ok(samples)
}

// ──────────────────────────────────────────────────
// アプリ本体
// ──────────────────────────────────────────────────
struct WhisperApp {
    status: String,
    transcription: String,
    is_recording: bool,
    audio_buffer: Arc<Mutex<Vec<f32>>>,
    context: Arc<WhisperContext>,
    realtime_rx: Option<mpsc::Receiver<String>>,
    stream: Option<cpal::Stream>,
    file_path: Option<PathBuf>,
    input_config: Option<cpal::SupportedStreamConfig>,
    egui_ctx: egui::Context,
}

impl WhisperApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        // フォント・テーマ設定
        let mut fonts = FontDefinitions::default();
        if let Some(font_data) = try_load_font_data() {
            fonts.font_data.insert("japanese_font".to_owned(), font_data);
            fonts.families.entry(FontFamily::Proportional).or_default().insert(0, "japanese_font".to_owned());
        }
        cc.egui_ctx.set_fonts(fonts);

        let mut visuals = Visuals::dark();
        let pink = Color32::from_rgb(255, 105, 180);
        visuals.panel_fill = Color32::from_rgb(30, 30, 40);
        visuals.widgets.hovered.bg_fill = pink;
        visuals.widgets.active.bg_fill = pink.linear_multiply(0.8);
        visuals.selection.bg_fill = pink;
        visuals.hyperlink_color = pink;
        cc.egui_ctx.set_visuals(visuals);

        let mut style = Style::default();
        style.text_styles.insert(egui::TextStyle::Heading, egui::FontId::new(36.0, FontFamily::Proportional));
        style.text_styles.insert(egui::TextStyle::Body, egui::FontId::new(20.0, FontFamily::Proportional));
        style.text_styles.insert(egui::TextStyle::Button, egui::FontId::new(22.0, FontFamily::Proportional));
        cc.egui_ctx.set_style(style);

        let ctx = WhisperContext::new_with_params(
            "models/ggml-large-v3-turbo.bin",
            WhisperContextParameters::default(),
        ).expect("Whisperモデルが見つかりません！ models/ggml-large-v3-turbo.bin を配置してください");

        Self {
            status: "準備完了".to_owned(),
            transcription: String::new(),
            is_recording: false,
            audio_buffer: Arc::new(Mutex::new(Vec::new())),
            context: Arc::new(ctx),
            realtime_rx: None,
            stream: None,
            file_path: None,
            input_config: None,
            egui_ctx: cc.egui_ctx.clone(),
        }
    }

    fn start_realtime_transcribe(&mut self, samples: Vec<f32>, ctx: &egui::Context) {
        let whisper_ctx = self.context.clone();
        let (tx, rx) = mpsc::channel::<String>();
        self.realtime_rx = Some(rx);

        let ctx_clone = ctx.clone();
        thread::spawn(move || {
            let mut state = whisper_ctx.create_state().expect("state作成失敗");

            let duration_sec = samples.len() as f32 / WHISPER_SAMPLE_RATE as f32;
            if duration_sec <= 30.0 {
                // 30秒以内なら一括処理
                let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
                params.set_language(Some("ja"));
                params.set_print_progress(false);
                params.set_print_realtime(false);
                params.set_print_timestamps(false);

                state.full(params, &samples).expect("Whisper推論失敗");
                let mut text = String::new();
                let num = state.full_n_segments().unwrap_or(0);
                for i in 0..num {
                    if let Ok(seg) = state.full_get_segment_text(i) {
                        text.push_str(&seg);
                    }
                }
                let _ = tx.send(text.trim().to_owned());
                return;
            }

            // 長い音声 → 5秒チャンクでリアルタイム風
            let chunk_samples = (WHISPER_SAMPLE_RATE as usize) * 5;
            let mut processed = 0;

            while processed < samples.len() {
                let end = (processed + chunk_samples).min(samples.len());
                let start_overlap = if processed == 0 { 0 } else { processed.saturating_sub(WHISPER_SAMPLE_RATE as usize) };
                let input = samples[start_overlap..end].to_vec();

                // 毎回新しいparamsを作成（重要！）
                let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
                params.set_language(Some("ja"));
                params.set_print_progress(false);
                params.set_print_realtime(false);
                params.set_print_timestamps(false);

                state.full(params, &input).expect("Whisper推論失敗");

                let mut text = String::new();
                let num = state.full_n_segments().unwrap_or(0);
                for i in 0..num {
                    if let Ok(seg) = state.full_get_segment_text(i) {
                        text.push_str(&seg);
                    }
                }

                let _ = tx.send(text.trim().to_owned());
                processed = end;

                thread::sleep(Duration::from_millis(200));
                ctx_clone.request_repaint();
            }

            // 最終結果（重複なし）
            let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
            //params.set_language(Some("ja"));
            params.set_language(None);
            params.set_detect_language(true);
            //params.set_beam_size(5);
            //params.set_best_of(5);
            params.set_temperature(0.2);
            params.set_entropy_thold(2.4);
            state.full(params, &samples).expect("最終推論失敗");
            let mut final_text = String::new();
            let num = state.full_n_segments().unwrap_or(0);
            for i in 0..num {
                if let Ok(seg) = state.full_get_segment_text(i) {
                    final_text.push_str(&seg);
                }
            }
            let _ = tx.send(final_text.trim().to_owned());
        });

        self.status = "リアルタイム文字起こし中…".to_owned();
        ctx.request_repaint();
    }

    fn start_recording(&mut self) {
        let host = cpal::default_host();
        let device = host.default_input_device().expect("入力デバイスが見つかりません");
        let config = device.default_input_config().expect("デフォルト設定取得失敗");

        let buffer = self.audio_buffer.clone();
        let err_fn = |err| eprintln!("録音エラー: {}", err);

        let stream = device.build_input_stream(
            &config.clone().into(),
            move |data: &[f32], _: &cpal::InputCallbackInfo| {
                let mut buf = buffer.lock().unwrap();
                buf.extend_from_slice(data);
            },
            err_fn,
            None,
        ).expect("ストリーム作成失敗");

        stream.play().expect("録音開始失敗");
        self.stream = Some(stream);
        self.is_recording = true;
        self.status = "録音＋リアルタイム文字起こし中".to_owned();
        self.input_config = Some(config);

        let buffer = self.audio_buffer.clone();
        let whisper_ctx = self.context.clone();
        let egui_ctx = self.egui_ctx.clone();
        let (tx, rx) = mpsc::channel();
        self.realtime_rx = Some(rx);

        thread::spawn(move || {
            let mut last_processed = 0;
            loop {
                thread::sleep(Duration::from_secs(1));

                let current_len = {
                    let buf = buffer.lock().unwrap();
                    buf.len()
                };

                if current_len <= last_processed {
                    continue;
                }

                let new_samples = {
                    let buf = buffer.lock().unwrap();
                    let chunk = buf[last_processed..].to_vec();
                    last_processed = buf.len();
                    chunk
                };

                // リサンプリング (48kHz → 16kHz)
                let src_rate = 48000; // ほぼこれ
                let mut resampler = FftFixedIn::<f32>::new(
                    src_rate as usize,
                    WHISPER_SAMPLE_RATE as usize,
                    1024,
                    2,
                    1,
                ).unwrap();

                let mut output = vec![vec![0.0f32; new_samples.len()]; 1];
                resampler.process_into_buffer(&[&new_samples], &mut output, None).unwrap();
                let resampled = output.into_iter().next().unwrap();

                let mut state = whisper_ctx.create_state().unwrap();

                let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
                params.set_language(Some("ja"));
                params.set_no_context(true); // リアルタイムでは文脈引き継ぎなし

                state.full(params, &resampled).unwrap();

                let mut text = String::new();
                let num = state.full_n_segments().unwrap_or(0);
                for i in 0..num {
                    if let Ok(seg) = state.full_get_segment_text(i) {
                        text.push_str(&seg);
                    }
                }
                if !text.trim().is_empty() {
                    let _ = tx.send(text.trim().to_owned());
                    egui_ctx.request_repaint();
                }
            }
        });
    }

    fn stop_recording_and_finalize(&mut self) {
        self.stream.take();
        self.is_recording = false;
        self.status = "最終処理中…".to_owned();

        let samples = {
            let mut buf = self.audio_buffer.lock().unwrap();
            let mut vec = Vec::new();
            std::mem::swap(&mut vec, &mut *buf);
            vec
        };

        let egui_ctx = self.egui_ctx.clone();
        let final_samples = if let Some(conf) = &self.input_config {
            let src_rate = conf.sample_rate().0;
            if src_rate != WHISPER_SAMPLE_RATE {
                let mut resampler = FftFixedIn::<f32>::new(
                    src_rate as usize,
                    WHISPER_SAMPLE_RATE as usize,
                    1024,
                    2,
                    1,
                ).expect("最終リサンプラー失敗");
                let mut output = vec![vec![0.0f32; samples.len()]; 1];
                resampler.process_into_buffer(&[&samples], &mut output, None).unwrap();
                output.into_iter().next().unwrap()
            } else {
                samples
            }
        } else {
            samples
        };

        self.start_realtime_transcribe(final_samples, &egui_ctx);
    }
}

impl eframe::App for WhisperApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // リアルタイム更新
        if let Some(rx) = &self.realtime_rx {
            while let Ok(text) = rx.try_recv() {
                self.transcription.push_str(&text);
                self.transcription.push(' ');
                ctx.request_repaint();
            }
        }

        // メニューバー
        egui::TopBottomPanel::top("menubar").show(ctx, |ui| {
            egui::menu::bar(ui, |ui| {
                ui.menu_button("ファイル", |ui| {
                    if ui.button("開く...").clicked() {
                        if let Some(p) = tfd::open_file_dialog("音声ファイルを選択", "", Some((&[
                            "*.mp3", "*.wav", "*.flac", "*.m4a", "*.aac", "*.ogg", "*.webm", "*.mp4", "*.mkv",
                        ], "音声・動画ファイル"))) {
                            let path = PathBuf::from(p);
                            match load_and_decode_audio(&path) {
                                Ok(data) => {
                                    self.file_path = Some(path.clone());
                                    self.start_realtime_transcribe(data, ctx);
                                }
                                Err(e) => self.status = format!("エラー: {}", e),
                            }
                        }
                        ui.close_menu();
                    }
                });
            });
        });

        // ドラッグ＆ドロップ
        if !ctx.input(|i| i.raw.dropped_files.is_empty()) {
            if let Some(file) = ctx.input(|i| i.raw.dropped_files.first().cloned()) {
                if let Some(path) = file.path {
                    if self.realtime_rx.is_none() && !self.is_recording {
                        match load_and_decode_audio(&path) {
                            Ok(data) => {
                                self.file_path = Some(path);
                                self.start_realtime_transcribe(data, ctx);
                            }
                            Err(e) => self.status = format!("エラー: {}", e),
                        }
                    }
                }
            }
        }

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.vertical_centered(|ui| {
                ui.add_space(30.0);
                ui.heading(RichText::new("ai-brain").size(48.0).color(Color32::from_rgb(255, 105, 180)));
                ui.label(RichText::new("リアルタイム文字起こし").size(20.0).color(Color32::LIGHT_GRAY));
                ui.add_space(30.0);
            });

            ui.horizontal(|ui| {
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    let btn_size = egui::vec2(240.0, 60.0);

                    let rec_label = if self.is_recording { "停止して確定" } else { "Mic" };
                    if ui.add_sized(btn_size, egui::Button::new(RichText::new(rec_label).size(22.0))).clicked() {
                        if self.is_recording {
                            self.stop_recording_and_finalize();
                        } else {
                            self.start_recording();
                        }
                    }

                    ui.add_space(30.0);

                    if ui.add_sized(btn_size, egui::Button::new(RichText::new("File").size(20.0))).clicked() {
                        if let Some(p) = tfd::open_file_dialog("音声ファイルを選択してください", "", Some((&[
                            "*.mp3", "*.wav", "*.flac", "*.m4a", "*.m4a", "*.aac", "*.ogg", "*.webm", "*.mp4", "*.mkv",
                        ], "音声・動画"))) {
                            let path = PathBuf::from(p);
                            match load_and_decode_audio(&path) {
                                Ok(data) => {
                                    self.file_path = Some(path);
                                    self.start_realtime_transcribe(data, ctx);
                                }
                                Err(e) => self.status = format!("エラー: {}", e),
                            }
                        }
                    }

                    ui.add_space(20.0);
                    if ui.add_sized(egui::vec2(120.0, 60.0), egui::Button::new("Clear")).clicked() {
                        self.transcription.clear();
                        self.file_path = None;
                        self.realtime_rx = None;
                        self.status = "準備完了".to_owned();
                    }
                });
            });

            ui.add_space(20.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("ステータス:").strong());
                ui.add_space(8.0);
                ui.label(&self.status);
                if self.realtime_rx.is_some() || self.is_recording {
                    ui.spinner();
                    ui.label(RichText::new("(リアルタイム更新中)").color(Color32::YELLOW));
                }
            });

            if let Some(p) = &self.file_path {
                ui.label(RichText::new(format!("読み込み元: {}", p.file_name().unwrap().to_string_lossy())).italics());
            }

            ui.add_space(20.0);
            ui.separator();
            ui.add_space(10.0);

            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.add(
                        egui::TextEdit::multiline(&mut self.transcription)
                            .font(egui::TextStyle::Body)
                            .desired_rows(20)
                            .frame(false)
                            .margin(egui::vec2(16.0, 16.0))
                            .text_color(Color32::WHITE)
                            .desired_width(f32::INFINITY),
                    );
                });
        });
    }
}

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1000.0, 800.0])
            .with_resizable(true)
            .with_drag_and_drop(true),
        ..Default::default()
    };

    eframe::run_native(
        "ai-brain - リアルタイム文字起こし",
        options,
        Box::new(|cc| Ok(Box::new(WhisperApp::new(cc)))),
    )
}
