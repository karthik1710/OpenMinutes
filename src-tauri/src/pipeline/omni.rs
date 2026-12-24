//! Routed speech-to-text for code-switched meetings: Omnilingual ASR for the
//! Tamil blocks, whisper for the rest.
//!
//! ## Why route at all
//!
//! whisper-small is the one STT model every machine has, and it is poor on
//! Tamil: 33% CER on FLEURS Tamil, and it detected Tamil as Malayalam or
//! Sinhala on 3 of 20 clips. Meta's Omnilingual ASR CTC models, run by the
//! sherpa-onnx runtime that already ships, are far better on Tamil (1B: 10.6%
//! CER) and weak on English (lowercase, no punctuation). So each block goes
//! to whichever model is good at the language it holds (docs/benchmarks.md,
//! "STT candidates on Tamil and English: FLEURS").
//!
//! ## The three passes
//!
//! 1. **Router.** Omnilingual 300M transcribes every utterance (a VAD piece
//!    of up to ~10 s) once. Only the *script* of what it wrote is used: Tamil
//!    script → Tamil, Latin script → English, anything else → let whisper
//!    decide. On the FLEURS clips this routed all 35 correctly. Consecutive
//!    utterances with the same route are then grouped into blocks of at most
//!    30 s ([`group_routed_blocks`]), so a switch of language at a pause is
//!    also a block boundary.
//! 2. **Tamil.** Omnilingual 1B transcribes the Tamil blocks.
//! 3. **Whisper.** The existing whisper-server transcribes the rest: Latin
//!    blocks forced to `en`, so whisper's Tamil detection never matters, and
//!    the others on `auto`, exactly as code-switched mode always did.
//!
//! The passes run one after another, so only one model is ever in memory, and
//! the whole stage finishes before the LLM loads.
//!
//! ## Optional, and never at the cost of a meeting
//!
//! This path runs only when both Omnilingual models and `sherpa-onnx-offline.exe`
//! are installed ([`is_available`]); otherwise code-switched mode is the
//! whisper-only block path in [`crate::pipeline::codeswitch`], unchanged. Any
//! failure here is an `Err`, and `stt.rs` falls back to that whisper path
//! with a visible warning.

use crate::pipeline::codeswitch::{self, Block, BlockLimits, BlockOutcome, BlockRun};
use crate::pipeline::models::{SttSegment, SttWord};
use crate::pipeline::paths::ModelPaths;
use crate::pipeline::preprocess;
use crate::pipeline::proc::{self, StageMetrics};
use crate::pipeline::stt;
use crate::pipeline::vad::SpeechSegment;
use serde::Deserialize;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

// ------------------------------------------------------------- block layout

/// No routed block, padding included, is longer than this. The files
/// Omnilingual reads add [`EDGE_SILENCE_MS`] at each end on top; with the
/// 25 s target and 2 s padding cap that still stays under 30 s.
///
/// Omnilingual's memory grows faster than its input: measured with the 1B
/// model, 30 s of audio peaks at 1.9 GB, 60 s at 4.2 GB, and a single
/// 4-minute input ran away to 37 GB of commit. 30 s keeps the model in the
/// same budget as everything else on a 16 GB machine.
pub const MAX_ROUTED_BLOCK_MS: i64 = 30_000;

/// Speech is grouped up to this before padding. Short enough that a block
/// absorbing a stretch it cannot cut still fits [`MAX_ROUTED_BLOCK_MS`].
const ROUTED_TARGET_MS: i64 = 25_000;

/// The routed plan reserves room for padding out of the 30 s, so a large
/// `vad_speech_pad_ms` would shrink every block. Past this it is capped: two
/// seconds either side is already far more silence than a word onset needs.
const MAX_ROUTED_PAD_MS: i64 = 2_000;

/// How speech is cut for the router: roughly one utterance per piece.
///
/// Routing used to be decided per transcription block (up to 30 s), and a
/// block holding both languages lost whichever had fewer letters in it: on a
/// mix of alternating Tamil and English sentences, the English inside
/// Tamil-routed blocks was dropped or came back in Tamil script. Deciding per
/// utterance and only then grouping same-route utterances into blocks keeps a
/// language switch at a pause on the right side of a block boundary.
///
/// Consecutive speech is grouped up to 8 s, an unbroken stretch over 10 s is
/// cut evenly, and a piece under 2 s is folded into its neighbour: a blip
/// that short writes too few letters to say anything about its script.
/// Switching *inside* an utterance with no pause is still decided for the
/// utterance as a whole.
const PIECE_LIMITS: BlockLimits = BlockLimits {
    target_ms: 8_000,
    max_ms: 10_000,
    min_ms: 2_000,
};

/// A piece whose router text has fewer letters than this is not routed on
/// its own; it follows its neighbours (see [`settle_routes`]).
const MIN_ROUTING_LETTERS: usize = 6;

/// Cuts speech into routing pieces, unpadded, in timeline order.
pub fn plan_route_pieces(speech: &[SpeechSegment], total_ms: i64) -> Vec<Block> {
    codeswitch::plan_blocks_within(speech, total_ms, 0, PIECE_LIMITS)
}

/// The piece's own route, or `None` when its text is too short to judge.
fn piece_route(text: &str) -> Option<Route> {
    let letters = text.chars().filter(|&c| is_tamil_letter(c) || c.is_alphabetic()).count();
    (letters >= MIN_ROUTING_LETTERS).then(|| classify_script(text))
}

/// Gives every undecided piece the route of the piece before it (or, at the
/// start, of the first decided piece), so a short "ok" or a cough never
/// opens a block of its own and never sends whisper a 30 s window holding
/// one second of speech. Nothing decided at all is [`Route::Other`]: whisper
/// on `auto`, as code-switched mode did before routing.
fn settle_routes(routes: &[Option<Route>]) -> Vec<Route> {
    let first = routes.iter().flatten().next().copied().unwrap_or(Route::Other);
    let mut last = first;
    routes
        .iter()
        .map(|route| {
            if let Some(route) = route {
                last = *route;
            }
            last
        })
        .collect()
}

/// Groups consecutive same-route pieces into transcription blocks, then pads
/// them into the surrounding silence. A block spans from its first piece to
/// its last, silence in between included, so mapping back stays exact; it
/// never exceeds [`MAX_ROUTED_BLOCK_MS`] after padding.
pub fn group_routed_blocks(
    pieces: &[Block],
    routes: &[Route],
    total_ms: i64,
    pad_ms: i64,
) -> (Vec<Block>, Vec<Route>) {
    let pad_ms = pad_ms.clamp(0, MAX_ROUTED_PAD_MS);
    let limit_ms = ROUTED_TARGET_MS.min(MAX_ROUTED_BLOCK_MS - 2 * pad_ms);
    let mut blocks: Vec<Block> = Vec::new();
    let mut block_routes: Vec<Route> = Vec::new();
    for (piece, &route) in pieces.iter().zip(routes) {
        match (blocks.last_mut(), block_routes.last()) {
            (Some(block), Some(&current))
                if current == route && piece.end_ms - block.start_ms <= limit_ms =>
            {
                block.end_ms = piece.end_ms;
            }
            _ => {
                blocks.push(*piece);
                block_routes.push(route);
            }
        }
    }
    codeswitch::pad_into_silence(&mut blocks, pad_ms, total_ms);
    (blocks, block_routes)
}

// ---------------------------------------------------------------- routing

/// Where a block goes, decided by the script the router wrote it in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    /// Mostly Tamil script → Omnilingual 1B.
    Tamil,
    /// Mostly Latin script → whisper, forced to English.
    Latin,
    /// Another script, a mix with no majority, or nothing at all → whisper
    /// on `auto`, as code-switched mode did before routing existed.
    Other,
}

impl Route {
    /// What whisper-server's `language` field receives for a non-Tamil block.
    fn whisper_language(self) -> &'static str {
        match self {
            Route::Latin => "en",
            _ => "auto",
        }
    }
}

/// Classifies the router's text by script, counting letters only — digits,
/// punctuation and spaces say nothing about the language. Tamil wins a tie,
/// because a block that is half Tamil is exactly what whisper-small gets wrong.
pub fn classify_script(text: &str) -> Route {
    let (mut letters, mut tamil, mut latin) = (0usize, 0usize, 0usize);
    for c in text.chars() {
        if is_tamil_letter(c) {
            tamil += 1;
        } else if c.is_alphabetic() {
            if is_latin_letter(c) {
                latin += 1;
            }
        } else {
            continue;
        }
        letters += 1;
    }
    if letters == 0 {
        Route::Other
    } else if tamil * 2 >= letters {
        Route::Tamil
    } else if latin * 2 >= letters {
        Route::Latin
    } else {
        Route::Other
    }
}

/// The Tamil block (U+0B80–U+0BFF) minus its digits and number/calendar
/// signs (U+0BE6 onwards). Vowel signs and the virama (்) count: Omnilingual
/// emits them as tokens of their own and they are part of how a Tamil word is
/// spelled, while `char::is_alphabetic` says no to the virama.
fn is_tamil_letter(c: char) -> bool {
    ('\u{0B80}'..='\u{0BE5}').contains(&c)
}

/// Basic Latin, Latin-1, Latin Extended-A/B and Latin Extended Additional.
fn is_latin_letter(c: char) -> bool {
    c.is_ascii_alphabetic()
        || (c.is_alphabetic()
            && (('\u{00C0}'..='\u{024F}').contains(&c) || ('\u{1E00}'..='\u{1EFF}').contains(&c)))
}

// --------------------------------------------------------- output parsing

/// One line of `sherpa-onnx-offline.exe`'s stdout: the result for one input
/// file. Only the fields used here; the rest (`lang`, `emotion`, `words`, …)
/// are empty for a CTC model and ignored.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct OmniLine {
    #[serde(default)]
    pub text: String,
    /// Seconds from the start of the file, one per entry of `tokens`.
    #[serde(default)]
    pub timestamps: Vec<f64>,
    /// Characters, Tamil combining marks included, with `" "` tokens between
    /// words.
    #[serde(default)]
    pub tokens: Vec<String>,
}

/// Parses stdout into exactly one result per input file, in input order.
///
/// Diagnostics go to stderr and are never read here; on stdout only lines
/// starting with `{` are results. A count that does not match is an error,
/// never a guess: results are matched to blocks by position, so one missing
/// line would shift every later block's text onto the wrong audio.
pub(crate) fn parse_output(stdout: &str, expected: usize) -> Result<Vec<OmniLine>, String> {
    let lines: Vec<&str> = stdout
        .lines()
        .map(str::trim)
        .filter(|line| line.starts_with('{'))
        .collect();
    if lines.len() != expected {
        return Err(format!(
            "sherpa-onnx-offline returned {} result(s) for {expected} audio file(s)",
            lines.len()
        ));
    }
    lines
        .iter()
        .enumerate()
        .map(|(index, line)| {
            serde_json::from_str(line).map_err(|e| {
                format!("could not parse sherpa-onnx-offline's result for file {}: {e}", index + 1)
            })
        })
        .collect()
}

// ------------------------------------------------------------- segments

/// A word whose last character is this far from the next word's first is
/// given this much time to finish. CTC timestamps mark where each character
/// *starts*, so the last one needs a little room of its own.
const WORD_TAIL_MS: i64 = 200;

/// A pause longer than this between two words starts a new segment.
const SEGMENT_GAP_MS: i64 = 800;

/// Segment length cap, in characters, mirroring whisper's `--max-len 80
/// --split-on-word`: a segment breaks before the word that would take it past
/// 80, never inside a word. Counted in code points, not bytes, so a Tamil
/// segment holds about as many words as an English one.
const MAX_SEGMENT_CHARS: usize = 80;

/// One word as Omnilingual spelled it, with block-relative times in seconds.
#[derive(Debug)]
struct RawWord {
    text: String,
    first_s: f64,
    last_s: f64,
}

/// Turns one Omnilingual result into segments on the original recording's
/// timeline, every segment tagged `language`.
///
/// Words come from the tokens, split on `" "` tokens. A word starts at its
/// first character's timestamp and ends [`WORD_TAIL_MS`] after its last one,
/// but never after the next word starts — taking the next word's start
/// outright would bridge every pause and hide exactly the gaps the segmenter
/// breaks on and alignment places speaker turns in. Segment text is its words
/// joined by single spaces, so the words always spell the text out, which
/// `align` requires before it will split a segment on them.
pub(crate) fn build_segments(line: &OmniLine, block: &Block, language: &str) -> Vec<SttSegment> {
    let text = line.text.split_whitespace().collect::<Vec<_>>().join(" ");
    if text.is_empty() {
        return Vec::new();
    }
    if line.timestamps.is_empty() {
        // Text without timing: kept, spanning the block, rather than lost.
        return vec![SttSegment {
            start_ms: block.start_ms,
            end_ms: block.end_ms,
            text,
            words: Vec::new(),
            language: Some(language.to_string()),
        }];
    }
    let words = place_words(&raw_words(line), block);
    segment_words(words, language)
}

fn raw_words(line: &OmniLine) -> Vec<RawWord> {
    let mut words: Vec<RawWord> = Vec::new();
    let mut current: Option<RawWord> = None;
    let mut time = 0.0;
    for (index, token) in line.tokens.iter().enumerate() {
        // A missing or non-finite timestamp inherits the one before it.
        if let Some(t) = line.timestamps.get(index).copied().filter(|t| t.is_finite()) {
            time = t;
        }
        if token.starts_with(char::is_whitespace) {
            words.extend(current.take());
        }
        let piece = token.trim();
        if !piece.is_empty() {
            match current.as_mut() {
                Some(word) => {
                    word.text.push_str(piece);
                    word.last_s = time;
                }
                None => {
                    current = Some(RawWord {
                        text: piece.to_string(),
                        first_s: time,
                        last_s: time,
                    })
                }
            }
        }
        if token.ends_with(char::is_whitespace) {
            words.extend(current.take());
        }
    }
    words.extend(current);
    words
}

fn place_words(raw: &[RawWord], block: &Block) -> Vec<SttWord> {
    let length = block.duration_ms();
    raw.iter()
        .enumerate()
        .map(|(index, word)| {
            let start = seconds_to_ms(word.first_s).clamp(0, length);
            let mut end = seconds_to_ms(word.last_s) + WORD_TAIL_MS;
            if let Some(next) = raw.get(index + 1) {
                end = end.min(seconds_to_ms(next.first_s));
            }
            let end = end.clamp(start, length);
            SttWord {
                start_ms: block.to_original_ms(start),
                end_ms: block.to_original_ms(end),
                text: word.text.clone(),
            }
        })
        .collect()
}

fn segment_words(words: Vec<SttWord>, language: &str) -> Vec<SttSegment> {
    let mut segments = Vec::new();
    let mut current: Vec<SttWord> = Vec::new();
    let mut chars = 0usize;
    for word in words {
        let length = word.text.chars().count();
        if let Some(last) = current.last() {
            let pause = word.start_ms - last.end_ms;
            if pause > SEGMENT_GAP_MS || chars + 1 + length > MAX_SEGMENT_CHARS {
                segments.push(finish_segment(std::mem::take(&mut current), language));
                chars = 0;
            }
        }
        chars += if current.is_empty() { length } else { length + 1 };
        current.push(word);
    }
    if !current.is_empty() {
        segments.push(finish_segment(current, language));
    }
    segments
}

fn finish_segment(words: Vec<SttWord>, language: &str) -> SttSegment {
    SttSegment {
        start_ms: words.first().map(|w| w.start_ms).unwrap_or_default(),
        end_ms: words.last().map(|w| w.end_ms).unwrap_or_default(),
        text: words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" "),
        words,
        language: Some(language.to_string()),
    }
}

fn seconds_to_ms(seconds: f64) -> i64 {
    if !seconds.is_finite() {
        return 0;
    }
    (seconds * 1000.0).round() as i64
}

// ------------------------------------------------------------- block files

/// The per-run folder of block WAVs `sherpa-onnx-offline.exe` reads.
///
/// These hold meeting audio, so the folder is deleted on every exit path —
/// success, error, or a panic unwinding through the run — by `Drop`. It sits
/// beside the audio being transcribed, inside the meeting's own folder, so
/// even a run killed outright (when no `Drop` runs) leaves it only where the
/// meeting's other audio already is, and deleting the meeting deletes it.
struct BlockFiles {
    dir: PathBuf,
}

impl BlockFiles {
    fn create(beside: &Path) -> Result<Self, String> {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let run = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let parent = beside.parent().unwrap_or_else(|| Path::new("."));
        let dir = parent.join(format!("omni-blocks-{}-{run}", std::process::id()));
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("could not create {}: {e}", dir.display()))?;
        Ok(Self { dir })
    }

    fn write(&self, index: usize, wav: &[u8]) -> Result<PathBuf, String> {
        let path = self.dir.join(format!("block-{:04}.wav", index + 1));
        std::fs::write(&path, wav).map_err(|e| format!("could not write {}: {e}", path.display()))?;
        Ok(path)
    }
}

impl Drop for BlockFiles {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Silence written at both ends of every block file.
///
/// Omnilingual 1B can fail on audio that starts or stops mid-speech, which is
/// where a cut through someone talking without a pause lands. On fast Tamil
/// narration one 28 s block came back as 158 scrambled characters; with this
/// silence around the same samples it came back as 628 readable ones, and a
/// 6.7 s piece went from 72 to 159 (docs/benchmarks.md, "Edge silence").
/// 300 ms did as well as a second.
const EDGE_SILENCE_MS: i64 = 300;

/// One span of the recording as a WAV with [`EDGE_SILENCE_MS`] at each end.
fn encode_with_edges(samples: &[f32], sample_rate: u32, span: &Block) -> Result<Vec<u8>, String> {
    let at = |ms: i64| ((ms.max(0) * sample_rate as i64) / 1000) as usize;
    let start = at(span.start_ms).min(samples.len());
    let end = at(span.end_ms).clamp(start, samples.len());
    let edge = at(EDGE_SILENCE_MS);
    let mut padded = vec![0.0f32; edge + (end - start) + edge];
    padded[edge..edge + (end - start)].copy_from_slice(&samples[start..end]);
    preprocess::encode_mono_16k(&padded)
}

/// Undoes the leading [`EDGE_SILENCE_MS`], so times count from the block's own
/// start again. A time inside the silence goes negative, and `place_words`
/// clamps it to the block.
fn remove_edge_offset(line: &mut OmniLine) {
    for time in &mut line.timestamps {
        *time -= EDGE_SILENCE_MS as f64 / 1000.0;
    }
}

/// Cuts each span out of the recording into `folder`, in order.
fn write_block_files(
    folder: &BlockFiles,
    samples: &[f32],
    sample_rate: u32,
    spans: &[Block],
) -> Result<Vec<BlockFile>, String> {
    spans
        .iter()
        .enumerate()
        .map(|(index, span)| {
            let wav = encode_with_edges(samples, sample_rate, span)?;
            Ok(BlockFile {
                path: folder.write(index, &wav)?,
                duration_ms: span.duration_ms() + 2 * EDGE_SILENCE_MS,
            })
        })
        .collect()
}

// ------------------------------------------------------------- recognizer

/// At most this many files per process. Memory is flat in the number of
/// files (1, 2 and 4 × 30 s blocks all peaked at ~1.9 GB for 1B), so this only
/// keeps one process's work, and its timeout, bounded.
const MAX_FILES_PER_PROCESS: usize = 64;

/// Command-line budget for the file list, well inside Windows' 32,767
/// characters, with room left for the executable, model and token paths.
const MAX_FILE_ARGS_CHARS: usize = 24_000;

/// Model load (~5–10 s for 1B, longer from a cold disk) plus slack.
const PROCESS_BASE_TIMEOUT: Duration = Duration::from_secs(300);

/// Allowed seconds of processing per second of audio. 1B measured 0.41×
/// realtime on an i7-1260P; this leaves room for a machine ten times slower.
const TIMEOUT_PER_AUDIO_SECOND: u64 = 5;

/// One input to a recognizer run.
struct BlockFile {
    path: PathBuf,
    duration_ms: i64,
}

/// What kind of model a [`Recognizer`] loads, which decides its arguments.
#[derive(Clone, Copy)]
enum Engine {
    Omnilingual,
    /// NVIDIA Parakeet TDT: English, cased and punctuated.
    Parakeet,
}

/// One model on `sherpa-onnx-offline.exe`.
struct Recognizer<'a> {
    engine: Engine,
    exe: &'a Path,
    model_dir: &'a Path,
    threads: usize,
}

impl Recognizer<'_> {
    /// Recognises every file, one process per chunk, and returns one result
    /// per file in input order, plus the highest peak RAM any process reached.
    fn run(&self, files: &[&BlockFile]) -> Result<(Vec<OmniLine>, Option<u64>), String> {
        let lengths: Vec<usize> = files.iter().map(|f| f.path.as_os_str().len()).collect();
        let mut results = Vec::with_capacity(files.len());
        let mut peak_ram_mb: Option<u64> = None;
        for range in chunk_ranges(&lengths) {
            let chunk = &files[range];
            let audio_ms: i64 = chunk.iter().map(|f| f.duration_ms).sum();
            let mut command = Command::new(self.exe);
            command
                .arg(format!("--num-threads={}", self.threads.max(1)))
                .arg(format!("--tokens={}", tokens_file(self.model_dir).display()))
;
            match self.engine {
                Engine::Omnilingual => {
                    command.arg(format!(
                        "--omnilingual-asr-model={}",
                        model_file(self.model_dir).display()
                    ));
                }
                Engine::Parakeet => {
                    for (flag, file) in PARAKEET_FILES {
                        command.arg(format!("--{flag}={}", self.model_dir.join(file).display()));
                    }
                    command.arg("--model-type=nemo_transducer");
                }
            }
            for file in chunk {
                command.arg(&file.path);
            }
            let measured = proc::run_measured_within(command, Some(timeout_for(audio_ms)))?;
            if !measured.success {
                return Err(format!(
                    "sherpa-onnx-offline.exe exited with {}: {}",
                    measured.status,
                    stt::last_lines(&measured.stderr, 4)
                ));
            }
            let mut lines = parse_output(&measured.stdout, chunk.len())?;
            lines.iter_mut().for_each(remove_edge_offset);
            results.extend(lines);
            peak_ram_mb = peak_ram_mb.max(measured.metrics.peak_ram_mb);
        }
        Ok((results, peak_ram_mb))
    }
}

/// Whether meetings marked English can run on Parakeet.
pub fn english_is_available(paths: &ModelPaths) -> bool {
    paths.sherpa_offline().exists()
        && tokens_file(&paths.english_dir).exists()
        && PARAKEET_FILES.iter().all(|(_, file)| paths.english_dir.join(file).exists())
}

/// Transcribes a meeting the organiser marked English: one model, no router.
/// Same blocks, edge silence and timestamp handling as the routed path.
pub fn transcribe_english(run: &BlockRun) -> Result<BlockOutcome, String> {
    let (samples, _, _) = preprocess::read_mono_16k(run.wav_path)?;
    let sample_rate = preprocess::TARGET_SAMPLE_RATE;
    let total_ms = codeswitch::samples_to_ms(samples.len(), sample_rate);
    let pieces = plan_route_pieces(run.speech, total_ms);
    let routes = vec![Route::Latin; pieces.len()];
    let (blocks, _) = group_routed_blocks(&pieces, &routes, total_ms, run.pad_ms);
    if blocks.is_empty() {
        return Err("there was no speech to transcribe".to_string());
    }

    let started = Instant::now();
    let folder = BlockFiles::create(run.wav_path)?;
    let files = write_block_files(&folder, &samples, sample_rate, &blocks)?;
    let inputs: Vec<&BlockFile> = files.iter().collect();
    let (lines, peak_ram_mb) = Recognizer {
        engine: Engine::Parakeet,
        exe: &run.paths.sherpa_offline(),
        model_dir: &run.paths.english_dir,
        threads: run.threads,
    }
    .run(&inputs)?;
    let segments = lines
        .iter()
        .zip(&blocks)
        .flat_map(|(line, block)| build_segments(line, block, "en"))
        .collect();
    Ok(BlockOutcome {
        segments,
        metrics: StageMetrics {
            wall_ms: started.elapsed().as_millis() as u64,
            peak_ram_mb,
        },
        blocks: blocks.len(),
    })
}

/// Splits a file list (given as each path's length) into consecutive chunks
/// of at most [`MAX_FILES_PER_PROCESS`] files and [`MAX_FILE_ARGS_CHARS`]
/// characters. A single over-long path still gets a chunk of its own.
fn chunk_ranges(path_lengths: &[usize]) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let (mut start, mut chars) = (0usize, 0usize);
    for (index, length) in path_lengths.iter().enumerate() {
        // Quotes and a separating space per argument.
        let cost = length + 3;
        let full = index - start >= MAX_FILES_PER_PROCESS || chars + cost > MAX_FILE_ARGS_CHARS;
        if index > start && full {
            ranges.push(start..index);
            start = index;
            chars = 0;
        }
        chars += cost;
    }
    if start < path_lengths.len() {
        ranges.push(start..path_lengths.len());
    }
    ranges
}

fn timeout_for(audio_ms: i64) -> Duration {
    let audio = Duration::from_millis(audio_ms.max(0) as u64);
    PROCESS_BASE_TIMEOUT + audio * TIMEOUT_PER_AUDIO_SECOND as u32
}

const PARAKEET_FILES: [(&str, &str); 3] = [
    ("encoder", "encoder.int8.onnx"),
    ("decoder", "decoder.int8.onnx"),
    ("joiner", "joiner.int8.onnx"),
];

fn model_file(dir: &Path) -> PathBuf {
    dir.join("model.int8.onnx")
}

fn tokens_file(dir: &Path) -> PathBuf {
    dir.join("tokens.txt")
}

/// True when the routed path can run: the recognizer and both models, each
/// with its token table. Checked per run, so installing the second model is
/// all it takes to switch code-switched mode over.
pub fn is_available(paths: &ModelPaths) -> bool {
    paths.sherpa_offline().is_file() && models_installed(paths)
}

/// Both models are installed but the recognizer is not: a sherpa-onnx
/// runtime copied before `sherpa-onnx-offline.exe` joined its `Launch` list
/// (scripts/prepare-runtimes.ps1). Without this check the routed path would
/// switch itself off without a word, which is exactly how the first baseline
/// run after it was built ended up measuring the old path.
pub fn recognizer_missing(paths: &ModelPaths) -> bool {
    models_installed(paths) && !paths.sherpa_offline().is_file()
}

fn models_installed(paths: &ModelPaths) -> bool {
    [&paths.omni_router_dir, &paths.omni_tamil_dir]
        .iter()
        .all(|dir| model_file(dir).is_file() && tokens_file(dir).is_file())
}

// ------------------------------------------------------------------- run

/// Transcribes a recording block by block, each block routed by script.
///
/// Unlike whisper's block path, a single block is worth it: routing improves
/// Tamil on a short recording just as much. `Ok(None)` only when VAD left no
/// speech to plan a block around, and the caller makes its single pass.
pub fn transcribe(run: &BlockRun) -> Result<Option<BlockOutcome>, String> {
    let (samples, _, _) = preprocess::read_mono_16k(run.wav_path)?;
    let sample_rate = preprocess::TARGET_SAMPLE_RATE;
    let total_ms = codeswitch::samples_to_ms(samples.len(), sample_rate);
    let pieces = plan_route_pieces(run.speech, total_ms);
    if pieces.is_empty() {
        return Ok(None);
    }

    let started = Instant::now();
    let mut peak_ram_mb: Option<u64> = None;
    let exe = run.paths.sherpa_offline();
    let router = Recognizer {
        engine: Engine::Omnilingual,
        exe: &exe,
        model_dir: &run.paths.omni_router_dir,
        threads: run.threads,
    };
    let tamil_model = Recognizer {
        model_dir: &run.paths.omni_tamil_dir,
        ..router
    };

    // Pass 1, per utterance. The router hears each piece with the same
    // padding a block gets, so a word onset at a piece edge is not clipped;
    // the routes then decide the blocks. Scoped, so the piece files are gone
    // before the next pass writes its own.
    let routes: Vec<Route> = {
        let mut heard = pieces.clone();
        codeswitch::pad_into_silence(&mut heard, run.pad_ms.clamp(0, MAX_ROUTED_PAD_MS), total_ms);
        let folder = BlockFiles::create(run.wav_path)?;
        let files = write_block_files(&folder, &samples, sample_rate, &heard)?;
        let all: Vec<&BlockFile> = files.iter().collect();
        let (lines, ram) = router
            .run(&all)
            .map_err(|e| format!("Omnilingual 300M (router) failed: {e}"))?;
        peak_ram_mb = peak_ram_mb.max(ram);
        let own: Vec<Option<Route>> = lines.iter().map(|line| piece_route(&line.text)).collect();
        settle_routes(&own)
    };
    let (blocks, routes) = group_routed_blocks(&pieces, &routes, total_ms, run.pad_ms);
    let mut per_block: Vec<Vec<SttSegment>> = vec![Vec::new(); blocks.len()];

    // Pass 2: Omnilingual 1B over the Tamil blocks only.
    let tamil: Vec<usize> = (0..blocks.len()).filter(|&i| routes[i] == Route::Tamil).collect();
    if !tamil.is_empty() {
        let folder = BlockFiles::create(run.wav_path)?;
        let chosen: Vec<Block> = tamil.iter().map(|&i| blocks[i]).collect();
        let files = write_block_files(&folder, &samples, sample_rate, &chosen)?;
        let inputs: Vec<&BlockFile> = files.iter().collect();
        let (lines, ram) = tamil_model
            .run(&inputs)
            .map_err(|e| format!("Omnilingual 1B (Tamil) failed: {e}"))?;
        peak_ram_mb = peak_ram_mb.max(ram);
        for (&index, line) in tamil.iter().zip(&lines) {
            per_block[index] = build_segments(line, &blocks[index], "ta");
        }
    }

    let to_whisper: Vec<usize> = (0..blocks.len()).filter(|&i| routes[i] != Route::Tamil).collect();
    if !to_whisper.is_empty() {
        let server = codeswitch::start_server(run)?;
        for &index in &to_whisper {
            let block = &blocks[index];
            let wav = codeswitch::encode_block(&samples, sample_rate, block)?;
            let raw = server
                .transcribe_block(&wav, routes[index].whisper_language())
                .map_err(|e| {
                    format!(
                        "block {} of {} ({}s-{}s) failed in whisper: {e}",
                        index + 1,
                        blocks.len(),
                        block.start_ms / 1000,
                        block.end_ms / 1000
                    )
                })?;
            per_block[index] = codeswitch::parse_block(&raw, block)?;
            peak_ram_mb = peak_ram_mb.max(server.peak_ram_mb());
        }
    }

    let count = |route| routes.iter().filter(|&&r| r == route).count();
    eprintln!(
        "[stt] routed {} utterance piece(s) into {} block(s): {} Tamil (Omnilingual 1B), {} Latin (whisper, en), {} other (whisper, auto)",
        pieces.len(),
        blocks.len(),
        count(Route::Tamil),
        count(Route::Latin),
        count(Route::Other)
    );

    // Blocks are in timeline order and never overlap, so concatenating them
    // in block order is timeline order.
    Ok(Some(BlockOutcome {
        segments: per_block.into_iter().flatten().collect(),
        metrics: StageMetrics {
            wall_ms: started.elapsed().as_millis() as u64,
            peak_ram_mb,
        },
        blocks: blocks.len(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn speech(start_ms: i64, end_ms: i64) -> SpeechSegment {
        SpeechSegment { start_ms, end_ms }
    }

    fn block(start_ms: i64, end_ms: i64) -> Block {
        Block { start_ms, end_ms }
    }

    /// An Omnilingual result as `sherpa-onnx-offline.exe` writes it: one
    /// character per token, `" "` between words, a start time per token.
    fn line_from(words: &[(&str, f64)], step_s: f64) -> OmniLine {
        let mut tokens = Vec::new();
        let mut timestamps = Vec::new();
        for (index, (word, start)) in words.iter().enumerate() {
            if index > 0 {
                tokens.push(" ".to_string());
                timestamps.push(*timestamps.last().unwrap_or(start));
            }
            for (offset, c) in word.chars().enumerate() {
                tokens.push(c.to_string());
                timestamps.push(start + offset as f64 * step_s);
            }
        }
        OmniLine {
            text: words.iter().map(|(w, _)| *w).collect::<Vec<_>>().join(" "),
            timestamps,
            tokens,
        }
    }

    // ------------------------------------------------------- block layout

    /// The whole layout for a recording in one language: pieces, all routed
    /// the same way, grouped into blocks.
    fn plan_routed_blocks(speech: &[SpeechSegment], total_ms: i64, pad_ms: i64) -> Vec<Block> {
        let pieces = plan_route_pieces(speech, total_ms);
        let routes = vec![Route::Latin; pieces.len()];
        group_routed_blocks(&pieces, &routes, total_ms, pad_ms).0
    }

    /// The property the 30 s cap exists for, over a spread of layouts and
    /// padding settings: no routed block, padding included, exceeds it.
    #[test]
    fn no_routed_block_exceeds_thirty_seconds_after_padding() {
        let mut seed: u64 = 0x5eed;
        let mut next = |bound: i64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as i64) % bound
        };
        for pad_ms in [0, 200, 350, 1_000, 2_000, 5_000, 60_000] {
            for _ in 0..200 {
                let mut layout = Vec::new();
                let mut at = next(3_000);
                for _ in 0..(1 + next(40)) {
                    // Utterances from a blip to a five-minute monologue,
                    // with gaps from none at all to a minute.
                    let length = 1 + if next(10) == 0 { next(300_000) } else { next(20_000) };
                    layout.push(speech(at, at + length));
                    at += length + next(60_000);
                }
                let total_ms = at + next(5_000);
                let blocks = plan_routed_blocks(&layout, total_ms, pad_ms);
                assert!(!blocks.is_empty());
                for b in &blocks {
                    assert!(
                        b.duration_ms() <= MAX_ROUTED_BLOCK_MS,
                        "{b:?} is {} ms with pad {pad_ms}",
                        b.duration_ms()
                    );
                    assert!(b.start_ms >= 0 && b.end_ms <= total_ms, "{b:?}");
                }
                for pair in blocks.windows(2) {
                    assert!(pair[0].end_ms <= pair[1].start_ms, "{blocks:?}");
                }
            }
        }
    }

    #[test]
    fn a_long_monologue_is_cut_into_blocks_that_leave_room_for_padding() {
        let blocks = plan_routed_blocks(&[speech(10_000, 130_000)], 200_000, 200);
        assert!(blocks.len() >= 5, "{blocks:?}");
        for b in &blocks {
            assert!(b.duration_ms() <= MAX_ROUTED_BLOCK_MS, "{b:?}");
        }
        // Padding still widens the outer edges into the silence around it.
        assert_eq!(blocks[0].start_ms, 9_800);
        assert_eq!(blocks.last().unwrap().end_ms, 130_200);
    }

    #[test]
    fn a_short_recording_still_makes_one_routed_block() {
        // whisper's path would skip blocking here; routing does not, because
        // it improves Tamil on a short recording just as much.
        let blocks = plan_routed_blocks(&[speech(1_000, 9_000)], 12_000, 200);
        assert_eq!(blocks, vec![block(800, 9_200)]);
        assert!(plan_routed_blocks(&[], 12_000, 200).is_empty());
    }

    #[test]
    fn utterances_are_routed_one_by_one_not_a_block_at_a_time() {
        // Three sentences a second apart: once these would have shared one
        // block and one route.
        let speech = [speech(0, 7_000), speech(8_000, 15_000), speech(16_000, 23_000)];
        let pieces = plan_route_pieces(&speech, 24_000);
        assert_eq!(pieces, vec![block(0, 7_000), block(8_000, 15_000), block(16_000, 23_000)]);
    }

    #[test]
    fn a_language_switch_at_a_pause_starts_a_new_block() {
        let pieces = [block(0, 7_000), block(8_000, 15_000), block(16_000, 23_000), block(24_000, 30_000)];
        let routes = [Route::Tamil, Route::Tamil, Route::Latin, Route::Tamil];
        let (blocks, block_routes) = group_routed_blocks(&pieces, &routes, 31_000, 0);
        assert_eq!(blocks, vec![block(0, 15_000), block(16_000, 23_000), block(24_000, 30_000)]);
        assert_eq!(block_routes, vec![Route::Tamil, Route::Latin, Route::Tamil]);
    }

    #[test]
    fn same_route_pieces_never_grow_a_block_past_the_cap() {
        let pieces: Vec<Block> = (0..12).map(|i| block(i * 9_000, i * 9_000 + 8_000)).collect();
        let routes = vec![Route::Tamil; pieces.len()];
        for pad_ms in [0, 350, 2_000, 10_000] {
            let (blocks, _) = group_routed_blocks(&pieces, &routes, 120_000, pad_ms);
            assert!(blocks.len() > 1);
            for b in &blocks {
                assert!(b.duration_ms() <= MAX_ROUTED_BLOCK_MS, "{b:?} with pad {pad_ms}");
            }
        }
    }

    #[test]
    fn a_piece_too_short_to_judge_follows_its_neighbours() {
        assert_eq!(piece_route("ok"), None);
        assert_eq!(piece_route("வணக்கம் நண்பர்களே"), Some(Route::Tamil));
        let own = [None, Some(Route::Tamil), None, Some(Route::Latin), None];
        assert_eq!(
            settle_routes(&own),
            vec![Route::Tamil, Route::Tamil, Route::Tamil, Route::Latin, Route::Latin]
        );
        assert_eq!(settle_routes(&[None, None]), vec![Route::Other, Route::Other]);
    }

    // ------------------------------------------------------------ routing

    #[test]
    fn tamil_script_routes_to_omnilingual() {
        assert_eq!(classify_script("வணக்கம் நண்பர்களே"), Route::Tamil);
        // Mostly Tamil with an English word in it still routes as Tamil.
        assert_eq!(classify_script("இந்த feature ரெடியா இருக்கா"), Route::Tamil);
    }

    #[test]
    fn latin_script_routes_to_whisper_in_english() {
        assert_eq!(classify_script("ask not what your country can do for you"), Route::Latin);
        assert_eq!(classify_script("café naïve résumé"), Route::Latin);
        assert_eq!(Route::Latin.whisper_language(), "en");
    }

    #[test]
    fn other_scripts_and_empty_text_route_to_whisper_on_auto() {
        assert_eq!(classify_script(""), Route::Other);
        assert_eq!(classify_script("   "), Route::Other);
        // Digits and punctuation are not letters, so they decide nothing.
        assert_eq!(classify_script("123, 456!"), Route::Other);
        assert_eq!(classify_script("नमस्ते दोस्तों"), Route::Other);
        assert_eq!(classify_script("മലയാളം"), Route::Other);
        assert_eq!(Route::Other.whisper_language(), "auto");
        assert_eq!(Route::Tamil.whisper_language(), "auto");
    }

    #[test]
    fn only_letters_count_towards_the_majority() {
        // Three Tamil letters against two Latin, surrounded by digits that
        // would otherwise outvote both.
        assert_eq!(classify_script("1234567890 கடை ab 0987654321"), Route::Tamil);
        // Tamil digits (௧௨௩) are not Tamil letters.
        assert_eq!(classify_script("௧௨௩௪௫ ok"), Route::Latin);
        // A tie goes to Tamil.
        assert_eq!(classify_script("கட ab"), Route::Tamil);
        // Neither has half: Devanagari holds the plurality.
        assert_eq!(classify_script("க a नमस्ते"), Route::Other);
    }

    // ------------------------------------------------------ output parsing

    #[test]
    fn one_result_per_file_is_read_in_order_and_stray_lines_are_ignored() {
        let stdout = "\r\n{\"lang\": \"\", \"text\": \"first\", \"timestamps\": [0.1], \"tokens\": [\"f\"]}\r\nsome note\r\n{\"text\": \"\", \"timestamps\": [], \"tokens\": []}\n";
        let lines = parse_output(stdout, 2).unwrap();
        assert_eq!(lines[0].text, "first");
        assert_eq!(lines[1].text, "");
    }

    #[test]
    fn a_missing_or_extra_result_is_an_error_not_a_shift() {
        let one = "{\"text\": \"a\"}\n";
        assert!(parse_output(one, 2).unwrap_err().contains("1 result(s) for 2"));
        assert!(parse_output("{\"text\": \"a\"}\n{\"text\": \"b\"}\n", 1).is_err());
        assert!(parse_output("", 1).is_err());
    }

    #[test]
    fn a_result_that_is_not_json_is_reported() {
        assert!(parse_output("{not json at all\n", 1).is_err());
    }

    /// Parsed from a real line, abridged: `sherpa-onnx-offline.exe` v1.13.6
    /// with Omnilingual 300M, on a FLEURS Tamil clip.
    #[test]
    fn a_real_tamil_line_parses_into_words_that_spell_its_text() {
        let raw = r#"{"lang": "", "emotion": "", "event": "", "text": "கோயத் பிக்குடே", "timestamps": [0.90, 1.00, 1.14, 1.32, 1.36, 1.64, 1.72, 1.78, 1.82, 1.84, 1.88, 1.92, 1.98, 2.06], "durations": [], "tokens":["க", "ோ", "ய", "த", "்", " ", "ப", "ி", "க", "்", "க", "ு", "ட", "ே"], "ys_log_probs": [], "words": []}"#;
        let line = parse_output(raw, 1).unwrap().remove(0);
        let segments = build_segments(&line, &block(60_000, 90_000), "ta");
        assert_eq!(segments.len(), 1);
        let segment = &segments[0];
        assert_eq!(segment.text, "கோயத் பிக்குடே");
        let words: Vec<&str> = segment.words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(words, vec!["கோயத்", "பிக்குடே"]);
        assert_eq!(words.join(" "), segment.text);
        // First character at 0.90 s into a block that starts at 60 s.
        assert_eq!(segment.words[0].start_ms, 60_900);
        // The first word's last mark is at 1.36 s; +200 ms is 1.56 s, before
        // the next word starts at 1.72 s (the " " token is at 1.64 s).
        assert_eq!(segment.words[0].end_ms, 61_560);
        assert_eq!(segment.words[1].start_ms, 61_720);
        assert_eq!(segment.words[1].end_ms, 62_260);
        assert_eq!(segment.language.as_deref(), Some("ta"));
        assert_eq!((segment.start_ms, segment.end_ms), (60_900, 62_260));
    }

    // ------------------------------------------------------------ segments

    #[test]
    fn a_word_ends_where_the_next_begins_when_they_run_together() {
        let line = line_from(&[("நான்", 0.0), ("வரேன்", 0.25)], 0.05);
        let words = &build_segments(&line, &block(0, 30_000), "ta")[0].words;
        // Last mark at 0.15 s + 0.2 s would reach 0.35 s, past the next
        // word's start at 0.25 s: the next word's start wins.
        assert_eq!((words[0].start_ms, words[0].end_ms), (0, 250));
        assert_eq!(words[1].start_ms, 250);
    }

    #[test]
    fn the_last_word_is_clamped_to_its_block() {
        let line = line_from(&[("bye", 29.85)], 0.05);
        let segments = build_segments(&line, &block(10_000, 40_000), "en");
        let last = segments[0].words.last().unwrap();
        assert_eq!(last.start_ms, 39_850);
        assert_eq!(last.end_ms, 40_000);
        assert!(segments[0].end_ms <= 40_000);
    }

    #[test]
    fn a_long_english_line_splits_on_words_at_eighty_characters() {
        let text = "however due to the slow communication channels styles in the west could lag behind by twenty five to thirty years";
        let words: Vec<(&str, f64)> = text
            .split(' ')
            .enumerate()
            .map(|(i, w)| (w, i as f64 * 0.4))
            .collect();
        let line = line_from(&words, 0.03);
        let segments = build_segments(&line, &block(0, 30_000), "en");
        assert!(segments.len() >= 2, "{segments:?}");
        for segment in &segments {
            assert!(segment.text.chars().count() <= MAX_SEGMENT_CHARS, "{}", segment.text);
            let spelled: Vec<&str> = segment.words.iter().map(|w| w.text.as_str()).collect();
            assert_eq!(spelled.join(" "), segment.text);
        }
        // Nothing lost, nothing split mid-word.
        let joined: Vec<&str> = segments.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(joined.join(" "), text);
        for pair in segments.windows(2) {
            assert!(pair[0].end_ms <= pair[1].start_ms);
        }
    }

    #[test]
    fn the_eighty_character_cap_counts_tamil_in_characters_not_bytes() {
        // 12 words of 6 code points: 83 characters with spaces but 216 bytes
        // of UTF-8. Split by characters, the first segment keeps 11 words.
        let words: Vec<(&str, f64)> = (0..12).map(|i| ("கொண்டு", i as f64 * 0.5)).collect();
        let segments = build_segments(&line_from(&words, 0.05), &block(0, 30_000), "ta");
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].words.len(), 11);
        assert_eq!(segments[0].text.chars().count(), 76);
    }

    #[test]
    fn a_long_pause_starts_a_new_segment() {
        let line = line_from(&[("one", 0.0), ("two", 0.4), ("three", 2.5)], 0.05);
        let segments = build_segments(&line, &block(0, 30_000), "en");
        let texts: Vec<&str> = segments.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(texts, vec!["one two", "three"]);
        assert_eq!(segments[1].start_ms, 2_500);
    }

    #[test]
    fn empty_text_yields_no_segment() {
        let line = OmniLine::default();
        assert!(build_segments(&line, &block(0, 30_000), "ta").is_empty());
        let blank = OmniLine {
            text: "  ".to_string(),
            timestamps: vec![0.1],
            tokens: vec![" ".to_string()],
        };
        assert!(build_segments(&blank, &block(0, 30_000), "ta").is_empty());
    }

    #[test]
    fn text_without_timestamps_is_kept_across_the_block() {
        let line = OmniLine {
            text: "வணக்கம்".to_string(),
            timestamps: Vec::new(),
            tokens: Vec::new(),
        };
        let segments = build_segments(&line, &block(5_000, 20_000), "ta");
        assert_eq!(segments.len(), 1);
        assert_eq!((segments[0].start_ms, segments[0].end_ms), (5_000, 20_000));
        assert!(segments[0].words.is_empty());
    }

    #[test]
    fn a_token_carrying_its_own_space_still_separates_words() {
        let line = OmniLine {
            text: "ab cd".to_string(),
            timestamps: vec![0.0, 0.1, 0.5, 0.6],
            tokens: vec!["a".into(), "b".into(), " c".into(), "d".into()],
        };
        let words = &build_segments(&line, &block(0, 30_000), "en")[0].words;
        let spelled: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(spelled, vec!["ab", "cd"]);
        assert_eq!(words[1].start_ms, 500);
    }

    // ------------------------------------------------------------ edge silence

    #[test]
    fn a_block_file_holds_its_samples_between_two_stretches_of_silence() {
        let samples = vec![0.5f32; 16_000 * 3];
        let wav = encode_with_edges(&samples, 16_000, &block(1_000, 2_000)).unwrap();
        let read: Vec<i16> = hound::WavReader::new(std::io::Cursor::new(wav))
            .unwrap()
            .into_samples::<i16>()
            .map(Result::unwrap)
            .collect();
        let edge = (EDGE_SILENCE_MS * 16) as usize;
        assert_eq!(read.len(), 16_000 + 2 * edge);
        assert!(read[..edge].iter().chain(&read[edge + 16_000..]).all(|&s| s == 0));
        assert!(read[edge..edge + 16_000].iter().all(|&s| s != 0));
    }

    #[test]
    fn edge_silence_does_not_shift_words_on_the_recording() {
        // Heard 0.3 s late because of the silence in front, one of them
        // reported inside the silence itself.
        let mut line = line_from(&[("நான்", 0.2), ("வரேன்", 1.3)], 0.05);
        remove_edge_offset(&mut line);
        let words = &build_segments(&line, &block(10_000, 20_000), "ta")[0].words;
        assert_eq!(words[0].start_ms, 10_000);
        assert_eq!(words[1].start_ms, 11_000);
    }

    // ------------------------------------------------------- process plumbing

    #[test]
    fn file_lists_are_chunked_by_count_and_by_command_line_length() {
        assert!(chunk_ranges(&[]).is_empty());
        assert_eq!(chunk_ranges(&[100; 10]), vec![0..10]);
        assert_eq!(chunk_ranges(&[100; 130]), vec![0..64, 64..128, 128..130]);
        // Long paths hit the character budget before the count.
        let ranges = chunk_ranges(&[1_000; 64]);
        assert!(ranges.len() > 1);
        for range in &ranges {
            assert!(range.len() * 1_003 <= MAX_FILE_ARGS_CHARS, "{range:?}");
        }
        assert_eq!(ranges.last().unwrap().end, 64);
        // One path over the whole budget still gets a process of its own.
        assert_eq!(chunk_ranges(&[30_000, 10]), vec![0..1, 1..2]);
    }

    #[test]
    fn the_timeout_grows_with_the_audio_it_covers() {
        assert_eq!(timeout_for(0), PROCESS_BASE_TIMEOUT);
        assert_eq!(timeout_for(-5), PROCESS_BASE_TIMEOUT);
        assert_eq!(timeout_for(60_000), PROCESS_BASE_TIMEOUT + Duration::from_secs(300));
    }

    #[test]
    fn block_files_are_deleted_on_success_and_on_a_panic() {
        let root = std::env::temp_dir().join(format!("openminutes-omni-files-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let audio = root.join("processed.wav");

        let folder = BlockFiles::create(&audio).unwrap();
        let written = folder.write(0, b"RIFF").unwrap();
        assert!(written.starts_with(&root) && written.exists());
        let dir = folder.dir.clone();
        drop(folder);
        assert!(!dir.exists(), "block files outlived the run");

        let leaked = std::sync::Arc::new(std::sync::Mutex::new(None));
        let seen = leaked.clone();
        let outcome = std::panic::catch_unwind(move || {
            let folder = BlockFiles::create(&audio).unwrap();
            folder.write(0, b"RIFF").unwrap();
            *seen.lock().unwrap() = Some(folder.dir.clone());
            panic!("a stage failed mid-run");
        });
        assert!(outcome.is_err());
        let dir = leaked.lock().unwrap().clone().unwrap();
        assert!(!dir.exists(), "a panic left meeting audio behind");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_routed_path_is_unavailable_until_both_models_are_installed() {
        let dir = std::env::temp_dir().join(format!("openminutes-omni-available-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let settings = crate::settings::Settings::default();
        let paths = ModelPaths::unchecked(&dir, &settings);
        let install = |model_dir: &Path| {
            std::fs::create_dir_all(model_dir).unwrap();
            std::fs::write(model_file(model_dir), b"weights").unwrap();
            std::fs::write(tokens_file(model_dir), b"tokens").unwrap();
        };
        std::fs::create_dir_all(paths.sherpa_offline().parent().unwrap()).unwrap();
        std::fs::write(paths.sherpa_offline(), b"exe").unwrap();
        assert!(!is_available(&paths));
        install(&paths.omni_router_dir);
        assert!(!is_available(&paths), "one model is not enough");
        install(&paths.omni_tamil_dir);
        assert!(is_available(&paths));
        std::fs::remove_file(tokens_file(&paths.omni_tamil_dir)).unwrap();
        assert!(!is_available(&paths), "a model without its token table cannot run");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn installed_models_without_the_recognizer_are_reported_not_ignored() {
        let dir = std::env::temp_dir().join(format!("openminutes-omni-recognizer-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let settings = crate::settings::Settings::default();
        let paths = ModelPaths::unchecked(&dir, &settings);
        assert!(!recognizer_missing(&paths), "nothing installed is not a fault");
        for model_dir in [&paths.omni_router_dir, &paths.omni_tamil_dir] {
            std::fs::create_dir_all(model_dir).unwrap();
            std::fs::write(model_file(model_dir), b"weights").unwrap();
            std::fs::write(tokens_file(model_dir), b"tokens").unwrap();
        }
        assert!(recognizer_missing(&paths));
        assert!(!is_available(&paths));
        std::fs::create_dir_all(paths.sherpa_offline().parent().unwrap()).unwrap();
        std::fs::write(paths.sherpa_offline(), b"exe").unwrap();
        assert!(!recognizer_missing(&paths));
        assert!(is_available(&paths));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// End to end against the real binaries: `cargo test omni::tests::smoke
    /// -- --ignored --nocapture`, with `OPENMINUTES_SMOKE_WAV` set to a 16 kHz
    /// mono Tamil clip and `OPENMINUTES_OMNI_DIR` to a folder holding both
    /// unpacked model folders (default: the installed `models/stt`). Uses the
    /// installed sherpa-onnx and whisper runtimes.
    #[test]
    #[ignore]
    fn smoke_routes_a_real_tamil_clip_through_omnilingual() {
        let wav = PathBuf::from(std::env::var("OPENMINUTES_SMOKE_WAV").expect("set OPENMINUTES_SMOKE_WAV"));
        let data_dir = crate::pipeline::paths::default_data_dir().unwrap();
        let settings = crate::settings::Settings::default();
        let mut paths = ModelPaths::unchecked(&data_dir, &settings);
        if let Ok(models) = std::env::var("OPENMINUTES_OMNI_DIR") {
            let name = |dir: &Path| dir.file_name().unwrap().to_owned();
            paths.omni_router_dir = Path::new(&models).join(name(&paths.omni_router_dir));
            paths.omni_tamil_dir = Path::new(&models).join(name(&paths.omni_tamil_dir));
        }
        assert!(is_available(&paths), "models or sherpa-onnx-offline.exe missing");

        let (samples, _, _) = preprocess::read_mono_16k(&wav).unwrap();
        let total_ms = codeswitch::samples_to_ms(samples.len(), preprocess::TARGET_SAMPLE_RATE);
        let speech = [speech(0, total_ms)];
        let outcome = transcribe(&BlockRun {
            paths: &paths,
            wav_path: &wav,
            speech: &speech,
            threads: 8,
            pad_ms: 200,
            data_dir: None,
        })
        .unwrap()
        .unwrap();

        eprintln!(
            "{} blocks, {} segments, {} ms, peak {:?} MB",
            outcome.blocks,
            outcome.segments.len(),
            outcome.metrics.wall_ms,
            outcome.metrics.peak_ram_mb
        );
        for segment in &outcome.segments {
            eprintln!(
                "[{}-{}] {:?} {}",
                segment.start_ms, segment.end_ms, segment.language, segment.text
            );
        }
        assert!(!outcome.segments.is_empty());
        assert!(outcome.segments.iter().all(|s| s.language.as_deref() == Some("ta")));
        for pair in outcome.segments.windows(2) {
            assert!(pair[0].start_ms <= pair[1].start_ms);
        }
        // Nothing left beside the audio.
        let leftovers = std::fs::read_dir(wav.parent().unwrap())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().starts_with("omni-blocks-"))
            .count();
        assert_eq!(leftovers, 0);
    }
}
