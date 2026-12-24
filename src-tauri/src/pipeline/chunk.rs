//! Speaker-aware chunking for MoM generation.
//!
//! A 60-minute meeting cannot be handed to a local model in one piece — not on
//! a 32 GB machine and certainly not on a 16 GB one, where the context window
//! is 4K tokens. So the transcript is split into chunks that each fit
//! comfortably, extracted from separately, and only then synthesised.
//!
//! Two invariants matter here:
//!
//! * **A turn is split only when it cannot fit a chunk by itself.** Cutting a
//!   speaker mid-sentence is how you get half a decision, so ordinary turns
//!   stay whole. But one person talking for half an hour is one turn, and sent
//!   whole it overflows the model's context and loses the minutes entirely.
//!   Its parts keep the speaker and get their own start times.
//! * **Timestamps survive chunking** ("never lose original timestamps").
//!   Each rendered turn carries its own second-offset so the model can quote it
//!   back as evidence.

use crate::pipeline::models::TranscriptSegment;

/// One unit of work for the extraction pass.
#[derive(Debug, Clone)]
pub struct Chunk {
    pub index: usize,
    pub start_ms: i64,
    pub end_ms: i64,
    pub segments: Vec<TranscriptSegment>,
}

impl Chunk {
    /// The text handed to the model: `[seconds] Person N: what they said`.
    ///
    /// `s.text` may already be masked — `mom::mask_for_grounding` applies the
    /// redaction policy to a copy of the transcript *before* chunking, so this
    /// renders whatever it was given and needs no policy of its own. Do not add
    /// one here: a second masking point is a second place to forget.
    pub fn render(&self) -> String {
        self.segments
            .iter()
            .map(|s| format!("[{}] {}: {}", s.start_ms / 1000, s.speaker_label, s.text))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Distinct speaker labels in this chunk, in first-appearance order.
    pub fn speakers(&self) -> Vec<String> {
        let mut seen: Vec<String> = Vec::new();
        for segment in &self.segments {
            if !seen.contains(&segment.speaker_label) {
                seen.push(segment.speaker_label.clone());
            }
        }
        seen
    }
}

/// How many characters of transcript fit one extraction call at a given
/// context size.
///
/// Deliberately pessimistic: it assumes ~2 characters per token, because Tamil
/// text in UTF-8 tokenizes far denser than English does, and a code-switched
/// meeting is a mix of both. Only about a third of the window is spent on
/// transcript — the rest holds the instructions and leaves room for the answer.
pub fn max_chunk_chars(context_tokens: usize) -> usize {
    let budget = (context_tokens as f64 * 0.35 * 2.0) as usize;
    budget.max(1_200)
}

/// Splits a transcript into chunks of at most `max_chars`, repeating
/// `overlap_turns` turns at each boundary so a decision made across a chunk
/// edge is visible on both sides.
pub fn chunk_transcript(
    segments: &[TranscriptSegment],
    max_chars: usize,
    overlap_turns: usize,
) -> Vec<Chunk> {
    let max_chars = max_chars.max(200);
    let segments: Vec<TranscriptSegment> = segments
        .iter()
        .flat_map(|segment| split_long_turn(segment, max_chars))
        .collect();
    let mut chunks: Vec<Chunk> = Vec::new();
    let mut current: Vec<TranscriptSegment> = Vec::new();
    let mut current_len = 0usize;

    for segment in &segments {
        // The rendered length, not the raw text length: the timestamp and
        // speaker prefix are part of what the model has to read.
        let cost = segment.text.chars().count() + segment.speaker_label.chars().count() + 16;

        if !current.is_empty() && current_len + cost > max_chars {
            let carry = tail(&current, overlap_turns, max_chars / 4);
            chunks.push(finish(chunks.len(), std::mem::take(&mut current)));
            current_len = carry
                .iter()
                .map(|s| s.text.chars().count() + s.speaker_label.chars().count() + 16)
                .sum();
            current = carry;
        }

        current.push(segment.clone());
        current_len += cost;
    }

    // A boundary is only ever crossed while placing a new turn, so whatever is
    // left here always contains content that is not just carried-over overlap.
    if !current.is_empty() {
        chunks.push(finish(chunks.len(), current));
    }

    chunks
}

/// Cuts a turn too long for one chunk into parts that fit, on word boundaries
/// and after a sentence end when the last quarter of a part has one. Tamil from
/// Omnilingual has no punctuation, so words are often all there is. Each part's
/// time is its share of the turn by characters: an estimate, but far closer
/// than stamping minutes of talk with the moment it began.
fn split_long_turn(turn: &TranscriptSegment, max_chars: usize) -> Vec<TranscriptSegment> {
    let total = turn.text.chars().count();
    let room = max_chars
        .saturating_sub(turn.speaker_label.chars().count() + 16)
        .max(1);
    if total <= room {
        return vec![turn.clone()];
    }

    let mut texts: Vec<String> = Vec::new();
    let mut current: Vec<&str> = Vec::new();
    let mut length = 0usize;
    for word in turn.text.split_whitespace() {
        let size = word.chars().count();
        if !current.is_empty() && length + 1 + size > room {
            texts.push(current.join(" "));
            current.clear();
            length = 0;
        }
        length += size + usize::from(!current.is_empty());
        current.push(word);
        if length * 4 >= room * 3 && word.ends_with(['.', '?', '!', '।']) {
            texts.push(current.join(" "));
            current.clear();
            length = 0;
        }
    }
    if !current.is_empty() {
        texts.push(current.join(" "));
    }

    let kept: usize = texts.iter().map(|t| t.chars().count()).sum::<usize>().max(1);
    let duration = (turn.end_ms - turn.start_ms).max(0);
    let at = |chars: usize| turn.start_ms + duration * chars as i64 / kept as i64;
    let mut before = 0usize;
    texts
        .into_iter()
        .map(|text| {
            let start_ms = at(before);
            before += text.chars().count();
            TranscriptSegment {
                start_ms,
                end_ms: at(before),
                text,
                // Offsets into the whole turn's text; chunk text is masked
                // before it gets here, so nothing downstream reads them.
                flags: Vec::new(),
                ..turn.clone()
            }
        })
        .collect()
}

fn finish(index: usize, segments: Vec<TranscriptSegment>) -> Chunk {
    let start_ms = segments.first().map(|s| s.start_ms).unwrap_or(0);
    let end_ms = segments.last().map(|s| s.end_ms).unwrap_or(start_ms);
    Chunk {
        index,
        start_ms,
        end_ms,
        segments,
    }
}

/// The last `count` turns, as long as they stay under `char_budget` — an
/// overlap must never be big enough to crowd out the new content it precedes.
fn tail(
    segments: &[TranscriptSegment],
    count: usize,
    char_budget: usize,
) -> Vec<TranscriptSegment> {
    if count == 0 {
        return Vec::new();
    }
    let mut carry: Vec<TranscriptSegment> = Vec::new();
    let mut used = 0usize;
    for segment in segments.iter().rev().take(count) {
        // Same cost formula as the main loop above — the overlap budget must
        // be measured the same way the chunk budget is, or it can silently
        // under-count what it is carrying over.
        let cost = segment.text.chars().count() + segment.speaker_label.chars().count() + 16;
        if used + cost > char_budget {
            break;
        }
        used += cost;
        carry.push(segment.clone());
    }
    carry.reverse();
    carry
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turn(start_s: i64, speaker: &str, text: &str) -> TranscriptSegment {
        TranscriptSegment {
            speaker: format!("SPEAKER_{speaker}"),
            speaker_label: format!("Person {speaker}"),
            start_ms: start_s * 1000,
            end_ms: start_s * 1000 + 4000,
            text: text.to_string(),
            language: None,
            flags: Vec::new(),
        }
    }

    fn long_meeting(turns: usize) -> Vec<TranscriptSegment> {
        (0..turns)
            .map(|i| {
                turn(
                    i as i64 * 10,
                    if i % 2 == 0 { "0" } else { "1" },
                    "this is a reasonably long sentence from a meeting transcript",
                )
            })
            .collect()
    }

    #[test]
    fn an_empty_transcript_produces_no_chunks() {
        assert!(chunk_transcript(&[], 2000, 1).is_empty());
    }

    #[test]
    fn a_short_meeting_is_one_chunk() {
        let chunks = chunk_transcript(&long_meeting(3), 4000, 1);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].segments.len(), 3);
        assert_eq!(chunks[0].index, 0);
    }

    #[test]
    fn a_long_meeting_splits_and_every_turn_survives() {
        let meeting = long_meeting(60);
        let chunks = chunk_transcript(&meeting, 1_200, 0);
        assert!(chunks.len() > 1);
        let seen: usize = chunks.iter().map(|c| c.segments.len()).sum();
        assert_eq!(seen, meeting.len(), "no turn may be dropped");
        for (i, chunk) in chunks.iter().enumerate() {
            assert_eq!(chunk.index, i);
        }
    }

    #[test]
    fn chunks_stay_near_the_character_budget() {
        let chunks = chunk_transcript(&long_meeting(60), 1_200, 1);
        for chunk in &chunks {
            if chunk.segments.len() > 1 {
                assert!(
                    chunk.render().chars().count() < 1_200 * 2,
                    "chunk {} is {} chars",
                    chunk.index,
                    chunk.render().chars().count()
                );
            }
        }
    }

    #[test]
    fn a_turn_too_long_for_a_chunk_is_split_without_losing_a_word() {
        let text = (0..2_000).map(|i| format!("சொல்{i}")).collect::<Vec<_>>().join(" ");
        let mut huge = turn(100, "0", &text);
        huge.end_ms = 1_900_000;
        let chunks = chunk_transcript(&[huge], 1_200, 1);
        assert!(chunks.len() > 5);
        for chunk in &chunks {
            assert!(chunk.render().chars().count() <= 1_200, "{}", chunk.render().len());
            assert!(chunk.segments.iter().all(|s| s.speaker_label == "Person 0"));
        }
        let parts: Vec<&TranscriptSegment> = chunks.iter().flat_map(|c| &c.segments).collect();
        let joined: Vec<&str> = parts.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(joined.join(" "), text);
        // The parts run through the turn's own time, in order.
        assert_eq!(parts[0].start_ms, 100_000);
        assert_eq!(parts.last().unwrap().end_ms, 1_900_000);
        for pair in parts.windows(2) {
            assert_eq!(pair[0].end_ms, pair[1].start_ms);
            assert!(pair[1].start_ms > pair[0].start_ms);
        }
    }

    #[test]
    fn a_turn_that_fits_is_left_exactly_as_it_was() {
        let original = turn(0, "0", "two  spaces stay.  And so does this.");
        let parts = split_long_turn(&original, 200);
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].text, original.text);
    }

    #[test]
    fn boundaries_overlap_so_context_is_not_lost() {
        let meeting = long_meeting(40);
        let chunks = chunk_transcript(&meeting, 1_200, 2);
        assert!(chunks.len() > 1);
        let first_end = chunks[0].segments.last().unwrap().start_ms;
        let second_start = chunks[1].segments.first().unwrap().start_ms;
        assert!(
            second_start <= first_end,
            "the second chunk should repeat the end of the first"
        );
    }

    #[test]
    fn chunk_bounds_come_from_the_turns_inside_it() {
        let chunks = chunk_transcript(&long_meeting(40), 1_200, 1);
        for chunk in &chunks {
            assert_eq!(chunk.start_ms, chunk.segments.first().unwrap().start_ms);
            assert_eq!(chunk.end_ms, chunk.segments.last().unwrap().end_ms);
            assert!(chunk.end_ms >= chunk.start_ms);
        }
    }

    #[test]
    fn rendering_keeps_timestamps_and_speakers() {
        let chunk = &chunk_transcript(&long_meeting(2), 4000, 0)[0];
        let rendered = chunk.render();
        assert!(rendered.starts_with("[0] Person 0: "));
        assert!(rendered.contains("\n[10] Person 1: "));
        assert_eq!(chunk.speakers(), vec!["Person 0", "Person 1"]);
    }

    #[test]
    fn context_size_drives_the_chunk_budget() {
        assert!(max_chunk_chars(8192) > max_chunk_chars(4096));
        assert!(max_chunk_chars(4096) > max_chunk_chars(2048));
        // Even a tiny context still gets a workable chunk.
        assert_eq!(max_chunk_chars(256), 1_200);
    }
}
