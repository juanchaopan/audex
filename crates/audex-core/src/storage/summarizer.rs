//! Pure-Rust zero-VRAM extractive keyphrase summarizer for safe transcript filenames.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use super::sanitize_summary_segment;

/// Maximum character length of the generated `<summary>` filename segment.
pub const MAX_SUMMARY_CHARS: usize = 48;

/// Maximum length (in Unicode scalar values) of a contiguous CJK run preserved intact
/// as a single phrase instead of being segmented into candidate spans.
const MAX_INTACT_CJK_RUN_CHARS: usize = 6;

/// Fallback summary used when no meaningful or Windows-safe keyphrases remain.
pub const FALLBACK_SUMMARY: &str = "Transcript";

const ENGLISH_STOPWORDS: &[&str] = &[
    "a",
    "about",
    "above",
    "after",
    "again",
    "against",
    "all",
    "also",
    "am",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "because",
    "been",
    "before",
    "being",
    "below",
    "between",
    "both",
    "but",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "doing",
    "done",
    "down",
    "during",
    "each",
    "few",
    "for",
    "from",
    "further",
    "get",
    "going",
    "got",
    "had",
    "has",
    "have",
    "having",
    "he",
    "her",
    "here",
    "hers",
    "herself",
    "him",
    "himself",
    "his",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "itself",
    "just",
    "know",
    "let",
    "like",
    "make",
    "may",
    "me",
    "might",
    "more",
    "most",
    "much",
    "must",
    "my",
    "myself",
    "need",
    "no",
    "nor",
    "not",
    "now",
    "of",
    "off",
    "ok",
    "okay",
    "on",
    "once",
    "one",
    "only",
    "or",
    "other",
    "our",
    "ours",
    "ourselves",
    "out",
    "over",
    "overlap",
    "own",
    "really",
    "remote",
    "right",
    "said",
    "same",
    "say",
    "see",
    "she",
    "should",
    "so",
    "some",
    "speaker",
    "still",
    "such",
    "sure",
    "take",
    "than",
    "that",
    "the",
    "their",
    "theirs",
    "them",
    "themselves",
    "then",
    "there",
    "these",
    "they",
    "thing",
    "think",
    "this",
    "those",
    "through",
    "to",
    "too",
    "two",
    "uh",
    "um",
    "under",
    "until",
    "up",
    "us",
    "use",
    "very",
    "want",
    "was",
    "way",
    "we",
    "well",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "who",
    "whom",
    "why",
    "will",
    "with",
    "would",
    "yeah",
    "yes",
    "yet",
    "you",
    "your",
    "yours",
    "yourself",
];

const CJK_STOPWORDS: &[&str] = &[
    "我们", "你们", "他们", "这个", "那个", "一个", "可以", "已经", "就是", "一下", "然后", "但是",
    "因为", "所以", "如果", "没有", "还是", "什么",
];

#[inline]
fn is_english_stopword(word: &str) -> bool {
    ENGLISH_STOPWORDS.binary_search(&word).is_ok()
}

fn is_cjk(c: char) -> bool {
    matches!(
        c as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x3040..=0x30FF | 0xAC00..=0xD7AF
    )
}

fn strip_leading_timestamp(mut line: &str) -> &str {
    line = line.trim_start();
    if let Some(rest) = line.strip_prefix('[')
        && let Some(close_idx) = rest.find(']')
        && close_idx > 0
        && close_idx <= 8
        && rest[..close_idx]
            .chars()
            .all(|c| c.is_ascii_digit() || c == ':')
    {
        return rest[close_idx + 1..].trim_start();
    }
    line
}

const OVERLAP_TAG: &str = "[overlap]";

fn strip_trailing_overlap(candidate: &str) -> &str {
    let trimmed = candidate.trim_end();
    if trimmed.len() >= OVERLAP_TAG.len() {
        let split = trimmed.len() - OVERLAP_TAG.len();
        if trimmed.is_char_boundary(split) && trimmed[split..].eq_ignore_ascii_case(OVERLAP_TAG) {
            return trimmed[..split].trim_end();
        }
    }
    candidate
}

fn strip_overlap_tags(input: &str) -> Cow<'_, str> {
    let bytes = input.as_bytes();
    let tag_len = OVERLAP_TAG.len();
    if bytes.len() < tag_len {
        return Cow::Borrowed(input);
    }

    let mut out: Option<String> = None;
    let mut last_copied = 0_usize;
    let mut i = 0_usize;

    while i + tag_len <= bytes.len() {
        if input.is_char_boundary(i)
            && input.is_char_boundary(i + tag_len)
            && input[i..i + tag_len].eq_ignore_ascii_case(OVERLAP_TAG)
        {
            let buf = out.get_or_insert_with(|| String::with_capacity(input.len()));
            buf.push_str(&input[last_copied..i]);
            buf.push(' ');
            i += tag_len;
            last_copied = i;
        } else {
            i += 1;
        }
    }

    match out {
        Some(mut buf) => {
            buf.push_str(&input[last_copied..]);
            Cow::Owned(buf)
        }
        None => Cow::Borrowed(input),
    }
}

fn is_numbered_speaker_prefix(text: &str, prefix: &str) -> bool {
    let prefix_len = prefix.len();
    if text.len() <= prefix_len || !text.is_char_boundary(prefix_len) {
        return false;
    }
    if !text[..prefix_len].eq_ignore_ascii_case(prefix) {
        return false;
    }
    let rest = &text[prefix_len..];
    let digits = rest.trim_start();
    rest.len() > digits.len() && !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit())
}

fn strip_speaker_prefix(line: &str) -> Cow<'_, str> {
    let mut rest = strip_leading_timestamp(line);
    if let Some(colon_idx) = rest.find(':') {
        let candidate = rest[..colon_idx].trim();
        let without_overlap = strip_trailing_overlap(candidate).trim();

        let is_speaker_label = without_overlap.eq_ignore_ascii_case("mic")
            || without_overlap.eq_ignore_ascii_case("system")
            || is_numbered_speaker_prefix(without_overlap, "speaker")
            || without_overlap.eq_ignore_ascii_case("me")
            || without_overlap.eq_ignore_ascii_case("remote")
            || is_numbered_speaker_prefix(without_overlap, "remote")
            || (without_overlap.is_empty() && candidate.eq_ignore_ascii_case(OVERLAP_TAG));

        if is_speaker_label {
            rest = rest[colon_idx + 1..].trim_start();
        }
    }

    strip_overlap_tags(rest)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CjkSpan {
    run_id: usize,
    start_char: usize,
    end_char: usize,
}

impl CjkSpan {
    #[inline]
    const fn overlaps(self, other: Self) -> bool {
        self.run_id == other.run_id
            && self.start_char < other.end_char
            && other.start_char < self.end_char
    }
}

struct Token {
    text: String,
    cjk_span: Option<CjkSpan>,
}

struct UnigramStats {
    score: f64,
    first_pos: usize,
    cjk_spans: Vec<CjkSpan>,
}

struct Candidate {
    phrase: String,
    score: f64,
    first_pos: usize,
    cjk_spans: Vec<CjkSpan>,
}

fn mark_cjk_stopword_chars(chars: &[char]) -> Vec<bool> {
    let mut masked = vec![false; chars.len()];
    let mut i = 0;
    while i < chars.len() {
        let mut matched_len = 0;
        for &stop in CJK_STOPWORDS {
            let stop_len = stop.chars().count();
            if i + stop_len <= chars.len()
                && stop
                    .chars()
                    .zip(&chars[i..i + stop_len])
                    .all(|(a, &b)| a == b)
            {
                matched_len = matched_len.max(stop_len);
            }
        }
        if matched_len > 0 {
            for flag in &mut masked[i..i + matched_len] {
                *flag = true;
            }
            i += matched_len;
        } else {
            i += 1;
        }
    }
    masked
}

fn push_cjk_tokens(run: &str, run_id: usize, out: &mut Vec<Token>) {
    let chars: Vec<char> = run.chars().collect();
    if chars.len() <= MAX_INTACT_CJK_RUN_CHARS {
        if !CJK_STOPWORDS.contains(&run) {
            out.push(Token {
                text: run.to_owned(),
                cjk_span: Some(CjkSpan {
                    run_id,
                    start_char: 0,
                    end_char: chars.len(),
                }),
            });
        }
        return;
    }

    let masked = mark_cjk_stopword_chars(&chars);
    let mut seg_start = 0;
    while seg_start < chars.len() {
        if masked[seg_start] {
            seg_start += 1;
            continue;
        }
        let mut seg_end = seg_start + 1;
        while seg_end < chars.len() && !masked[seg_end] {
            seg_end += 1;
        }
        let seg_len = seg_end - seg_start;
        if seg_len >= 2 {
            if seg_len <= MAX_INTACT_CJK_RUN_CHARS {
                let phrase: String = chars[seg_start..seg_end].iter().collect();
                out.push(Token {
                    text: phrase,
                    cjk_span: Some(CjkSpan {
                        run_id,
                        start_char: seg_start,
                        end_char: seg_end,
                    }),
                });
            } else {
                for offset in seg_start..seg_end - 1 {
                    let bigram: String = chars[offset..offset + 2].iter().collect();
                    out.push(Token {
                        text: bigram,
                        cjk_span: Some(CjkSpan {
                            run_id,
                            start_char: offset,
                            end_char: offset + 2,
                        }),
                    });
                }
            }
        }
        seg_start = seg_end;
    }
}

fn tokenize_for_summary(text: &str) -> Vec<Token> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut cjk_run = String::new();
    let mut next_run_id = 0_usize;

    let flush_latin = |cur: &mut String, tokens: &mut Vec<Token>| {
        if !cur.is_empty() {
            tokens.push(Token {
                text: cur.to_lowercase(),
                cjk_span: None,
            });
            cur.clear();
        }
    };
    let mut flush_cjk = |cjk_run: &mut String, tokens: &mut Vec<Token>| {
        if !cjk_run.is_empty() {
            push_cjk_tokens(cjk_run, next_run_id, tokens);
            next_run_id += 1;
            cjk_run.clear();
        }
    };

    for ch in text.chars() {
        if is_cjk(ch) {
            flush_latin(&mut cur, &mut tokens);
            cjk_run.push(ch);
        } else if ch.is_alphanumeric() || ch == '-' {
            flush_cjk(&mut cjk_run, &mut tokens);
            cur.push(ch);
        } else {
            flush_latin(&mut cur, &mut tokens);
            flush_cjk(&mut cjk_run, &mut tokens);
        }
    }
    flush_latin(&mut cur, &mut tokens);
    flush_cjk(&mut cjk_run, &mut tokens);
    tokens
}

fn capitalize_word(word: &str) -> String {
    if word.chars().any(is_cjk) {
        return word.to_owned();
    }
    let mut chars = word.chars();
    match chars.next() {
        Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()),
        None => String::new(),
    }
}

fn truncate_to_summary_limit(input: &str) -> String {
    let mut bounded: String = input.chars().take(MAX_SUMMARY_CHARS).collect();
    while bounded.ends_with(['.', ' ', '-']) {
        bounded.pop();
    }
    bounded
}

fn score_candidates(tokens: &[Token]) -> Vec<Candidate> {
    let total = f64::from(u32::try_from(tokens.len().max(1)).unwrap_or(u32::MAX));
    let mut unigram_score: HashMap<String, UnigramStats> = HashMap::new();
    let mut bigram_score: HashMap<String, (f64, usize)> = HashMap::new();

    for (idx, tok) in tokens.iter().enumerate() {
        let trimmed = tok.text.trim_matches('-');
        let is_cjk_tok = tok.cjk_span.is_some();
        let char_len = trimmed.chars().count();
        if (!is_cjk_tok && char_len < 3) || is_english_stopword(trimmed) {
            continue;
        }
        let pos_ratio = f64::from(u32::try_from(idx).unwrap_or(u32::MAX)) / total;
        let pos_weight = 1.0 + 0.35 * (1.0 - pos_ratio);
        let len_weight = if is_cjk_tok {
            1.4
        } else {
            let capped = f64::from(u32::try_from(char_len.min(12)).unwrap_or(12));
            (capped / 5.0).clamp(0.8, 1.8)
        };
        let entry = unigram_score
            .entry(trimmed.to_owned())
            .or_insert_with(|| UnigramStats {
                score: 0.0,
                first_pos: idx,
                cjk_spans: Vec::new(),
            });
        entry.score += pos_weight * len_weight;
        if let Some(span) = tok.cjk_span {
            entry.cjk_spans.push(span);
        }
    }

    for idx in 0..tokens.len().saturating_sub(1) {
        if tokens[idx].cjk_span.is_some() || tokens[idx + 1].cjk_span.is_some() {
            continue;
        }
        let first = tokens[idx].text.trim_matches('-');
        let second = tokens[idx + 1].text.trim_matches('-');
        if first.is_empty()
            || second.is_empty()
            || is_english_stopword(first)
            || is_english_stopword(second)
            || first.chars().count() < 3
            || second.chars().count() < 3
            || first == second
        {
            continue;
        }
        let phrase = format!("{first} {second}");
        let pos_ratio = f64::from(u32::try_from(idx).unwrap_or(u32::MAX)) / total;
        let pos_weight = 1.0 + 0.3 * (1.0 - pos_ratio);
        let entry = bigram_score.entry(phrase).or_insert((0.0, idx));
        entry.0 += 2.2 * pos_weight;
    }

    let mut candidates: Vec<Candidate> =
        Vec::with_capacity(bigram_score.len() + unigram_score.len());
    for (phrase, &(score, first_pos)) in &bigram_score {
        let mut parts = phrase.split(' ');
        let boost_a = parts
            .next()
            .and_then(|p| unigram_score.get(p))
            .map_or(0.0, |v| v.score * 0.25);
        let boost_b = parts
            .next()
            .and_then(|p| unigram_score.get(p))
            .map_or(0.0, |v| v.score * 0.25);
        candidates.push(Candidate {
            phrase: phrase.clone(),
            score: score + boost_a + boost_b,
            first_pos,
            cjk_spans: Vec::new(),
        });
    }
    for (word, stats) in unigram_score {
        candidates.push(Candidate {
            phrase: word,
            score: stats.score,
            first_pos: stats.first_pos,
            cjk_spans: stats.cjk_spans,
        });
    }

    candidates.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.first_pos.cmp(&b.first_pos))
            .then_with(|| a.phrase.cmp(&b.phrase))
    });
    candidates
}

fn select_keyphrases(candidates: Vec<Candidate>) -> Vec<String> {
    let mut chosen_words: Vec<String> = Vec::new();
    let mut used_tokens: HashSet<String> = HashSet::new();
    let mut chosen_cjk_phrases: Vec<String> = Vec::new();
    let mut claimed_cjk_spans: Vec<CjkSpan> = Vec::new();
    let mut current_chars = 0_usize;

    for cand in candidates {
        let parts: Vec<&str> = cand.phrase.split(' ').collect();
        if parts.iter().any(|p| used_tokens.contains(*p)) {
            continue;
        }
        if !cand.cjk_spans.is_empty() {
            let overlaps_claimed = cand.cjk_spans.iter().any(|span| {
                claimed_cjk_spans
                    .iter()
                    .any(|claimed| span.overlaps(*claimed))
            });
            if overlaps_claimed {
                continue;
            }
            let overlaps_text = chosen_cjk_phrases.iter().any(|chosen| {
                chosen.contains(cand.phrase.as_str()) || cand.phrase.contains(chosen.as_str())
            });
            if overlaps_text {
                continue;
            }
        }
        if chosen_words.len() + parts.len() > 5 {
            continue;
        }
        let formatted: Vec<String> = parts.iter().map(|p| capitalize_word(p)).collect();
        let added_chars: usize = formatted.iter().map(|w| w.chars().count()).sum::<usize>()
            + formatted.len()
            - usize::from(chosen_words.is_empty());

        if !chosen_words.is_empty() && current_chars + added_chars > MAX_SUMMARY_CHARS {
            continue;
        }

        if !cand.cjk_spans.is_empty() {
            claimed_cjk_spans.extend(cand.cjk_spans);
            chosen_cjk_phrases.push(cand.phrase.clone());
        }
        for (raw, cap) in parts.iter().zip(formatted) {
            used_tokens.insert((*raw).to_owned());
            chosen_words.push(cap);
        }
        current_chars += added_chars;

        if chosen_words.len() >= 4 {
            break;
        }
    }

    chosen_words
}

/// Generates a concise, Windows-safe `<summary>` segment (up to [`MAX_SUMMARY_CHARS`] characters)
/// directly from transcript text using a zero-VRAM pure-Rust extractive keyphrase scorer.
///
/// Short CJK runs (`<= 6` characters) are preserved intact as whole phrases; longer CJK runs
/// reject overlapping candidate spans so redundant shifted bigrams are never emitted together.
/// Falls back to [`FALLBACK_SUMMARY`] (`"Transcript"`) when the input has no meaningful content
/// or sanitizes to an empty or Windows-reserved device name.
pub fn summarize_for_filename(text: &str) -> String {
    let mut cleaned = String::with_capacity(text.len());
    for line in text.lines() {
        let stripped = strip_speaker_prefix(line);
        if !stripped.is_empty() {
            if !cleaned.is_empty() {
                cleaned.push(' ');
            }
            cleaned.push_str(&stripped);
        }
    }
    let tokens = tokenize_for_summary(&cleaned);
    if tokens.is_empty() {
        return FALLBACK_SUMMARY.to_owned();
    }

    let candidates = score_candidates(&tokens);
    let chosen_words = select_keyphrases(candidates);
    if chosen_words.is_empty() {
        return FALLBACK_SUMMARY.to_owned();
    }

    let joined = truncate_to_summary_limit(&chosen_words.join(" "));
    sanitize_summary_segment(&joined)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;
    use rstest::rstest;

    use crate::storage::{
        WINDOWS_FORBIDDEN_CHARS, build_transcript_filename, is_windows_reserved_name,
        validate_filename,
    };

    use super::*;

    #[rstest]
    #[case(
        "standup_infra",
        "[09:00] Me: Morning team, quick standup update. I finished the Kubernetes ingress migration in staging yesterday.\n[09:01] Remote: Nice, did the TLS certificate renewal pass?\n[09:01] Me: Yes, automated renewal worked cleanly. Today I am fixing the Redis connection pool timeout before Friday's release.\n[09:02] Remote: Sounds good, I will review your pull request right after this call.",
        &["Kubernetes", "Certificate", "Renewal", "Ingress"]
    )]
    #[case(
        "incident_payment",
        "[14:12] Remote: We are seeing elevated 502 errors on the Stripe payment gateway checkout endpoint since 2 PM.\n[14:13] Me: Checking Datadog now. Latency jumped from 120ms to 4 seconds right after the webhook worker deploy.\n[14:14] Remote: Let's roll back the webhook worker deployment immediately and inspect the Postgres lock table.\n[14:15] Me: Rollback triggered. Error rate is dropping back to zero, I will draft the postmortem document.",
        &["Webhook", "Worker"]
    )]
    #[case(
        "arch_review",
        "[11:00] Me: For Audex audio capture we should use native Windows WASAPI loopback and microphone capture via the windows crate.\n[11:01] Remote: What about resampling to 16 kilohertz for ONNX Runtime inference?\n[11:02] Me: We can run rubato on a dedicated OS thread with bounded crossbeam channels so the Win32 Direct2D subtitle overlay never blocks.\n[11:03] Remote: That keeps resident memory under 150 megabytes and guarantees zero raw audio files on disk.",
        &["Audio", "Capture", "Windows"]
    )]
    #[case(
        "product_roadmap",
        "[15:30] Remote: For Q3 enterprise onboarding, customers are asking for single sign-on with Okta SAML and audit log exports.\n[15:31] Me: Audit log CSV export is small, maybe one sprint. Okta SAML plus SCIM provisioning will take three weeks.\n[15:32] Remote: Let's prioritize Okta SAML for the July milestone and move billing invoice customization to August.",
        &["Okta", "Saml"]
    )]
    #[case(
        "bilingual_zh_en",
        "[10:00] Remote: 今天我们讨论一下移动端视频渲染性能优化和内存泄漏的问题。\n[10:01] Me: 我用 profiler 看了一下，Direct2D 纹理缓存没有及时释放，导致长时间会议后显存缓慢增长。\n[10:02] Remote: 好的，那这周先把显存释放和纹理回收机制修好，下周再测端到端延迟。",
        &["显存", "纹理", "释放"]
    )]
    #[case(
        "short_one_liner",
        "[16:45] Remote: Hey quick reminder to send the signed NDA to legal before five o'clock today.",
        &["Reminder", "Nda"]
    )]
    #[case(
        "noisy_fragment",
        "[13:02] Remote: Uh yeah okay um can you hear me? Testing testing one two three.",
        &["Testing"]
    )]
    fn summarizes_all_spike_3_transcript_cases(
        #[case] case_id: &str,
        #[case] transcript: &str,
        #[case] expected_any_terms: &[&str],
    ) {
        let summary = summarize_for_filename(transcript);
        assert!(
            !summary.is_empty() && summary.chars().count() <= MAX_SUMMARY_CHARS,
            "case {case_id}: invalid length in '{summary}'"
        );
        assert!(
            expected_any_terms.iter().any(|term| summary.contains(term)),
            "case {case_id}: expected one of {expected_any_terms:?} in '{summary}'"
        );
        assert!(
            !summary.contains("Remote") && !summary.contains("Overlap"),
            "case {case_id}: leaked speaker prefix into '{summary}'"
        );
        assert!(validate_filename(&summary).is_ok());
    }

    #[rstest]
    #[case("[17:00] Remote: CON")]
    #[case("[17:00] Remote 2 [Overlap]: NUL")]
    #[case("COM1")]
    #[case("LPT9")]
    #[case("")]
    #[case("   ...   ")]
    #[case("[09:00] Me: um uh yeah okay")]
    fn falls_back_to_transcript_on_reserved_or_empty_input(#[case] input: &str) {
        assert_eq!(summarize_for_filename(input), FALLBACK_SUMMARY);
    }

    #[test]
    fn stopwords_tables_are_sorted_and_deduplicated() {
        assert!(
            ENGLISH_STOPWORDS.windows(2).all(|w| w[0] < w[1]),
            "ENGLISH_STOPWORDS must be strictly sorted for binary_search"
        );
        let unique_cjk: HashSet<&str> = CJK_STOPWORDS.iter().copied().collect();
        assert_eq!(
            unique_cjk.len(),
            CJK_STOPWORDS.len(),
            "CJK_STOPWORDS must not contain duplicates"
        );
    }

    #[test]
    fn strips_numbered_remote_and_overlap_prefixes() {
        let summary = summarize_for_filename(
            "[20:31] Remote 2 [Overlap]: Verify Windows installer upgrade path tonight.",
        );
        assert!(!summary.contains("Remote"));
        assert!(!summary.contains("Overlap"));
        assert!(summary.contains("Windows") || summary.contains("Installer"));

        let uppercase_overlap = summarize_for_filename(
            "[20:31] REMOTE 3 [OVERLAP]: Confirm DirectML [OVERLAP] memory budget.",
        );
        assert!(!uppercase_overlap.contains("Remote"));
        assert!(!uppercase_overlap.contains("Overlap"));
        assert!(uppercase_overlap.contains("Directml") || uppercase_overlap.contains("Memory"));
    }

    #[test]
    fn strips_neutral_and_legacy_speaker_prefixes_while_preserving_system_topic_word() {
        // Must strip leading "System:" speaker prefix while keeping "System" in the topic body.
        assert_eq!(
            summarize_for_filename("System: System architecture review"),
            "System Architecture Review"
        );
        assert_eq!(
            summarize_for_filename("[09:00] System: System architecture review"),
            "System Architecture Review"
        );
        assert!(
            !is_english_stopword("system"),
            "'system' must not be in ENGLISH_STOPWORDS"
        );

        let mic = summarize_for_filename("[10:15] Mic: Quarterly budget sync");
        assert!(!mic.contains("Mic"));
        assert_eq!(mic, "Quarterly Budget Sync");

        let speaker_one = summarize_for_filename("[10:16] Speaker 1: Quarterly roadmap review");
        assert!(!speaker_one.contains("Speaker"));
        assert_eq!(speaker_one, "Quarterly Roadmap Review");

        let speaker_overlap =
            summarize_for_filename("[10:17] Speaker 2 [Overlap]: DirectML memory budget check");
        assert!(!speaker_overlap.contains("Speaker"));
        assert!(!speaker_overlap.contains("Overlap"));
        assert!(speaker_overlap.contains("Directml") && speaker_overlap.contains("Memory"));

        let legacy_me = summarize_for_filename("[10:18] Me: Installer upgrade checklist");
        assert!(!legacy_me.contains("Me"));
        assert_eq!(legacy_me, "Installer Upgrade Checklist");

        let legacy_remote = summarize_for_filename("[10:19] Remote 1: Release notes review");
        assert!(!legacy_remote.contains("Remote"));
        assert_eq!(legacy_remote, "Release Notes Review");

        // Fallback when only speaker prefix and filler remain.
        assert_eq!(
            summarize_for_filename("[10:20] System [Overlap]: um uh okay"),
            FALLBACK_SUMMARY
        );
        assert_eq!(summarize_for_filename("[10:21] Mic: NUL"), FALLBACK_SUMMARY);
    }

    #[rstest]
    #[case("尽量合并", "尽量合并")]
    #[case("[14:32] Me: 尽量合并", "尽量合并")]
    #[case("[09:15] Remote 1: 压力测试", "压力测试")]
    #[case("音频采集", "音频采集")]
    #[case("测试", "测试")]
    #[case("六字短语测试", "六字短语测试")]
    #[case("压力测试，音频采集", "压力测试 音频采集")]
    #[case("我们", FALLBACK_SUMMARY)]
    #[case("[10:00] Me: 可以", FALLBACK_SUMMARY)]
    fn preserves_short_cjk_phrases_intact(#[case] input: &str, #[case] expected: &str) {
        let summary = summarize_for_filename(input);
        assert_eq!(summary, expected);
        assert!(validate_filename(&summary).is_ok());
    }

    fn collect_cjk_runs(text: &str) -> Vec<Vec<char>> {
        let mut runs = Vec::new();
        let mut cur = Vec::new();
        for line in text.lines() {
            let stripped = strip_speaker_prefix(line);
            for ch in stripped.chars() {
                if is_cjk(ch) {
                    cur.push(ch);
                } else if !cur.is_empty() {
                    runs.push(std::mem::take(&mut cur));
                }
            }
            if !cur.is_empty() {
                runs.push(std::mem::take(&mut cur));
            }
        }
        runs
    }

    fn find_all_cjk_spans(runs: &[Vec<char>], phrase: &str) -> Vec<CjkSpan> {
        let needle: Vec<char> = phrase.chars().collect();
        let mut spans = Vec::new();
        if needle.is_empty() {
            return spans;
        }
        for (run_id, run) in runs.iter().enumerate() {
            if run.len() < needle.len() {
                continue;
            }
            for start_char in 0..=run.len() - needle.len() {
                if run[start_char..start_char + needle.len()] == needle[..] {
                    spans.push(CjkSpan {
                        run_id,
                        start_char,
                        end_char: start_char + needle.len(),
                    });
                }
            }
        }
        spans
    }

    #[rstest]
    #[case("今天我们讨论一下移动端视频渲染性能优化和内存泄漏的问题")]
    #[case("这是一个比较长的中文测试句子用于验证不会出现重叠词组")]
    #[case(
        "[10:00] Remote: 今天我们讨论一下移动端视频渲染性能优化和内存泄漏的问题。\n[10:01] Me: 我用 profiler 看了一下，Direct2D 纹理缓存没有及时释放，导致长时间会议后显存缓慢增长。\n[10:02] Remote: 好的，那这周先把显存释放和纹理回收机制修好，下周再测端到端延迟。"
    )]
    #[case("今天讨论音频采集性能，音频采集延迟很低")]
    #[case("纹理缓存及时释放")]
    fn longer_cjk_transcripts_never_emit_overlapping_spans(#[case] transcript: &str) {
        let summary = summarize_for_filename(transcript);
        assert!(
            !summary.is_empty() && summary.chars().count() <= MAX_SUMMARY_CHARS,
            "invalid summary length: '{summary}'"
        );
        assert!(validate_filename(&summary).is_ok());

        let runs = collect_cjk_runs(transcript);
        let cjk_tokens: Vec<&str> = summary
            .split_whitespace()
            .filter(|tok| tok.chars().any(is_cjk))
            .collect();
        assert!(
            !cjk_tokens.is_empty(),
            "expected at least one CJK token in '{summary}'"
        );

        for (i, tok_a) in cjk_tokens.iter().enumerate() {
            let spans_a = find_all_cjk_spans(&runs, tok_a);
            for tok_b in &cjk_tokens[i + 1..] {
                assert!(
                    !tok_a.contains(tok_b) && !tok_b.contains(tok_a),
                    "overlapping CJK substrings '{tok_a}' and '{tok_b}' in '{summary}'"
                );
                let spans_b = find_all_cjk_spans(&runs, tok_b);
                for sa in &spans_a {
                    for sb in &spans_b {
                        assert!(
                            !sa.overlaps(*sb),
                            "overlapping CJK source spans for '{tok_a}' ({sa:?}) and '{tok_b}' ({sb:?}) in '{summary}'"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn repeated_long_cjk_phrase_rejects_shifted_middle_bigram() {
        let summary = summarize_for_filename("今天讨论音频采集性能，音频采集延迟很低");
        assert!(
            summary.contains("音频") && summary.contains("采集"),
            "expected non-overlapping repeated terms in '{summary}'"
        );
        assert!(
            !summary.contains("频采"),
            "shifted overlapping bigram '频采' must not appear in '{summary}'"
        );
    }

    proptest! {
        #[test]
        fn summarizer_always_produces_valid_bounded_filename(input in ".*") {
            let summary = summarize_for_filename(&input);
            prop_assert!(!summary.is_empty());
            prop_assert!(summary.chars().count() <= MAX_SUMMARY_CHARS);
            prop_assert!(!summary.contains('/'));
            prop_assert!(!summary.contains('\\'));
            prop_assert!(!summary.contains(".."));
            prop_assert!(!summary.ends_with('.'));
            prop_assert!(!summary.ends_with(' '));
            prop_assert!(!summary.chars().any(|c| c.is_control() || WINDOWS_FORBIDDEN_CHARS.contains(&c)));
            prop_assert!(!is_windows_reserved_name(&summary));
            prop_assert!(validate_filename(&summary).is_ok());

            let dt: jiff::ZonedDateTime = "2026-12-25T20:31:00+00:00[UTC]".parse().expect("dt");
            let full = build_transcript_filename(&dt, &summary, 1);
            prop_assert!(validate_filename(&full).is_ok());
        }
    }
}
