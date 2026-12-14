//! Pure-Rust zero-VRAM extractive keyphrase summarizer for safe transcript filenames.

use std::collections::{HashMap, HashSet};

use super::{is_windows_reserved_name, sanitize_filename_segment};

/// Maximum character length of the generated `<summary>` filename segment.
pub const MAX_SUMMARY_CHARS: usize = 48;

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
    "因为", "所以", "一下", "如果", "没有", "还是", "什么",
];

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

fn strip_speaker_prefix(line: &str) -> String {
    let mut rest = strip_leading_timestamp(line);
    if let Some(colon_idx) = rest.find(':') {
        let candidate = rest[..colon_idx].trim();
        let without_overlap = candidate
            .strip_suffix("[Overlap]")
            .or_else(|| candidate.strip_suffix("[overlap]"))
            .map_or(candidate, str::trim);

        let is_speaker_label = without_overlap.eq_ignore_ascii_case("me")
            || without_overlap.eq_ignore_ascii_case("remote")
            || without_overlap
                .strip_prefix("Remote ")
                .or_else(|| without_overlap.strip_prefix("remote "))
                .is_some_and(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()))
            || (without_overlap.is_empty() && candidate.eq_ignore_ascii_case("[Overlap]"));

        if is_speaker_label {
            rest = rest[colon_idx + 1..].trim_start();
        }
    }

    rest.replace("[Overlap]", " ").replace("[overlap]", " ")
}

fn push_cjk_ngrams(run: &str, out: &mut Vec<String>) {
    let chars: Vec<char> = run.chars().collect();
    if chars.len() <= 2 {
        if !CJK_STOPWORDS.contains(&run) {
            out.push(run.to_owned());
        }
        return;
    }
    for window in chars.windows(2) {
        let bigram: String = window.iter().collect();
        if !CJK_STOPWORDS.contains(&bigram.as_str()) {
            out.push(bigram);
        }
    }
}

fn tokenize_for_summary(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut cjk_run = String::new();

    for ch in text.chars() {
        if is_cjk(ch) {
            if !cur.is_empty() {
                tokens.push(cur.to_lowercase());
                cur.clear();
            }
            cjk_run.push(ch);
        } else if ch.is_alphanumeric() || ch == '-' {
            if !cjk_run.is_empty() {
                push_cjk_ngrams(&cjk_run, &mut tokens);
                cjk_run.clear();
            }
            cur.push(ch);
        } else {
            if !cur.is_empty() {
                tokens.push(cur.to_lowercase());
                cur.clear();
            }
            if !cjk_run.is_empty() {
                push_cjk_ngrams(&cjk_run, &mut tokens);
                cjk_run.clear();
            }
        }
    }
    if !cur.is_empty() {
        tokens.push(cur.to_lowercase());
    }
    if !cjk_run.is_empty() {
        push_cjk_ngrams(&cjk_run, &mut tokens);
    }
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

/// Generates a concise, Windows-safe `<summary>` segment (up to [`MAX_SUMMARY_CHARS`] characters)
/// directly from transcript text using a zero-VRAM pure-Rust extractive keyphrase scorer.
///
/// Falls back to [`FALLBACK_SUMMARY`] (`"Transcript"`) when the input has no meaningful content
/// or sanitizes to an empty or Windows-reserved device name.
pub fn summarize_for_filename(text: &str) -> String {
    let stops: HashSet<&'static str> = ENGLISH_STOPWORDS.iter().copied().collect();
    let cleaned_lines: Vec<String> = text.lines().map(strip_speaker_prefix).collect();
    let cleaned = cleaned_lines.join(" ");
    let tokens = tokenize_for_summary(&cleaned);
    if tokens.is_empty() {
        return FALLBACK_SUMMARY.to_owned();
    }

    let total = f64::from(u32::try_from(tokens.len().max(1)).unwrap_or(u32::MAX));
    let mut unigram_score: HashMap<String, (f64, usize)> = HashMap::new();
    let mut bigram_score: HashMap<String, (f64, usize)> = HashMap::new();

    for (idx, tok) in tokens.iter().enumerate() {
        let trimmed = tok.trim_matches('-');
        let is_cjk_tok = trimmed.chars().any(is_cjk);
        let char_len = trimmed.chars().count();
        if (!is_cjk_tok && char_len < 3) || stops.contains(trimmed) {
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
            .or_insert((0.0, idx));
        entry.0 += pos_weight * len_weight;
    }

    for idx in 0..tokens.len().saturating_sub(1) {
        let first = tokens[idx].trim_matches('-');
        let second = tokens[idx + 1].trim_matches('-');
        if first.is_empty()
            || second.is_empty()
            || stops.contains(first)
            || stops.contains(second)
            || first.chars().any(is_cjk)
            || second.chars().any(is_cjk)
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

    let mut candidates: Vec<(String, f64, usize)> =
        Vec::with_capacity(bigram_score.len() + unigram_score.len());
    for (phrase, &(score, first_pos)) in &bigram_score {
        let mut parts = phrase.split(' ');
        let boost_a = parts
            .next()
            .and_then(|p| unigram_score.get(p))
            .map_or(0.0, |v| v.0 * 0.25);
        let boost_b = parts
            .next()
            .and_then(|p| unigram_score.get(p))
            .map_or(0.0, |v| v.0 * 0.25);
        candidates.push((phrase.clone(), score + boost_a + boost_b, first_pos));
    }
    for (word, &(score, first_pos)) in &unigram_score {
        candidates.push((word.clone(), score, first_pos));
    }

    candidates.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.0.cmp(&b.0))
    });

    let mut chosen_words: Vec<String> = Vec::new();
    let mut used_tokens: HashSet<String> = HashSet::new();
    let mut current_chars = 0_usize;

    for (cand, _, _) in candidates {
        let parts: Vec<&str> = cand.split(' ').collect();
        if parts.iter().any(|p| used_tokens.contains(*p)) {
            continue;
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

        for (raw, cap) in parts.iter().zip(formatted) {
            used_tokens.insert((*raw).to_owned());
            chosen_words.push(cap);
        }
        current_chars += added_chars;

        if chosen_words.len() >= 4 {
            break;
        }
    }

    if chosen_words.is_empty() {
        return FALLBACK_SUMMARY.to_owned();
    }

    let raw_joined = truncate_to_summary_limit(&chosen_words.join(" "));
    if raw_joined.is_empty() || is_windows_reserved_name(&raw_joined) {
        return FALLBACK_SUMMARY.to_owned();
    }

    let sanitized = truncate_to_summary_limit(&sanitize_filename_segment(&raw_joined));
    if sanitized.is_empty() || is_windows_reserved_name(&sanitized) {
        FALLBACK_SUMMARY.to_owned()
    } else {
        sanitized
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;
    use rstest::rstest;

    use crate::storage::{WINDOWS_FORBIDDEN_CHARS, build_transcript_filename, validate_filename};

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
    fn strips_numbered_remote_and_overlap_prefixes() {
        let summary = summarize_for_filename(
            "[20:31] Remote 2 [Overlap]: Verify Windows installer upgrade path tonight.",
        );
        assert!(!summary.contains("Remote"));
        assert!(!summary.contains("Overlap"));
        assert!(summary.contains("Windows") || summary.contains("Installer"));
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
