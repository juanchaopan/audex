//! Model-agnostic non-speech artifact and degenerate repetition loop detection.
//!
//! Operates strictly on text structure (balanced non-speech tag brackets, punctuation/musical
//! symbols, consecutive identical tokens, dominant repeating n-grams, and extreme token-diversity
//! collapse) without any hardcoded per-model phrase blacklists.

use std::collections::HashSet;
use std::hash::Hash;

/// Minimum consecutive identical word tokens considered a degenerate loop.
const MIN_CONSECUTIVE_IDENTICAL_WORDS: usize = 4;

/// Minimum consecutive identical CJK/Kana/Hangul characters considered a degenerate loop.
const MIN_CONSECUTIVE_IDENTICAL_CJK_CHARS: usize = 6;

/// Minimum consecutive repetitions of a multi-token n-gram required to flag a loop.
const MIN_NGRAM_REPETITIONS: usize = 3;

/// Word n-gram length bounds (`2..=8` words).
const MIN_WORD_NGRAM_LEN: usize = 2;
const MAX_WORD_NGRAM_LEN: usize = 8;

/// CJK/Kana/Hangul span length bounds (`2..=12` characters).
const MIN_CJK_NGRAM_LEN: usize = 2;
const MAX_CJK_NGRAM_LEN: usize = 12;

/// Minimum total words before extreme token-diversity collapse (`unique / total <= 0.25`) triggers.
const MIN_WORDS_FOR_DIVERSITY_COLLAPSE: usize = 12;

/// Minimum total CJK/Kana/Hangul characters before character-diversity collapse (`<= 0.25`) triggers.
const MIN_CJK_FOR_DIVERSITY_COLLAPSE: usize = 18;

const fn is_musical_note(ch: char) -> bool {
    matches!(ch, '♩' | '♪' | '♫' | '♬' | '♭' | '♮' | '♯' | '🎵' | '🎶')
}

const fn is_non_speech_punctuation(ch: char) -> bool {
    if ch.is_ascii_punctuation() {
        return true;
    }
    matches!(
        ch,
        '\u{00A1}'
            | '\u{00AB}'
            | '\u{00B7}'
            | '\u{00BB}'
            | '\u{00BF}'
            | '\u{2000}'..='\u{206F}'
            | '\u{3000}'..='\u{3004}'
            | '\u{3008}'..='\u{303F}'
            | '\u{30A0}'
            | '\u{30FB}'
            | '\u{FE10}'..='\u{FE1F}'
            | '\u{FE30}'..='\u{FE6B}'
            | '\u{FF01}'..='\u{FF0F}'
            | '\u{FF1A}'..='\u{FF20}'
            | '\u{FF3B}'..='\u{FF40}'
            | '\u{FF5B}'..='\u{FF65}'
    )
}

const fn is_cjk_kana_hangul(ch: char) -> bool {
    matches!(
        ch,
        '\u{1100}'..='\u{11FF}'
            | '\u{3041}'..='\u{3096}'
            | '\u{30A1}'..='\u{30FA}'
            | '\u{30FC}'
            | '\u{3130}'..='\u{318F}'
            | '\u{31F0}'..='\u{31FF}'
            | '\u{3400}'..='\u{4DBF}'
            | '\u{4E00}'..='\u{9FFF}'
            | '\u{AC00}'..='\u{D7A3}'
            | '\u{F900}'..='\u{FAFF}'
            | '\u{FF66}'..='\u{FF9D}'
            | '\u{20000}'..='\u{2A6DF}'
            | '\u{2A700}'..='\u{2EBEF}'
            | '\u{30000}'..='\u{323AF}'
    )
}

const fn closing_bracket_for(open: char) -> Option<char> {
    match open {
        '[' => Some(']'),
        '(' => Some(')'),
        '（' => Some('）'),
        '【' => Some('】'),
        _ => None,
    }
}

/// Attempts to consume a balanced bracketed tag starting at `rest` (e.g., `[...]`, `(...)`,
/// `（...）`, `【...】`, or `<|...|>`), returning the remaining slice after the closing delimiter.
fn consume_balanced_tag(rest: &str) -> Option<&str> {
    if let Some(after_open) = rest.strip_prefix("<|") {
        let close_offset = after_open.find("|>")?;
        return Some(&after_open[close_offset + 2..]);
    }

    let open = rest.chars().next()?;
    let close = closing_bracket_for(open)?;
    let mut depth = 0_usize;

    for (idx, ch) in rest.char_indices() {
        if ch == open {
            depth = depth.saturating_add(1);
        } else if ch == close {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(&rest[idx + ch.len_utf8()..]);
            }
        }
    }

    None
}

/// Returns `true` if `text` is empty or consists solely of whitespace, ASCII/Unicode punctuation,
/// musical notes (`♪`, `♫`, `♬`, `♩`), and balanced bracketed/parenthesized/special non-speech
/// tags (`[...]`, `(...)`, `（...）`, `【...】`, `<|...|>`).
///
/// Returns `false` if any real spoken word or alphanumeric character exists outside those tags.
pub fn is_standalone_non_speech_artifact(text: &str) -> bool {
    let mut rest = text.trim();
    if rest.is_empty() {
        return true;
    }

    while !rest.is_empty() {
        if let Some(after_tag) = consume_balanced_tag(rest) {
            rest = after_tag;
            continue;
        }

        let Some(ch) = rest.chars().next() else {
            break;
        };

        if ch.is_whitespace() || is_musical_note(ch) || is_non_speech_punctuation(ch) {
            rest = &rest[ch.len_utf8()..];
            continue;
        }

        return false;
    }

    true
}

fn tokenize_words(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut chars = text.chars().peekable();

    while let Some(ch) = chars.next() {
        if ch.is_alphanumeric() {
            for lower in ch.to_lowercase() {
                current.push(lower);
            }
        } else if matches!(ch, '\'' | '\u{2019}') {
            if !current.is_empty() && chars.peek().is_some_and(|next| next.is_alphanumeric()) {
                current.push('\'');
            } else if !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }

    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

fn has_consecutive_identical_run<T: PartialEq>(items: &[T], min_run: usize) -> bool {
    if items.len() < min_run || min_run <= 1 {
        return items.len() >= min_run && min_run > 0;
    }

    let mut run = 1_usize;
    for pair in items.windows(2) {
        if pair[0] == pair[1] {
            run += 1;
            if run >= min_run {
                return true;
            }
        } else {
            run = 1;
        }
    }
    false
}

/// Returns `true` when any consecutive repetition of an n-gram of length `min_n..=max_n`
/// repeats at least `min_reps` times consecutively and covers at least `60%` of `items`.
fn has_dominant_ngram_repetition<T: PartialEq>(
    items: &[T],
    min_n: usize,
    max_n: usize,
    min_reps: usize,
) -> bool {
    let total = items.len();
    let max_possible_n = (total / min_reps).min(max_n);
    if max_possible_n < min_n {
        return false;
    }

    for n in min_n..=max_possible_n {
        let limit = total - n * min_reps;
        for start in 0..=limit {
            let pattern = &items[start..start + n];
            if &items[start + n..start + 2 * n] != pattern {
                continue;
            }
            let mut reps = 2_usize;
            while start + (reps + 1) * n <= total
                && &items[start + reps * n..start + (reps + 1) * n] == pattern
            {
                reps += 1;
            }
            // Coverage >= 60% checked with exact integer math: (reps * n) / total >= 3 / 5.
            if reps >= min_reps && (reps * n).saturating_mul(5) >= total.saturating_mul(3) {
                return true;
            }
        }
    }
    false
}

fn has_extreme_diversity_collapse<T: Eq + Hash>(items: &[T], min_len: usize) -> bool {
    let total = items.len();
    if total < min_len {
        return false;
    }
    let unique = items.iter().collect::<HashSet<_>>().len();
    // unique / total <= 0.25 checked with exact integer math: unique * 4 <= total.
    unique.saturating_mul(4) <= total
}

/// Returns `true` if `text` exhibits a generic, model-agnostic degenerate repetition loop
/// across word tokens or CJK/Kana/Hangul characters.
///
/// Preserves normal short or emphatic human speech such as `"Yes"`, `"no, no"`,
/// `"wait, wait, what did you say?"`, `"go go go"`, `"好，好"`, `"谢谢"`, and `"哈哈哈"`.
pub fn is_degenerate_repetition_loop(text: &str) -> bool {
    let words = tokenize_words(text);
    if has_consecutive_identical_run(&words, MIN_CONSECUTIVE_IDENTICAL_WORDS)
        || has_dominant_ngram_repetition(
            &words,
            MIN_WORD_NGRAM_LEN,
            MAX_WORD_NGRAM_LEN,
            MIN_NGRAM_REPETITIONS,
        )
        || has_extreme_diversity_collapse(&words, MIN_WORDS_FOR_DIVERSITY_COLLAPSE)
    {
        return true;
    }

    let cjk_chars: Vec<char> = text.chars().filter(|&ch| is_cjk_kana_hangul(ch)).collect();
    has_consecutive_identical_run(&cjk_chars, MIN_CONSECUTIVE_IDENTICAL_CJK_CHARS)
        || has_dominant_ngram_repetition(
            &cjk_chars,
            MIN_CJK_NGRAM_LEN,
            MAX_CJK_NGRAM_LEN,
            MIN_NGRAM_REPETITIONS,
        )
        || has_extreme_diversity_collapse(&cjk_chars, MIN_CJK_FOR_DIVERSITY_COLLAPSE)
}

/// Returns `true` when `text` is either a standalone non-speech artifact or a degenerate
/// repetition loop and should be suppressed from subtitles and transcript persistence.
pub fn is_non_speech_or_degenerate_repetition(text: &str) -> bool {
    is_standalone_non_speech_artifact(text) || is_degenerate_repetition_loop(text)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn standalone_non_speech_artifacts_are_detected() {
        let artifacts = [
            "",
            "   \t\n  ",
            "...",
            ".,!?;:—–",
            "。。。？！",
            "♪",
            "♪ ♫ ♬ ♩",
            "[MUSIC]",
            "[BLANK_AUDIO]",
            "(gentle music)",
            "（笑声）",
            "【音乐】",
            "<|nospeech|>",
            "<|BGM|><|Applause|>",
            "[Music] [Applause]",
            "♪ [MUSIC] ♪",
            "(music), (applause)...",
            "[[NESTED_TAG]]",
            "() [] （） 【】 <||>",
        ];

        for sample in artifacts {
            assert!(
                is_standalone_non_speech_artifact(sample),
                "expected standalone non-speech artifact for {sample:?}"
            );
            assert!(is_non_speech_or_degenerate_repetition(sample));
        }
    }

    #[test]
    fn real_speech_with_or_without_tags_is_not_treated_as_non_speech_artifact() {
        let real_speech = [
            "Hello (team)",
            "Yes.",
            "好",
            "OK",
            "Hi",
            "100%",
            "[Music] Hello there",
            "Thanks [applause]",
            "[Unclosed tag text",
            "(unclosed note",
            "<|unclosed speech",
            "A",
        ];

        for sample in real_speech {
            assert!(
                !is_standalone_non_speech_artifact(sample),
                "real speech must not be classified as non-speech artifact: {sample:?}"
            );
        }
    }

    #[test]
    fn degenerate_word_and_cjk_repetition_loops_are_detected() {
        let loops = [
            "the the the the",
            "you you you you",
            "Uh the the the the end",
            "Thank you. Thank you. Thank you.",
            "Thank you. Thank you. Thank you. Thank you.",
            "I don't know. I don't know. I don't know.",
            "I don\u{2019}t know! I don't know! I don't know!",
            "Subscribe to the channel. Subscribe to the channel. Subscribe to the channel.",
            "one two three one three two three one two one three two",
            "你好好好好好好",
            "啊啊啊啊啊啊",
            "谢谢观看谢谢观看谢谢观看",
            "请订阅，请订阅，请订阅",
            "ありがとうございます ありがとうございます ありがとうございます",
            "감사합니다 감사합니다 감사합니다",
            "甲乙丙丁甲丙乙丁甲丁乙丙甲乙丁丙甲丙",
        ];

        for sample in loops {
            assert!(
                is_degenerate_repetition_loop(sample),
                "expected degenerate repetition loop for {sample:?}"
            );
            assert!(is_non_speech_or_degenerate_repetition(sample));
        }
    }

    #[test]
    fn normal_short_emphatic_and_multilingual_speech_passes_through() {
        let valid_speech = [
            "Yes",
            "OK",
            "Hi",
            "no, no",
            "yeah, yeah",
            "wait, wait, what did you say?",
            "go go go",
            "好，好",
            "对，对",
            "谢谢",
            "哈哈",
            "哈哈哈",
            "哈哈哈哈",
            "Let's confirm the Q4 release checklist before wrapping up.",
            "I think I think we should ship the build tonight.",
            "We said thank you thank you thank you at the end of the long quarterly engineering review.",
            "今天我们讨论一下音频降噪和实时字幕延迟优化的方案。",
            "DirectML idle VRAM stays at 0 MB after worker shutdown.",
        ];

        for sample in valid_speech {
            assert!(
                !is_non_speech_or_degenerate_repetition(sample),
                "normal human speech must not be suppressed: {sample:?}"
            );
        }
    }

    proptest! {
        #[test]
        fn repeated_word_phrase_three_or_more_times_is_always_flagged(
            w1 in "[a-z]{2,6}",
            w2 in "[a-z]{2,6}",
            reps in 3_usize..=6,
        ) {
            let phrase = format!("{w1} {w2}.");
            let text = std::iter::repeat_n(phrase, reps).collect::<Vec<_>>().join(" ");
            prop_assert!(is_degenerate_repetition_loop(&text));
            prop_assert!(is_non_speech_or_degenerate_repetition(&text));
        }

        #[test]
        fn repeated_cjk_span_three_or_more_times_is_always_flagged(
            c1 in proptest::char::range('\u{4E00}', '\u{4E30}'),
            c2 in proptest::char::range('\u{4E31}', '\u{4E60}'),
            c3 in proptest::char::range('\u{4E61}', '\u{4E90}'),
            reps in 3_usize..=6,
        ) {
            let span: String = [c1, c2, c3].into_iter().collect();
            let text = span.repeat(reps);
            prop_assert!(is_degenerate_repetition_loop(&text));
            prop_assert!(is_non_speech_or_degenerate_repetition(&text));
        }

        #[test]
        fn distinct_word_sentences_are_never_flagged_as_loops(
            count in 1_usize..=20,
        ) {
            let sentence = (0..count)
                .map(|i| format!("word{i}"))
                .collect::<Vec<_>>()
                .join(" ");
            prop_assert!(!is_standalone_non_speech_artifact(&sentence));
            prop_assert!(!is_degenerate_repetition_loop(&sentence));
        }

        #[test]
        fn arbitrary_unicode_strings_never_panic(s in "\\PC{0,120}") {
            let artifact = is_standalone_non_speech_artifact(&s);
            let loop_flag = is_degenerate_repetition_loop(&s);
            prop_assert_eq!(is_non_speech_or_degenerate_repetition(&s), artifact || loop_flag);
        }
    }
}
