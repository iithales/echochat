use std::collections::VecDeque;

// 保留未成句的文字；网络分包的位置不决定朗读断句的位置。
#[derive(Default)]
pub(crate) struct SpeechText {
    pending: VecDeque<char>,
}

impl SpeechText {
    pub(crate) fn push(&mut self, text: &str) -> Result<(), String> {
        if text.contains('\0') {
            return Err("朗读文字包含无效字符".into());
        }
        if self.pending.len() + text.chars().count() > 100_000 {
            return Err("待朗读文字过多，请停止后缩短问题再试".into());
        }
        self.pending.extend(text.chars());
        Ok(())
    }

    // 后续优先完整句子；较长句子可以在逗号处分开，长度上限只作兜底。
    pub(crate) fn take(&mut self, finished: bool, idle: bool) -> Option<String> {
        self.take_with_limits(16, 32, 80, finished, idle)
    }

    // 首段可以在完整短语后提前开始，但不再每 12 字强制截断。
    pub(crate) fn take_opening(&mut self, finished: bool, idle: bool) -> Option<String> {
        // 完整短句（如“可以。”）不应为了凑满 8 字一直等待后面的解释。
        // 逗号仍需至少 6 字，避免把每个小停顿都切成独立语音。
        self.take_with_limits(1, 6, 32, finished, idle)
    }

    // One answer is one acoustic sequence. Wait only for text completion;
    // the native worker still streams PCM while synthesizing this text.
    pub(crate) fn take_complete(&mut self, finished: bool) -> Option<String> {
        if !finished || self.pending.is_empty() {
            return None;
        }
        Some(self.pending.drain(..).collect())
    }

    fn take_with_limits(
        &mut self,
        minimum: usize,
        phrase_minimum: usize,
        maximum: usize,
        finished: bool,
        idle: bool,
    ) -> Option<String> {
        let mut boundary = None;
        let mut soft = None;
        let mut idle_boundary = None;
        for (i, &c) in self.pending.iter().take(maximum).enumerate() {
            let length = i + 1;
            let sentence = matches!(c, '。' | '！' | '？' | '!' | '?' | '；' | ';' | '\n')
                || (c == '.'
                    && self
                        .pending
                        .get(i + 1)
                        .map_or(finished || idle, |n| n.is_whitespace()));
            let phrase = matches!(c, '，' | ',' | '：' | ':');
            if sentence || (phrase && length >= minimum) {
                idle_boundary = Some(length);
            }
            if (sentence && length >= minimum) || (phrase && length >= phrase_minimum) {
                boundary = Some(length);
                break;
            }
            // 超长句优先回退到已有标点或单词间空格，避免在词中间截断。
            if (sentence || phrase || c.is_whitespace()) && length >= minimum {
                soft = Some(length);
            }
        }
        let end = boundary.or_else(|| {
            if self.pending.len() >= maximum {
                Some(soft.unwrap_or(maximum))
            } else if finished && !self.pending.is_empty() {
                Some(self.pending.len())
            } else if idle {
                // 网络暂时没有新文字时，只放行完整的句子/短语，不切残句。
                idle_boundary.filter(|&end| end == self.pending.len())
            } else {
                None
            }
        })?;
        Some(self.pending.drain(..end).collect())
    }

    pub(crate) fn clear(&mut self) {
        self.pending.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_short_opening_does_not_wait_for_more_text_or_idle() {
        let mut text = SpeechText::default();
        text.push("可以。").unwrap();
        assert_eq!(text.take_opening(false, false).as_deref(), Some("可以。"));
        text.push("先，").unwrap();
        assert!(text.take_opening(false, false).is_none());
        text.push("把问题说明白，后续内容").unwrap();
        assert_eq!(
            text.take_opening(false, false).as_deref(),
            Some("先，把问题说明白，")
        );
        assert_eq!(text.take(true, false).as_deref(), Some("后续内容"));
    }

    #[test]
    fn streams_first_sentence_before_eof_and_preserves_unicode_tail() {
        let first = "你好，接下来介绍如何让语音更流畅。";
        let mut text = SpeechText::default();
        for c in first.chars() {
            text.push(&c.to_string()).unwrap();
        }
        assert_eq!(text.take(false, false).as_deref(), Some(first));
        text.push("还有🙂没有标点的结尾").unwrap();
        assert!(text.take(false, false).is_none());
        assert_eq!(
            text.take(true, false).as_deref(),
            Some("还有🙂没有标点的结尾")
        );
        assert!(text.take(true, false).is_none());
    }

    #[test]
    fn arbitrary_fragments_do_not_lose_duplicate_or_reorder_text() {
        let original = format!(
            "好的。数值是 3.14，{}最后一句。",
            "中文🙂没有标点".repeat(40)
        );
        let mut text = SpeechText::default();
        let mut chunks = Vec::new();
        for c in original.chars() {
            text.push(&c.to_string()).unwrap();
            while let Some(chunk) = if chunks.is_empty() {
                text.take_opening(false, false)
            } else {
                text.take(false, false)
            } {
                chunks.push(chunk);
            }
        }
        while let Some(chunk) = text.take(true, false) {
            chunks.push(chunk);
        }
        assert_eq!(chunks.concat(), original);
        assert!(chunks[0].chars().count() <= 48);
        assert!(chunks.iter().all(|s| s.chars().count() <= 80));
        assert!(chunks.iter().any(|s| s.contains("3.14")));
    }

    #[test]
    fn short_sentence_flushes_on_idle_and_cancel_discards_tail() {
        let mut text = SpeechText::default();
        text.push("好的。").unwrap();
        assert!(text.take(false, false).is_none());
        assert_eq!(text.take(false, true).as_deref(), Some("好的。"));
        text.push("未朗读部分").unwrap();
        text.clear();
        assert!(text.take(true, true).is_none());
        assert!(text.push("无效\0文字").is_err());
        assert!(text.push(&"字".repeat(100_001)).is_err());
    }

    #[test]
    fn idle_does_not_split_tiny_openings_when_more_text_is_already_queued() {
        let mut text = SpeechText::default();
        text.push("好的。可以。接下来我会介绍如何让语音播放更加连贯，后面还有内容。")
            .unwrap();
        let first = text.take(true, true).unwrap();
        assert!(first.starts_with("好的。可以。"));
        assert!(first.chars().count() >= 12);
    }

    #[test]
    fn opening_arrives_early_without_losing_the_rest_of_the_sentence() {
        let original = "我们可以这样做，首先提前加载语音模型，然后边生成边播放。";
        let mut text = SpeechText::default();
        let mut spoken = String::new();
        let mut opening = None;
        for c in original.chars() {
            text.push(&c.to_string()).unwrap();
            if opening.is_none() {
                if let Some(chunk) = text.take_opening(false, false) {
                    spoken.push_str(&chunk);
                    opening = Some(chunk);
                }
            }
        }
        assert_eq!(opening.as_deref(), Some("我们可以这样做，"));
        while let Some(chunk) = text.take(true, false) {
            spoken.push_str(&chunk);
        }
        assert_eq!(spoken, original);
    }

    #[test]
    fn unpunctuated_opening_is_bounded_and_a_short_answer_can_flush() {
        let mut text = SpeechText::default();
        text.push("一二三四五六七八九十一二三四五六").unwrap();
        assert!(text.take_opening(false, false).is_none());
        text.push("，").unwrap();
        assert_eq!(
            text.take_opening(false, false).as_deref(),
            Some("一二三四五六七八九十一二三四五六，")
        );
        text.push(&"字".repeat(60)).unwrap();
        assert_eq!(text.take_opening(false, false).unwrap().chars().count(), 32);
        text.clear();
        text.push("你好。").unwrap();
        assert_eq!(text.take_opening(false, true).as_deref(), Some("你好。"));
    }

    #[test]
    fn later_text_keeps_a_complete_sentence_across_small_network_fragments() {
        let sentence =
            "首先提前加载语音模型，然后按完整的自然分句生成声音，让每个词语的重音和语调保持连贯。";
        let mut text = SpeechText::default();
        let mut chunks = Vec::new();
        for c in sentence.chars() {
            text.push(&c.to_string()).unwrap();
            if let Some(chunk) = text.take(false, false) {
                chunks.push(chunk);
            }
        }
        assert_eq!(chunks, vec![sentence.to_string()]);
    }

    #[test]
    fn idle_does_not_cut_an_unfinished_phrase_and_long_english_uses_word_boundaries() {
        let mut text = SpeechText::default();
        text.push("接下来我们会详细介绍如何让语音播放更加").unwrap();
        assert!(text.take(false, true).is_none());
        text.push("连贯自然。").unwrap();
        assert_eq!(
            text.take(false, false).as_deref(),
            Some("接下来我们会详细介绍如何让语音播放更加连贯自然。")
        );
        let english = "Natural speech should preserve complete words and phrases even when a long sentence needs to be divided into smaller parts";
        text.push(english).unwrap();
        let first = text.take(false, false).unwrap();
        assert!(first.ends_with(' '));
        let tail = text.take(true, false).unwrap();
        assert_eq!(first + &tail, english);
        text.push("This unfinished statement still needs ").unwrap();
        assert!(text.take(false, true).is_none());
    }
}
