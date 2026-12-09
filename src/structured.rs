//! Reading structured (JSON) answers without depending on how one engine happens to format them.
//!
//! The same model, prompt and greedy decoding can come back as `{"a": 1}` from one engine, `{"a":1}` from another, and wrapped in a
//! Markdown code fence from a third (or from the same engine with different settings). The content is the same; the bytes are not. So a
//! caller should never compare answers byte for byte or hand the raw text to a JSON parser: take the payload with [`json_payload`],
//! parse it, and compare values.

/// The JSON payload of a model's answer: the text with surrounding whitespace and one enclosing Markdown code fence (` ``` ` or
/// ` ```json `, any case) removed. Text that is not fenced is returned trimmed and otherwise unchanged; nothing inside the payload is
/// altered, and nothing is guessed (an unclosed fence, or text before or after a fence, is returned trimmed as it is, for the parser to
/// reject).
pub fn json_payload(text: &str) -> &str {
    let t = text.trim();
    let Some(after_open) = t.strip_prefix("```") else {
        return t;
    };
    // the opening fence's line may name a language: ```json
    let Some(newline) = after_open.find('\n') else {
        return t;
    };
    let lang = after_open[..newline].trim();
    if !(lang.is_empty() || lang.eq_ignore_ascii_case("json")) {
        return t;
    }
    match after_open[newline + 1..].trim_end().strip_suffix("```") {
        Some(inner) => inner.trim(),
        None => t,
    }
}

#[cfg(test)]
mod tests {
    use super::json_payload;

    #[test]
    fn unfenced_json_is_returned_trimmed_and_unchanged() {
        assert_eq!(json_payload("  {\"a\": 1}\n"), "{\"a\": 1}");
        assert_eq!(json_payload("[1, 2]"), "[1, 2]");
    }

    #[test]
    fn a_fence_with_or_without_a_language_is_removed() {
        assert_eq!(json_payload("```json\n{\"a\":1}\n```"), "{\"a\":1}");
        assert_eq!(json_payload("```JSON\n{\"a\":1}\n```\n"), "{\"a\":1}");
        assert_eq!(json_payload("```\n{\"a\":1}\n```"), "{\"a\":1}");
        assert_eq!(
            json_payload("\n```json\n  {\"a\": 1}  \n```  "),
            "{\"a\": 1}"
        );
    }

    #[test]
    fn the_same_answer_from_two_engines_parses_to_the_same_value() {
        // seen in practice: one engine fenced the object, the other did not, and spacing differed
        let a = "```json\n{\"device\": \"front_door_lock\", \"action\": \"lock\", \"value\": null}\n```";
        let b = "{\"device\":\"front_door_lock\",\"action\":\"lock\",\"value\":null}";
        let pa: serde_json::Value = serde_json::from_str(json_payload(a)).unwrap();
        let pb: serde_json::Value = serde_json::from_str(json_payload(b)).unwrap();
        assert_eq!(pa, pb);
    }

    #[test]
    fn nothing_is_guessed_when_the_fence_is_not_a_plain_json_fence() {
        // another language, an unclosed fence, text around the fence: returned trimmed, for the parser to reject
        assert_eq!(
            json_payload("```python\nx = 1\n```"),
            "```python\nx = 1\n```"
        );
        assert_eq!(json_payload("```json\n{\"a\":1}"), "```json\n{\"a\":1}");
        assert_eq!(
            json_payload("Here it is: ```json\n{}\n```"),
            "Here it is: ```json\n{}\n```"
        );
        assert_eq!(json_payload("```{\"a\":1}```"), "```{\"a\":1}```");
    }

    #[test]
    fn windows_line_endings_and_spaces_after_the_language_are_handled() {
        assert_eq!(
            json_payload("```json  \r\n{\"a\":1}\r\n```\r\n"),
            "{\"a\":1}"
        );
    }

    #[test]
    fn the_payload_inside_a_fence_is_not_altered() {
        let inner = "{\"code\": \"```\", \"n\": 1}";
        let fenced = format!("```json\n{inner}\n```");
        assert_eq!(json_payload(&fenced), inner);
    }
}
