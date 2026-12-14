//! Zero-dependency incremental JSON / JSON-Schema constraint state machine and OpenAI `logit_bias`
//! processor for structured decoding.

use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use tokenizers::Tokenizer;

/// OpenAI-compatible `logit_bias` map (`token_id -> additive bias in [-100.0, 100.0]`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LogitBiasMap {
    biases: BTreeMap<usize, f32>,
}

impl LogitBiasMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.biases.is_empty()
    }

    pub fn insert(&mut self, token_id: usize, bias: f32) -> Result<(), String> {
        if !bias.is_finite() || !(-100.0..=100.0).contains(&bias) {
            return Err(format!("logit_bias {bias} must be finite and in [-100, 100]"));
        }
        self.biases.insert(token_id, bias);
        Ok(())
    }

    /// Parse an OpenAI `"logit_bias": {"123": -100, "456": 2.5}` JSON object.
    pub fn from_json(value: &Value) -> Result<Self, String> {
        let Some(map) = value.as_object() else {
            return Err("logit_bias must be a JSON object".into());
        };
        let mut out = Self::new();
        for (key, raw_bias) in map {
            let token_id = key
                .parse::<usize>()
                .map_err(|_| format!("logit_bias key {key:?} must be a non-negative token ID"))?;
            let bias = raw_bias
                .as_f64()
                .ok_or_else(|| format!("logit_bias[{key:?}] must be a number"))? as f32;
            out.insert(token_id, bias)?;
        }
        Ok(out)
    }

    /// Apply biases in-place to a `[vocab_size]` logits slice (`-100` clamps to `-inf`).
    pub fn apply(&self, logits: &mut [f32]) {
        for (&token_id, &bias) in &self.biases {
            if let Some(slot) = logits.get_mut(token_id)
                && slot.is_finite()
            {
                if bias <= -100.0 {
                    *slot = f32::NEG_INFINITY;
                } else {
                    *slot += bias;
                }
            }
        }
    }
}

/// Root constraint derived from OpenAI `response_format`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JsonRootKind {
    AnyValue,
    Object,
    Array,
}

/// Lightweight structural specification extracted from an OpenAI `response_format` payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonSchemaSpec {
    pub name: Option<String>,
    pub root: JsonRootKind,
    pub required_keys: BTreeSet<String>,
    pub allowed_keys: Option<BTreeSet<String>>,
    pub max_depth: usize,
}

impl Default for JsonSchemaSpec {
    fn default() -> Self {
        Self {
            name: None,
            root: JsonRootKind::Object,
            required_keys: BTreeSet::new(),
            allowed_keys: None,
            max_depth: 64,
        }
    }
}

impl JsonSchemaSpec {
    /// Parse OpenAI `response_format` (`{"type": "text" | "json_object" | "json_schema", ...}`).
    /// Returns `Ok(None)` when `type == "text"`.
    pub fn from_openai_response_format(value: &Value) -> Result<Option<Self>, String> {
        let Some(kind) = value.get("type").and_then(Value::as_str) else {
            return Err("response_format.type must be a string".into());
        };
        match kind {
            "text" => Ok(None),
            "json_object" => Ok(Some(Self::default())),
            "json_schema" => {
                let Some(wrapper) = value.get("json_schema").and_then(Value::as_object) else {
                    return Err("response_format.json_schema must be an object".into());
                };
                let name = wrapper
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::to_string);
                let mut spec = Self {
                    name,
                    ..Self::default()
                };
                if let Some(schema) = wrapper.get("schema") {
                    match schema.get("type").and_then(Value::as_str) {
                        Some("object") | None => spec.root = JsonRootKind::Object,
                        Some("array") => spec.root = JsonRootKind::Array,
                        Some(_) => spec.root = JsonRootKind::AnyValue,
                    }
                    if let Some(req) = schema.get("required").and_then(Value::as_array) {
                        for item in req {
                            if let Some(key) = item.as_str() {
                                spec.required_keys.insert(key.to_string());
                            }
                        }
                    }
                    if schema.get("additionalProperties") == Some(&Value::Bool(false))
                        && let Some(props) = schema.get("properties").and_then(Value::as_object)
                    {
                        spec.allowed_keys = Some(props.keys().cloned().collect());
                    }
                }
                Ok(Some(spec))
            }
            other => Err(format!("unsupported response_format.type {other:?}")),
        }
    }

    ///Validate a finished JSON payload against this structural schema specification.
    pub fn validate_value(&self, text: &str) -> Result<Value, String> {
        let parsed: Value =
            serde_json::from_str(text).map_err(|e| format!("invalid JSON output: {e}"))?;
        match (&self.root, &parsed) {
            (JsonRootKind::Object, Value::Object(map)) => {
                for req in &self.required_keys {
                    if !map.contains_key(req) {
                        return Err(format!("missing required JSON property {req:?}"));
                    }
                }
                if let Some(allowed) = &self.allowed_keys {
                    for key in map.keys() {
                        if !allowed.contains(key) {
                            return Err(format!("disallowed additional JSON property {key:?}"));
                        }
                    }
                }
            }
            (JsonRootKind::Object, _) => return Err("expected root JSON object".into()),
            (JsonRootKind::Array, Value::Array(_)) => {}
            (JsonRootKind::Array, _) => return Err("expected root JSON array".into()),
            (JsonRootKind::AnyValue, _) => {}
        }
        Ok(parsed)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ContainerFrame {
    Object { seen_keys: BTreeSet<String>, is_root: bool },
    Array,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Expect {
    Value,
    ObjectKeyOrEnd,
    ObjectKey,
    Colon,
    AfterValue,
    Done,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Lexer {
    None,
    InString {
        is_key: bool,
        escaped: bool,
        unicode_remaining: u8,
        buffer: String,
    },
    Keyword {
        target: &'static [u8],
        index: usize,
    },
    Number(NumPhase),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumPhase {
    Minus,
    LeadingZero,
    IntDigits,
    Dot,
    FracDigits,
    ExpSignOrDigit,
    ExpDigitRequired,
    ExpDigits,
}

/// Incremental pushdown JSON validator capable of testing candidate token substrings in `O(len)`
/// without re-parsing the prefix generated so far.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonGrammarState {
    spec: JsonSchemaSpec,
    stack: Vec<ContainerFrame>,
    expect: Expect,
    lexer: Lexer,
    started: bool,
}

impl JsonGrammarState {
    pub fn new(spec: JsonSchemaSpec) -> Self {
        Self {
            spec,
            stack: Vec::new(),
            expect: Expect::Value,
            lexer: Lexer::None,
            started: false,
        }
    }

    /// True once a syntactically & structurally valid root JSON value has finished.
    pub fn is_complete(&self) -> bool {
        if !self.stack.is_empty() {
            return false;
        }
        match self.lexer {
            Lexer::None => self.expect == Expect::Done,
            Lexer::Number(
                NumPhase::LeadingZero
                | NumPhase::IntDigits
                | NumPhase::FracDigits
                | NumPhase::ExpDigits,
            ) => matches!(self.spec.root, JsonRootKind::AnyValue),
            _ => false,
        }
    }

    /// Advance the automaton by `fragment`. Returns `Err(())` immediately if `fragment` cannot
    /// form a valid continuation of the constrained JSON grammar.
    pub fn advance_str(&mut self, fragment: &str) -> Result<(), ()> {
        for ch in fragment.chars() {
            self.advance_char(ch)?;
        }
        Ok(())
    }

    pub fn advance_char(&mut self, ch: char) -> Result<(), ()> {
        loop {
            match &mut self.lexer {
                Lexer::InString {
                    is_key,
                    escaped,
                    unicode_remaining,
                    buffer,
                } => {
                    if *unicode_remaining > 0 {
                        if !ch.is_ascii_hexdigit() {
                            return Err(());
                        }
                        *unicode_remaining -= 1;
                        return Ok(());
                    }
                    if *escaped {
                        *escaped = false;
                        match ch {
                            '"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't' => {
                                buffer.push(ch);
                                return Ok(());
                            }
                            'u' => {
                                *unicode_remaining = 4;
                                return Ok(());
                            }
                            _ => return Err(()),
                        }
                    }
                    match ch {
                        '\\' => {
                            *escaped = true;
                            return Ok(());
                        }
                        '"' => {
                            let finished_key = *is_key;
                            let key_text = std::mem::take(buffer);
                            self.lexer = Lexer::None;
                            if finished_key {
                                if let Some(ContainerFrame::Object { seen_keys, is_root }) =
                                    self.stack.last_mut()
                                {
                                    if *is_root
                                        && let Some(allowed) = &self.spec.allowed_keys
                                        && !allowed.contains(&key_text)
                                    {
                                        return Err(());
                                    }
                                    seen_keys.insert(key_text);
                                }
                                self.expect = Expect::Colon;
                            } else {
                                self.finish_scalar_value()?;
                            }
                            return Ok(());
                        }
                        c if (c as u32) < 0x20 => return Err(()),
                        c => {
                            buffer.push(c);
                            return Ok(());
                        }
                    }
                }
                Lexer::Keyword { target, index } => {
                    if !ch.is_ascii() || ch as u8 != target[*index] {
                        return Err(());
                    }
                    *index += 1;
                    if *index == target.len() {
                        self.lexer = Lexer::None;
                        self.finish_scalar_value()?;
                    }
                    return Ok(());
                }
                Lexer::Number(phase) => {
                    let next = match (*phase, ch) {
                        (NumPhase::Minus, '0') => Some(NumPhase::LeadingZero),
                        (NumPhase::Minus, '1'..='9') => Some(NumPhase::IntDigits),
                        (NumPhase::LeadingZero, '.') => Some(NumPhase::Dot),
                        (NumPhase::LeadingZero, 'e' | 'E') => Some(NumPhase::ExpSignOrDigit),
                        (NumPhase::IntDigits, '0'..='9') => Some(NumPhase::IntDigits),
                        (NumPhase::IntDigits, '.') => Some(NumPhase::Dot),
                        (NumPhase::IntDigits, 'e' | 'E') => Some(NumPhase::ExpSignOrDigit),
                        (NumPhase::Dot, '0'..='9') => Some(NumPhase::FracDigits),
                        (NumPhase::FracDigits, '0'..='9') => Some(NumPhase::FracDigits),
                        (NumPhase::FracDigits, 'e' | 'E') => Some(NumPhase::ExpSignOrDigit),
                        (NumPhase::ExpSignOrDigit, '+' | '-') => Some(NumPhase::ExpDigitRequired),
                        (NumPhase::ExpSignOrDigit | NumPhase::ExpDigitRequired | NumPhase::ExpDigits, '0'..='9') => {
                            Some(NumPhase::ExpDigits)
                        }
                        (
                            NumPhase::LeadingZero
                            | NumPhase::IntDigits
                            | NumPhase::FracDigits
                            | NumPhase::ExpDigits,
                            _,
                        ) => None,
                        _ => return Err(()),
                    };
                    if let Some(next_phase) = next {
                        *phase = next_phase;
                        return Ok(());
                    }
                    // Number finished on delimiter `ch`; re-process `ch` in structural mode.
                    self.lexer = Lexer::None;
                    self.finish_scalar_value()?;
                    continue;
                }
                Lexer::None => break,
            }
        }

        if matches!(ch, ' ' | '\t' | '\n' | '\r') {
            return Ok(());
        }

        match self.expect {
            Expect::Value => {
                if !self.started {
                    match (&self.spec.root, ch) {
                        (JsonRootKind::Object, '{') => {}
                        (JsonRootKind::Object, _) => return Err(()),
                        (JsonRootKind::Array, '[') => {}
                        (JsonRootKind::Array, _) => return Err(()),
                        (JsonRootKind::AnyValue, _) => {}
                    }
                }
                let is_root = !self.started;
                self.started = true;
                match ch {
                    '{' => {
                        if self.stack.len() >= self.spec.max_depth {
                            return Err(());
                        }
                        self.stack.push(ContainerFrame::Object {
                            seen_keys: BTreeSet::new(),
                            is_root,
                        });
                        self.expect = Expect::ObjectKeyOrEnd;
                        Ok(())
                    }
                    '[' => {
                        if self.stack.len() >= self.spec.max_depth {
                            return Err(());
                        }
                        if let Some(ContainerFrame::Array) = self.stack.last() {}
                        self.stack.push(ContainerFrame::Array);
                        // Empty array `[]` is handled below if next token is `]`.
                        self.expect = Expect::Value;
                        Ok(())
                    }
                    ']' if matches!(self.stack.last(), Some(ContainerFrame::Array)) => {
                        self.stack.pop();
                        self.finish_scalar_value()
                    }
                    '"' => {
                        self.lexer = Lexer::InString {
                            is_key: false,
                            escaped: false,
                            unicode_remaining: 0,
                            buffer: String::new(),
                        };
                        Ok(())
                    }
                    't' => {
                        self.lexer = Lexer::Keyword {
                            target: b"true",
                            index: 1,
                        };
                        Ok(())
                    }
                    'f' => {
                        self.lexer = Lexer::Keyword {
                            target: b"false",
                            index: 1,
                        };
                        Ok(())
                    }
                    'n' => {
                        self.lexer = Lexer::Keyword {
                            target: b"null",
                            index: 1,
                        };
                        Ok(())
                    }
                    '-' => {
                        self.lexer = Lexer::Number(NumPhase::Minus);
                        Ok(())
                    }
                    '0' => {
                        self.lexer = Lexer::Number(NumPhase::LeadingZero);
                        Ok(())
                    }
                    '1'..='9' => {
                        self.lexer = Lexer::Number(NumPhase::IntDigits);
                        Ok(())
                    }
                    _ => Err(()),
                }
            }
            Expect::ObjectKeyOrEnd => match ch {
                '}' => self.close_object(),
                '"' => {
                    self.lexer = Lexer::InString {
                        is_key: true,
                        escaped: false,
                        unicode_remaining: 0,
                        buffer: String::new(),
                    };
                    Ok(())
                }
                _ => Err(()),
            },
            Expect::ObjectKey => match ch {
                '"' => {
                    self.lexer = Lexer::InString {
                        is_key: true,
                        escaped: false,
                        unicode_remaining: 0,
                        buffer: String::new(),
                    };
                    Ok(())
                }
                _ => Err(()),
            },
            Expect::Colon => {
                if ch == ':' {
                    self.expect = Expect::Value;
                    Ok(())
                } else {
                    Err(())
                }
            }
            Expect::AfterValue => match (self.stack.last(), ch) {
                (Some(ContainerFrame::Object { .. }), ',') => {
                    self.expect = Expect::ObjectKey;
                    Ok(())
                }
                (Some(ContainerFrame::Object { .. }), '}') => self.close_object(),
                (Some(ContainerFrame::Array), ',') => {
                    self.expect = Expect::Value;
                    Ok(())
                }
                (Some(ContainerFrame::Array), ']') => {
                    self.stack.pop();
                    self.finish_scalar_value()
                }
                _ => Err(()),
            },
            Expect::Done => Err(()),
        }
    }

    fn close_object(&mut self) -> Result<(), ()> {
        let Some(ContainerFrame::Object { seen_keys, is_root }) = self.stack.pop() else {
            return Err(());
        };
        if is_root {
            for req in &self.spec.required_keys {
                if !seen_keys.contains(req) {
                    return Err(());
                }
            }
        }
        self.finish_scalar_value()
    }

    fn finish_scalar_value(&mut self) -> Result<(), ()> {
        if self.stack.is_empty() {
            self.expect = Expect::Done;
        } else {
            self.expect = Expect::AfterValue;
        }
        Ok(())
    }
}

/// Pre-decoded vocabulary pieces used to mask invalid JSON continuation tokens in-place.
#[derive(Debug, Clone)]
pub struct TokenConstraintMask {
    pieces: Vec<Option<String>>,
}

impl TokenConstraintMask {
    /// Build a reusable token piece table from `tokenizer` up to `vocab_size`.
    pub fn from_tokenizer(tokenizer: &Tokenizer, vocab_size: usize) -> Self {
        let mut pieces = Vec::with_capacity(vocab_size);
        for id in 0..vocab_size {
            let piece = u32::try_from(id)
                .ok()
                .and_then(|u| tokenizer.decode(&[u], false).ok())
                .filter(|s| !s.is_empty() && !s.contains('\u{FFFD}'));
            pieces.push(piece);
        }
        Self { pieces }
    }

    /// Mask every token in `logits` whose piece cannot legally extend `state`.
    pub fn apply_to_logits(
        &self,
        state: &JsonGrammarState,
        logits: &mut [f32],
        eos_token_ids: &[i32],
    ) {
        let complete = state.is_complete();
        for (id, slot) in logits.iter_mut().enumerate() {
            if !slot.is_finite() {
                continue;
            }
            let is_eos = i32::try_from(id).is_ok_and(|tok| eos_token_ids.contains(&tok));
            if is_eos {
                if !complete {
                    *slot = f32::NEG_INFINITY;
                }
                continue;
            }
            if complete {
                // Only trailing whitespace or EOS is legal once the root value closes.
                let valid = self
                    .pieces
                    .get(id)
                    .and_then(Option::as_deref)
                    .is_some_and(|p| p.chars().all(|c| matches!(c, ' ' | '\t' | '\n' | '\r')));
                if !valid {
                    *slot = f32::NEG_INFINITY;
                }
                continue;
            }
            let Some(Some(piece)) = self.pieces.get(id) else {
                *slot = f32::NEG_INFINITY;
                continue;
            };
            let mut probe = state.clone();
            if probe.advance_str(piece).is_err() {
                *slot = f32::NEG_INFINITY;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn json_grammar_enforces_required_and_allowed_properties() {
        let spec = JsonSchemaSpec::from_openai_response_format(&json!({
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "pop": {"type": "integer"}
                    },
                    "required": ["city"],
                    "additionalProperties": false
                }
            }
        }))
        .unwrap()
        .unwrap();

        let mut ok = JsonGrammarState::new(spec.clone());
        assert!(ok.advance_str("{\"city\": \"Zurich\", \"pop\": 430000}").is_ok());
        assert!(ok.is_complete());
        assert!(spec.validate_value("{\"city\": \"Zurich\", \"pop\": 430000}").is_ok());

        let mut missing_req = JsonGrammarState::new(spec.clone());
        assert!(missing_req.advance_str("{\"pop\": 1}").is_err());

        let mut extra_prop = JsonGrammarState::new(spec);
        assert!(extra_prop.advance_str("{\"unknown\": 1}").is_err());
    }

    #[test]
    fn logit_bias_clamps_ban_and_adds_offsets() {
        let map = LogitBiasMap::from_json(&json!({"0": -100, "2": 1.5})).unwrap();
        let mut logits = vec![3.0_f32, 1.0, 2.0];
        map.apply(&mut logits);
        assert_eq!(logits[0], f32::NEG_INFINITY);
        assert_eq!(logits[1], 1.0);
        assert_eq!(logits[2], 3.5);
    }
}
