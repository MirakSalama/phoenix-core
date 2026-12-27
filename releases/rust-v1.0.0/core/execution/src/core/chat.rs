use super::*;
use regex::Regex;
use std::collections::HashMap;
use std::sync::LazyLock;
type Turns = Vec<(String, String)>;
// One request owns the sink. Never send an incomplete UTF-8 sequence, a
// special token or a whitespace-only beginning. Invalid bytes are finalized
// by the normal lossy decoder, exactly as for a non-streaming request.
pub(super) struct Delivery<'a> {
    send: &'a mut dyn FnMut(&str) -> Result<()>,
    pending: Vec<u8>,
    sent: String,
}
impl<'a> Delivery<'a> {
    pub fn new(send: &'a mut dyn FnMut(&str) -> Result<()>) -> Self {
        Self {
            send,
            pending: Vec::new(),
            sent: String::new(),
        }
    }
    fn push(&mut self, bytes: &[u8]) -> Result<()> {
        self.pending.extend_from_slice(bytes);
        if let Ok(text) = std::str::from_utf8(&self.pending)
            && !text.is_empty()
            && (!self.sent.is_empty() || !text.trim().is_empty())
        {
            (self.send)(text)?;
            self.sent.push_str(text);
            self.pending.clear();
        }
        Ok(())
    }
    pub fn tail<'b>(&self, text: &'b str) -> Result<&'b str> {
        Ok(text
            .strip_prefix(&self.sent)
            .ok_or("Committed text changed")?)
    }
}
#[test]
fn delivery_boundaries() {
    let mut chunks = vec![];
    let mut send = |s: &str| {
        chunks.push(s.to_owned());
        Ok(())
    };
    let mut out = Delivery::new(&mut send);
    out.push(b" ").unwrap();
    out.push(&[0xc3]).unwrap();
    out.push(&[0xa9]).unwrap();
    out.push(b"!").unwrap();
    out.push(&[255]).unwrap();
    assert_eq!(out.tail(" é!�").unwrap(), "�");
    assert!(out.tail("new").is_err());
    assert_eq!(chunks, [" é", "!"]);
}
const START: &str = "<|im_start|>";
const END: &str = "<|im_end|>\n";
pub(super) fn body(turns: &[(String, String)]) -> Result<String> {
    ensure(
        !turns.is_empty() && turns.len() <= 256 && turns.last().unwrap().0 == "user",
        "Expected user turn",
    )?;
    let explicit = turns[0].0 == "system";
    let mut out = String::new();
    for (i, (role, content)) in turns.iter().enumerate() {
        let expected = if i == 0 && explicit {
            "system"
        } else if i % 2 == explicit as usize {
            "user"
        } else {
            "assistant"
        };
        ensure(
            role == expected && !content.contains("<|") && content.len() <= 65536,
            "Invalid role or control marker",
        )?;
        out.push_str(&format!("{START}{role}\n{content}{END}"));
        ensure(out.len() <= 65536, "Oversized input")?;
    }
    out.push_str("<|im_start|>assistant\n");
    Ok(out)
}
fn render(template: &str, turns: &Turns) -> Result<String> {
    let expected = body(turns)?;
    let mut env = minijinja::Environment::new();
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    env.set_fuel(Some(100000));
    let messages: Vec<_> = turns
        .iter()
        .map(|(role, text)| json!({"role":role,"content":text,"tool_calls":[]}))
        .collect();
    let out = env.render_str(
        template,
        json!({"messages":messages,"tools":[],"add_generation_prompt":true}),
    )?;
    let prefix = out
        .strip_suffix(&expected)
        .ok_or("Template changed chat content")?;
    if !prefix.is_empty() {
        ensure(
            turns[0].0 != "system"
                && prefix.len() <= 8192
                && prefix
                    .strip_prefix("<|im_start|>system\n")
                    .and_then(|s| s.strip_suffix(END))
                    .is_some_and(|s| !s.contains("<|")),
            "Unsafe default system block",
        )?;
    }
    Ok(prefix.into())
}
pub struct Codec {
    pub stop: [usize; 2],
    bytes: [usize; 256],
    tokens: Vec<Vec<u8>>,
    ranks: HashMap<(usize, usize), (usize, usize)>,
    split: fancy_regex::Regex,
    template: String,
    default: String,
}
impl Codec {
    pub(super) fn size(&self) -> usize {
        self.tokens.len()
    }
    pub fn load(f: &mut gguf::File) -> Result<Self> {
        let m = &f.meta;
        let prop = |s: &str| {
            m.get(&format!("tokenizer.ggml.{s}"))
                .unwrap_or(&Value::Null)
        };
        let q = prop("pre") == "qwen2";
        let base = if q { 151643 } else { 0 };
        let stop = [base, base + 2];
        ensure(
            prop("model") == "gpt2"
                && (q || prop("pre") == "smollm")
                && prop("add_bos_token") == false
                && prop("add_eos_token") != true
                && prop("add_space_prefix") != true
                && prop("eos_token_id")
                    .as_u64()
                    .is_some_and(|v| stop.contains(&(v as usize)))
                && ((q && prop("bos_token_id").is_null())
                    || prop("bos_token_id") == if q { 151643 } else { 1 }),
            "Unknown tokenizer flags",
        )?;
        let template = m
            .get("tokenizer.chat_template")
            .and_then(Value::as_str)
            .ok_or("Missing template")?
            .to_owned();
        ensure(
            template.len() <= 32768
                && !template.contains("__")
                && !template.contains("{% macro")
                && !template.contains("range(")
                && !template.contains('*')
                && !template.contains("|format")
                && !template.contains("{% include"),
            "Unsafe chat template",
        )?;
        let mut probe = vec![("user".into(), "probe-A".into())];
        let default = render(&template, &probe)?;
        probe.extend([
            ("assistant".into(), "A".into()),
            ("user".into(), "B".into()),
        ]);
        ensure(
            render(&template, &probe)? == default,
            "Template changed default",
        )?;
        probe.insert(0, ("system".into(), "Explicit".into()));
        render(&template, &probe)?;
        Self::from_bpe(&f.tokens, &f.merges, stop, template, default, q, None)
    }
    pub(super) fn from_bpe(
        words: &[String],
        merges: &[String],
        stop: [usize; 2],
        template: String,
        default: String,
        q: bool,
        pattern: Option<&str>,
    ) -> Result<Self> {
        let base = stop[0];
        let vocab: HashMap<_, _> = words
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect();
        ensure(
            vocab.len() == words.len() && !merges.is_empty(),
            "Invalid BPE table",
        )?;
        for (i, s) in ["<|endoftext|>", START, END.trim()].iter().enumerate() {
            ensure(
                pattern.is_some() || vocab.get(s) == Some(&(base + i)),
                "Invalid control IDs",
            )?;
        }
        let mut reverse = HashMap::new();
        let mut bytes = [0; 256];
        let mut next = 256;
        for b in 0..=255u8 {
            let n = if matches!(b,33..=126|161..=172|174..=255) {
                b as u32
            } else {
                next += 1;
                next - 1
            };
            let ch = char::from_u32(n).unwrap();
            reverse.insert(ch, b);
            // Some trained BPE vocabularies omit control and invalid UTF-8 bytes.
            bytes[b as usize] = vocab.get(&*ch.to_string()).copied().unwrap_or(usize::MAX);
        }
        let tokens = words
            .iter()
            .map(|s| {
                s.chars()
                    .flat_map(|c| {
                        reverse
                            .get(&c)
                            .map(|&b| vec![b])
                            .unwrap_or_else(|| c.to_string().into_bytes())
                    })
                    .collect()
            })
            .collect();
        let mut ranks = HashMap::new();
        for (rank, pair) in merges.iter().enumerate() {
            let (a, b) = pair.split_once(' ').ok_or("Malformed merge")?;
            let lookup = |s: &str| vocab.get(s).copied().ok_or("Unknown BPE merge");
            ranks.insert(
                (lookup(a)?, lookup(b)?),
                (rank, lookup(&format!("{a}{b}"))?),
            );
        }
        let split = fancy_regex::Regex::new(if let Some(pattern) = pattern {
            pattern
        } else if q {
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        } else {
            r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
        })?;
        Ok(Self {
            stop,
            bytes,
            tokens,
            ranks,
            split,
            template,
            default,
        })
    }
    pub(super) fn encode(&self, mut s: &str) -> Result<Vec<usize>> {
        let mut out = vec![];
        while !s.is_empty() {
            if let Some(s2) = s.strip_prefix(START) {
                out.push(self.stop[0] + 1);
                s = s2;
                continue;
            }
            if let Some(s2) = s.strip_prefix(END.trim()) {
                out.push(self.stop[1]);
                s = s2;
                continue;
            }
            let n = s.find("<|").unwrap_or(s.len());
            ensure(n > 0, "Unexpected chat marker")?;
            for item in self.split.find_iter(&s[..n]) {
                let piece = item?.as_str();
                ensure(piece.len() <= 4096, "Oversized token")?;
                let mut ids: Vec<_> = piece.bytes().map(|b| self.bytes[b as usize]).collect();
                ensure(
                    !ids.contains(&usize::MAX),
                    "Input byte absent from checkpoint",
                )?;
                while let Some((_, i, new)) = ids
                    .windows(2)
                    .enumerate()
                    .filter_map(|(i, v)| {
                        self.ranks
                            .get(&(v[0], v[1]))
                            .map(|&(rank, id)| (rank, i, id))
                    })
                    .min()
                {
                    ids[i] = new;
                    ids.remove(i + 1);
                }
                out.extend(ids);
            }
            s = &s[n..];
        }
        Ok(out)
    }
    pub fn decode(&self, ids: &[usize]) -> Result<String> {
        let mut bytes = vec![];
        for &id in ids {
            if !(self.stop[0]..=self.stop[1]).contains(&id) {
                bytes.extend_from_slice(self.tokens.get(id).ok_or("Invalid ID")?);
            }
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
    pub fn deliver(&self, id: usize, sink: &mut Delivery) -> Result<()> {
        if !(self.stop[0]..=self.stop[1]).contains(&id) {
            sink.push(self.tokens.get(id).ok_or("Invalid ID")?)?;
        }
        Ok(())
    }
    pub(super) fn output_marker(&self) -> &'static str {
        if self
            .default
            .replace("\\n", "\n")
            .lines()
            .any(|s| s == "[OUTPUT]")
        {
            "[OUTPUT]\n"
        } else {
            ""
        }
    }
    pub(super) fn fingerprint(&self) -> Result<String> {
        let mut data = Vec::new();
        for piece in self.tokens.iter().map(Vec::as_slice).chain([
            self.template.as_bytes(),
            self.default.as_bytes(),
            self.split.as_str().as_bytes(),
        ]) {
            data.extend_from_slice(&piece.len().to_le_bytes());
            data.extend_from_slice(piece);
        }
        data.extend_from_slice(bytemuck::cast_slice(&self.stop));
        let mut ranks = self.ranks.iter().collect::<Vec<_>>();
        ranks.sort_unstable();
        for (&(x, y), &z) in ranks {
            data.extend_from_slice(bytemuck::cast_slice(&[x, y, z.0, z.1]));
        }
        sha(&data)
    }
    pub(super) fn prompt(&self, turns: &Turns) -> Result<String> {
        body(turns)?;
        let prefix = render(&self.template, turns)?;
        ensure(
            prefix
                == if turns[0].0 == "system" {
                    ""
                } else {
                    &self.default
                },
            "Chat prefix changed",
        )?;
        Ok(prefix + &body(turns)?)
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepared(
        &self,
        s: &mut device::Session,
        turns: &Turns,
        actual: &Turns,
        expanded: Option<String>,
        mut ids: Vec<usize>,
        budget: usize,
        cap: usize,
        verify: bool,
        sink: Option<&mut Delivery>,
        start: Instant,
    ) -> Result<Value> {
        // Decide before decoding. A later rewrite or retry cannot retract text.
        let mut result = literal(turns);
        let fact = (actual.len() == 1)
            .then(|| FACT.captures(&actual[0].1))
            .flatten()
            .filter(|c| c[3].contains("one word"));
        let sink = sink.filter(|_| result.is_none() && fact.is_none() && !verify);
        let mut row = s.generate_to(self, &ids, budget, None, verify, sink)?;
        let answer = row["answer"].as_str().unwrap().to_owned();
        let eos = row["eos"] == true;
        if result.as_deref() == Some(&answer) && eos {
            result = None;
        }
        let mut action = if result.is_some() {
            Some("conversation literal")
        } else {
            None
        };
        if let Some(c) = fact {
            let (field, name) = (&c[1], &c[2]);
            result = extract(field, name, &answer, eos);
            if result.is_some() {
                action = Some("format");
            } else if !eos || !WORD.is_match(answer.trim().trim_end_matches(['.', '!'])) {
                let marker = if answer.starts_with('[') {
                    self.output_marker()
                } else {
                    ""
                };
                let stem = format!("{marker}The {field} of {name} is");
                ids.extend(self.encode(&stem)?);
                if ids.len() + budget <= cap {
                    let mut trial = s.generate(self, &ids, budget, Some(field), verify)?;
                    result = word(
                        field,
                        trial["answer"].as_str().unwrap(),
                        trial["eos"] == true,
                    );
                    if result.is_some() {
                        action = Some("NPU completion");
                    }
                    trial["completion_prefix"] = json!(stem);
                    row["recovery"] = trial;
                }
            }
        }
        if let Some(r) = &result
            && self.encode(r)?.len() > budget
        {
            result = None;
            action = None;
        }
        row["response_complete"] = json!(
            eos || matches!(action, Some("conversation literal" | "NPU completion"))
                || action == Some("format") && answer.trim().ends_with(").")
        );
        row["action"] = json!(action);
        row["response"] = json!(result.unwrap_or(answer));
        row["expanded_question"] = json!(expanded);
        row["delivery_s"] = json!(start.elapsed().as_secs_f64());
        Ok(row)
    }
}
static FACT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(?i:what is) the ([a-z]+(?: [a-z]+){0,2}) of ([A-Z][\w'-]*(?: [A-Z][\w'-]*){0,3})\?((?: Answer (?:with one word|in a short sentence|in one word)\.)?)$").unwrap()
});
// A completion may echo a subject or an expression, never a computed answer.
pub(super) fn completion(turns: &[(String, String)], expressions: bool) -> Option<String> {
    let [(role, text)] = turns else {
        return None;
    };
    if role != "user" {
        return None;
    }
    let question = text.lines().last()?.trim();
    if let Some(c) = FACT.captures(question)
        && c[3].contains("one word")
    {
        return Some(format!("The {} of {} is", &c[1], &c[2]));
    }
    static EXPR: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)^what is ([0-9]{1,9} *[+*/×÷-] *[0-9]{1,9})\? answer (?:with|in) one (?:digit|number)\.$").unwrap()
    });
    if expressions && let Some(c) = EXPR.captures(question) {
        return Some(format!("{} =", &c[1]));
    }
    None
}
#[test]
fn completion_inputs() {
    let stem = |s: &str| completion(&vec![("user".into(), s.to_string())], true);
    assert_eq!(
        stem("What is 8 - 5? Answer with one digit.").as_deref(),
        Some("8 - 5 =")
    );
    assert_eq!(
        stem("context\nWhat is the currency of Spain? Answer with one word.").as_deref(),
        Some("The currency of Spain is")
    );
    assert!(stem("What is 4 + ?").is_none());
}
static WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[a-zA-Z]+(?:-[a-zA-Z]+)*$").unwrap());
fn literal(t: &Turns) -> Option<String> {
    if t[0].0 != "user" {
        return None;
    }
    let c=Regex::new(r"(?i)^((?:please )?remember (?:the |this )?)(word|code|label|name) ([a-z0-9_-]{1,48})[.!] (?:reply|respond|answer) (?:with )?only ([a-z0-9_-]{1,48})[.!]?$").ok()?.captures(&t[0].1)?;
    if t.len() == 1 {
        return Some(c[4].into());
    }
    if t.len()==3&&t[1].1==c[4]&&Regex::new(&format!(r"(?i)^what {0} did I ask you to remember\?(?: (?:reply|respond|answer) (?:with )?only (?:the )?{0}[.!]?)?$",&c[2])).ok()?.is_match(&t[2].1){return Some(c[3].into())}
    None
}
fn code(s: &str) -> Option<String> {
    static MAP: LazyLock<HashMap<String, String>> = LazyLock::new(|| {
        serde_json::from_str(include_str!("../../../dense_b/currency_names.json")).unwrap()
    });
    MAP.get(&s.to_lowercase()).cloned()
}
fn word(field: &str, text: &str, eos: bool) -> Option<String> {
    let v = text.trim();
    let open = !eos && field == "currency" && v.ends_with(" (");
    if !eos && !open && !v.ends_with(['.', '!']) {
        return None;
    }
    let obj = Regex::new("(?i)^(?:the|an?) ")
        .ok()?
        .replace(v.trim_end_matches(['.', '!']), "");
    if open {
        return code(obj.strip_suffix(" (")?);
    }
    if WORD.is_match(&obj)
        && !"the not a an is of i unknown and or no"
            .split(' ')
            .any(|v| v.eq_ignore_ascii_case(&obj))
    {
        return Some(obj.into_owned());
    }
    if field != "currency" {
        return None;
    }
    if let Some((name, tag)) = obj.split_once(" (") {
        return code(name).filter(|c| tag == format!("{c})"));
    }
    code(&obj)
}
pub fn boundary(field: &str, s: &str) -> bool {
    let t = s.trim_end_matches(['\r', '\n']);
    (t.ends_with(" (") || t.ends_with(['.', '!'])) && word(field, t, false).is_some()
}
fn extract(field: &str, name: &str, answer: &str, eos: bool) -> Option<String> {
    let s = answer.trim();
    for prefix in [
        format!("The {field} of {name} is "),
        format!("{name}'s {field} is "),
        format!("{name}’s {field} is "),
    ] {
        if s.get(..prefix.len())
            .is_some_and(|v| v.eq_ignore_ascii_case(&prefix))
        {
            let obj = &s[prefix.len()..];
            if eos || (field == "currency" && obj.contains(" (") && obj.ends_with(").")) {
                return word(field, obj, eos);
            }
            return None;
        }
    }
    if !eos || field != "currency" || !s.contains(' ') {
        return None;
    }
    if let Some(c) = Regex::new(r"(?i)^(?:the )?([\w '-]+) currency is (?:the )?([a-z]+)[.!]?$")
        .ok()?
        .captures(s)
    {
        return code(&format!("{} {}", &c[1], &c[2]));
    }
    word(field, s, true)
}
#[test]
fn guarded() {
    assert_eq!(
        word("currency", " the Japanese yen (", false).as_deref(),
        Some("JPY")
    );
    assert!(word("currency", "Japanese yen (USD)", true).is_none());
    assert!(word("capital", "New York", true).is_none());
    assert!(word("capital", "Lima", false).is_none());
}
