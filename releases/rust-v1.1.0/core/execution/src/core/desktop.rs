use super::*;
use std::{io::Read, path::Path};
pub type Turns = Vec<(String, String)>;
use phoenix_xrt::power::Power;
enum Provider {
    Dense(Box<device::Session>),
}
// Only a fixed, answer-free instruction may be saved. Never replace an application system turn.
pub const STYLES: [&str; 3] = [
    "",
    "Answer directly. Return only the requested answer without explanation.",
    "You are a helpful assistant.",
];
pub const COMPLETION: usize = STYLES.len();
fn styled(t: &Turns, style: usize) -> Option<Turns> {
    if t.len() != 1 || t[0].0 != "user" {
        return None;
    }
    let text = &t[0].1;
    let instruction = if style != 0
        && text
            .split_ascii_whitespace()
            .collect::<Vec<_>>()
            .windows(2)
            .any(|w| {
                w[0].eq_ignore_ascii_case("one")
                    && matches!(
                        w[1].trim_end_matches(['.', '!', '?'])
                            .to_ascii_lowercase()
                            .as_str(),
                        "word" | "digit" | "number"
                    )
            }) {
        STYLES.get(style)?
    } else {
        return None;
    };
    let mut v = t.clone();
    v.insert(0, ("system".into(), instruction.to_string()));
    Some(v)
}
#[test]
fn preserve_instructions() {
    let t = vec![("user".into(), "Answer with one word.".into())];
    let v = styled(&t, 1).unwrap();
    assert_eq!(v[1], t[0]);
    assert!(styled(&v, 2).is_none());
    assert!(styled(&t, 0).is_none());
}
struct Prepared {
    ids: Vec<usize>,
    turns: Option<Turns>,
    prefix: Option<String>,
    added: bool,
    budget: Value,
    limit: usize,
    reserve: usize,
}
// A worker owns one immutable model, tokenizer, template and XRT plan.
// Use structural equality for caller identities, including delimiter characters.
#[derive(Debug, PartialEq, Eq)]
struct CacheScope {
    project: String,
    session: Option<String>,
    revision: Option<String>,
}

fn cache_scope(opts: &Value, revision: Option<&str>) -> Result<Option<CacheScope>> {
    fn key(opts: &Value, name: &str) -> Result<Option<String>> {
        let Some(value) = opts.get(name) else {
            return Ok(None);
        };
        let s = value.as_str().ok_or("Expected string project/session ID")?;
        ensure(
            !s.trim().is_empty() && s.len() <= 256 && !s.chars().any(char::is_control),
            "Invalid project/session ID (expected 1–256 bytes, no control characters)",
        )?;
        Ok(Some(s.to_owned()))
    }
    let session = key(opts, "session")?;
    let Some(project) = key(opts, "project")? else {
        ensure(session.is_none(), "Session requires a project ID")?;
        return Ok(None); // Legacy single-owner pipe, no persistent memory.
    };
    Ok(Some(CacheScope {
        project,
        session,
        revision: revision.map(str::to_owned),
    }))
}

#[test]
fn scope_identity() {
    let scope = |v: Value| cache_scope(&v, None).unwrap();
    assert_eq!(scope(Value::Null), None);
    let legacy = scope(json!({"project":"a"}));
    assert_ne!(legacy, scope(json!({"project":"a","session":"b"})));
    assert_ne!(legacy, cache_scope(&json!({"project":"a"}), Some("-")).unwrap());
    assert_ne!(scope(json!({"project":"a:b","session":"c"})),
               scope(json!({"project":"a","session":"b:c"})));
    for v in [json!({"session":"x"}), json!({"project":5}), json!({"project":" "}),
              json!({"project":"a","session":null}), json!({"project":"a","session":"x".repeat(257)}),
              json!({"project":"a","session":"a\nb"})] {
        assert!(cache_scope(&v, None).is_err());
    }
}

pub struct Host {
    pub style: usize,
    tokenizer_hash: String,
    gguf_type: Value,
    execution_hash: String,
    scope: Option<CacheScope>,
    engine: Provider,
    pub codec: chat::Codec,
    pub capacity: usize,
    pub name: String,
    pub binding: String,
    pub hash: String,
    pub schedule: Value,
    pub validating: bool,
    pub profile_id: String,
    pub admission: &'static str,
    pub cols: &'static str,
    _power: Power,
}
struct Checkpoint {
    id: String,
    hash: String,
    report: Value,
    dense: Option<scheduler::Prepared>,
}
fn identify(key: &str) -> Result<Checkpoint> {
    ensure(!key.starts_with(r"\\"), "Local GGUF required")?;
    let hash = MODEL.to_owned();
    let file = gguf::File::read(key, &hash)?;
    ensure(file.hash == MODEL, "Wrong model")?;
    let plan = scheduler::Prepared::inspect(file)?;
    Ok(Checkpoint {
        id: "dense".into(),
        hash,
        report: plan.report.clone(),
        dense: Some(plan),
    })
}
impl Host {
    pub fn needs_profile(&self) -> bool {
        self.binding == "dense"
            || self.binding.starts_with("lfm-q")
            || self.binding.starts_with("lfm350-q")
    }
    pub fn open(key: &str) -> Result<Self> {
        let mut host = Self::load(key, identify(key)?)?;
        if host.needs_profile() {
            optimizer::admit(key, &mut host)?;
        }
        Ok(host)
    }
    pub fn trial(key: &str) -> Result<Self> {
        Self::load(key, identify(key)?)
    }
    fn load(key: &str, model: Checkpoint) -> Result<Self> {
        let Checkpoint {
            id,
            hash,
            report: schedule,
            dense: planned,
        } = model;
        let gguf_type = planned
            .as_ref()
            .map(|p| &p.file)
            .and_then(|f| f.meta.get("general.file_type"))
            .cloned()
            .unwrap_or(Value::Null);
        if let Some(p) = planned.as_ref() {
            let extra = schedule["estimated_setup_mib"]
                .as_u64()
                .ok_or("Missing memory estimate")? as usize
                - p.file.bytes() / (1 << 20);
            ensure(
                target::available() > extra + 512,
                "Not enough free RAM for the scheduled buffers",
            )?;
        }
        let power = Power::enter()?;
        let cols = "[1,2,3,4]";
        let (engine, codec, capacity) = {
            let scheduler::Prepared {
                graph: g,
                file,
                codec,
                ..
            } = planned.ok_or("Missing NPU plan")?;
            let cap = g.limit;
            (
                Provider::Dense(Box::new(device::Session::open(file, g)?)),
                codec,
                cap,
            )
        };
        check(cols)?;
        let binding = id;
        ensure(
            codec.fingerprint()? == TOKENIZER,
            "Unexpected embedded tokenizer",
        )?;
        Ok(Self {
            style: 0,
            tokenizer_hash: codec.fingerprint()?,
            gguf_type,
            execution_hash: hash.clone(),
            scope: None,
            engine,
            codec,
            capacity,
            name: Path::new(key).file_name().unwrap().to_string_lossy().into(),
            binding,
            hash,
            cols,
            schedule,
            profile_id: String::new(),
            admission: "fixed",
            validating: false,
            _power: power,
        })
    }
    pub fn reset_dense(&mut self) {
        {
            let Provider::Dense(s) = &mut self.engine;
            s.reset()
        }
    }
    fn completion(&self, t: &Turns) -> Option<String> {
        let force = self.style == COMPLETION;
        if !force {
            return None;
        }
        let stem = chat::completion(t, force)?;
        Some(format!("{}{stem}", self.codec.output_marker()))
    }
    fn render(&self, t: &Turns) -> Result<String> {
        self.codec.prompt(t)
    }
    pub fn encode(&self, text: &str) -> Result<Vec<usize>> {
        self.codec.encode(text)
    }
    pub fn generate(
        &mut self,
        t: Option<&Turns>,
        raw: Option<Vec<usize>>,
        limit: usize,
    ) -> Result<Value> {
        self.generate_to(t, raw, limit, None)
    }
    pub(super) fn identity(&self, admitted: bool, verified: bool) -> Result<Value> {
        Ok(
            json!({"hardware":"NPU Phoenix","backend":"XRT","variant_compatible":true,"weights_loaded":true,
           "admitted":admitted,"verified_device":if verified{Some("XDNA 1")}else{None},
           "image_sha256":optimizer::image()?, "columns":self.cols,"mode":"Performance","worker_sha256":optimizer::build_id()?,
           "experimental":"Fusion 258 paired gate/up + SiLU, scalar FF unchanged / XDNA1 Extended 254 / paired 64-256-1024-2048 immutable KV, scalar fixed, Qwen only",
           "runtime":env!("CARGO_PKG_VERSION"),"pid":std::process::id(),"capacity":self.capacity,
           "requested_model":self.name,"checkpoint_sha256":self.hash,"execution_checkpoint_sha256":self.execution_hash,
           "tokenizer_sha256":self.tokenizer_hash,"gguf_file_type":self.gguf_type,"binding":self.binding,
           "plan":self.schedule,"tokenizer_source":if self.binding=="dense"{"embedded GGUF"}else{"provider assets"},
           "profile":self.profile_id}),
        )
    }
    fn prepare(
        &self,
        t: Option<&Turns>,
        raw: Option<Vec<usize>>,
        limit: usize,
        reserve: usize,
    ) -> Result<Prepared> {
        let prefix = t.and_then(|turns| self.completion(turns));
        let tailored = t
            .filter(|_| prefix.is_none())
            .and_then(|turns| styled(turns, self.style));
        let added = tailored.is_some();
        let turns = tailored.or_else(|| t.cloned());
        let mut ids = if let Some(t) = turns.as_ref() {
            ensure(
                !t.iter()
                    .any(|(_, v)| v.contains("<think>") || v.contains("</think>")),
                "Unexpected reasoning marker",
            )?;
            self.encode(&self.render(t)?)?
        } else {
            raw.ok_or("Missing prompt")?
        };
        if let Some(stem) = &prefix {
            ids.extend(self.codec.encode(stem)?)
        }
        ensure(
            ids.iter().all(|&i| i < self.codec.size()),
            "Invalid token ID",
        )?;
        let mut budget = breath::budget(self.capacity, ids.len(), limit, reserve)?;
        let cached = match &self.engine {
            Provider::Dense(s) if !self.validating => s.shared(&ids),
            _ => 0,
        };
        if let Some(t) = &turns {
            // Count spans in the one encoded sequence, including template boundaries.
            let starts = ids
                .iter()
                .enumerate()
                .filter_map(|(i, &id)| (id == self.codec.stop[0] + 1).then_some(i))
                .collect::<Vec<_>>();
            if let Some(offset) = starts.len().checked_sub(t.len() + 1) {
                let current = starts[offset + t.len() - 1];
                let history = starts[offset + usize::from(t[0].0 == "system")];
                budget["fixed_system_and_tools"] = json!(history);
                budget["history"] = json!(current - history);
                budget["current_with_data_and_reply_marker"] = json!(ids.len() - current);
            }
        }
        budget["reused"] = json!(cached);
        budget["uncached"] = json!(ids.len() - cached);
        Ok(Prepared {
            ids,
            turns,
            prefix,
            added,
            budget,
            limit,
            reserve,
        })
    }
    pub(super) fn request(
        &mut self,
        q: &Value,
        default: usize,
        forecast: bool,
        sink: Option<&mut chat::Delivery>,
    ) -> Result<Value> {
        let started = Instant::now();
        let limit = breath::limit(q, default)?;
        let reserve = breath::reserve(q)?;
        let ctx = context(q)?;
        let scope = cache_scope(&q["phoenix"], ctx.revision.as_deref())?;
        let reset = scope != self.scope;
        let compact = q["phoenix"]["compact"] == true;
        let mut turns = ctx.turns;
        let last = turns.len() - 1;
        for item in &ctx.evidence {
            turns[last].1.push_str(item)
        }
        let mut p = self.prepare(Some(&turns), None, limit, reserve)?;
        let before = p.ids.len();
        let mut reused_before = p.budget["reused"].as_u64().unwrap();
        if reset {
            reused_before = 0
        }
        let mut removed = vec![];
        let mut dropped = 0;
        let mut compact_s = 0.;
        if p.budget["admitted"] != true && compact {
            let tick = Instant::now();
            let mut len = turns[last].1.len();
            for item in ctx.evidence.iter().rev() {
                len -= item.len();
                turns[last].1.truncate(len);
                dropped += 1;
                p = self.prepare(Some(&turns), None, limit, reserve)?;
                if p.budget["admitted"] == true {
                    break;
                }
            }
            if p.budget["admitted"] != true && !ctx.optional.is_empty() {
                // Consider both ends of older optional history. A later cut can
                // preserve a larger resident prefix. Never rewrite fitting turns.
                let mut best = None;
                for reverse in [false, true] {
                    let mut cuts = ctx.optional.clone();
                    if reverse {
                        cuts.reverse()
                    }
                    let mut skip = vec![];
                    for index in cuts {
                        skip.push(index);
                        let t: Turns = turns
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| !skip.iter().any(|j| *i == *j || *i == *j + 1))
                            .map(|(_, v)| v.clone())
                            .collect();
                        let mut candidate = self.prepare(Some(&t), None, limit, reserve)?;
                        if reset {
                            candidate.budget["uncached"] = json!(candidate.ids.len())
                        }
                        let fits = candidate.budget["admitted"] == true;
                        let cost = (
                            candidate.budget["deficit"].as_u64().unwrap(),
                            candidate.budget["uncached"].as_u64().unwrap(),
                            skip.len(),
                        );
                        if best.as_ref().is_none_or(|prior| cost < *prior) {
                            best = Some(cost);
                            removed = skip.clone();
                            p = candidate;
                        }
                        if fits {
                            break;
                        }
                    }
                    if ctx.optional.len() == 1 {
                        break;
                    }
                }
            }
            compact_s = tick.elapsed().as_secs_f64();
        }
        if reset {
            p.budget["uncached"] = json!(p.ids.len());
            p.budget["reused"] = json!(0)
        }
        p.budget["original_reused"] = json!(reused_before);
        p.budget["original_input"] = json!(before);
        p.budget["compaction_s"] = json!(compact_s);
        p.budget["removed_optional_pairs"] = json!(removed);
        p.budget["optional_data_removed"] = json!(dropped);
        p.budget["duplicates"] = json!(ctx.duplicates);
        p.budget["memory_revision"] = json!(ctx.revision);
        p.budget["tool_sets"] = json!(ctx.tools);
        p.budget["history_pairs"] = json!((last - usize::from(turns[0].0 == "system")) / 2);
        if forecast {
            return Ok(
                json!({"budget":p.budget,"execution":self.identity(p.budget["admitted"]==true,false)?}),
            );
        }
        breath::require(&p.budget)?;
        if reset {
            self.reset_dense();
            self.scope = scope;
        }
        self.execute(p, sink, started)
    }
    pub fn generate_to(
        &mut self,
        t: Option<&Turns>,
        raw: Option<Vec<usize>>,
        limit: usize,
        sink: Option<&mut chat::Delivery>,
    ) -> Result<Value> {
        let start = Instant::now();
        let p = self.prepare(t, raw, limit, 0)?;
        if self.scope.is_some() {
            self.reset_dense();
            self.scope = None;
        }
        self.execute(p, sink, start)
    }
    fn execute(
        &mut self,
        p: Prepared,
        sink: Option<&mut chat::Delivery>,
        start: Instant,
    ) -> Result<Value> {
        breath::require(&p.budget)?;
        let result = self.run_prepared(p, sink, start);
        if result.is_err() {
            self.reset_dense()
        }
        result
    }
    fn run_prepared(
        &mut self,
        p: Prepared,
        sink: Option<&mut chat::Delivery>,
        start: Instant,
    ) -> Result<Value> {
        let Prepared {
            ids,
            turns,
            prefix,
            added,
            budget,
            limit,
            reserve,
        } = p;
        let t = turns.as_ref();
        let sink = sink.filter(|_| cfg!(feature = "incremental-text") && !self.validating);
        performance()?;
        let empty_retry = false;
        let before = phoenix_xrt::activity();
        let prepared = start.elapsed().as_secs_f64();
        let mut r = match &mut self.engine {
            Provider::Dense(s) => {
                if let Some(turns) = t.filter(|_| prefix.is_none()) {
                    if self.validating {
                        s.reset()
                    }
                    self.codec.prepared(
                        s,
                        turns,
                        turns,
                        None,
                        ids.clone(),
                        limit,
                        self.capacity - reserve,
                        self.validating,
                        sink,
                        start,
                    )?
                } else {
                    if self.validating {
                        s.reset();
                    }
                    s.generate_to(
                        &self.codec,
                        &ids,
                        limit,
                        None,
                        self.validating,
                        sink.filter(|_| prefix.is_none()),
                    )?
                }
            }
        };
        if let Some(e) = r["error"].as_str() {
            return Err(e.to_string().into());
        }
        let generated = start.elapsed().as_secs_f64();
        check(self.cols)?;
        let count = r["ids"].as_array().ok_or("No output")?.len();
        let n = r["prompt_ids"].as_array().map_or(ids.len(), Vec::len);
        let cached = r["cache_read_tokens"]
            .as_u64()
            .or_else(|| r["reused"].as_u64())
            .unwrap_or(0) as usize;
        let text = r["response"]
            .as_str()
            .or_else(|| r["answer"].as_str())
            .ok_or("Missing text")?
            .to_owned();
        let text = if prefix.is_some() {
            text.trim().to_owned()
        } else {
            text
        };
        ensure(
            self.validating || !text.trim().is_empty(),
            "NPU returned no text. Chat was not completed.",
        )?;
        let eos = r["eos"] == true || r["response_complete"] == true;
        let after = phoenix_xrt::activity();
        ensure(
            after.submissions > before.submissions,
            "No verified NPU submissions for response",
        )?;
        let mut activity = json!({"submissions":after.submissions-before.submissions,"upload_bytes":after.upload_bytes-before.upload_bytes,"read_bytes":after.read_bytes-before.read_bytes});
        if cfg!(feature = "incremental-text") {
            activity["prefill_before_final_token_s"] = r["prefill_s"].clone();
            activity["prepare_s"] = json!(prepared);
            activity["provider_s"] = json!(generated - prepared);
            activity["finish_s"] = json!(start.elapsed().as_secs_f64() - generated);
        }
        Ok(
            json!({"budget":budget,"execution":self.identity(true,after.submissions>before.submissions)?,"xrt":activity,"empty_retry":empty_retry,"style":self.style,"completion_prefix":prefix,"instruction_added":added,"raw":r["answer"],"raw_eos":r["eos"],"assistance":r["action"],"response":text,"generated_ids":r["ids"].take(),"generated_tokens":count,"prompt_tokens":n,"prompt_tokens_processed":n.saturating_sub(cached),"cache_read_tokens":cached,"capacity":self.capacity,"time_to_first_token_s":r["ttft_s"],"decode_tokens_per_s":r["decode_tps"],"generation_stop":if eos{"eos"}else{"length"},"stopped_on_eos":eos,"peak_worker_mib":peak(),"device":"Phoenix NPU1","mode":"Performance","binding":self.binding,"pid":std::process::id()}),
        )
    }
}
pub(super) fn context(req: &Value) -> Result<breath::Context> {
    for key in req.as_object().ok_or("Expected a request object")?.keys() {
        ensure(
            matches!(
                key.as_str(),
                "kind"
                    | "id"
                    | "messages"
                    | "max_tokens"
                    | "max_completion_tokens"
                    | "n_predict"
                    | "stream"
                    | "phoenix"
                    | "grammar"
                    | "tools"
                    | "functions"
            ),
            "Unsupported request option. Use plain greedy text chat.",
        )?;
    }
    for k in [
        "tools",
        "functions",
        "tool_choice",
        "function_call",
        "thinking",
        "response_schema",
        "grammar",
        "json_schema",
        "image_data",
        "images",
        "suffix",
        "logprobs",
        "logit_bias",
        "response_format",
        "require_complete",
    ] {
        let v = &req[k];
        if matches!(k, "tool_choice" | "function_call") && (v == "auto" || v == "none") {
            continue;
        }
        if matches!(k, "tools" | "functions") && v.is_array() {
            continue;
        }
        ensure(
            v.is_null() || v == false || v == "" || v == &json!([]),
            "Unsupported structured request",
        )?;
    }
    ensure(
        req["tools"].is_null() || req["tools"] == json!([]),
        "Tool actions unsupported",
    )?;
    ensure(
        req["functions"].is_null() || req["functions"] == json!([]),
        "Functions unsupported",
    )?;
    ensure(
        req["messages"].as_array().is_some_and(|a| {
            a.iter().all(|m| {
                matches!(m["role"].as_str(), Some("system" | "assistant" | "user"))
                    && m["tool_calls"].is_null()
                    && m["function_call"].is_null()
            })
        }),
        "Expected plain text messages",
    )?;
    breath::context(req)
}
fn emit(row: Value) -> Result<()> {
    let mut out = std::io::stdout().lock();
    writeln!(out, "{row}")?;
    out.flush()?;
    Ok(())
}
pub fn entry(args: &[String]) -> Result<()> {
    let mut h = match Host::open(args.get(1).ok_or("Select a model")?) {
        Ok(h) => h,
        Err(e) => {
            emit(json!({"kind":"fatal","text":e.to_string()}))?;
            return Err(e);
        }
    };
    emit(
        json!({"kind":"ready","execution":h.identity(false,false)?,"style":h.style,"profile_id":h.profile_id,"admission":h.admission,"sha":h.hash,"schedule":h.schedule,"capacity":h.capacity,"binding":h.binding,"pid":std::process::id(),"mode":"Performance"}),
    )?;
    // Keep all device operations on the owner thread, including cancellation cleanup.
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    };
    let active = Arc::new(Mutex::new(None::<(Value, Arc<AtomicBool>)>));
    let requests = active.clone();
    let (tx, rx) = mpsc::sync_channel(1);
    std::thread::spawn(move || {
        let mut input = std::io::stdin().lock();
        loop {
            let mut buf = Vec::new();
            let Ok(n) = input.by_ref().take(1048577).read_until(b'\n', &mut buf) else {
                break;
            };
            if n == 0 {
                break;
            }
            let error = |id: &Value, text: &str| emit(json!({"kind":"error","id":id,"text":text}));
            if n > 1048576 {
                let _ = error(&Value::Null, "Oversized request");
                break;
            }
            let Ok(req) = serde_json::from_slice::<Value>(&buf) else {
                let _ = error(&Value::Null, "Invalid JSON");
                continue;
            };
            let id = &req["id"];
            let mut current = requests.lock().unwrap();
            match req["kind"].as_str() {
                Some("stop" | "cancel" | "shutdown") => {
                    let exit = req["kind"] == "shutdown";
                    if let Some((pending, flag)) = current.as_ref()
                        && (exit || id.is_null() || id == pending)
                    {
                        flag.store(true, Ordering::Release)
                    }
                    if exit {
                        break;
                    }
                }
                Some("chat" | "forecast") => {
                    if current.is_some() {
                        drop(current);
                        let _ = error(id, "Worker busy");
                        continue;
                    }
                    let flag = Arc::new(AtomicBool::new(false));
                    *current = Some((id.clone(), flag.clone()));
                    if tx.try_send((req, flag)).is_err() {
                        break;
                    }
                }
                _ => {
                    drop(current);
                    let _ = error(id, "Expected text chat");
                }
            }
        }
    });
    for (req, flag) in rx {
        let id = &req["id"];
        let mut send =
            |text: &str| emit(json!({"kind":"chunk","id":id,"text":text,"replace":false}));
        let mut delivery = chat::Delivery::new(&mut send);
        let answer = phoenix_xrt::runtime::scoped(flag.clone(), || {
            phoenix_xrt::runtime::checkpoint()?;
            h.request(&req, 96, req["kind"] == "forecast", Some(&mut delivery))
        });
        let mut guard = active.lock().unwrap();
        let cancelled = flag.load(Ordering::Acquire);
        guard.take();
        drop(guard);
        if cancelled {
            h.reset_dense()
        }
        if cancelled {
            emit(json!({"kind":"cancelled","id":id,"text":"Generation cancelled"}))?;
            continue;
        }
        match answer {
            Ok(mut r) if req["kind"] == "forecast" => {
                r["kind"] = json!("forecast");
                r["id"] = id.clone();
                emit(r)?
            }
            Ok(mut r) => {
                let tail = delivery.tail(r["response"].as_str().ok_or("Missing reply")?)?;
                if !tail.is_empty() {
                    send(tail)?;
                }
                r["kind"] = json!("reply");
                r["id"] = id.clone();
                emit(r)?
            }
            Err(e) => emit(json!({"kind":"error","id":id,"text":e.to_string()}))?,
        }
    }
    Ok(())
}
