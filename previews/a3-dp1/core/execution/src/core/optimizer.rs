use super::*;
use desktop::Host;
use std::fs;
fn correct(answer: &str, expected: &str) -> bool {
    // A boxed final answer can repeat an explicit declaration. Both must agree.
    let answer = answer.to_ascii_lowercase();
    let answer = if let Some((prefix, suffix)) = answer.split_once(r"\boxed{") {
        if suffix.strip_suffix('}') != Some(expected) {
            return false;
        }
        if prefix.trim().is_empty() {
            return true;
        }
        prefix.trim().trim_end_matches(['.', '!'])
    } else {
        answer.as_str()
    };
    answer == expected
        || match expected {
            "4" => matches!(
                answer,
                "2 + 2 = 4" | "2+2=4" | "the answer is 4" | "the sum of 2 and 2 is 4"
            ),
            "paris" => answer == "the capital of france is paris",
            _ => false,
        }
}
#[test]
fn answers() {
    assert!(correct("The sum of 2 and 2 is 4", "4"));
    assert!(!correct("The answer is 3", "4"));
    assert!(!correct("2 or 4", "4"));
    assert!(correct("The sum of 2 and 2 is 4.\n\n\\boxed{4}", "4"));
    assert!(correct(r"\boxed{4}", "4"));
    assert!(!correct(r"The answer is 3. \boxed{4}", "4"));
    assert!(!correct(r"4 \boxed{3}", "4"));
    assert!(!correct(r"4 \boxed{4} or 3", "4"));
    assert!(!correct("not Paris", "paris"));
    assert!(correct("The capital of France is Paris", "paris"));
    assert!(!correct("The capital of France is Paris. London", "paris"));
}
pub(super) fn build_id() -> Result<&'static str> {
    static BUILD: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    if let Some(s) = BUILD.get() {
        return Ok(s);
    }
    let digest = sha(&fs::read(std::env::current_exe()?)?)?;
    Ok(BUILD.get_or_init(|| digest))
}
const TRANSFER: [(&str, &str); 2] = [
    ("What is 3 + 2? Answer with one digit.", "5"),
    (
        "What is the capital of Japan? Answer with one word.",
        "tokyo",
    ),
];
fn transfer_answer(text: &str, prompt: &str, key: &str) -> bool {
    let answer = text.trim().trim_end_matches(['.', '!']);
    if answer.eq_ignore_ascii_case(key) {
        return true;
    }
    // An echoed expression must be identical to the question and have one result.
    // This does no arithmetic and never edits the model's reply.
    let Some(expr) = prompt
        .strip_prefix("What is ")
        .and_then(|s| s.strip_suffix("? Answer with one digit."))
    else {
        return false;
    };
    let equation = if let Some((prefix, boxed)) = answer.split_once(r"\boxed{") {
        if boxed.strip_suffix('}') != Some(key) {
            return false;
        }
        prefix.trim().trim_end_matches(['.', '!'])
    } else {
        answer
    };
    equation
        .split_once('=')
        .is_some_and(|(left, right)| left.trim() == expr && right.trim() == key)
}
fn transfer_passed(rows: &Value) -> bool {
    rows.as_array().is_some_and(|rows| {
        rows.len() == TRANSFER.len()
            && rows.iter().zip(TRANSFER).all(|(row, (prompt, key))| {
                let r = &row["reply"];
                row["prompt"] == prompt
                    && r["raw_eos"] == true
                    && ["raw", "response"].iter().all(|field| {
                        r[*field]
                            .as_str()
                            .is_some_and(|v| transfer_answer(v, prompt, key))
                    })
            })
    })
}
fn context_passed(r: &Value) -> bool {
    if r["profile"]["plan"]["capacity"].as_u64().unwrap_or(0) <= 1024 {
        return true;
    }
    let reply = &r["context_check"];
    let minimum = if r["profile"]["binding"] == "dense" {
        1025
    } else {
        950
    };
    reply["raw_eos"] == true
        && reply["prompt_tokens"]
            .as_u64()
            .is_some_and(|n| n >= minimum)
        && ["response", "raw"].iter().all(|k| {
            reply[*k]
                .as_str()
                .is_some_and(|s| correct(s.trim().trim_end_matches(['.', '!']), "paris"))
        })
}
fn passed(r: &Value) -> bool {
    r["approved"] == true
        && context_passed(r)
        && r["style"]
            .as_u64()
            .is_some_and(|i| i <= desktop::COMPLETION as u64)
        && transfer_passed(&r["transfer"])
        && r["exact_replay"] == true
        && r["stop_check"] == true
        && r["mode"] == "Performance"
        && ["Arithmetic", "Geography", "Replay"]
            .iter()
            .all(|k| r["checks"][*k] == true)
}
fn profile(host: &Host) -> Result<Value> {
    if !host.needs_profile() {
        return Ok(Value::Null);
    }
    let platform = report("platform")?;
    ensure(platform.contains("NPU Phoenix"), "Expected Phoenix NPU")?;
    let build = build_id()?;
    Ok(
        json!({"image":image()?,"tokenizer":TOKENIZER,"sha":host.hash,"build":build,"plan":host.schedule,"binding":host.binding,"device":"NPU Phoenix","mode":"Performance"}),
    )
}

pub fn image() -> Result<Value> {
    Ok(serde_json::from_str::<Value>(scheduler::MANIFEST)?["binary"].clone())
}
fn file() -> std::path::PathBuf {
    phoenix_xrt::runtime::paths().state.join("validated.dpapi")
}
pub(super) fn admit(_: &str, host: &mut Host) -> Result<()> {
    let bytes = fs::read(file()).map_err(|_| "No local validation. Run validate first.")?;
    let run: Value = serde_json::from_slice(&target::protect(&bytes, false)?)?;
    ensure(
        run["profile"] == profile(host)?
            && run["style"] == 1
            && passed(&run)
            && run["checkpoint"] == host.hash
            && run["policy"] == host.binding,
        "Invalid or stale profile. Run validate again.",
    )?;
    host.style = 1;
    host.admission = "reused";
    host.profile_id = sha(&bytes)?;
    Ok(())
}
pub fn validate(id: &str) -> Result<()> {
    let path = file();
    if path.try_exists()? {
        fs::remove_file(&path)?;
    }
    let mut h = Host::trial(id)?;
    let host = &mut h;
    let identity = profile(host)?;
    host.style = 1;
    host.validating = true;
    let mut run = assess(host)?;
    run["profile"] = identity;
    // Evaluate the chosen style once. Never use these answers to choose another style.
    if host.validating && run["approved"] == true {
        let mut rows = Vec::new();
        for (prompt, key) in TRANSFER {
            host.reset_dense();
            let turns = vec![("user".to_owned(), prompt.to_owned())];
            let reply = host.generate(Some(&turns), None, 24)?;
            let format = reply["response"].as_str().is_some_and(|s| {
                s.trim()
                    .trim_end_matches(['.', '!'])
                    .eq_ignore_ascii_case(key)
            });
            rows.push(json!({"prompt":prompt,"reply":reply,"exact_format":format}));
        }
        run["transfer"] = Value::Array(rows);
        let short_ok = transfer_passed(&run["transfer"]);
        if short_ok && host.capacity > 1024 {
            let question = format!(
                "{}\nWhat is the capital of France? Answer with one word.",
                " hello".repeat(if host.binding == "dense" { 1030 } else { 980 })
            );
            let turns = vec![("user".to_owned(), question)];
            host.reset_dense();
            run["context_check"] = host.generate(Some(&turns), None, 10)?;
        }
        let ok = short_ok && context_passed(&run);
        run["approved"] = json!(ok);
        run["promoted"] = json!(ok);
    }
    host.validating = false;

    ensure(
        passed(&run) && run["context_check"]["generated_ids"] == json!([59604, 151645]),
        "NPU validation failed, chat withheld",
    )?;
    fs::create_dir_all(path.parent().unwrap())?;
    let sealed = target::protect(&serde_json::to_vec(&run)?, true)?;
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    f.write_all(&sealed)?;
    f.sync_all()?;
    println!("{run}");
    Ok(())
}
fn assess(host: &mut Host) -> Result<Value> {
    let mut format_checks = serde_json::Map::new();
    let mut checks = serde_json::Map::new();
    let mut samples = vec![];
    for (name, prompt, expected) in [
        (
            "Geography",
            "What is the capital of France? Answer with one word.",
            "paris",
        ),
        ("Arithmetic", "What is 2 + 2? Answer with one digit.", "4"),
        (
            "Replay",
            "What is the capital of France? Answer with one word.",
            "paris",
        ),
    ] {
        let t = vec![("user".to_string(), prompt.to_string())];
        let before = Instant::now();
        // Leave space for a complete sentence plus the stop token, even for a one-digit request.
        let r = host.generate(Some(&t), None, 24)?;
        let answer = r["response"]
            .as_str()
            .unwrap_or_default()
            .trim()
            .trim_end_matches(['.', '!']);
        format_checks.insert(name.into(), json!(answer.eq_ignore_ascii_case(expected)));
        checks.insert(
            name.into(),
            json!(
                correct(answer, expected)
                    && (!host.validating
                        || correct(
                            r["raw"]
                                .as_str()
                                .unwrap_or_default()
                                .trim()
                                .trim_end_matches(['.', '!']),
                            expected
                        ))
            ),
        );
        // Skip redundant probes once a candidate cannot qualify. Keep the last full
        // measurement for the UI if no strategy works.
        let rejected = host.validating
            && host.style != desktop::COMPLETION
            && (checks[name] != true || r["raw_eos"] != true);
        samples.push((r, before.elapsed().as_secs_f64()));
        if rejected {
            break;
        }
    }
    let pass = checks.values().filter(|v| **v == true).count();
    let exact = samples.len() == 3
        && samples[0].0["generated_ids"] == samples[2].0["generated_ids"]
        && samples[0].0["response"] == samples[2].0["response"];
    let initial = &samples[0].0;
    let stopped = samples.iter().all(|s| s.0["raw_eos"] == true);
    let run = json!({"style":host.style,"mode":"Performance","tiles":if host.cols.starts_with("[0"){20}else{16},"policy":host.binding,"checkpoint":host.hash,"format_checks":format_checks,"checked":if samples.len()==3{"2 questions and 1 replay"}else{"stopped after mismatch"},"checks":checks,"score":format!("{pass}/{}",samples.len()),"approved":pass==3&&exact&&stopped,"stop_check":stopped,"promoted":host.needs_profile() && pass==3 && exact && stopped,"peak_mib":peak(),"first_ms":initial["time_to_first_token_s"].as_f64().unwrap_or(0.)*1000.,"rate":initial["decode_tokens_per_s"],"latency":samples.get(2).map(|r|r.1),"samples":samples,"exact_replay":exact});
    Ok(run)
}
