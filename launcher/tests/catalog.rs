use serde_json::{Value, json};
use std::{fs, net::TcpListener, path::PathBuf, thread, time::Duration};
use stralith_launcher::{
    Health, Service,
    api::{Evaluation, Feed},
    config::Profile,
    core::catalog::{Pack, scan},
    health,
};

#[test]
fn directory_entries_are_temporary_and_do_not_share_cache_paths() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.json");
    let first = dir.path().join("A.basalt");
    let next = dir.path().join("B.basalt");
    fs::write(&first, "a").unwrap();
    fs::write(&next, "b").unwrap();
    let data = json!({"version":2,"models":[{"alias":"B","model":"A.basalt","conversation-cache-dir":"cache","temperature":0.7}]});
    fs::write(&path, data.to_string()).unwrap();
    let mut p = Profile::read(&path).unwrap();
    p.add_packs(&[
        Pack {
            path: first,
            bytes: 1,
        },
        Pack {
            path: next.clone(),
            bytes: 1,
        },
        Pack {
            path: next.clone(),
            bytes: 1,
        },
    ]);
    assert_eq!(p.models.len(), 2);
    let cfg = p.runtime(1, false).unwrap();
    assert_eq!(cfg["models"][0]["alias"], "B-2");
    assert_eq!(cfg["models"][0]["model"], json!(next));
    assert!(cfg["models"][0].get("conversation-cache-dir").is_none());
    assert_eq!(cfg["models"][0]["temperature"], 0.7);
    assert_eq!(cfg["models"][1]["alias"], "B");
    assert_eq!(cfg["server"]["max-loaded-models"], 1);
    assert_eq!(cfg["server"]["model-cache-mib"], 0);
    assert_eq!(fs::read_to_string(path).unwrap(), data.to_string());
}

#[test]
#[ignore = "Requires two compatible Qwen4 packs, STRALITH_CONFIG and a free GPU"]
fn switch_local_models() {
    let dir = tempfile::tempdir().unwrap();
    let path = PathBuf::from(std::env::var_os("STRALITH_CONFIG").unwrap());
    let original = Profile::read(&path).unwrap();
    let mut data: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    data["server"]["port"] = json!(port);
    data["server"]["totals-file"] = json!(dir.path().join("totals.json"));
    data["models"][0]["model"] = json!(original.models[0].path);
    let cfg = dir.path().join("catalog.json");
    fs::write(&cfg, data.to_string()).unwrap();
    let mut p = Profile::read(&cfg).unwrap();
    p.key = original.key;
    let (drafter, vision) = p.scan_settings();
    let packs = scan(p.models[0].path.parent().unwrap(), &drafter, vision).unwrap();
    p.add_packs(&packs);
    assert!(p.models.len() > 1);
    let mut service = Service::start(&p, 0, false).unwrap();
    println!("{} packs, log {}", p.models.len(), service.log.display());
    for _ in 0..300 {
        if matches!(health(port), Health::Ready(_)) || service.exit().unwrap().is_some() {
            break;
        }
        thread::sleep(Duration::from_millis(500));
    }
    assert_eq!(health(port), Health::Ready(p.models[0].name.clone()));
    let key = p.key.as_deref();
    let models = Feed::default().read(port, key, &["/v1/models".into()]).1;
    let rows = models.get("/v1/models")["data"].as_array().unwrap();
    for row in rows {
        println!(
            "{} {} {}",
            row["id"], row["status"], row["reasoning"]["supported_efforts"]
        );
    }
    assert_eq!(rows.len(), p.models.len());
    let second = &p.models[1].name;
    Evaluation::default().load(port, key, second).unwrap();
    assert_eq!(health(port), Health::Ready(second.clone()));
    let after = Feed::default().read(port, key, &["/v1/models".into()]).1;
    assert_eq!(
        after.get("/v1/models")["data"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| r["status"]["value"] == "loaded")
            .count(),
        1
    );
    use stralith_launcher::{
        api::Effort,
        benchmark::{Runner, Step, Suite},
    };
    let models = vec![second.clone(), p.models[0].name.clone()];
    assert!(Effort::Low.supported(&models, rows));
    let runner = Runner {
        suite: Suite::Cmmlu,
        models,
        port,
        key: p.key.clone(),
        job: Default::default(),
        effort: Effort::Low,
    };
    let mut prompts = Vec::new();
    for (index, step) in runner.start(1).unwrap() {
        match step {
            Step::Loaded => println!("model {} ready", index + 1),
            Step::Failed(e) => panic!("{e}"),
            Step::Answer(a) => {
                println!("answer {:?}, elapsed {:.2}s", a.parsed, a.seconds);
                assert!(
                    a.parsed.is_some(),
                    "No final answer: {:?}",
                    a.reply.chars().take(50).collect::<String>()
                );
                println!("Reasoning tokens: {:?}", a.reasoning_tokens);
                prompts.push(a.q.prompt);
            }
        }
    }
    assert_eq!(prompts.len(), 2);
    assert_eq!(prompts[0], prompts[1]);
    assert_eq!(health(port), Health::Ready(p.models[0].name.clone()));
    service.stop().unwrap();
    fs::remove_file(&service.log).unwrap();
}
