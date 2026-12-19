use serde_json::json;
use std::{fs, net::TcpListener, path::PathBuf, thread, time::Duration};
use stralith_launcher::{
    Health, Service,
    benchmark::{Runner, Suite},
    config::Profile,
    health,
};

#[test]
#[ignore = "Load the local Stralith model on a free loopback port"]
fn stralith_real_service() {
    let (mut service, _, _dir) = start_local();
    stop_local(&mut service);
}
fn start_local() -> (Service, Profile, tempfile::TempDir) {
    let path = PathBuf::from(std::env::var_os("STRALITH_CONFIG").unwrap());
    let original = Profile::read(&path).unwrap();
    println!(
        "Selected {} on port {} (LAN: {})",
        original.models[0].path.display(),
        original.port,
        original.lan
    );
    let dir = tempfile::tempdir().unwrap();
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();

    let mut cfg: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    cfg["server"]["port"] = json!(port);
    cfg["server"]["totals-file"] = json!(dir.path().join("totals.json"));
    let file = dir.path().join("qwen_config.json");
    fs::write(&file, cfg.to_string()).unwrap();
    let mut profile = Profile::read(&file).unwrap();
    profile.key = original.key;
    let mut service = Service::start(&profile, 0, false).unwrap();
    for _ in 0..180 {
        if matches!(health(port), Health::Ready(_)) || service.exit().unwrap().is_some() {
            break;
        }
        thread::sleep(Duration::from_millis(500));
    }
    let log = String::from_utf8_lossy(&fs::read(&service.log).unwrap()).into_owned();
    assert_eq!(
        health(port),
        Health::Ready(profile.models[0].name.clone()),
        "{log}"
    );
    assert!(log.contains("[Stralith] "));
    assert!(log.contains("stralith_proj=1,stralith_nvfp4=1"));
    (service, profile, dir)
}
fn stop_local(service: &mut Service) {
    service.stop().unwrap();
    fs::remove_file(&service.log).unwrap();
}

#[test]
#[ignore = "Requires STRALITH_CONFIG, GPU, four local banks and the MoE model"]
fn local_benchmark() {
    let (mut service, profile, _dir) = start_local();
    for suite in [Suite::Cmmlu, Suite::Mmlu, Suite::Arc, Suite::Gsm] {
        let runner = Runner {
            suite,
            port: profile.port,
            key: profile.key.clone(),
            models: vec![profile.models[0].name.clone()],
            effort: Default::default(),
            job: Default::default(),
        };
        let mut run = runner.start(1).unwrap();
        use stralith_launcher::benchmark::Step;
        assert!(matches!(run.next(), Some((0, Step::Loaded))));
        let Some((0, Step::Answer(answer))) = run.next() else {
            panic!("no answer")
        };
        assert!(run.next().is_none());
        println!("{suite:?}: {:?} / {}", answer.parsed, answer.q.answer);
        assert!(answer.parsed.is_some(), "{suite:?}: {}", answer.reply);
    }
    check_routes(&profile);
    let (_, frame) =
        stralith_launcher::api::Feed::default().read(profile.port, profile.key.as_deref(), &[]);
    assert!(frame.error.is_none(), "{:?}", frame.error);
    let metrics = frame.metrics;
    let hw = metrics.hardware.expect("hardware");
    println!(
        "CPU {:?}, GPUs {}, expert count {:?}, timings {}",
        hw.cpu,
        hw.gpus.len(),
        metrics.experts.total,
        metrics.requests.len()
    );
    assert!(hw.cpu.is_some() && !hw.gpus.is_empty());
    assert!(!metrics.experts.tier.is_empty());
    assert!(metrics.requests.iter().any(|r| r.decode_tok_s.is_some()));
    stop_local(&mut service);
}
#[test]
#[ignore = "Read telemetry from the configured local service"]
fn web_console_routes() {
    let path = PathBuf::from(std::env::var_os("STRALITH_CONFIG").unwrap());
    let p = Profile::read(&path).unwrap();
    check_routes(&p);
}
fn check_routes(p: &Profile) {
    let mut feed = stralith_launcher::api::Feed::default();
    let paths = [
        "/health",
        "/metrics",
        "/status",
        "/v1/status",
        "/v1/models",
        "/props",
        "/slots",
        "/api/logs?limit=300",
        "/api/monitor",
        "/api/salty/config",
        "/api/extra/version",
        "/api/docs/search?q=cache",
        "/api/docs/read?path=running.md",
        "/openapi.json",
        "/metrics?format=prometheus",
    ]
    .map(String::from);
    let (_, snapshot) = feed.read(p.port, p.key.as_deref(), &paths);
    assert!(snapshot.error.is_none(), "{:?}", snapshot.error);
    assert!(snapshot.state["engine"].is_object());
    assert!(snapshot.state["slots"].is_array());
    for (route, data) in &snapshot.extra {
        assert!(data.is_ok(), "{route} {:?}", data.as_ref().err());
    }
    assert!(
        snapshot
            .get("/metrics?format=prometheus")
            .as_str()
            .unwrap()
            .contains("# HELP")
    );
    let mut detail = vec![];
    if let Some(id) = snapshot.get("/api/monitor")["requests"][0]["id"].as_str() {
        detail.push(stralith_launcher::api::endpoints::request_detail(id));
    }
    let (_, next) = feed.read(p.port, p.key.as_deref(), &detail);
    assert!(next.error.is_none());
    if let Some(route) = detail.first() {
        assert!(next.get(route).get("input").is_some());
    }
}
