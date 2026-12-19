use serde_json::json;
use std::{
    fs,
    io::{Read, Write},
    net::TcpListener,
    thread,
    time::Duration,
};
use stralith_launcher::{
    Health, Service,
    config::{Profile, engine},
    health, tail,
};

fn fixture(port: u16) -> (tempfile::TempDir, Profile) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.json");
    fs::write(dir.path().join("dummy.basalt"), "placeholder").unwrap();
    fs::write(
        &path,
        json!({"version":2,"server":{"port":port,"mock-engine":true,"host":"0.0.0.0"},"models":[
               {"alias":"First","model":"dummy.basalt"},{"alias":"Second","model":"dummy.basalt"}
        ]})
        .to_string(),
    )
    .unwrap();
    let profile = Profile::read(&path).unwrap();
    (dir, profile)
}

#[test]
fn reorders_in_memory_only() {
    let (_dir, p) = fixture(8302);
    let orig = fs::read(&p.path).unwrap();
    let c = p.runtime(1, false).unwrap();
    assert_eq!(c["models"][0]["alias"], "Second");
    assert_eq!(c["models"][1]["alias"], "First");
    assert_eq!(c["models"][0]["model"], "dummy.basalt");
    assert_eq!(c["server"]["host"], "127.0.0.1");
    assert_eq!(
        c["server"]["totals-file"],
        p.path.with_extension("totals.json").to_str().unwrap()
    );
    assert_eq!(p.runtime(0, true).unwrap()["server"]["host"], "0.0.0.0");
    assert_eq!(fs::read(&p.path).unwrap(), orig);
    assert!(p.runtime(2, false).is_err());
}
#[test]
fn rejects_broken_configs() {
    let (_dir, p) = fixture(8080);
    for data in [
        json!({"version":2,"models":[]}),
        json!({"version":2,"server":{"port":65536},"models":[{"model":"a"}]}),
        json!({"version":2,"models":[{"alias":"a","model":"1"},{"alias":"A","model":"2"}]}),
    ] {
        fs::write(&p.path, data.to_string()).unwrap();
        assert!(Profile::read(&p.path).is_err());
    }
    fs::write(
        &p.path,
        r#"{"version":2,"models":[{"model":"missing.basalt"}]}"#,
    )
    .unwrap();
    assert!(Profile::read(&p.path).unwrap().runtime(0, false).is_err());
}
#[test]
fn protects_busy_port() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let (_dir, p) = fixture(port);
    assert!(
        Service::start(&p, 0, false)
            .err()
            .unwrap()
            .to_string()
            .contains("端口")
    );
    assert_eq!(listener.local_addr().unwrap().port(), port);
}
#[test]
fn detects_stralith_and_foreign_http() {
    for (body, expected) in [
        (json!({"loaded":true}), Health::Occupied),
        (
            json!({"service":"stralith","status":"loading","percent":31}),
            Health::Loading("31%".into()),
        ),
        (
            json!({"service":"stralith","model":"test","loaded":true}),
            Health::Ready("test".into()),
        ),
    ] {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            let (mut client, _) = l.accept().unwrap();
            let mut bytes = [0u8; 256];
            // Read the complete request before closing the socket on Windows.
            let mut n = 0;
            while !bytes[..n].ends_with(b"\r\n\r\n") {
                let count = client.read(&mut bytes[n..]).unwrap();
                assert!(count > 0);
                n += count;
            }
            assert!(bytes[..n].starts_with(b"GET /health "));
            write!(client, "HTTP/1.0 200 OK\r\nConnection: close\r\n\r\n{body}").unwrap();
        });
        assert_eq!(health(port), expected);
        server.join().unwrap();
    }
}
#[test]
fn reads_bounded_log_tail() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("stdout.log");
    fs::write(
        &file,
        (0..330).map(|i| format!("第{i}行\r\n")).collect::<String>(),
    )
    .unwrap();
    let lines = tail(&file).unwrap();
    assert_eq!(lines.len(), 100);
    assert_eq!(lines.last().unwrap(), "第329行");
}
#[test]
fn project_binaries_use_stralith_names() {
    assert_eq!(engine().file_stem().unwrap(), "stralith");
    assert!(
        stralith_launcher::config::python()
            .starts_with(stralith_launcher::config::home().join(".venv"))
    );
}
#[test]
#[ignore = "Uses the Stralith mock engine"]
fn mock_service_lifecycle() {
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let (dir, p) = fixture(port);
    let orig = fs::read(&p.path).unwrap();
    let mut service = Service::start(&p, 1, false).unwrap();
    for _ in 0..100 {
        if matches!(health(port), Health::Ready(_) | Health::Idle(_)) {
            break;
        }
        if service.exit().unwrap().is_some() {
            break;
        }
        thread::sleep(Duration::from_millis(150));
    }
    let result = health(port);
    assert!(
        matches!(result,Health::Ready(ref n)|Health::Idle(ref n) if n=="Second"),
        "{result:?} {:?}",
        tail(&service.log)
    );
    let log = service.log.clone();
    service.stop().unwrap();
    drop(service);
    for _ in 0..30 {
        if health(port) == Health::Offline {
            break;
        }
        thread::sleep(Duration::from_millis(100));
    }
    assert_eq!(health(port), Health::Offline);
    assert!(tail(&log).unwrap().len() > 1);
    fs::remove_file(log).unwrap();
    assert_eq!(fs::read(&p.path).unwrap(), orig);
    assert!(fs::read_dir(dir.path()).unwrap().all(|f| {
        !f.unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".stralith-run-")
    }));
}
