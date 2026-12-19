use serde_json::{Value, json};
use std::fs;
use stralith_launcher::{
    config::Profile,
    parameters::{FIELDS, Preset},
};

fn setup() -> (tempfile::TempDir, Profile, Value) {
    let temp = tempfile::tempdir().unwrap();
    let data = json!({"version":2,"server":{"host":"0.0.0.0","port":8080,"thinking-temperature":0.9},
        "engine":{"max-context":16384,"top-p":0.95},"models":[
        {"alias":"A","model":"test.basalt","unrelated":{"sample":[1,2]},"temperature":0.7,"max-context":32768,"grammar":false,"top_k":5},
        {"alias":"B","model":"other.basalt","temperature":0.3}
    ]});
    let path = temp.path().join("settings.json");
    fs::write(&path, format!("\u{feff}{data}\r\n")).unwrap();
    fs::write(temp.path().join("test.basalt"), "mock").unwrap();
    let p = Profile::read(&path).unwrap();
    (temp, p, data)
}
#[test]
fn edit_roundtrip_and_backup() {
    let (_temp, p, mut expected) = setup();
    let before = fs::read(&p.path).unwrap();
    assert_eq!(p.overrides(0, "top-p"), (String::new(), "0.95".into()));
    assert_eq!(p.overrides(0, "top-k").0, "5");
    let backup = p
        .save_parameters(
            0,
            &[
                ("temperature", "0.25".into()),
                ("max-context", "".into()),
                ("grammar", "true".into()),
                ("top-k", "10".into()),
                ("reasoning-effort", "high".into()),
                ("kv", "int8".into()),
                ("prefill", "auto:8192".into()),
                ("gpu", "0".into()),
            ],
        )
        .unwrap()
        .unwrap();
    assert_eq!(fs::read(&backup).unwrap(), before);
    assert!(backup.starts_with(p.root().join("backups/config/launcher")));
    expected["models"][0]
        .as_object_mut()
        .unwrap()
        .remove("max-context");
    for (key, value) in [
        ("temperature", json!(0.25)),
        ("grammar", json!(true)),
        ("top_k", json!(10)),
        ("reasoning-effort", json!("high")),
        ("kv", json!("int8")),
        ("prefill", json!("auto:8192")),
        ("gpu", json!("0")),
    ] {
        expected["models"][0][key] = value;
    }
    let text = fs::read_to_string(&p.path).unwrap();
    assert!(text.starts_with('\u{feff}') && text.ends_with("\r\n"));
    assert_eq!(
        serde_json::from_str::<Value>(text.trim_start_matches('\u{feff}')).unwrap(),
        expected
    );
    let after = Profile::read(&p.path).unwrap();
    assert_eq!(after.models[0].context, "16384");
    assert_eq!(after.models[0].kv, "INT8");
    assert_eq!(
        after.runtime(0, false).unwrap()["models"][0],
        expected["models"][0]
    );
}
#[test]
fn invalid_edit_is_not_partially_written() {
    let (_temp, p, _) = setup();
    let before = fs::read(&p.path).unwrap();
    for (key, bad) in [
        ("top-p", "0"),
        ("relaxed-drafting", "0"),
        ("kv-pool", "false"),
        ("top-k", "-2"),
        ("temperature", "NaN"),
        ("temperature", "-1"),
        ("max-context", "1.5"),
        ("repetition-penalty", "0"),
        ("max-running", "65"),
        ("penalty-last-n", "4097"),
        ("gpu", "0,"),
        ("prefill", "auto:0"),
        ("grammar", "yes"),
        ("video-max-tokens", "63"),
        ("reasoning-effort", "nope"),
        ("model", "other.basalt"),
        ("alias", "C"),
    ] {
        assert!(
            p.save_parameters(0, &[("top-k", "10".into()), (key, bad.into())])
                .is_err(),
            "accepted {key} {bad}"
        );
    }
    assert!(
        p.save_parameters(0, &[("kv", "k8v4".into()), ("kv-resident", "20480".into())])
            .is_err()
    );
    assert_eq!(fs::read(&p.path).unwrap(), before);
    assert!(!p.root().join("backups").exists());
}
#[test]
fn no_op_and_external_changes() {
    let (_temp, p, _) = setup();
    assert!(
        p.save_parameters(0, &[("top-p", "".into()), ("temperature", "0.7".into())])
            .unwrap()
            .is_none()
    );
    assert!(!p.root().join("backups").exists());
    p.save_parameters(1, &[("temperature", "0.9".into())])
        .unwrap();
    let newer = fs::read(&p.path).unwrap();
    assert!(
        p.save_parameters(0, &[("temperature", "1".into())])
            .is_err()
    );
    assert_eq!(fs::read(&p.path).unwrap(), newer);
}
#[test]
fn field_list_is_unique() {
    let mut keys = std::collections::BTreeSet::new();
    for field in FIELDS.iter().flat_map(|group| group.iter()) {
        assert!(keys.insert(field.key));
    }
    assert_eq!(keys.len(), 45);
}

#[test]
fn presets_only_change_reasoning_and_export_the_request_cap() {
    let (_temp, mut profile, mut expected) = setup();
    let options = Preset::load(&profile).unwrap();
    assert_eq!(options.len(), 4);
    for (preset, (effort, budget, output)) in options.iter().zip([
        ("xhigh", 24576, 65536),
        ("high", 8192, 24576),
        ("medium", 4096, 16384),
        ("medium", 1024, 2048),
    ]) {
        assert_eq!(
            preset.request("B"),
            json!({"model":"B","reasoning_effort":effort,
            "reasoning_budget_tokens":budget,"max_tokens":output})
        );
        let backup = profile
            .save_parameters(1, &preset.edits())
            .unwrap()
            .unwrap();
        let read = |path: &std::path::Path| {
            serde_json::from_str::<Value>(
                fs::read_to_string(path)
                    .unwrap()
                    .trim_start_matches('\u{feff}'),
            )
            .unwrap()
        };
        assert_eq!(read(&backup), expected);
        expected["models"][1]["reasoning-effort"] = json!(effort);
        expected["models"][1]["reasoning-budget-tokens"] = json!(budget);
        assert_eq!(read(&profile.path), expected);
        profile = Profile::read(&profile.path).unwrap();
        assert!(
            profile
                .save_parameters(1, &preset.edits())
                .unwrap()
                .is_none()
        );
    }
}

#[test]
fn custom_presets_and_resident_budget_are_validated() {
    let (temp, profile, _) = setup();
    let dir = temp.path().join("presets");
    fs::create_dir(&dir).unwrap();
    let path = dir.join("qwen4-chat.json");
    let mut data: Value = serde_json::from_str(include_str!("../presets/qwen4-chat.json")).unwrap();
    data["quick"]["max_tokens"] = json!(3000);
    fs::write(&path, data.to_string()).unwrap();
    assert_eq!(Preset::load(&profile).unwrap()[3].output, 3000);
    data["quick"]["reasoning_budget_tokens"] = json!(3000);
    fs::write(&path, data.to_string()).unwrap();
    assert!(Preset::load(&profile).is_err());
    for bad in ["0", "-1", "NaN", "inf"] {
        assert!(
            profile
                .save_parameters(0, &[("resident-budget-gib", bad.into())])
                .is_err()
        );
    }
    profile
        .save_parameters(0, &[("resident-budget-gib", "9.5".into())])
        .unwrap();
    assert_eq!(
        Profile::read(&profile.path)
            .unwrap()
            .overrides(0, "resident-budget-gib")
            .0,
        "9.5"
    );
}

#[test]
#[ignore = "Set STRALITH_CONFIG to a v2 profile. Only a temporary copy is written."]
fn real_profile_roundtrip() {
    let source = std::env::var_os("STRALITH_CONFIG").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.json");
    fs::copy(&source, &path).unwrap();
    let original = fs::read(&source).unwrap();
    let p = Profile::read(&path).unwrap();
    let mut keys = std::collections::BTreeSet::new();
    for index in 0..p.models.len() {
        for field in FIELDS.iter().flat_map(|group| group.iter()) {
            let (s, _) = p.overrides(index, field.key);
            if !s.is_empty() {
                field
                    .parse(&s)
                    .unwrap_or_else(|e| panic!("{} {e}", field.key));
                keys.insert(field.key);
            }
        }
    }
    let before = fs::read_to_string(&path).unwrap();
    let mut expected: Value = serde_json::from_str(before.trim_start_matches('\u{feff}')).unwrap();
    let edits = [
        ("temperature", "0.625".into()),
        ("reasoning-budget-tokens", "8192".into()),
        ("max-context", "131072".into()),
        ("pool-workers", "4".into()),
        ("stall-seconds", "90".into()),
    ];
    let saved = p.save_parameters(0, &edits).unwrap().unwrap();
    for (key, value) in edits {
        expected["models"][0][key] = serde_json::from_str(&value).unwrap();
    }
    let after = Profile::read(&path).unwrap();
    assert_eq!(after.models[0].context, "131072");
    let file = fs::read_to_string(&path).unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(file.trim_start_matches('\u{feff}')).unwrap(),
        expected
    );
    assert_eq!(fs::read(saved).unwrap(), original);
    assert_eq!(fs::read(&source).unwrap(), original);
    println!(
        "{} models, {} distinct parameter keys checked",
        p.models.len(),
        keys.len()
    );
}
