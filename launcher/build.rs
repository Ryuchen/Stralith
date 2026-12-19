use std::{env, path::PathBuf, process::Command};

fn main() {
    translations();
    println!("cargo:rerun-if-changed=stralith.ico");
    println!("cargo:rerun-if-changed=stralith.rc");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows")
        || env::var_os("CARGO_FEATURE_DESKTOP").is_none()
    {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let msvc = env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
    let file = out.join(if msvc { "stralith.res" } else { "stralith.o" });
    let result = if msvc {
        Command::new("rc.exe")
            .args(["/nologo", "/fo"])
            .arg(&file)
            .arg("stralith.rc")
            .status()
    } else {
        Command::new("windres")
            .args(["-i", "stralith.rc", "-O", "coff", "-o"])
            .arg(&file)
            .status()
    };
    if result.is_ok_and(|s| s.success()) {
        println!(
            "cargo:rustc-link-arg-bin=stralith-launcher={}",
            file.display()
        );
    } else {
        println!("cargo:warning=Windows resource compiler unavailable, using default icon");
    }
}

// Compile both catalogs into the program. The Rust compiler checks format
// arguments for both languages and no locale files are needed at runtime.
fn translations() {
    use std::fmt::Write;
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let catalog = |name: &str| -> serde_json::Value {
        let path = format!("locales/{name}.json");
        println!("cargo:rerun-if-changed={path}");
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
    };
    let zh = catalog("zh-CN");
    let en = catalog("en-US");
    let mut code =
        String::from("pub fn t(s:&'static str)->&'static str{if !english(){return s} match s {\n");
    let mut formats = String::from("macro_rules! ui_format {\n");
    for group in ["labels", "validation", "messages"] {
        let source = zh[group].as_object().unwrap();
        let target = en[group].as_object().unwrap();
        assert_eq!(
            source.len(),
            target.len(),
            "locale size mismatch in {group}"
        );
        for (id, label) in source {
            let cn = label.as_str().unwrap();
            let eng = target[id]
                .as_str()
                .unwrap_or_else(|| panic!("Missing translation: {id}"));
            match group {
                "labels"=>writeln!(code,"{cn:?} => {eng:?},").unwrap(),
                "validation"=>writeln!(code,"({cn:?},{eng:?}),").unwrap(),
                _=>writeln!(formats,"({id:?}, $($args:tt)*) => {{ if crate::i18n::english() {{format!({eng:?}, $($args)*)}} else {{format!({cn:?}, $($args)*)}} }};").unwrap()
            }
        }
        match group {
            "labels" => code.push_str("_=>s,}}\nconst VALIDATION:&[(&str,&str)]=&[\n"),
            "validation" => code.push_str("];\n"),
            _ => formats.push_str("}\n"),
        }
    }
    std::fs::write(out.join("translations.rs"), code).unwrap();
    std::fs::write(out.join("messages.rs"), formats).unwrap();
}
