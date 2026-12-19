//! Hardware information available before the model server starts.
#[cfg(windows)]
mod windows {
    use serde_json::{Value, json};
    use std::{mem::size_of, os::windows::process::CommandExt, process::Command, ptr::null_mut};
    use windows_sys::{
        Win32::{
            Foundation::FILETIME,
            System::{Registry::*, SystemInformation::*, Threading::GetSystemTimes},
        },
        core::w,
    };

    fn cpu_name() -> Option<String> {
        let mut name = [0u16; 256];
        let mut bytes = size_of_val(&name) as u32;
        // The registry length is in bytes, including the trailing NUL.
        let ret = unsafe {
            RegGetValueW(
                HKEY_LOCAL_MACHINE,
                w!("HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0"),
                w!("ProcessorNameString"),
                RRF_RT_REG_SZ,
                null_mut(),
                name.as_mut_ptr().cast(),
                &mut bytes,
            )
        };
        (ret == 0).then(|| {
            String::from_utf16_lossy(&name[..bytes as usize / 2])
                .trim_matches('\0')
                .trim()
                .to_owned()
        })
    }
    fn cores() -> Option<usize> {
        let mut len = 0;
        // Query the byte count first, then allocate an aligned array of records.
        unsafe { GetLogicalProcessorInformation(null_mut(), &mut len) };
        let mut info = vec![
            SYSTEM_LOGICAL_PROCESSOR_INFORMATION::default();
            len as usize / size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION>()
        ];
        if info.is_empty()
            || unsafe { GetLogicalProcessorInformation(info.as_mut_ptr(), &mut len) } == 0
        {
            return None;
        }
        Some(
            info.iter()
                .filter(|x| x.Relationship == RelationProcessorCore)
                .count(),
        )
    }
    fn cpu_load(last: &mut Option<(u64, u64)>) -> Option<f64> {
        let (mut idle, mut kernel, mut user) = (
            FILETIME::default(),
            FILETIME::default(),
            FILETIME::default(),
        );
        // Kernel time includes idle time. All three counters share the same units.
        if unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) } == 0 {
            return None;
        }
        let ticks = |t: FILETIME| ((t.dwHighDateTime as u64) << 32) + t.dwLowDateTime as u64;
        let total = ticks(kernel) + ticks(user);
        let idle = ticks(idle);
        let (old, rest) = last.replace((total, idle))?;
        let dt = total.checked_sub(old)?;
        (dt > 0).then(|| 100. * dt.saturating_sub(idle.saturating_sub(rest)) as f64 / dt as f64)
    }
    pub fn sample(last: &mut Option<(u64, u64)>) -> Value {
        let mut mem = MEMORYSTATUSEX {
            dwLength: size_of::<MEMORYSTATUSEX>() as u32,
            ..Default::default()
        };
        let ok = unsafe { GlobalMemoryStatusEx(&mut mem) } != 0;
        let mut hw = json!({"cpu":cpu_load(last),"ram_used":ok.then(||mem.ullTotalPhys-mem.ullAvailPhys),"ram_total":ok.then_some(mem.ullTotalPhys),"gpus":[]});
        let mut st = json!({"cpu_name":cpu_name(),"cores":cores(),"threads":std::thread::available_parallelism().ok().map(usize::from),"gpus":[]});
        let bin = std::path::PathBuf::from(std::env::var_os("SystemRoot").unwrap_or_default())
            .join("System32/nvidia-smi.exe");
        if bin.is_absolute() && let Ok(out)=Command::new(bin).creation_flags(0x08000000).args(["--query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu,power.draw,power.limit,temperature.gpu,clocks.sm,clocks.mem,pcie.link.gen.current,pcie.link.width.current,pci.bus_id","--format=csv,noheader,nounits"]).output() && out.status.success(){
 for row in String::from_utf8_lossy(&out.stdout).lines(){
 let parts=row.split(',').map(str::trim).collect::<Vec<_>>();
 if parts.len()!=14{continue}
 let num=|i:usize|parts[i].parse::<f64>().ok().filter(|v|v.is_finite());
 let index=parts[0].parse::<usize>().unwrap_or_default();
 let bytes=|i|num(i).map(|x|(x*1048576.)as u64);
 st["driver"]=parts[2].into();
 st["gpus"].as_array_mut().unwrap().push(json!({"index":index,"name":parts[1],"bus":parts[13]}));
 hw["gpus"].as_array_mut().unwrap().push(json!({"index":index,"mem_total":bytes(3),"mem_used":bytes(4),"util":num(5),"power":num(6),"power_limit":num(7),"temp":num(8),"sm_clock":num(9),"mem_clock":num(10),"pcie_gen":num(11),"pcie_width":num(12)}));
 }
 }
        json!({"hardware":hw,"hardware_static":st})
    }
}
#[cfg(windows)]
pub use windows::sample;
#[cfg(not(windows))]
pub fn sample(_: &mut Option<(u64, u64)>) -> serde_json::Value {
    serde_json::Value::Null
}

#[cfg(all(test, windows))]
mod tests {
    #[test]
    #[ignore = "Read this Windows machine's CPU, memory and NVIDIA adapter"]
    fn local_hardware() {
        let mut cpu = None;
        let first = super::sample(&mut cpu);
        let second = super::sample(&mut cpu);
        assert!(first["hardware_static"]["cpu_name"].is_string());
        assert!(second["hardware"]["cpu"].is_number());
        assert!(second["hardware"]["ram_total"].as_u64().unwrap() > 0);
        assert!(second["hardware_static"]["gpus"][0]["name"].is_string());
        assert!(second["hardware"]["gpus"][0]["mem_total"].as_u64().unwrap() > 0);
    }
}
