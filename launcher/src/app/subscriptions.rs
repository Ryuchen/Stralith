use super::Launcher;
use gpui_kit::Context;
use std::time::Duration;
use stralith_launcher::{api::Feed, tail, telemetry::hardware::Machine};
impl Launcher {
    pub(super) fn subscribe(cx: &mut Context<Self>) {
        Self::sample_hardware(cx);
        cx.on_app_quit(|v, _| {
            v.bench.cancel();
            v.library.cancel();
            v.session.service.take();
            async {}
        })
        .detach();
        Self::watch_service(cx);
    }
    fn sample_hardware(cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            let mut cpu = None;
            loop {
                let Ok(refresh) = this.update(cx, |v, _| {
                    v.monitor.machine.details.is_null()
                        || v.monitor.data.state["hardware"].is_null()
                }) else {
                    break;
                };
                if refresh {
                    let (info, prev) = cx
                        .background_executor()
                        .spawn(async move { (Machine::sample(&mut cpu), cpu) })
                        .await;
                    cpu = prev;
                    if this
                        .update(cx, |v, cx| {
                            v.monitor.machine = info;
                            cx.notify()
                        })
                        .is_err()
                    {
                        break;
                    }
                }
                cx.background_executor().timer(Duration::from_secs(2)).await;
            }
        })
        .detach();
    }
    fn watch_service(cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            let mut feed = Feed::default();
            let mut last = 0;
            loop {
                let Ok((target, log, revision, paths)) = this.update(cx, |v, _| {
                    (
                        v.session.profile.as_ref().map(|p| (p.port, p.key.clone())),
                        v.session.log.clone(),
                        v.session.revision,
                        v.paths(),
                    )
                }) else {
                    break;
                };
                if last != revision {
                    feed = Feed::default();
                    last = revision;
                }
                let (returned, state, mut data, lines, paths) = cx
                    .background_executor()
                    .spawn(async move {
                        let (state, data) = target
                            .map(|(port, key)| feed.read(port, key.as_deref(), &paths))
                            .unwrap_or_default();
                        let lines = log.and_then(|p| tail(&p).ok());
                        (feed, state, data, lines, paths)
                    })
                    .await;
                feed = returned;
                let online = !data.state.is_null() && data.error.is_none();
                if this
                    .update(cx, |v, cx| {
                        if revision != v.session.revision {
                            return;
                        }
                        let mut changed = !data.state.is_null()
                            || !v.monitor.data.state.is_null()
                            || v.monitor.data.error != data.error;
                        if paths != v.paths() {
                            data.extra.clear();
                        }
                        if data.state["started"] != v.monitor.data.state["started"] {
                            v.nav.clear_selection();
                        }
                        v.monitor.data = data;
                        if let Some(lines) = lines
                            && lines != v.session.lines
                        {
                            v.session.lines = lines;
                            changed = true
                        }
                        if let Some(s) = v.session.service.as_mut() {
                            match s.exit() {
                                Ok(Some(exit)) => {
                                    v.session.service = None;
                                    v.fail(ui_format!("server_exited", exit = exit));
                                    changed = true;
                                }
                                Err(err) => {
                                    v.fail(err.to_string());
                                    changed = true;
                                }
                                _ => {
                                    changed = true;
                                }
                            }
                        }
                        if let stralith_launcher::Health::Ready(name) = &state
                            && v.editor.is_none()
                            && v.session.service.is_some()
                            && let Some(i) = v
                                .session
                                .profile
                                .as_ref()
                                .and_then(|p| p.models.iter().position(|m| &m.name == name))
                        {
                            v.session.selected = i;
                        }
                        if state != v.session.status {
                            v.session.status = state;
                            changed = true
                        }
                        if v.copied
                            .is_some_and(|t| t.elapsed() > Duration::from_secs(2))
                        {
                            v.copied = None;
                            changed = true
                        }
                        if changed {
                            cx.notify()
                        }
                    })
                    .is_err()
                {
                    break;
                }
                cx.background_executor()
                    .timer(Duration::from_millis(if online { 45 } else { 950 }))
                    .await;
            }
        })
        .detach();
    }
}
