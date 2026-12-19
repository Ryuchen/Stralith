pub fn encode(s: &str) -> String {
    s.bytes()
        .map(|c| {
            if c.is_ascii_alphanumeric() || b"-_.~".contains(&c) {
                (c as char).to_string()
            } else {
                format!("%{c:02X}")
            }
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Endpoint {
    Stream,
    Health,
    Metrics,
    Status,
    Service,
    Models,
    Props,
    Slots,
    Settings,
    Version,
    Schema,
    Docs,
    Requests,
    Logs,
    Prometheus,
}

impl Endpoint {
    pub const fn path(self) -> &'static str {
        match self {
            Self::Stream => "/api/state/stream",
            Self::Health => "/health",
            Self::Metrics => "/metrics",
            Self::Status => "/status",
            Self::Service => "/v1/status",
            Self::Models => "/v1/models",
            Self::Props => "/props",
            Self::Slots => "/slots",
            Self::Settings => "/api/salty/config",
            Self::Version => "/api/extra/version",
            Self::Schema => "/openapi.json",
            Self::Docs => "/api/docs/search",
            Self::Requests => "/api/monitor",
            Self::Logs => "/api/logs?limit=300",
            Self::Prometheus => "/metrics?format=prometheus",
        }
    }

    pub fn paths(self, article: Option<&str>, search: &str) -> Vec<String> {
        match self {
            Self::Stream => vec![],
            Self::Docs => vec![match article {
                Some(p) => format!("/api/docs/read?path={}", encode(p)),
                None => format!("{}?q={}", self.path(), encode(search)),
            }],
            other => vec![other.path().into()],
        }
    }
}

pub const LOGS: &str = Endpoint::Logs.path();
pub const MONITOR: &str = Endpoint::Requests.path();
pub fn request_detail(id: &str) -> String {
    format!("{MONITOR}?id={}", encode(id))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_fetch_extra_routes_for_the_selected_page() {
        assert!(Endpoint::Stream.paths(None, "").is_empty());
        assert_eq!(
            Endpoint::Docs.paths(None, "a+b"),
            ["/api/docs/search?q=a%2Bb"]
        );
        assert_eq!(
            Endpoint::Docs.paths(Some("dir/file.md"), ""),
            ["/api/docs/read?path=dir%2Ffile.md"]
        );
        assert_eq!(Endpoint::Logs.paths(None, ""), ["/api/logs?limit=300"]);
        assert_eq!(request_detail("a&b"), "/api/monitor?id=a%26b");
    }
}
