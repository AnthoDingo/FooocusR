//! Security layers: API key auth, per-client rate limiting, CORS and body limits.
//!
//! Protected paths are `/v1/*` and `/metrics` (API server) and `/api/*` (web UI server);
//! everything else (UI page, `/health`, `/docs`, `/swagger.yaml`) stays public.

use crate::core::config::Config;
use axum::{
    extract::{ConnectInfo, DefaultBodyLimit, Request, State},
    http::{header, HeaderMap, HeaderValue, Method, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    Json, Router,
};
use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use tower_http::cors::{AllowOrigin, CorsLayer};

/// Max JSON request body size.
pub const MAX_BODY_BYTES: usize = 64 * 1024;
/// Max prompt / negative prompt length (characters).
pub const MAX_PROMPT_CHARS: usize = 2000;
/// Environment variable overriding `api_keys` (comma-separated).
pub const API_KEYS_ENV: &str = "FOOOCUSR_API_KEYS";

/// Validates a prompt length; returns a 400-ready message on failure.
pub fn validate_prompt(field: &str, text: &str) -> Result<(), String> {
    let len = text.chars().count();
    if len > MAX_PROMPT_CHARS {
        return Err(format!("{} too long: {} characters (max {})", field, len, MAX_PROMPT_CHARS));
    }
    Ok(())
}

/// Nettoie un prompt avant usage : les caractères de contrôle (retours à la ligne,
/// tabulations, NUL, séquences d'échappement de terminal ESC…) et les caractères de
/// mise en forme invisibles (marques bidi U+202A..U+202E / U+2066..U+2069, espaces de
/// largeur nulle) deviennent des espaces. Ils ne servent à rien pour l'encodeur de
/// texte, et permettraient de falsifier les logs, de piloter un terminal qui les
/// affiche ou de produire des métadonnées PNG non conformes (NUL dans tEXt).
pub fn clean_prompt(text: &str) -> String {
    let invisible = |c: char| matches!(c, '\u{200B}'..='\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2060}'..='\u{2069}' | '\u{FEFF}');
    let s: String = text.chars().map(|c| if c.is_control() || invisible(c) { ' ' } else { c }).collect();
    s.trim().to_string()
}

/// Parses a comma-separated key list (empty entries ignored).
pub fn parse_key_list(s: &str) -> Vec<String> {
    s.split(',').map(str::trim).filter(|k| !k.is_empty()).map(String::from).collect()
}

/// Keys in effect: `FOOOCUSR_API_KEYS` if set and non-empty, else `config.api_keys`.
pub fn effective_keys(config: &Config) -> Vec<String> {
    match std::env::var(API_KEYS_ENV) {
        Ok(v) if !parse_key_list(&v).is_empty() => parse_key_list(&v),
        _ => config.api_keys.iter().map(|k| k.trim().to_string()).filter(|k| !k.is_empty()).collect(),
    }
}

/// Constant-time comparison: time depends only on `a.len()` (the configured key).
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = (a.len() != b.len()) as u8;
    for (i, x) in a.iter().enumerate() {
        diff |= x ^ b.get(i).copied().unwrap_or(0);
    }
    diff == 0
}

/// Token-bucket rate limiter keyed by client identity.
pub struct RateLimiter {
    per_minute: u32,
    buckets: Mutex<HashMap<String, (f64, Instant)>>,
}

impl RateLimiter {
    pub fn new(per_minute: u32) -> Self {
        Self { per_minute, buckets: Mutex::new(HashMap::new()) }
    }

    /// `Ok(())` if allowed, else `Err(retry_after)`.
    pub fn check(&self, key: &str) -> Result<(), Duration> {
        self.check_at(key, Instant::now())
    }

    fn check_at(&self, key: &str, now: Instant) -> Result<(), Duration> {
        if self.per_minute == 0 {
            return Ok(());
        }
        let cap = self.per_minute as f64;
        let rate = cap / 60.0; // tokens per second
        let mut map = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
        if map.len() > 10_000 {
            // Drop buckets that would be full again anyway.
            map.retain(|_, (t, last)| *t + now.saturating_duration_since(*last).as_secs_f64() * rate < cap);
        }
        let (tokens, last) = map.entry(key.to_string()).or_insert((cap, now));
        *tokens = (*tokens + now.saturating_duration_since(*last).as_secs_f64() * rate).min(cap);
        *last = now;
        if *tokens >= 1.0 {
            *tokens -= 1.0;
            Ok(())
        } else {
            Err(Duration::from_secs_f64((1.0 - *tokens) / rate))
        }
    }
}

/// Shared security state (one per process, shared by API and UI servers).
pub struct Security {
    keys: Vec<String>,
    limiter: RateLimiter,
    cors_origins: Vec<String>,
}

impl Security {
    pub fn new(keys: Vec<String>, rate_limit_per_minute: u32, cors_origins: Vec<String>) -> Self {
        Self { keys, limiter: RateLimiter::new(rate_limit_per_minute), cors_origins }
    }

    pub fn from_config(config: &Config) -> Self {
        Self::new(effective_keys(config), config.rate_limit_per_minute, config.cors_allowed_origins.clone())
    }

    pub fn auth_enabled(&self) -> bool {
        !self.keys.is_empty()
    }

    /// Checks a presented key against all configured keys without early exit.
    pub fn key_matches(&self, presented: &str) -> bool {
        self.keys.iter().fold(false, |ok, k| ct_eq(k.as_bytes(), presented.as_bytes()) | ok)
    }
}

/// Process-wide instance, built from the first config passed in.
pub fn shared(config: &Config) -> Arc<Security> {
    static INSTANCE: OnceLock<Arc<Security>> = OnceLock::new();
    Arc::clone(INSTANCE.get_or_init(|| Arc::new(Security::from_config(config))))
}

/// Extracts the key from `Authorization: Bearer <key>` or `X-API-Key`.
fn presented_key(headers: &HeaderMap) -> Option<&str> {
    if let Some(v) = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) {
        let v = v.trim();
        if v.len() > 7 && v[..7].eq_ignore_ascii_case("bearer ") {
            return Some(v[7..].trim());
        }
    }
    headers.get("x-api-key").and_then(|v| v.to_str().ok()).map(str::trim)
}

fn is_protected(path: &str) -> bool {
    path.starts_with("/v1/") || path == "/v1" || path.starts_with("/api/") || path == "/api" || path == "/metrics"
}

fn json_error(status: StatusCode, kind: &str, message: &str) -> Response {
    let body = serde_json::json!({ "error": { "message": message, "type": kind } });
    (status, Json(body)).into_response()
}

async fn guard(State(sec): State<Arc<Security>>, req: Request, next: Next) -> Response {
    if req.method() == Method::OPTIONS || !is_protected(req.uri().path()) {
        return next.run(req).await;
    }
    let key = presented_key(req.headers()).map(str::to_string);
    if sec.auth_enabled() {
        match key.as_deref() {
            Some(k) if sec.key_matches(k) => {}
            _ => {
                let mut resp = json_error(
                    StatusCode::UNAUTHORIZED,
                    "unauthorized",
                    "Missing or invalid API key (use 'Authorization: Bearer <key>' or 'X-API-Key')",
                );
                resp.headers_mut().insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
                return resp;
            }
        }
    }
    // Only state-changing (POST) requests are rate-limited, so status polling stays cheap.
    if req.method() == Method::POST {
        let ip = req.extensions().get::<ConnectInfo<SocketAddr>>().map(|c| c.0.ip());
        let client = match (sec.auth_enabled(), key) {
            (true, Some(k)) => format!("key:{}", k),
            _ => format!("ip:{}", ip.map(|i| i.to_string()).unwrap_or_else(|| "unknown".into())),
        };
        if let Err(retry) = sec.limiter.check(&client) {
            let secs = retry.as_secs_f64().ceil().max(1.0) as u64;
            let mut resp = json_error(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limited",
                &format!("Rate limit exceeded, retry in {}s", secs),
            );
            resp.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from(secs));
            return resp;
        }
    }
    next.run(req).await
}

/// Builds the CORS layer; `None` = no CORS headers (same-origin only).
pub fn cors_layer(origins: &[String]) -> Option<CorsLayer> {
    let origins: Vec<&str> = origins.iter().map(|o| o.trim()).filter(|o| !o.is_empty()).collect();
    if origins.is_empty() {
        return None;
    }
    let allow = if origins.contains(&"*") {
        AllowOrigin::any()
    } else {
        let list: Vec<HeaderValue> = origins
            .iter()
            .filter_map(|o| match HeaderValue::from_str(o.trim_end_matches('/')) {
                Ok(v) => Some(v),
                Err(_) => {
                    log::warn!("Ignoring invalid CORS origin '{}'", o);
                    None
                }
            })
            .collect();
        AllowOrigin::list(list)
    };
    Some(
        CorsLayer::new()
            .allow_origin(allow)
            .allow_methods([Method::GET, Method::POST, Method::DELETE, Method::OPTIONS])
            .allow_headers([header::AUTHORIZATION, header::CONTENT_TYPE, header::HeaderName::from_static("x-api-key")]),
    )
}

/// Wraps a router with body limit, auth/rate-limit guard and CORS (outermost).
/// En-têtes de sécurité sur toutes les réponses : pas d'interprétation d'un contenu
/// sous un autre type MIME, pas d'affichage dans un cadre d'un autre site
/// (clickjacking), pas d'URL envoyée en référent.
async fn security_headers(req: axum::extract::Request, next: middleware::Next) -> axum::response::Response {
    use axum::http::{header, HeaderValue};
    let mut res = next.run(req).await;
    let h = res.headers_mut();
    h.insert(header::X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff"));
    h.insert(header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY"));
    h.insert(header::REFERRER_POLICY, HeaderValue::from_static("no-referrer"));
    res
}

pub fn apply(router: Router, sec: Arc<Security>) -> Router {
    let cors = cors_layer(&sec.cors_origins);
    let router = router
        .layer(middleware::from_fn(security_headers))
        .layer(middleware::from_fn_with_state(sec, guard))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES));
    match cors {
        Some(c) => router.layer(c),
        None => router,
    }
}

fn is_loopback(addr: &str) -> bool {
    let a = addr.trim().trim_start_matches('[').trim_end_matches(']');
    a.eq_ignore_ascii_case("localhost") || a.parse::<IpAddr>().map(|ip| ip.is_loopback()).unwrap_or(false)
}

/// Prints warnings about risky settings at startup.
pub fn log_startup_warnings(config: &Config) {
    let sec = shared(config);
    let mut exposed = vec![];
    if !is_loopback(&config.api_addr) {
        exposed.push(format!("API on {}", config.api_addr));
    }
    if !config.disable_ui && !is_loopback(&config.ui_addr) {
        exposed.push(format!("Web UI on {}", config.ui_addr));
    }
    if sec.auth_enabled() {
        log::info!("API key authentication enabled ({} key(s)).", sec.keys.len());
    } else if !exposed.is_empty() {
        log::warn!(
            "WARNING: {} listening on a non-loopback address WITHOUT authentication. \
             Anyone on the network can generate images. Set `api_keys` in config.json \
             or the {} environment variable.",
            exposed.join(", "),
            API_KEYS_ENV
        );
    }
    if sec.cors_origins.iter().any(|o| o.trim() == "*") {
        log::warn!("CORS allows any origin (\"*\").");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::Body, routing::{get, post}};
    use tower::ServiceExt;

    fn app(sec: Security) -> Router {
        let r = Router::new()
            .route("/v1/x", post(|| async { "ok" }))
            .route("/v1/styles", get(|| async { "ok" }))
            .route("/api/x", post(|| async { "ok" }))
            .route("/", get(|| async { "page" }))
            .route("/metrics", get(|| async { "ok" }))
            .route("/health", get(|| async { "up" }));
        apply(r, Arc::new(sec))
    }

    fn keyed() -> Security {
        Security::new(vec!["secret1".into(), "other".into()], 0, vec![])
    }

    async fn send(app: &Router, req: axum::http::Request<Body>) -> Response {
        app.clone().oneshot(req).await.unwrap()
    }

    fn post_req(path: &str, hdr: Option<(&str, &str)>) -> axum::http::Request<Body> {
        let mut b = axum::http::Request::post(path);
        if let Some((k, v)) = hdr {
            b = b.header(k, v);
        }
        b.body(Body::empty()).unwrap()
    }

    #[test]
    fn constant_time_eq() {
        assert!(ct_eq(b"abc", b"abc"));
        assert!(!ct_eq(b"abc", b"abd"));
        assert!(!ct_eq(b"abc", b"ab"));
        assert!(!ct_eq(b"", b"a"));
        assert!(ct_eq(b"", b""));
    }

    #[tokio::test]
    async fn auth_bearer_header_and_wrong_key() {
        let a = app(keyed());
        assert_eq!(send(&a, post_req("/v1/x", Some(("authorization", "Bearer secret1")))).await.status(), 200);
        assert_eq!(send(&a, post_req("/api/x", Some(("x-api-key", "other")))).await.status(), 200);
        let r = send(&a, post_req("/v1/x", Some(("authorization", "Bearer nope")))).await;
        assert_eq!(r.status(), 401);
        let body = axum::body::to_bytes(r.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["type"], "unauthorized");
        assert_eq!(send(&a, post_req("/v1/x", None)).await.status(), 401);
        assert_eq!(send(&a, post_req("/v1/x", Some(("authorization", "secret1")))).await.status(), 401);
        // Public routes
        let get = |p: &str| axum::http::Request::get(p).body(Body::empty()).unwrap();
        assert_eq!(send(&a, get("/")).await.status(), 200);
        assert_eq!(send(&a, get("/health")).await.status(), 200);
        assert_eq!(send(&a, get("/v1/styles")).await.status(), 401);
        assert_eq!(send(&a, get("/metrics")).await.status(), 401);
    }

    #[tokio::test]
    async fn no_keys_configured_is_open() {
        let a = app(Security::new(vec![], 0, vec![]));
        assert_eq!(send(&a, post_req("/v1/x", None)).await.status(), 200);
        assert_eq!(send(&a, post_req("/api/x", Some(("authorization", "Bearer x")))).await.status(), 200);
    }

    #[tokio::test]
    async fn body_limit_enforced() {
        let a = Router::new().route(
            "/v1/x",
            post(|Json(v): Json<serde_json::Value>| async move { v.to_string() }),
        );
        let a = apply(a, Arc::new(Security::new(vec![], 0, vec![])));
        let big = format!("{{\"p\":\"{}\"}}", "a".repeat(MAX_BODY_BYTES + 10));
        let req = axum::http::Request::post("/v1/x")
            .header("content-type", "application/json")
            .body(Body::from(big))
            .unwrap();
        assert_eq!(send(&a, req).await.status(), StatusCode::PAYLOAD_TOO_LARGE);
    }

    #[test]
    fn rate_limiter_token_bucket() {
        let l = RateLimiter::new(2);
        let t0 = Instant::now();
        assert!(l.check_at("a", t0).is_ok());
        assert!(l.check_at("a", t0).is_ok());
        let retry = l.check_at("a", t0).unwrap_err();
        assert!(retry.as_secs() >= 29 && retry.as_secs() <= 30);
        assert!(l.check_at("b", t0).is_ok()); // separate bucket
        assert!(l.check_at("a", t0 + Duration::from_secs(31)).is_ok()); // refilled
        assert!(RateLimiter::new(0).check_at("a", t0).is_ok());
    }

    #[tokio::test]
    async fn rate_limit_returns_429_with_retry_after() {
        let a = app(Security::new(vec![], 1, vec![]));
        assert_eq!(send(&a, post_req("/v1/x", None)).await.status(), 200);
        let r = send(&a, post_req("/v1/x", None)).await;
        assert_eq!(r.status(), 429);
        assert!(r.headers().get(header::RETRY_AFTER).is_some());
        // GET is not rate-limited
        let get = axum::http::Request::get("/v1/styles").body(Body::empty()).unwrap();
        assert_eq!(send(&a, get).await.status(), 200);
    }

    #[tokio::test]
    async fn cors_config() {
        assert!(cors_layer(&[]).is_none());
        assert!(cors_layer(&[" ".into()]).is_none());
        assert!(cors_layer(&["*".into()]).is_some());
        let a = app(Security::new(vec!["k".into()], 0, vec!["http://ok.example".into()]));
        let pre = |origin: &str| {
            axum::http::Request::builder()
                .method(Method::OPTIONS)
                .uri("/v1/x")
                .header("origin", origin)
                .header("access-control-request-method", "POST")
                .body(Body::empty())
                .unwrap()
        };
        let r = send(&a, pre("http://ok.example")).await;
        assert_eq!(r.headers().get("access-control-allow-origin").unwrap(), "http://ok.example");
        let r = send(&a, pre("http://evil.example")).await;
        assert!(r.headers().get("access-control-allow-origin").is_none());
        // No CORS configured: no header
        let a = app(Security::new(vec![], 0, vec![]));
        let r = send(&a, pre("http://ok.example")).await;
        assert!(r.headers().get("access-control-allow-origin").is_none());
    }

    #[test]
    fn helpers() {
        assert_eq!(parse_key_list(" a, ,b,"), vec!["a", "b"]);
        assert!(validate_prompt("prompt", &"x".repeat(MAX_PROMPT_CHARS)).is_ok());
        assert!(validate_prompt("prompt", &"x".repeat(MAX_PROMPT_CHARS + 1)).is_err());
    }

    #[test]
    fn cleans_control_and_invisible_characters() {
        assert_eq!(clean_prompt("a pug\nINFO fake log\x1b[31m\0"), "a pug INFO fake log [31m");
        assert_eq!(clean_prompt("a\u{202E}b\u{200B}c"), "a b c");
        assert_eq!(clean_prompt("  un chat, https://example.com/x?y=1  "), "un chat, https://example.com/x?y=1");
        assert!(is_loopback("127.0.0.1") && is_loopback("::1") && is_loopback("localhost"));
        assert!(!is_loopback("0.0.0.0"));
    }
}
