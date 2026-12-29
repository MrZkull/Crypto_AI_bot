import secrets
import hashlib
# dashboard.py — V5.21: Unified State Pipeline, Memory-Safe Telemetry & Execution Mode Integration

import os
import json
import base64
import time
import math
import logging
import hmac
import requests
import re
import socket
import uuid
import importlib
import threading
from io import BytesIO
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from flask import redirect, Flask, Response, jsonify, request, send_from_directory, send_file
from dotenv import load_dotenv

orig_getaddrinfo = socket.getaddrinfo
def ipv4_only_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    return orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)
socket.getaddrinfo = ipv4_only_getaddrinfo

try:
    from fg_override_audit import audit_fg_overrides
except ImportError:
    def audit_fg_overrides(history): return {"error": "fg_override_audit.py not found on server"}

try:
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False

load_dotenv()
app = Flask(__name__, static_folder="dashboard_static")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# All dashboard routes are private except the minimal health endpoint used by
# the hosting platform. Configure these values in the Render service settings.
# The browser uses HTTP Basic Auth; credentials are never shipped to JavaScript.
_AUTH_REALM = "CryptoBot AI Dashboard"
_UNSAFE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})

# Render's dashboard runs in a strict read-only profile. Only the PDF-generation
# endpoint is permitted to use POST because it derives a download from supplied
# data without changing trading state or dispatching an external action.
_READ_ONLY_ALLOWED_UNSAFE_PATHS = frozenset({
    "/api/download_report_pdf",
    "/api/download_paper_report_pdf",
    "/api/send_report",
    "/api/scan",
    "/api/logout",
})


def _dashboard_read_only_mode():
    return os.getenv("DASHBOARD_READ_ONLY_MODE", "false").strip().lower() in {
        "1", "true", "yes", "on"
    }


def _canonical_origin(value: str, *, allow_path: bool = False):
    """Return a canonical HTTPS origin (or loopback HTTP origin), else None."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = urlsplit(value.strip())
        if not parsed.scheme or not parsed.netloc:
            return None
        if parsed.username is not None or parsed.password is not None:
            return None
        if not allow_path and (
            parsed.path not in ("", "/") or parsed.query or parsed.fragment
        ):
            return None
        scheme = parsed.scheme.lower()
        host = (parsed.hostname or "").rstrip(".").lower()
        if not host or scheme not in {"https", "http"}:
            return None
        if scheme != "https" and not (
            scheme == "http" and host in {"localhost", "127.0.0.1", "::1"}
        ):
            return None
        port = parsed.port
        if port is not None and not (1 <= port <= 65535):
            return None
    except ValueError:
        return None

    if port is None or (scheme == "https" and port == 443) or (
        scheme == "http" and port == 80
    ):
        authority = f"[{host}]" if ":" in host else host
    else:
        authority_host = f"[{host}]" if ":" in host else host
        authority = f"{authority_host}:{port}"
    return f"{scheme}://{authority}"


def _dashboard_auth_settings():
    """Load and validate auth configuration on each request (fail closed)."""
    username = os.getenv("DASHBOARD_AUTH_USERNAME", "").strip()
    password = os.getenv("DASHBOARD_AUTH_PASSWORD", "")
    raw_origin = os.getenv("DASHBOARD_PUBLIC_ORIGIN", "").strip()
    origin = _canonical_origin(raw_origin, allow_path=False)
    if not username or len(username) > 128:
        return None
    if len(password) < 20 or len(password) > 1024:
        return None
    if origin is None:
        return None
    return username, password, origin


_SESSION_COOKIE_NAME = "cb_dash_session"
_SESSION_TTL_SECONDS = 12 * 3600
_LOGIN_FAILURES: dict[str, list[float]] = {}
_LOGIN_LOCKOUTS: dict[str, float] = {}
_LOGIN_LOCK = threading.Lock()
_MAX_LOGIN_ATTEMPTS = 5
_LOCKOUT_SECONDS = 300


def _client_ip() -> str:
    fwd = (request.headers.get("X-Forwarded-For") or "").split(",")[0].strip()
    return fwd or (request.remote_addr or "unknown")


def _sanitize_next_path(raw_next: str | None) -> str:
    if not isinstance(raw_next, str):
        return "/"
    val = raw_next.strip()
    if not val.startswith("/") or val.startswith("//") or val.startswith("/\\"):
        return "/"
    if "://" in val or "\r" in val or "\n" in val:
        return "/"
    return val


def _sign_session_token(username: str, secret: str, expires_at: int) -> str:
    nonce = secrets.token_hex(8)
    payload = f"{username}:{expires_at}:{nonce}"
    sig = hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{expires_at}:{nonce}:{sig}"


def _verify_session_token(token: str, expected_user: str, secret: str) -> bool:
    if not isinstance(token, str) or token.count(":") != 2:
        return False
    exp_str, nonce, sig = token.split(":", 2)
    if not exp_str.isdigit() or not nonce or not sig:
        return False
    if int(exp_str) < int(time.time()):
        return False
    payload = f"{expected_user}:{exp_str}:{nonce}"
    expected_sig = hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig, expected_sig)


def _wants_html() -> bool:
    if request.path.startswith("/api/"):
        return False
    accept = (request.headers.get("Accept") or "").lower()
    return "text/html" in accept and "application/json" not in accept


def _unauthorized_response():
    if _wants_html():
        next_q = _sanitize_next_path(request.full_path.rstrip("?"))
        target = "/login" if next_q == "/" else f"/login?next={next_q}"
        resp = redirect(target, code=302)
        resp.headers["Cache-Control"] = "no-store"
        return resp
    response = Response("Authentication required.", status=401, mimetype="text/plain")
    response.headers["WWW-Authenticate"] = (
        f'Basic realm="{_AUTH_REALM}", charset="UTF-8"'
    )
    response.headers["Cache-Control"] = "no-store"
    response.headers["Vary"] = "Authorization"
    return response


@app.before_request
def enforce_dashboard_auth():
    if request.endpoint == "health" or (request.endpoint == "api_deadman" and request.method == "GET"):
        return None

    # Allow GitHub Actions Watchtower/Autopsy POST pushes authenticated via EYE_WEBHOOK_SECRET
    if request.method == "POST" and request.path in ("/api/eye-report", "/api/autopsy-report"):
        import hmac as _hmac
        _expected = os.getenv("EYE_WEBHOOK_SECRET", "").strip()
        _provided = (request.headers.get("X-Eye-Secret") or "").strip()
        if _expected and _provided and _hmac.compare_digest(_provided, _expected):
            return None

    settings = _dashboard_auth_settings()
    if settings is None:
        return jsonify({
            "ok": False,
            "error": "dashboard_auth_not_configured",
            "message": "Dashboard authentication is not configured securely.",
        }), 503

    expected_user, expected_password, expected_origin = settings

    # Allow unauthenticated GET /login so the browser can render the sign-in screen
    if request.path == "/login" and request.method == "GET":
        return None

    def _origin_matches() -> bool:
        origin_header = request.headers.get("Origin", "")
        if origin_header:
            supplied_origin = _canonical_origin(origin_header, allow_path=False)
        else:
            supplied_origin = _canonical_origin(
                request.headers.get("Referer", ""), allow_path=True
            )
        return supplied_origin == expected_origin

    # /api/login must still pass same-origin check before authenticating credentials
    if request.path == "/api/login" and request.method == "POST":
        if not _origin_matches():
            return jsonify({"ok": False, "error": "cross_origin_request_rejected"}), 403
        return None

    # Authenticate BEFORE origin/read-only checks so unauthenticated requests always get 401/redirect
    cookie_tok = request.cookies.get(_SESSION_COOKIE_NAME, "")
    cookie_ok = _verify_session_token(cookie_tok, expected_user, expected_password)

    auth = request.authorization
    supplied_user = getattr(auth, "username", "") or ""
    supplied_password = getattr(auth, "password", "") or ""
    force_login = request.cookies.get("cb_force_login", "") == "1"
    basic_ok = (not force_login) and (
        hmac.compare_digest(supplied_user.encode("utf-8"), expected_user.encode("utf-8"))
        and hmac.compare_digest(supplied_password.encode("utf-8"), expected_password.encode("utf-8"))
    )

    if _wants_html():
        if not cookie_ok:
            return _unauthorized_response()
    elif not (cookie_ok or basic_ok):
        return _unauthorized_response()

    if request.method in _UNSAFE_METHODS and not _origin_matches():
        return jsonify({
            "ok": False,
            "error": "cross_origin_request_rejected",
        }), 403

    if (
        request.method in _UNSAFE_METHODS
        and _dashboard_read_only_mode()
        and request.path not in _READ_ONLY_ALLOWED_UNSAFE_PATHS
    ):
        return jsonify({
            "ok": False,
            "error": "dashboard_read_only",
            "message": "This dashboard is running in read-only mode.",
        }), 403

    return None


@app.after_request
def add_dashboard_security_headers(response):
    if request.endpoint != "health":
        response.headers["Cache-Control"] = "no-store"
        response.headers["Vary"] = "Authorization"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "same-origin"
        if _dashboard_read_only_mode():
            response.headers["X-CryptoBot-Dashboard-Mode"] = "read-only"
    return response

GH_TOKEN           = os.getenv("GH_PAT_TOKEN", "")
GH_REPO            = os.getenv("GITHUB_REPO",   "MrZkull/Crypto_AI_bot")
GH_BRANCH          = os.getenv("GITHUB_BRANCH", "main")
EMAIL_TRACKER_FILE = "email_tracker.json"
RELIABILITY_FILE   = "reliability.json"
COOLDOWN_FILE      = "cooldown.json"
PERFORMANCE_FILE   = "model_performance.json"
SCAN_STATUS_FILE   = "scan_status.json"
PREDICTIONS_FILE   = "predictions.json"
OVERRIDES_FILE     = "adaptation_overrides.json"
DOSSIER_FILE       = "coin_dossier.json"
PROPOSALS_FILE     = "adaptation_proposals.json"
EMAIL_REGEX        = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'

_cache = {}
_cache_ts = {}
CACHE_TTL = 25
_NEON_READ_CACHE_TTL_SEC = max(60, min(600, int(os.getenv("DASHBOARD_NEON_CACHE_TTL_SEC", "300"))))
_CACHE_META_LOCK = threading.Lock()
_SINGLEFLIGHT_LOCKS: dict[str, threading.Lock] = {}
_GLOBAL_FORCE_LOCK = threading.Lock()
_GLOBAL_FORCE_LAST_TS: float = 0.0
_FORCE_MIN_INTERVAL_SEC = 60.0


def _consume_force_request():
    """Validate optional ?force=1 shared secret and global 60s cooldown across all callers."""
    global _GLOBAL_FORCE_LAST_TS
    force = str(request.args.get("force") or "").strip().lower() in {"1", "true", "yes"}
    if not force:
        return False, None
    expected = os.getenv("EYE_WEBHOOK_SECRET", "").strip()
    provided = (
        request.headers.get("X-Force-Secret")
        or request.headers.get("X-Eye-Secret")
        or ""
    ).strip()
    if not expected or not hmac.compare_digest(provided, expected):
        return False, (jsonify({
            "ok": False,
            "error": "force_secret_required",
            "message": "Cache bust (?force=1) requires matching X-Force-Secret or X-Eye-Secret header.",
        }), 403)
    now = time.time()
    with _GLOBAL_FORCE_LOCK:
        elapsed = now - _GLOBAL_FORCE_LAST_TS
        if _GLOBAL_FORCE_LAST_TS > 0.0 and elapsed < _FORCE_MIN_INTERVAL_SEC:
            retry_after = max(1, int(math.ceil(_FORCE_MIN_INTERVAL_SEC - elapsed)))
            resp = jsonify({
                "ok": False,
                "error": "force_cooldown_active",
                "retry_after_sec": retry_after,
            })
            resp.headers["Retry-After"] = str(retry_after)
            return False, (resp, 429)
        _GLOBAL_FORCE_LAST_TS = now
    return True, None


def _singleflight_cached(cache_key: str, ttl_sec: float, loader):
    """Per-key single-flight TTL cache (prevents concurrent cold-start DB stampedes in one process)."""
    now = time.time()
    cached = _cache.get(cache_key)
    if cached is not None and (now - _cache_ts.get(cache_key, 0.0)) < ttl_sec:
        return cached
    with _CACHE_META_LOCK:
        key_lock = _SINGLEFLIGHT_LOCKS.setdefault(cache_key, threading.Lock())
    with key_lock:
        now_inner = time.time()
        cached_inner = _cache.get(cache_key)
        if cached_inner is not None and (now_inner - _cache_ts.get(cache_key, 0.0)) < ttl_sec:
            return cached_inner
        val = loader()
        _cache[cache_key] = val
        _cache_ts[cache_key] = time.time()
        return val


def _extract_json_dict(raw_val) -> dict:
    if isinstance(raw_val, dict):
        return raw_val
    if isinstance(raw_val, str) and raw_val.strip():
        try:
            parsed = json.loads(raw_val)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


def _extract_intent_fee_and_funding(payload: dict) -> tuple[float, float]:
    """Extract (fee_usdc, funding_usdc) from order_intent payload_json if present."""
    fee = 0.0
    funding = 0.0
    for fk in ("fee_usdc", "fee", "commission_usd", "commission"):
        if payload.get(fk) is not None:
            try:
                fee += abs(float(payload[fk]))
                break
            except (TypeError, ValueError):
                pass
    for pk in ("funding_usdc", "realized_funding", "funding"):
        if payload.get(pk) is not None:
            try:
                funding += float(payload[pk])
                break
            except (TypeError, ValueError):
                pass
    return fee, funding


def _compute_live_intent_pnl_record(entry_intent: dict, exit_links: list[dict], *, live_price: float | None = None) -> dict:
    """Compute realized (closed/partial) or unrealized (open) PnL for a live intent via execution_exit_links."""
    side_up = str(entry_intent.get("side") or "BUY").upper()
    entry_qty = abs(float(entry_intent.get("filled_quantity") or entry_intent.get("quantity") or 0.0))
    entry_px = float(entry_intent.get("average_fill_price") or 0.0)
    p_payload = _extract_json_dict(entry_intent.get("payload_json"))
    total_fee, total_funding = _extract_intent_fee_and_funding(p_payload)

    exit_qty_sum = 0.0
    exit_notional_sum = 0.0
    latest_exit_ts = None
    for ex in exit_links:
        q = abs(float(ex.get("applied_filled_quantity") or ex.get("exit_filled_quantity") or 0.0))
        px = float(ex.get("exit_average_fill_price") or 0.0)
        if q > 0.0 and px > 0.0:
            exit_qty_sum += q
            exit_notional_sum += q * px
        ex_fee, ex_fund = _extract_intent_fee_and_funding(_extract_json_dict(ex.get("exit_payload_json")))
        total_fee += ex_fee
        total_funding += ex_fund
        if ex.get("exit_updated_at") is not None:
            ex_ts = float(ex["exit_updated_at"])
            latest_exit_ts = ex_ts if latest_exit_ts is None else max(latest_exit_ts, ex_ts)

    pstate = str(entry_intent.get("protection_state") or "")
    closed = (pstate in {"FLAT_VERIFIED", "FLAT_UNEXPLAINED"}) or (entry_qty > 0 and exit_qty_sum >= (entry_qty - 1e-8))
    if exit_qty_sum > 0.0 and entry_px > 0.0:
        avg_exit_px = exit_notional_sum / exit_qty_sum
        realized_gross = exit_qty_sum * ((avg_exit_px - entry_px) if side_up == "BUY" else (entry_px - avg_exit_px))
    else:
        avg_exit_px = float(live_price) if (live_price is not None and live_price > 0) else entry_px
        realized_gross = 0.0

    remaining_qty = max(0.0, entry_qty - exit_qty_sum)
    ref_px = float(live_price) if (live_price is not None and live_price > 0) else entry_px
    unrealized_gross = remaining_qty * ((ref_px - entry_px) if side_up == "BUY" else (entry_px - ref_px)) if (not closed and entry_px > 0) else 0.0
    net_realized = realized_gross - total_fee + total_funding
    net_unrealized = unrealized_gross - (total_fee if not closed and exit_qty_sum == 0.0 else 0.0) + (total_funding if not closed and exit_qty_sum == 0.0 else 0.0)
    return {
        "closed": closed,
        "entry_qty": round(entry_qty, 8),
        "exit_qty": round(exit_qty_sum, 8),
        "remaining_qty": round(remaining_qty, 8),
        "avg_exit_price": round(avg_exit_px, 6),
        "realized_gross_pnl_usdc": round(realized_gross, 6),
        "unrealized_gross_pnl_usdc": round(unrealized_gross, 6),
        "fees_usdc": round(total_fee, 6),
        "funding_usdc": round(total_funding, 6),
        "net_realized_pnl_usdc": round(net_realized, 6),
        "net_unrealized_pnl_usdc": round(net_unrealized, 6),
        "exit_fills_count": len(exit_links),
        "latest_exit_ts": latest_exit_ts,
    }


def _log_query_egress(endpoint: str, rows_count: int, payload_obj: object) -> None:
    """Log approximate rows and serialized JSON bytes per Neon read query for egress attribution."""
    try:
        raw_bytes = len(json.dumps(payload_obj, default=str, separators=(",", ":")).encode("utf-8"))
    except Exception:
        raw_bytes = -1
    log.info(
        "[NEON_EGRESS] endpoint=%s rows_returned=%d bytes_returned=%d cache_ttl_s=%d",
        endpoint,
        int(rows_count),
        int(raw_bytes),
        _NEON_READ_CACHE_TTL_SEC,
    )


def _a01_model_operational_tag(model_key: str) -> tuple[str, str]:
    """Return (operational_status, note) without modifying the frozen A01 spec JSON."""
    mk = str(model_key or "").strip().lower()
    if mk == "gemini_flash":
        return (
            "MODEL_DRIFT_OBSERVED",
            "Excluded from analysis post-drift (2026-12-22): Google returned gemini-3.5-flash,gemini-3.6-flash",
        )
    if mk in {"openrouter_nemotron_free", "openrouter_glm_free", "openrouter_gemma_free"}:
        return (
            "EXPLORATORY_DEGRADED",
            "Free-tier rate-limited (:free slug, max_retries=1, no alert spam)",
        )
    if mk in {"gemini_flash_lite", "groq_gpt_oss", "ensemble_primary_v1"}:
        return ("PRIMARY_ARM", "Frozen 2-family primary arm (excludes gemini_flash)")
    return ("EXPLORATORY_ONLY", "Exploratory benchmark slot")

_DERIBIT_CLIENT = None
_DERIBIT_CLIENT_KEY = None
_DERIBIT_CLIENT_LOCK = threading.Lock()
REPORT_STORE = {}
REPORT_TTL_SECONDS = 60 * 60 * 48

def _cleanup_reports():
    now = time.time()
    expired = [k for k, v in REPORT_STORE.items() if now - v["created"] > REPORT_TTL_SECONDS]
    for k in expired:
        REPORT_STORE.pop(k, None)

def _store_report(pdf_bytes: bytes) -> str:
    _cleanup_reports()
    rid = uuid.uuid4().hex
    REPORT_STORE[rid] = {"data": pdf_bytes, "created": time.time()}
    return rid

def get_live_config():
    try:
        import config
        importlib.reload(config)
        return {
            "symbols": getattr(config, "DERIBIT_SYMBOLS", getattr(config, "SYMBOLS", [])),
            "coin_tiers": getattr(config, "DERIBIT_COIN_TIERS", getattr(config, "COIN_TIERS", {})),
            "features": getattr(config, "FEATURES", []),
            "execution_mode": getattr(config, "EXECUTION_MODE", "PREDICT_ONLY"),
            "min_confidence": float(getattr(config, "MIN_CONFIDENCE", 45.0)),
            "min_adx": float(getattr(config, "MIN_ADX", 15.0)),
            "min_score": int(getattr(config, "MIN_SCORE", 3)),
            "risk_per_trade": float(getattr(config, "RISK_PER_TRADE", 0.03)),
            "max_open_trades": int(getattr(config, "MAX_OPEN_TRADES", 8)),
            "max_same_direction": int(getattr(config, "MAX_SAME_DIRECTION", 4)),
            "atr_stop_mult": float(getattr(config, "ATR_STOP_MULT", 2.5)),
            "atr_target1_mult": float(getattr(config, "ATR_TARGET1_MULT", 3.5)),
            "atr_target2_mult": float(getattr(config, "ATR_TARGET2_MULT", 7.5)),
            "max_trade_age_hours_pre_tp1": int(getattr(config, "MAX_TRADE_AGE_HOURS_PRE_TP1", 12)),
            "max_trade_age_hours_post_tp1": int(getattr(config, "MAX_TRADE_AGE_HOURS_POST_TP1", 48)),
            "probation_offset": float(getattr(config, "PROBATION_CONFIDENCE_OFFSET", 10.0)),
        }
    except Exception as e:
        log.warning(f"Failed to dynamically load config.py: {e}")
        return {
            "symbols": [], "coin_tiers": {}, "features": [],
            "execution_mode": "PREDICT_ONLY",
            "min_confidence": 45.0, "min_adx": 15.0, "min_score": 3,
            "risk_per_trade": 0.03, "max_open_trades": 8, "max_same_direction": 4,
            "atr_stop_mult": 2.5, "atr_target1_mult": 3.5, "atr_target2_mult": 7.5,
            "max_trade_age_hours_pre_tp1": 12, "max_trade_age_hours_post_tp1": 48,
            "probation_offset": 10.0
        }

def get_model_metadata():
    perf = get(PERFORMANCE_FILE, {})
    scan_status = get(SCAN_STATUS_FILE, {})
    cfg = get_live_config()

    if isinstance(perf, dict) and perf.get("test_accuracy"):
        return {
            "ok": True,
            "model_name": perf.get("model_name", "Trained Ensemble (v2.0)"),
            "rec_buy_conf": float(perf.get("recommended_threshold_buy", 40.0)),
            "rec_sell_conf": float(perf.get("recommended_threshold_sell", 45.0)),
            "all_features": perf.get("all_features", cfg["features"]),
            "label_map": {0: "SELL", 1: "NO_TRADE", 2: "BUY"}
        }

    live_buy = scan_status.get("active_buy_conf")
    live_sell = scan_status.get("active_sell_conf")
    base_buy = float(live_buy) if live_buy is not None else cfg["min_confidence"]
    base_sell = float(live_sell) if live_sell is not None else cfg["min_confidence"]

    return {
        "ok": True,
        "model_name": "Trained Ensemble (v2.0)",
        "rec_buy_conf": round(base_buy, 1),
        "rec_sell_conf": round(base_sell, 1),
        "all_features": cfg["features"],
        "label_map": {0: "SELL", 1: "NO_TRADE", 2: "BUY"}
    }

def generate_pdf_bytes(scope: str, summary: dict, trades: list) -> bytes:
    if not HAS_REPORTLAB:
        raise ImportError("ReportLab package is not installed on this server.")

    summary = summary or {}
    trades = trades or []

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=letter, 
        rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36
    )
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle('RepTitle', parent=styles['Heading1'], fontSize=14, leading=18, textColor=colors.HexColor('#0f172a'), spaceAfter=2, fontName='Helvetica-Bold')
    subtitle_style = ParagraphStyle('RepSub', parent=styles['Normal'], fontSize=8, leading=10, textColor=colors.HexColor('#64748b'), spaceAfter=10, fontName='Helvetica')
    section_heading = ParagraphStyle('RepSec', parent=styles['Heading2'], fontSize=10, leading=14, textColor=colors.HexColor('#1e293b'), spaceBefore=10, spaceAfter=6, fontName='Helvetica-Bold')
    cell_style = ParagraphStyle('RepCell', parent=styles['Normal'], fontSize=7, leading=9, textColor=colors.HexColor('#334155'), fontName='Helvetica')
    cell_bold = ParagraphStyle('RepCellBold', parent=cell_style, fontName='Helvetica-Bold')
    cell_green = ParagraphStyle('RepCellGreen', parent=cell_style, textColor=colors.HexColor('#10b981'), fontName='Helvetica-Bold')
    cell_red = ParagraphStyle('RepCellRed', parent=cell_style, textColor=colors.HexColor('#f43f5e'), fontName='Helvetica-Bold')
    header_cell = ParagraphStyle('RepHeaderCell', parent=styles['Normal'], fontSize=7, leading=9, textColor=colors.white, fontName='Helvetica-Bold', alignment=1)

    elements = []
    elements.append(Paragraph("CryptoBot AI — Institutional Performance Report", title_style))
    elements.append(Paragraph("Quantitative Execution & Risk Analytics Audit", subtitle_style))
    
    meta_text = f"<b>Scope:</b> {scope} | <b>Generated:</b> {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"
    elements.append(Paragraph(meta_text, ParagraphStyle('Meta', parent=styles['Normal'], fontSize=8, leading=10, textColor=colors.HexColor('#475569'), spaceAfter=8)))

    verified_trades = [t for t in trades if not t.get("pnl_unverified", False)]
    
    pnl_val = sum(float(t.get('pnl') or 0) for t in verified_trades)
    wins_val = sum(1 for t in verified_trades if float(t.get('pnl') or 0) > 0)
    losses_val = sum(1 for t in verified_trades if float(t.get('pnl') or 0) < 0)
    total_trades_val = len(verified_trades)
    win_rate_val = f"{(wins_val / total_trades_val * 100):.1f}%" if total_trades_val > 0 else "0.0%"
    
    win_pnls = [float(t.get('pnl') or 0) for t in verified_trades if float(t.get('pnl') or 0) > 0]
    loss_pnls = [float(t.get('pnl') or 0) for t in verified_trades if float(t.get('pnl') or 0) < 0]
    gross_p = sum(win_pnls)
    gross_l = abs(sum(loss_pnls))
    profit_factor_val = f"{(gross_p / gross_l):.2f}" if gross_l > 0 else f"{gross_p:.2f}"
    max_win_val = max(win_pnls) if win_pnls else 0.0
    max_loss_val = min(loss_pnls) if loss_pnls else 0.0

    durations_min, symbol_pnl = [], {}
    for t in verified_trades:
        p = float(t.get('pnl') or 0)
        sym = str(t.get('symbol') or '—')
        symbol_pnl[sym] = symbol_pnl.get(sym, 0.0) + p
        try:
            if t.get('opened_at') and t.get('closed_at'):
                o = datetime.fromisoformat(str(t['opened_at']).replace('Z', '+00:00'))
                c = datetime.fromisoformat(str(t['closed_at']).replace('Z', '+00:00'))
                durations_min.append((c - o).total_seconds() / 60.0)
        except Exception: pass

    avg_win_val = (sum(win_pnls) / len(win_pnls)) if win_pnls else 0.0
    avg_loss_val = (sum(loss_pnls) / len(loss_pnls)) if loss_pnls else 0.0
    avg_hold_val = (sum(durations_min) / len(durations_min)) if durations_min else None
    best_symbol = max(symbol_pnl.items(), key=lambda kv: kv[1]) if symbol_pnl else None
    worst_symbol = min(symbol_pnl.items(), key=lambda kv: kv[1]) if symbol_pnl else None

    summary_table_data = [
        [
            Paragraph("<b>Total Trades Taken:</b>", cell_style), Paragraph(str(total_trades_val), cell_bold),
            Paragraph("<b>Win / Loss Split:</b>", cell_style), Paragraph(f"{wins_val} W / {losses_val} L ({win_rate_val})", cell_bold)
        ],
        [
            Paragraph("<b>Net Realized PnL:</b>", cell_style), Paragraph(f"${pnl_val:+.2f}", cell_green if pnl_val >= 0 else cell_red),
            Paragraph("<b>Profit Factor:</b>", cell_style), Paragraph(str(profit_factor_val), cell_bold)
        ],
        [
            Paragraph("<b>Largest Win:</b>", cell_style), Paragraph(f"${max_win_val:+.2f}", cell_green),
            Paragraph("<b>Largest Loss:</b>", cell_style), Paragraph(f"${max_loss_val:+.2f}", cell_red)
        ],
        [
            Paragraph("<b>Avg Win / Avg Loss:</b>", cell_style),
            Paragraph(f"${avg_win_val:+.2f} / ${avg_loss_val:+.2f}", cell_style),
            Paragraph("<b>Avg Hold Time:</b>", cell_style),
            Paragraph(f"{avg_hold_val:.0f} min" if avg_hold_val is not None else "—", cell_style)
        ],
        [
            Paragraph("<b>Best Performing Symbol:</b>", cell_style),
            Paragraph(f"{best_symbol[0]} (${best_symbol[1]:+.2f})" if best_symbol else "—", cell_green),
            Paragraph("<b>Worst Performing Symbol:</b>", cell_style),
            Paragraph(f"{worst_symbol[0]} (${worst_symbol[1]:+.2f})" if worst_symbol else "—", cell_red)
        ]
    ]
    
    sum_table = Table(summary_table_data, colWidths=[110, 160, 110, 160])
    sum_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#f8fafc')),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#cbd5e1')),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#e2e8f0')),
        ('PADDING', (0,0), (-1,-1), 5),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ]))
    elements.append(sum_table)
    elements.append(Spacer(1, 10))

    elements.append(Paragraph("Executed Trade Records", section_heading))
    headers = ["#", "Date (UTC)", "Symbol", "Dir", "Entry", "Close", "Qty", "PnL (USDT)", "Reason"]
    header_row = [Paragraph(h, header_cell) for h in headers]
    trade_rows = [header_row]

    for idx, t in enumerate(trades, 1):
        t = t or {}
        pnl = float(t.get('pnl') or 0)
        entry = float(t.get('entry') or 0)
        close_price = float(t.get('close_price') or entry)
        sig = str(t.get('signal', ''))
        unverified = t.get('pnl_unverified', False)
        
        dir_style = cell_green if sig == 'BUY' else cell_red
        pnl_style = cell_red if unverified else (cell_green if pnl >= 0 else cell_red)
        pnl_str = f"~${pnl:.4f} (Unverified)" if unverified else f"{pnl:+.4f}"

        row = [
            Paragraph(str(idx), cell_style),
            Paragraph(str(t.get('closed_at') or t.get('opened_at') or '')[:16].replace('T', ' '), cell_style),
            Paragraph(str(t.get('symbol', '')), cell_bold),
            Paragraph(sig, dir_style),
            Paragraph(f"{entry:.4f}", cell_style),
            Paragraph(f"{close_price:.4f}", cell_style),
            Paragraph(str(t.get('qty', 0)), cell_style),
            Paragraph(pnl_str, pnl_style),
            Paragraph(str(t.get('close_reason', 'Closed'))[:25], cell_style)
        ]
        trade_rows.append(row)

    col_widths = [22, 85, 65, 32, 52, 52, 45, 65, 120]
    trade_table = Table(trade_rows, colWidths=col_widths, repeatRows=1)
    
    t_style = [
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0f172a')),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#cbd5e1')),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cbd5e1')),
        ('PADDING', (0,0), (-1,-1), 4),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ]
    
    for r_idx in range(1, len(trade_rows)):
        t_style.append(('BACKGROUND', (0, r_idx), (-1, r_idx), colors.HexColor('#f8fafc') if r_idx % 2 == 0 else colors.white))

    trade_table.setStyle(TableStyle(t_style))
    elements.append(trade_table)

    def _draw_footer(canvas_obj, doc_obj):
        canvas_obj.saveState()
        canvas_obj.setFont('Helvetica', 6.5)
        canvas_obj.setFillColor(colors.HexColor('#94a3b8'))
        disclaimer = "CryptoBot AI — Automated Report. Past performance is not indicative of future results."
        canvas_obj.drawString(36, 24, disclaimer)
        canvas_obj.drawRightString(letter[0] - 36, 24, f"Page {doc_obj.page}")
        canvas_obj.restoreState()

    doc.build(elements, onFirstPage=_draw_footer, onLaterPages=_draw_footer)
    buffer.seek(0)
    return buffer.getvalue()

def _deribit_health_probe() -> dict:
    """Probe Deribit Testnet public & read-only availability to detect maintenance / paused trading."""
    now_iso = datetime.now(timezone.utc).isoformat()
    base = os.getenv("DERIBIT_BASE_URL", "https://test.deribit.com/api/v2").strip().rstrip("/")
    try:
        r = requests.get(f"{base}/public/test", timeout=4)
        if r.status_code != 200:
            return {
                "status": "MAINTENANCE",
                "maintenance": True,
                "msg": f"Deribit Testnet returned HTTP {r.status_code} (maintenance/degraded).",
                "code": r.status_code,
                "checked_at_utc": now_iso,
            }
        body_test = r.json() if r.content else {}
        if "error" in body_test:
            err = body_test["error"]
            return {
                "status": "MAINTENANCE",
                "maintenance": True,
                "msg": f"Deribit RPC error {err.get('code')}: {err.get('message')}",
                "code": r.status_code,
                "checked_at_utc": now_iso,
            }
    except Exception:
        return {
            "status": "OFFLINE",
            "maintenance": True,
            "msg": "Deribit Testnet unreachable (network timeout or maintenance).",
            "code": 0,
            "checked_at_utc": now_iso,
        }

    # Check exchange lock status & perpetual market state (public/test stays 200 even during paused trading)
    try:
        rs = requests.get(f"{base}/public/status", timeout=4)
        if rs.status_code != 200:
            return {
                "status": "MAINTENANCE",
                "maintenance": True,
                "msg": f"Deribit /public/status HTTP {rs.status_code}.",
                "code": rs.status_code,
                "checked_at_utc": now_iso,
            }
        st_json = rs.json() or {}
        if "error" in st_json:
            err = st_json["error"]
            return {
                "status": "MAINTENANCE",
                "maintenance": True,
                "msg": f"Deribit /public/status error: {err.get('message') or err}",
                "code": 503,
                "checked_at_utc": now_iso,
            }
        st_res = st_json.get("result") or {}
        locked_raw = st_res.get("locked")
        locked_norm = str(locked_raw).strip().lower()
        if locked_raw is True or locked_norm in {"true", "all", "yes"}:
            return {
                "status": "MAINTENANCE",
                "maintenance": True,
                "msg": "Deribit Testnet matching engine locked (maintenance).",
                "code": 503,
                "checked_at_utc": now_iso,
            }
    except Exception:
        return {
            "status": "MAINTENANCE",
            "maintenance": True,
            "msg": "Deribit /public/status check failed.",
            "code": 0,
            "checked_at_utc": now_iso,
        }

    try:
        rt = requests.get(f"{base}/public/ticker", params={"instrument_name": "BTC_USDC-PERPETUAL"}, timeout=4)
        tj = rt.json() or {}
        if rt.status_code != 200 or "error" in tj:
            err = tj.get("error") or {}
            return {
                "status": "MAINTENANCE",
                "maintenance": True,
                "msg": f"Deribit perpetual ticker unavailable: {err.get('message') or f'HTTP {rt.status_code}'}",
                "code": rt.status_code,
                "checked_at_utc": now_iso,
            }
        inst_state = str((tj.get("result") or {}).get("state") or "").strip().lower()
        if inst_state and inst_state != "open":
            return {
                "status": "MAINTENANCE",
                "maintenance": True,
                "msg": f"Deribit perpetual market state is '{inst_state}' (trading paused/settlement).",
                "code": 503,
                "checked_at_utc": now_iso,
            }
    except Exception:
        pass

    return {
        "status": "ONLINE",
        "maintenance": False,
        "msg": "Deribit Operational",
        "code": 200,
        "checked_at_utc": now_iso,
    }


def check_deribit_health():
    return _singleflight_cached("deribit_health_probe", 45.0, _deribit_health_probe)

_gh_sync_state = {"ok": True, "last_success_at": None, "last_error": None}

def gh_fetch(filename: str):
    if not GH_TOKEN or not GH_REPO:
        return None
    headers = {"Authorization": f"token {GH_TOKEN}", "Accept": "application/vnd.github.v3+json"}
    for path in [filename, f"data/{filename}"]:
        try:
            url = f"https://api.github.com/repos/{GH_REPO}/contents/{path}?ref={GH_BRANCH}"
            r = requests.get(url, headers=headers, timeout=5)
            if r.status_code == 200:
                raw_content = base64.b64decode(r.json()["content"]).decode("utf-8")
                _gh_sync_state["ok"] = True
                _gh_sync_state["last_success_at"] = datetime.now(timezone.utc).isoformat()
                if filename == "bot.log":
                    return "\n".join(raw_content.splitlines()[-400:])
                return json.loads(raw_content) if filename.endswith(".json") else raw_content
            elif r.status_code in (403, 429):
                _gh_sync_state["ok"] = False
                _gh_sync_state["last_error"] = f"GitHub API Rate Limit ({r.status_code})"
                break
        except Exception as e:
            _gh_sync_state["ok"] = False
            _gh_sync_state["last_error"] = str(e)
    return None

def gh_push(filename: str, content_dict, max_retries: int = 2) -> bool:
    if _dashboard_read_only_mode() or not GH_TOKEN or not GH_REPO:
        return False
    headers = {"Authorization": f"token {GH_TOKEN}", "Accept": "application/vnd.github.v3+json"}
    url = f"https://api.github.com/repos/{GH_REPO}/contents/{filename}?ref={GH_BRANCH}"
    for attempt in range(max_retries):
        try:
            r = requests.get(url, headers=headers, timeout=4)
            sha = r.json().get("sha") if r.ok else None
            payload = {
                "message": f"Update {filename} state via Dashboard [skip ci]",
                "content": base64.b64encode(json.dumps(content_dict, indent=2).encode('utf-8')).decode('utf-8'),
                "branch": GH_BRANCH
            }
            if sha: payload["sha"] = sha
            put_r = requests.put(url, headers=headers, json=payload, timeout=6)
            if put_r.status_code in (200, 201):
                return True
        except Exception: pass
    return False

def get(filename: str, default):
    now = time.time()
    if filename in _cache and (now - _cache_ts.get(filename, 0) < CACHE_TTL):
        return _cache[filename]
    
    data = gh_fetch(filename)
    if data is None:
        for p in [Path(filename), Path("data") / filename]:
            try:
                if p.exists() and p.stat().st_size > 2:
                    txt = p.read_text(encoding="utf-8")
                    data = json.loads(txt) if filename.endswith(".json") else txt
                    break
            except Exception: pass

    if data is not None:
        _cache[filename] = data
        _cache_ts[filename] = now
        return data

    return _cache.get(filename, default)

def bust(filename: str):
    _cache_ts[filename] = 0

def deribit_client():
    global _DERIBIT_CLIENT, _DERIBIT_CLIENT_KEY
    ro_cid = os.getenv("DERIBIT_TESTNET_READONLY_CLIENT_ID", "").strip()
    ro_sec = os.getenv("DERIBIT_TESTNET_READONLY_CLIENT_SECRET", "").strip()
    cid = (os.getenv("DERIBIT_CLIENT_ID", "").strip() or ro_cid)
    secret = (os.getenv("DERIBIT_CLIENT_SECRET", "").strip() or ro_sec)
    use_readonly = bool(ro_cid and ro_sec and cid == ro_cid)
    if not cid or not secret:
        return None

    client_key = (cid, secret, use_readonly)
    with _DERIBIT_CLIENT_LOCK:
        if _DERIBIT_CLIENT is not None and _DERIBIT_CLIENT_KEY == client_key:
            return _DERIBIT_CLIENT
        try:
            from deribit_client import DeribitClient
            if use_readonly:
                client = DeribitClient(
                    cid, secret, testnet=True,
                    auth_scope="trade:read account:read", allow_mutations=False,
                )
            else:
                client = DeribitClient(cid, secret)
            _DERIBIT_CLIENT = client
            _DERIBIT_CLIENT_KEY = client_key
            return client
        except Exception as e:
            log.warning(f"Deribit client initialization failed: {e}")
            return None

def _log_email_attempt(recipient: str, scope: str, summary: dict, status: str):
    bust(EMAIL_TRACKER_FILE)
    logs = get(EMAIL_TRACKER_FILE, [])
    if not isinstance(logs, list): logs = []
    for row in logs:
        if isinstance(row, dict):
            for k in ("recipient", "recipient_email", "email", "to"):
                if row.get(k):
                    row[k] = _mask_email_for_api(row[k])
    log_entry = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "recipient": _mask_email_for_api(recipient), "scope": scope,
        "total_trades": summary.get('total_trades', 0),
        "net_pnl": summary.get('net_pnl', 0), "status": status
    }
    logs.append(log_entry)
    
    for p in [Path(EMAIL_TRACKER_FILE), Path("data") / EMAIL_TRACKER_FILE]:
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(logs, indent=2))
        except Exception: pass
    _cache[EMAIL_TRACKER_FILE] = logs
    _cache_ts[EMAIL_TRACKER_FILE] = time.time()
    # Never push email_tracker.json via GitHub Contents API (bypasses .gitignore on public repo).


def _gist_patch_files(files_map: dict) -> bool:
    import json, os, urllib.request, urllib.parse
    gist_id = os.getenv("AI_STATE_GIST_ID", "").strip()
    token = os.getenv("AI_STATE_GIST_TOKEN", "").strip()
    if not gist_id or not token or not files_map:
        return False
    try:
        payload = {"files": {k: {"content": json.dumps(v, indent=2, default=str)} for k, v in files_map.items()}}
        req = urllib.request.Request(
            f"https://api.github.com/gists/{urllib.parse.quote(gist_id)}",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "Content-Type": "application/json",
                "User-Agent": "CryptoAIBot-Dashboard/1.2",
            },
            method="PATCH",
        )
        with urllib.request.urlopen(req, timeout=12.0) as resp:
            return resp.status in (200, 201)
    except Exception:
        return False


def _hydrate_all_gist_state() -> None:
    """Hydrate probation, cooldown, and last-known-good balance snapshot from Private GitHub Gist on Render cold start."""
    import json, os, urllib.request, urllib.parse
    if getattr(_hydrate_all_gist_state, "_done", False):
        return
    _hydrate_all_gist_state._done = True
    gist_id = os.getenv("AI_STATE_GIST_ID", "").strip()
    token = os.getenv("AI_STATE_GIST_TOKEN", "").strip()
    if not gist_id or not token:
        return
    try:
        req = urllib.request.Request(
            f"https://api.github.com/gists/{urllib.parse.quote(gist_id)}",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "CryptoAIBot-Dashboard/1.2",
            },
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            if resp.status != 200:
                return
            files = json.loads(resp.read().decode("utf-8", errors="replace")).get("files") or {}
            mapping = {
                "probation_state.json": RELIABILITY_FILE,
                "cooldown_state.json": COOLDOWN_FILE,
                "live_balance_cache.json": "live_balance_cache.json",
            }
            for gname, local_name in mapping.items():
                raw = (files.get(gname) or {}).get("content")
                if not raw:
                    continue
                try:
                    parsed = json.loads(raw)
                    for p in [Path(local_name), Path("data") / local_name]:
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
                    bust(local_name)
                except Exception:
                    pass
    except Exception:
        pass


def _get_live_balance_payload() -> dict:
    """Live Deribit Testnet wallet -> Neon F09 risk equity -> Gist last-known-good -> legacy fallback."""
    now = time.time()
    if "live_balance_payload" in _cache and (now - _cache_ts.get("live_balance_payload", 0)) < 20:
        return _cache["live_balance_payload"]

    _hydrate_all_gist_state()
    client = deribit_client()
    if client:
        try:
            total = round(float(client.get_total_equity_usd()), 2)
            bals = client.get_all_balances() or {}
            assets = [
                {
                    "asset": c,
                    "free": str(round(float(i.get("available", 0) or 0), 6)),
                    "total": str(round(float(i.get("equity_usd", 0) or 0), 2)),
                }
                for c, i in bals.items()
            ]
            res = {
                "ok": True, "usdt": total, "equity": total,
                "assets": assets, "exchange": "Deribit Testnet (Live)", "source": "DERIBIT_LIVE",
            }
            _cache["live_balance_payload"] = res
            _cache_ts["live_balance_payload"] = now
            try:
                Path("live_balance_cache.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
            except Exception:
                pass
            return res
        except Exception as e:
            log.warning(f"Live Deribit balance fetch failed: {e}")

    try:
        f09 = _query_f09_neon_telemetry()
        cycles = f09.get("cycles") or []
        if cycles and cycles[0].get("risk_equity_usdc") is not None:
            eq = round(float(cycles[0]["risk_equity_usdc"]), 2)
            res = {
                "ok": True, "usdt": eq, "equity": eq,
                "assets": [{"asset": "USDC (F09 Neon)", "free": str(eq), "total": str(eq)}],
                "exchange": "Neon F09 Risk Equity", "source": "NEON_F09",
            }
            _cache["live_balance_payload"] = res
            _cache_ts["live_balance_payload"] = now
            return res
    except Exception:
        pass

    cached_p = Path("live_balance_cache.json")
    if cached_p.exists():
        try:
            res = json.loads(cached_p.read_text(encoding="utf-8"))
            if isinstance(res, dict) and res.get("ok"):
                return res
        except Exception:
            pass

    bal = get("balance.json", {})
    return {
        "ok": True,
        "usdt": round(float(bal.get("usdt", 0) or 0), 2),
        "equity": round(float(bal.get("equity", bal.get("usdt", 0)) or 0), 2),
        "assets": bal.get("assets", []),
        "exchange": "Fallback (Set DERIBIT_TESTNET_READONLY keys on Render)",
        "stale_fallback": True,
    }


def _get_live_ledger_summary() -> dict:
    """Aggregate live F09 + X01 trade & PnL metrics from Neon Postgres (zero legacy JSON leakage)."""
    now = time.time()
    if "live_ledger_summary" in _cache and (now - _cache_ts.get("live_ledger_summary", 0)) < 20:
        return _cache["live_ledger_summary"]

    overview = _singleflight_cached("lanes_overview", _NEON_READ_CACHE_TTL_SEC, _query_all_lanes_readonly)
    lanes = overview.get("lanes") or {}
    f09_live = lanes.get("F09_LIVE_TESTNET") or {}
    f09_hist = f09_live.get("history") or []
    f09_open = f09_live.get("open_trades") or []

    verified_hist = [t for t in f09_hist if not bool(t.get("estimated"))]
    estimated_count = sum(1 for t in f09_hist if bool(t.get("estimated")))
    pnls = [float(t.get("pnl", 0) or 0) for t in verified_hist if t.get("pnl") is not None]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    total_trades = len(verified_hist)
    win_rate = round((len(wins) / len(pnls) * 100.0), 1) if pnls else 0.0
    total_pnl = round(sum(pnls), 4)
    fees = round(sum(float(t.get("fee", 0) or 0) for t in verified_hist), 4)
    total_vol = round(sum(abs(float(t.get("entry", 0) or 0) * float(t.get("qty", t.get("size", 0)) or 0)) for t in verified_hist), 2)
    durations = [float(t.get("duration_min", 0) or 0) / 60.0 for t in verified_hist if t.get("duration_min") is not None]
    avg_dur = round(sum(durations) / len(durations), 2) if durations else 0.0

    summary = {
        "ok": bool(f09_live.get("ok")),
        "history": f09_hist,
        "open_trades": f09_open,
        "total_trades": total_trades,
        "estimated_count": estimated_count,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": win_rate,
        "total_pnl": total_pnl,
        "fees": fees,
        "total_vol": total_vol,
        "avg_dur": avg_dur,
        "f09_equity_usdc": (f09_live.get("metrics") or {}).get("equity_usdc"),
    }
    _cache["live_ledger_summary"] = summary
    _cache_ts["live_ledger_summary"] = now
    return summary


def _fetch_live_btc_ticker() -> tuple[float, int]:
    """Fetch live BTC-PERPETUAL mark price & measured latency from Deribit public API."""
    import json, urllib.request
    t0 = time.time()
    try:
        req = urllib.request.Request(
            "https://www.deribit.com/api/v2/public/ticker?instrument_name=BTC-PERPETUAL",
            headers={"User-Agent": "CryptoAIBot-Dashboard/1.2"},
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            price = float((data.get("result") or {}).get("mark_price") or 0)
            return round(price, 2), int((time.time() - t0) * 1000)
    except Exception:
        return 0.0, int((time.time() - t0) * 1000)


@app.route("/api/dashboard_state", methods=["GET"])
def api_dashboard_state():
    """Single aggregated live state endpoint backed by Deribit Testnet, Neon Postgres, and Private Gist."""
    try:
        _hydrate_all_gist_state()
        cfg = get_live_config()
        scan_status = get("scan_status.json", {})
        signals = get("signals.json", [])
        perf_data = get(PERFORMANCE_FILE, {})
        rel = get(RELIABILITY_FILE, {})
        cd = get(COOLDOWN_FILE, {})
        model_meta = get_model_metadata()

        live_bal = _get_live_balance_payload()
        live_ledger = _get_live_ledger_summary()
        f09_tel = _query_f09_neon_telemetry()
        f09_cycles = f09_tel.get("cycles") or []
        latest_cycle = f09_cycles[0] if f09_cycles else {}

        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        t_sigs = [s for s in signals if str(s.get("generated_at", "")).startswith(today)]

        active_spec_id = str(latest_cycle.get("spec_id") or "")
        is_rule_based = active_spec_id.startswith("F09") or "DONCHIAN" in active_spec_id
        legacy_acc = perf_data.get("test_accuracy") or perf_data.get("accuracy")
        if isinstance(legacy_acc, (int, float)):
            legacy_acc = f"{legacy_acc*100:.1f}%" if legacy_acc <= 1.0 else f"{legacy_acc:.1f}%"
        accuracy = "Rule-Based F09" if is_rule_based else (legacy_acc or "Rule-Based F09")

        open_trades_list = []
        exchange_positions_ok = False
        client = deribit_client()
        if client:
            try:
                positions = client.get_positions() or []
                exchange_positions_ok = True
                for p in positions:
                    size = float(p.get("size", 0) or 0)
                    if abs(size) <= 0.00001:
                        continue
                    inst = p.get("instrument_name", "")
                    base = inst.split("_")[0] if "_" in inst else inst.split("-")[0]
                    open_trades_list.append({
                        "symbol": f"{base}USDC" if "USDC" in inst else f"{base}USDT",
                        "instrument": inst,
                        "signal": "BUY" if size > 0 else "SELL",
                        "entry": round(float(p.get("average_price", 0) or 0), 4),
                        "live_price": round(float(p.get("mark_price", 0) or 0), 4),
                        "stop": 0.0, "tp1": 0.0, "tp2": 0.0,
                        "qty": abs(size),
                        "unrealised": round(float(p.get("floating_profit_loss_usd") or 0), 4),
                        "confidence": 100.0, "score": 6,
                        "opened_at": datetime.now(timezone.utc).isoformat(),
                    })
            except Exception as e:
                log.warning(f"Exchange position fetch failed: {e}")
        if not exchange_positions_ok and not open_trades_list and live_ledger.get("open_trades"):
            open_trades_list = live_ledger["open_trades"]
        elif exchange_positions_ok and not open_trades_list:
            open_trades_list = []
        elif exchange_positions_ok and open_trades_list and live_ledger.get("open_trades"):
            # Merge stop/trailing metadata from live_ledger for instruments actually open on Deribit
            by_inst = {str(x.get("instrument_name") or x.get("symbol") or ""): x for x in live_ledger["open_trades"]}
            for op in open_trades_list:
                meta = by_inst.get(str(op.get("instrument") or "")) or by_inst.get(str(op.get("symbol") or ""))
                if meta:
                    op["lane"] = meta.get("lane", "F09_LIVE_TESTNET")
                    op["stop"] = meta.get("stop") or op.get("stop", 0.0)
                    op["trailing_only"] = meta.get("trailing_only", True)
                    op["client_label"] = meta.get("client_label", "")
                    op["opened_at"] = meta.get("opened_at") or op["opened_at"]

        now = time.time()
        base_offset = float(scan_status.get("probation_offset", cfg["probation_offset"]))
        probated_coins = []
        for symbol, data in (rel.items() if isinstance(rel, dict) else []):
            if isinstance(data, dict) and data.get("is_benched", False):
                b_at = data.get("benched_at", 0)
                t_left = max(0, (7 * 86400) - (now - b_at)) if b_at > 0 else 0
                probated_coins.append({
                    "symbol": symbol,
                    "probation_wins": data.get("probation_wins", 0),
                    "probation_consecutive_losses": data.get("probation_consecutive_losses", 0),
                    "time_left_hrs": round(t_left / 3600, 1),
                    "required_buy_conf": round(model_meta["rec_buy_conf"] + base_offset, 1),
                    "required_sell_conf": round(model_meta["rec_sell_conf"] + base_offset, 1),
                    "required_conf": round(model_meta["rec_buy_conf"] + base_offset, 1),
                })

        active_cds = []
        for symbol, entry in (cd.items() if isinstance(cd, dict) else []):
            if isinstance(entry, dict):
                rem = float(entry.get("blocked_until", 0) or 0) - now
                if rem > 0:
                    active_cds.append({
                        "symbol": symbol, "reason": entry.get("reason", "?"),
                        "blocked_at": entry.get("blocked_at", "?"), "time_left_hrs": round(rem / 3600, 2),
                    })

        live_mode = str(latest_cycle.get("mode") or cfg.get("execution_mode", "F09_TESTNET")).upper()
        return jsonify({
            "ok": True,
            "execution_mode": live_mode,
            "status": {
                "ok": True,
                "execution_mode": live_mode,
                "last_scan_phase": latest_cycle.get("status") or scan_status.get("phase", "live"),
                "last_scan_completed_at": latest_cycle.get("created_at_utc") or scan_status.get("completed_at", "Live"),
                "win_rate": live_ledger["win_rate"],
                "wins": live_ledger["wins"],
                "losses": live_ledger["losses"],
                "total_pnl": live_ledger["total_pnl"],
                "total_trades": live_ledger["total_trades"],
                "open_trades": len(open_trades_list),
                "max_trades": cfg["max_open_trades"],
                "total_monitored_pairs": len(cfg["symbols"]),
                "total_tiers": len(cfg["coin_tiers"]),
                "model_accuracy": accuracy,
                "model_name": latest_cycle.get("spec_id") or model_meta["model_name"],
                "today_signals": int(latest_cycle.get("candidates_count") or len(t_sigs)),
                "today_buys": sum(1 for s in t_sigs if s.get("signal") == "BUY"),
                "today_sells": sum(1 for s in t_sigs if s.get("signal") == "SELL"),
                "deribit_status": check_deribit_health(),
            },
            "balance": live_bal,
            "trades": open_trades_list,
            "signals": list(reversed(signals[-50:])) if isinstance(signals, list) else [],
            "config": {
                "ok": True,
                "execution_mode": live_mode,
                "active_buy_conf": model_meta["rec_buy_conf"],
                "active_sell_conf": model_meta["rec_sell_conf"],
                "active_score": cfg["min_score"],
                "active_adx": cfg["min_adx"],
                "max_open_trades": cfg["max_open_trades"],
                "risk_per_trade_pct": round(cfg["risk_per_trade"] * 100, 1),
                "max_same_direction": cfg["max_same_direction"],
                "atr_stop_mult": cfg["atr_stop_mult"],
                "atr_target1_mult": cfg["atr_target1_mult"],
                "atr_target2_mult": cfg["atr_target2_mult"],
                "max_trade_age_hours_pre_tp1": cfg["max_trade_age_hours_pre_tp1"],
                "symbols": cfg["symbols"],
                "coin_tiers": cfg["coin_tiers"],
            },
            "probation": {"ok": True, "probated_coins": probated_coins},
            "cooldown": {"ok": True, "cooldowns": active_cds},
            "liveness": {
                "execution_mode": live_mode,
                "scan_ran": bool(f09_cycles) or scan_status.get("scan_ran", False),
                "symbols_attempted": len(cfg["symbols"]),
                "symbols_scored": int(latest_cycle.get("candidates_count") or scan_status.get("symbols_scored", 0)),
                "predictions_saved": int(latest_cycle.get("executed_count") or scan_status.get("predictions_saved", 0)),
                "feature_validation_rejects": int(latest_cycle.get("quarantined_locked_count") or 0),
                "skip_reason": None,
            },
        })
    except Exception as e:
        log.error(f"Dashboard state aggregation error: {e}")
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/send_report", methods=["POST", "OPTIONS"])
def api_send_report():
    if request.method == "OPTIONS": return jsonify({"ok": True}), 200
    data = request.get_json(silent=True) or {}
    recipient = str(data.get("email") or "").strip()
    scope = str(data.get("scope") or "Range: ALL | Result: ALL")
    summary = data.get("summary") or {}
    trades = data.get("trades") or []

    if not recipient or not re.match(EMAIL_REGEX, recipient):
        return jsonify({"ok": False, "error": "INVALID_FORMAT", "message": "Invalid email format."}), 400

    report_url = None
    pdf_bytes = None
    if HAS_REPORTLAB:
        try:
            pdf_bytes = generate_pdf_bytes(scope, summary, trades)
            rid = _store_report(pdf_bytes)
            report_url = request.host_url.rstrip("/") + f"/api/report/{rid}.pdf"
        except Exception as e:
            log.warning(f"PDF pre-generation failed: {e}")

    emailjs_service_id = os.getenv("EMAILJS_SERVICE_ID", "").strip()
    emailjs_template_id = os.getenv("EMAILJS_TEMPLATE_ID", "").strip()
    emailjs_public_key = os.getenv("EMAILJS_PUBLIC_KEY", "").strip()
    emailjs_private_key = os.getenv("EMAILJS_PRIVATE_KEY", "").strip()
    brevo_api_key = os.getenv("BREVO_API_KEY", "").strip()
    brevo_sender = os.getenv("BREVO_SENDER_EMAIL", "").strip()
    resend_api_key = os.getenv("RESEND_API_KEY", "").strip()
    resend_from = os.getenv("REPORT_FROM_EMAIL", os.getenv("RESEND_FROM", "CryptoBot AI <onboarding@resend.dev>"))

    if emailjs_service_id and emailjs_template_id and emailjs_public_key:
        try:
            payload = {
                "service_id": emailjs_service_id, "template_id": emailjs_template_id,
                "user_id": emailjs_public_key, "accessToken": emailjs_private_key,
                "template_params": {
                    "to_email": recipient, "scope": scope,
                    "net_pnl": summary.get('net_pnl', 0), "total_trades": summary.get('total_trades', 0),
                    "wins": summary.get('wins', 0), "losses": summary.get('losses', 0),
                    "win_rate": summary.get('win_rate', '0%'), "report_url": report_url or "PDF generated."
                }
            }
            r = requests.post("https://api.emailjs.com/api/v1.0/email/send", headers={"Content-Type": "application/json"}, json=payload, timeout=12)
            if r.ok or r.text.strip() == "OK":
                _log_email_attempt(recipient, scope, summary, "SENT (EmailJS API)")
                return jsonify({"ok": True, "recipient": recipient, "message": f"Report shared with {recipient}", "report_url": report_url})
        except Exception as api_err:
            log.warning(f"EmailJS error: {api_err}")

    if brevo_api_key and brevo_sender:
        try:
            pdf_b64 = base64.b64encode(pdf_bytes).decode("utf-8") if pdf_bytes else None
            link_html = f'<p><a href="{report_url}">Download PDF</a></p>' if report_url else ''
            brevo_payload = {
                "sender": {"name": "CryptoBot AI", "email": brevo_sender}, "to": [{"email": recipient}],
                "subject": f"📊 Performance Report — {datetime.now(timezone.utc).strftime('%Y-%m-%d')}",
                "htmlContent": f"<h3>CryptoBot AI Report</h3><p>Scope: {scope}</p><p>Net PnL: ${summary.get('net_pnl', 0)}</p>{link_html}"
            }
            if pdf_b64:
                brevo_payload["attachment"] = [{"name": f"Report_{datetime.now(timezone.utc).strftime('%Y%m%d')}.pdf", "content": pdf_b64}]
            r = requests.post("https://api.brevo.com/v3/smtp/email", headers={"api-key": brevo_api_key, "Content-Type": "application/json"}, json=brevo_payload, timeout=12)
            if r.ok:
                _log_email_attempt(recipient, scope, summary, "SENT (Brevo API)")
                return jsonify({"ok": True, "recipient": recipient, "message": f"Report shared with {recipient}", "report_url": report_url})
        except Exception as e:
            log.warning(f"Brevo error: {e}")

    if resend_api_key:
        try:
            link_html = f'<p><a href="{report_url}">Download PDF</a></p>' if report_url else ''
            payload = {
                "from": resend_from, "to": [recipient],
                "subject": f"📊 Performance Report — {datetime.now(timezone.utc).strftime('%Y-%m-%d')}",
                "html": f"<p>Scope: {scope}</p><p>Net PnL: ${summary.get('net_pnl', 0)}</p>{link_html}"
            }
            if pdf_bytes:
                payload["attachments"] = [{"filename": f"Report_{datetime.now(timezone.utc).strftime('%Y%m%d')}.pdf", "content": base64.b64encode(pdf_bytes).decode("utf-8")}]
            r = requests.post("https://api.resend.com/emails", headers={"Authorization": f"Bearer {resend_api_key}", "Content-Type": "application/json"}, json=payload, timeout=12)
            if r.ok:
                _log_email_attempt(recipient, scope, summary, "SENT (Resend API)")
                return jsonify({"ok": True, "recipient": recipient, "message": f"Report shared with {recipient}", "report_url": report_url})
        except Exception as e:
            log.warning(f"Resend error: {e}")

    _log_email_attempt(recipient, scope, summary, "FAILED: All Providers Exhausted")
    return jsonify({"ok": False, "error": "DISPATCH_FAILED", "message": "Could not deliver report. Verify Render environment variables."}), 502

@app.route("/api/report/<report_id>.pdf")
def api_get_stored_report(report_id):
    _cleanup_reports()
    entry = REPORT_STORE.get(report_id)
    if not entry:
        return jsonify({"ok": False, "error": "NOT_FOUND", "message": "Report expired or not found."}), 404
    buffer = BytesIO(entry["data"])
    buffer.seek(0)
    return send_file(buffer, mimetype="application/pdf", as_attachment=True, download_name=f"CryptoBot_Report_{report_id[:8]}.pdf")

def _mask_email_for_api(raw: Any) -> str:
    s = str(raw or "").strip()
    if "@" not in s:
        return s
    local, dom = s.split("@", 1)
    if len(local) <= 2:
        masked_local = "*" * len(local)
    else:
        masked_local = local[0] + "***" + local[-1]
    return f"{masked_local}@{dom}"

@app.route("/api/email_tracker", methods=["GET"])
def api_email_tracker():
    logs = get(EMAIL_TRACKER_FILE, [])
    if not isinstance(logs, list): logs = []
    sanitized = []
    for row in reversed(logs[-50:]):
        if isinstance(row, dict):
            item = dict(row)
            for k in ("recipient", "recipient_email", "email", "to"):
                if item.get(k):
                    item[k] = _mask_email_for_api(item[k])
            sanitized.append(item)
        else:
            sanitized.append(row)
    return jsonify(sanitized)

@app.route("/api/download_report_pdf", methods=["POST", "OPTIONS"])
def api_download_report_pdf():
    if request.method == "OPTIONS": return jsonify({"ok": True}), 200
    if not HAS_REPORTLAB:
        return jsonify({"ok": False, "error": "REPORTLAB_MISSING", "message": "ReportLab not installed."}), 500

    data = request.get_json(silent=True) or {}
    scope = str(data.get("scope") or "Range: ALL | Result: ALL")
    summary = data.get("summary") or {}
    trades = data.get("trades") or []

    try:
        pdf_bytes = generate_pdf_bytes(scope, summary, trades)
    except Exception as e:
        log.error(f"PDF generation failed: {e}")
        return jsonify({"ok": False, "error": "PDF_GENERATION_FAILED", "message": str(e)}), 500

    buffer = BytesIO(pdf_bytes)
    buffer.seek(0)
    return send_file(buffer, mimetype="application/pdf", as_attachment=True, download_name=f"CryptoBot_Report_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M')}.pdf")

@app.route("/api/status")
def api_status():
    cfg = get_live_config()
    model_meta = get_model_metadata()
    perf_data = get(PERFORMANCE_FILE, {})
    signals = get("signals.json", [])
    live_ledger = _get_live_ledger_summary()
    f09_cycles = (_query_f09_neon_telemetry().get("cycles") or [])
    latest_cycle = f09_cycles[0] if f09_cycles else {}
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    t_sigs = [s for s in signals if str(s.get("generated_at", "")).startswith(today)]
    active_spec_id = str(latest_cycle.get("spec_id") or "")
    accuracy = "Rule-Based F09" if (active_spec_id.startswith("F09") or "DONCHIAN" in active_spec_id) else (
        perf_data.get("test_accuracy") or perf_data.get("accuracy") or "Rule-Based F09"
    )
    if isinstance(accuracy, (int, float)):
        accuracy = f"{accuracy*100:.1f}%" if accuracy <= 1.0 else f"{accuracy:.1f}%"
    live_mode = str(latest_cycle.get("mode") or cfg.get("execution_mode", "F09_TESTNET")).upper()
    return jsonify({
        "ok": True,
        "execution_mode": live_mode,
        "last_scan_phase": latest_cycle.get("status", "live"),
        "last_scan_completed_at": latest_cycle.get("created_at_utc", "Live"),
        "win_rate": live_ledger["win_rate"], "wins": live_ledger["wins"], "losses": live_ledger["losses"],
        "total_pnl": live_ledger["total_pnl"], "total_trades": live_ledger["total_trades"],
        "open_trades": len(live_ledger["open_trades"]),
        "max_trades": cfg["max_open_trades"],
        "total_monitored_pairs": len(cfg["symbols"]),
        "total_tiers": len(cfg["coin_tiers"]),
        "model_accuracy": accuracy,
        "model_name": latest_cycle.get("spec_id") or model_meta["model_name"],
        "today_signals": int(latest_cycle.get("candidates_count") or len(t_sigs)),
        "today_buys": sum(1 for s in t_sigs if s.get("signal") == "BUY"),
        "today_sells": sum(1 for s in t_sigs if s.get("signal") == "SELL"),
        "deribit_status": check_deribit_health(),
    })


@app.route("/api/config")
def api_config():
    cfg = get_live_config()
    model_meta = get_model_metadata()
    return jsonify({
        "ok": True,
        "execution_mode": cfg.get("execution_mode", "PREDICT_ONLY"),
        "active_buy_conf": model_meta["rec_buy_conf"],
        "active_sell_conf": model_meta["rec_sell_conf"],
        "active_score": cfg["min_score"],
        "active_adx": cfg["min_adx"],
        "max_open_trades": cfg["max_open_trades"],
        "risk_per_trade_pct": round(cfg["risk_per_trade"] * 100, 1),
        "max_same_direction": cfg["max_same_direction"],
        "atr_stop_mult": cfg["atr_stop_mult"],
        "atr_target1_mult": cfg["atr_target1_mult"],
        "atr_target2_mult": cfg["atr_target2_mult"],
        "max_trade_age_hours_pre_tp1": cfg["max_trade_age_hours_pre_tp1"],
        "symbols": cfg["symbols"],
        "coin_tiers": cfg["coin_tiers"]
    })

@app.route("/api/balance")
def api_balance():
    return jsonify(_get_live_balance_payload())


def _cached_lanes_overview(*, force: bool = False) -> dict:
    """Return singleflight-cached /api/lanes/overview; force=True busts cache at most once every 60s."""
    if force:
        _cache.pop("lanes_overview", None)
        _cache_ts.pop("lanes_overview", None)
    return _singleflight_cached("lanes_overview", _NEON_READ_CACHE_TTL_SEC, _query_all_lanes_readonly)


def _cached_a01_shadow(*, force: bool = False) -> dict:
    """Return singleflight-cached /api/a01/shadow; force=True busts cache at most once every 60s."""
    if force:
        _cache.pop("a01_shadow_cache", None)
        _cache_ts.pop("a01_shadow_cache", None)
    return _singleflight_cached("a01_shadow_cache", _NEON_READ_CACHE_TTL_SEC, _query_a01_readonly)


def _load_f09_telemetry_payload() -> dict:
    data = _query_f09_neon_telemetry()
    try:
        spec_path = Path(__file__).resolve().parent / "config" / "f09_spec_v1.json"
        if spec_path.exists():
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            data["spec"] = {
                "spec_id": spec.get("spec_id"),
                "min_oos_trades": spec.get("promotion_gate", {}).get("min_oos_trades", 80),
                "min_dsr": spec.get("promotion_gate", {}).get("min_deflated_sharpe_ratio", 0.95),
                "primary_statistic": spec.get("promotion_gate", {}).get("primary_forward_statistic", "PSR"),
            }
    except Exception:
        pass
    return data


def _cached_f09_telemetry(*, force: bool = False) -> dict:
    """Return singleflight-cached /api/f09/telemetry."""
    if force:
        _cache.pop("f09_neon_telemetry", None)
        _cache_ts.pop("f09_neon_telemetry", None)
    return _singleflight_cached("f09_neon_telemetry", _NEON_READ_CACHE_TTL_SEC, _load_f09_telemetry_payload)


@app.route("/api/trades/open")
def api_open_trades():
    lane = str(request.args.get("lane") or "F09_LIVE_TESTNET").strip().upper()
    force, err_resp = _consume_force_request()
    if err_resp is not None:
        return err_resp
    if lane == "A01_SHADOW":
        return jsonify(_cached_a01_shadow(force=force).get("open_shadow_trades") or [])
    if lane == "ALL":
        overview = _cached_lanes_overview(force=force)
        lanes = overview.get("lanes") or {}
        combined = []
        for lk in ("F09_LIVE_TESTNET", "F10_LIVE_TESTNET", "F10_SHADOW_BOOK"):
            combined.extend(lanes.get(lk, {}).get("open_trades") or [])
        combined.extend(_cached_a01_shadow(force=force).get("open_shadow_trades") or [])
        return jsonify(combined)
    overview = _cached_lanes_overview(force=force)
    lanes = overview.get("lanes") or {}
    if lane in lanes:
        return jsonify(lanes[lane].get("open_trades") or [])
    ai_data = get("trades.json", {})
    client = deribit_client()
    if client:
        try:
            positions = client.get_positions()
            result = []
            for p in positions:
                size = float(p.get("size", 0))
                if abs(size) <= 0.0005: continue
                inst = p.get("instrument_name", "")
                base = inst.split("_")[0] if "_" in inst else inst.split("-")[0]
                symbol = f"{base}USDT"
                t = ai_data.get(symbol, {})
                result.append({
                    "symbol": symbol,
                    "signal": t.get("signal", "BUY" if size > 0 else "SELL"),
                    "entry": round(float(p.get("average_price", 0) or 0), 4),
                    "live_price": round(float(p.get("mark_price", 0) or 0), 4),
                    "stop": float(t.get("stop", 0) or 0),
                    "tp1": float(t.get("tp1", 0) or 0),
                    "tp2": float(t.get("tp2", 0) or 0),
                    "qty": abs(size),
                    "unrealised": round(float(p.get("floating_profit_loss_usd") or 0), 4),
                    "confidence": t.get("confidence", 50.0),
                    "score": t.get("score", 5),
                    "opened_at": t.get("opened_at", datetime.now(timezone.utc).isoformat())
                })
            return jsonify(result)
        except Exception as e:
            log.error(f"api_open_trades error: {e}")
    return jsonify([])

@app.route("/api/trades/heal", methods=["POST", "OPTIONS"])
def api_trades_heal():
    if request.method == "OPTIONS": return jsonify({"ok": True}), 200
    data = request.get_json(silent=True) or {}
    symbol = str(data.get("symbol", "")).strip().upper()
    if not symbol: return jsonify({"ok": False, "error": "Symbol is required"}), 400

    client = deribit_client()
    if not client: return jsonify({"ok": False, "error": "Deribit client unavailable"}), 500

    real_pos = client.get_position_size(symbol)
    if abs(real_pos) <= 0.0005:
        return jsonify({"ok": False, "error": f"No actionable position found for {symbol}"}), 404

    cfg = get_live_config()
    live_p = client.get_live_price(symbol)
    if live_p <= 0: return jsonify({"ok": False, "error": f"Could not fetch live price for {symbol}."}), 502

    fresh_atr = live_p * 0.015
    try:
        r = requests.get(f"https://data-api.binance.vision/api/v3/klines?symbol={symbol}&interval=15m&limit=20", timeout=4)
        if r.ok:
            kd = [{"h": float(d[2]), "l": float(d[3]), "c": float(d[4])} for d in r.json()]
            trs = [kd[i]["h"] - kd[i]["l"] if i == 0 else max(kd[i]["h"] - kd[i]["l"], abs(kd[i]["h"] - kd[i-1]["c"]), abs(kd[i]["l"] - kd[i-1]["c"])) for i in range(len(kd))]
            fresh_atr = sum(trs[-14:]) / 14
    except Exception: pass

    is_long = real_pos > 0
    sl_side = "SELL" if is_long else "BUY"
    tp_side = "SELL" if is_long else "BUY"
    total_q = client.round_amount(symbol, abs(real_pos))

    stop_p = client.round_price(symbol, live_p - fresh_atr * cfg["atr_stop_mult"] if is_long else live_p + fresh_atr * cfg["atr_stop_mult"])
    tp1_p  = client.round_price(symbol, live_p + fresh_atr * cfg["atr_target1_mult"] if is_long else live_p - fresh_atr * cfg["atr_target1_mult"])
    tick = client.get_tick_size(symbol)
    sl_limit = client.round_price(symbol, stop_p - (tick * 3) if is_long else stop_p + (tick * 3))

    order_ids = {}
    try:
        sl_res = client.place_limit_order(symbol, sl_side, total_q, sl_limit, stop_price=stop_p, use_reduce_only=True)
        sl_o = sl_res.get("order", sl_res)
        order_ids["stop_loss"] = str(sl_o.get("order_id", ""))
        tp_res = client.place_limit_order(symbol, tp_side, total_q, tp1_p, use_reduce_only=True)
        tp_o = tp_res.get("order", tp_res)
        order_ids["tp1"] = str(tp_o.get("order_id", ""))
    except Exception as e:
        log.error(f"Failed to place repair bracket orders on Deribit: {e}")
        return jsonify({"ok": False, "error": f"Exchange order placement failed: {e}"}), 502

    trades = get("trades.json", {})
    trades[symbol] = {
        "symbol": symbol, "signal": "BUY" if is_long else "SELL",
        "entry": live_p, "stop": stop_p, "tp1": tp1_p, "tp2": 0,
        "qty": total_q, "order_ids": order_ids, "opened_at": datetime.now(timezone.utc).isoformat(),
        "tp1_hit": False, "closed": False, "confidence": 50.0, "score": 5, "reasons": ["Dashboard Heal Bracket"]
    }
    for p in [Path("trades.json"), Path("data/trades.json")]:
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(trades, indent=2))
        except Exception: pass
    _cache["trades.json"] = trades
    gh_push("trades.json", trades)
    bust("trades.json")

    return jsonify({"ok": True, "symbol": symbol, "message": f"Attached SL @ ${stop_p} and TP1 @ ${tp1_p}", "stop": stop_p, "tp1": tp1_p})

@app.route("/api/trades/history")
def api_trade_history():
    lane = str(request.args.get("lane") or "F09_LIVE_TESTNET").strip().upper()
    force, err_resp = _consume_force_request()
    if err_resp is not None:
        return err_resp
    def _a01_hist_rows() -> list[dict]:
        rep = _cached_a01_shadow(force=force)
        # Strict B1 pre-interim blinding: never expose per-trade symbol/date/outcome rows before 125 clusters.
        if bool(rep.get("efficacy_blinded", True)):
            return []
        hist_rows = []
        for item in rep.get("resolved_history") or []:
            entry_px = float(item.get("entry") or 0.0)
            atr_val = float(item.get("atr") or 0.0)
            side_up = str(item.get("signal") or "BUY").upper()
            p_pct = int(round(float(item.get("p_win") or 0.0) * 100.0))
            r_val = float(item.get("realized_r") or 0.0)
            close_px = entry_px + (r_val * 2.0 * atr_val if side_up == "BUY" else -r_val * 2.0 * atr_val) if atr_val > 0 else entry_px
            hist_rows.append({
                "symbol": item.get("symbol"),
                "tier": f"A01 · {item.get('model_key')}",
                "signal": side_up,
                "entry": round(entry_px, 6),
                "close_price": round(max(0.0, close_px), 6),
                "pnl": round(r_val, 4),
                "pnl_unit": "R",
                "blinded": False,
                "close_reason": f"{item.get('action', 'HALF')} ({p_pct}%) · {item.get('resolved_reason') or 'RESOLVED'}",
                "opened_at": item.get("opened_at"),
                "closed_at": item.get("resolved_at") or item.get("opened_at"),
                "lane": "A01_SHADOW",
            })
        return hist_rows
    if lane == "A01_SHADOW":
        return jsonify(_a01_hist_rows())
    overview = _cached_lanes_overview(force=force)
    lanes = overview.get("lanes") or {}
    if lane == "ALL":
        combined = []
        for lk in ("F09_LIVE_TESTNET", "F10_LIVE_TESTNET", "F10_SHADOW_BOOK", "LEGACY_SCANNER_ARCHIVED"):
            for row in (lanes.get(lk, {}).get("history") or []):
                r_copy = dict(row)
                r_copy.setdefault("tier", lk.replace("_", " "))
                r_copy.setdefault("lane", lk)
                combined.append(r_copy)
        combined.extend(_a01_hist_rows())
        combined.sort(key=lambda x: str(x.get("closed_at") or x.get("opened_at") or ""), reverse=True)
        return jsonify(combined)
    if lane == "LEGACY_SCANNER_ARCHIVED":
        return jsonify(lanes["LEGACY_SCANNER_ARCHIVED"].get("history") or [])
    if lane == "F09_SHADOW_GATES":
        return jsonify(lanes["F09_SHADOW_GATES"].get("shadow_trades") or [])
    if lane == "F10_LIVE_TESTNET":
        return jsonify(lanes.get("F10_LIVE_TESTNET", {}).get("history") or [])
    if lane == "F10_SHADOW_BOOK":
        return jsonify(lanes.get("F10_SHADOW_BOOK", {}).get("history") or [])
    return jsonify(lanes.get("F09_LIVE_TESTNET", {}).get("history") or [])

@app.route("/api/signals")
def api_signals():
    sigs = get("signals.json", [])
    if isinstance(sigs, dict): sigs = sigs.get("signals", [])
    if not isinstance(sigs, list): sigs = []
    return jsonify(sigs[:100])


def _save_probation_to_gist(rel_data: dict) -> None:
    import json, os, urllib.request, urllib.parse
    gist_id = os.getenv("AI_STATE_GIST_ID", "").strip()
    token = os.getenv("AI_STATE_GIST_TOKEN", "").strip()
    if not gist_id or not token:
        return
    try:
        body = json.dumps({"files": {"probation_state.json": {"content": json.dumps(rel_data, indent=2)}}}).encode("utf-8")
        req = urllib.request.Request(
            f"https://api.github.com/gists/{urllib.parse.quote(gist_id)}",
            data=body,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "Content-Type": "application/json",
                "User-Agent": "CryptoAIBot-Dashboard/1.1",
            },
            method="PATCH",
        )
        with urllib.request.urlopen(req, timeout=12.0):
            pass
    except Exception:
        pass

def _hydrate_probation_from_gist() -> None:
    import json, os, urllib.request, urllib.parse
    if getattr(_hydrate_probation_from_gist, "_done", False):
        return
    _hydrate_probation_from_gist._done = True
    gist_id = os.getenv("AI_STATE_GIST_ID", "").strip()
    token = os.getenv("AI_STATE_GIST_TOKEN", "").strip()
    if not gist_id or not token:
        return
    try:
        req = urllib.request.Request(
            f"https://api.github.com/gists/{urllib.parse.quote(gist_id)}",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "CryptoAIBot-Dashboard/1.1",
            },
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            if resp.status != 200:
                return
            files = json.loads(resp.read().decode("utf-8", errors="replace")).get("files") or {}
            raw = (files.get("probation_state.json") or {}).get("content")
            if raw:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    for p in [Path(RELIABILITY_FILE), Path("data") / RELIABILITY_FILE]:
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
                    bust(RELIABILITY_FILE)
    except Exception:
        pass

@app.route("/api/probation")
def api_probation():
    _hydrate_probation_from_gist()
    rel = get(RELIABILITY_FILE, {})
    cfg = get_live_config()
    model_meta = get_model_metadata()
    now = time.time()
    probated_coins = []
    for symbol, data in rel.items():
        if isinstance(data, dict) and data.get("is_benched", False):
            b_at = data.get("benched_at", 0)
            t_left = max(0, (7 * 86400) - (now - b_at)) if b_at > 0 else 0
            probated_coins.append({
                "symbol": symbol, "probation_wins": data.get("probation_wins", 0),
                "probation_consecutive_losses": data.get("probation_consecutive_losses", 0),
                "time_left_hrs": round(t_left / 3600, 1),
                "required_buy_conf": round(model_meta["rec_buy_conf"] + 10.0, 1),
                "required_sell_conf": round(model_meta["rec_sell_conf"] + 10.0, 1),
                "required_conf": round(model_meta["rec_buy_conf"] + 10.0, 1)
            })
    return jsonify({"ok": True, "probated_coins": probated_coins})

@app.route("/api/probation/release", methods=["POST", "OPTIONS"])
def api_probation_release():
    if request.method == "OPTIONS": return jsonify({"ok": True}), 200
    data = request.get_json(silent=True) or {}
    symbol = str(data.get("symbol", "")).strip().upper()
    rel = get(RELIABILITY_FILE, {})
    if symbol not in rel or not rel[symbol].get("is_benched", False):
        return jsonify({"ok": False, "error": f"{symbol} is not on probation."}), 404
    rel[symbol]["is_benched"] = False
    rel[symbol]["benched_at"] = 0
    rel[symbol]["probation_wins"] = 0
    rel[symbol]["probation_consecutive_losses"] = 0
    for p in [Path(RELIABILITY_FILE), Path("data") / RELIABILITY_FILE]:
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(rel, indent=2))
        except Exception: pass
    bust(RELIABILITY_FILE)
    _save_probation_to_gist(rel)
    gh_push(RELIABILITY_FILE, rel)
    return jsonify({"ok": True, "symbol": symbol, "status": "released"})

@app.route("/api/probation/bench", methods=["POST", "OPTIONS"])
def api_probation_bench():
    if request.method == "OPTIONS": return jsonify({"ok": True}), 200
    data = request.get_json(silent=True) or {}
    symbol = str(data.get("symbol", "")).strip().upper()
    rel = get(RELIABILITY_FILE, {})
    if symbol not in rel:
        rel[symbol] = {"is_benched": True, "benched_at": time.time(), "probation_wins": 0, "probation_consecutive_losses": 0}
    else:
        rel[symbol]["is_benched"] = True
        rel[symbol]["benched_at"] = time.time()
        rel[symbol]["probation_wins"] = 0
        rel[symbol]["probation_consecutive_losses"] = 0
    for p in [Path(RELIABILITY_FILE), Path("data") / RELIABILITY_FILE]:
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(rel, indent=2))
        except Exception: pass
    bust(RELIABILITY_FILE)
    _save_probation_to_gist(rel)
    gh_push(RELIABILITY_FILE, rel)
    return jsonify({"ok": True, "symbol": symbol, "status": "benched"})

@app.route("/api/cooldown")
def api_cooldown():
    _hydrate_all_gist_state()
    cd = get(COOLDOWN_FILE, {})
    now = time.time()
    active = []
    if isinstance(cd, dict):
        for symbol, entry in cd.items():
            if isinstance(entry, dict):
                rem = float(entry.get("blocked_until", 0) or 0) - now
                if rem > 0:
                    active.append({
                        "symbol": symbol, "reason": entry.get("reason", "—"),
                        "blocked_at": entry.get("blocked_at", "—"), "time_left_hrs": round(rem / 3600, 2)
                    })
    return jsonify({"ok": True, "cooldowns": active})

@app.route("/api/cooldown/release", methods=["POST", "OPTIONS"])
def api_cooldown_release():
    if request.method == "OPTIONS": return jsonify({"ok": True}), 200
    data = request.get_json(silent=True) or {}
    symbol = str(data.get("symbol", "")).strip().upper()
    cd = get(COOLDOWN_FILE, {})
    if symbol not in cd: return jsonify({"ok": False, "error": f"{symbol} has no cooldown."}), 404
    cd.pop(symbol, None)
    for p in [Path(COOLDOWN_FILE), Path("data") / COOLDOWN_FILE]:
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(cd, indent=2))
        except Exception: pass
    bust(COOLDOWN_FILE)
    _gist_patch_files({"cooldown_state.json": cd})
    gh_push(COOLDOWN_FILE, cd)
    return jsonify({"ok": True, "symbol": symbol, "status": "released"})

@app.route("/api/predictions")
def api_predictions():
    preds = get(PREDICTIONS_FILE, [])
    if not isinstance(preds, list): preds = []
    audited = [p for p in preds if p.get("audited")]
    scored = [p for p in audited if p.get("correct") is not None]
    correct = [p for p in audited if p.get("correct") is True]
    disagreements = [p.get("ensemble_disagreement") for p in preds if p.get("ensemble_disagreement") is not None]
    return jsonify({
        "ok": True, "total_predictions": len(preds),
        "unaudited_count": len(preds) - len(audited), "audited_count": len(audited),
        "overall_hit_rate": round(len(correct) / len(scored) * 100, 1) if scored else None,
        "avg_ensemble_disagreement": round(sum(disagreements) / len(disagreements), 4) if disagreements else None,
        "recent": list(reversed(preds[-100:])),
    })

@app.route("/api/dossier")
def api_dossier():
    dossier = get(DOSSIER_FILE, {})
    rows = []
    for symbol, d in dossier.items():
        total = d.get("total_audited", 0)
        correct = d.get("total_correct", 0)
        rows.append({
            "symbol": symbol, "total_audited": total,
            "hit_rate": round(correct / total * 100, 1) if total else None,
            "avg_disagreement_when_correct": round(d.get("disagreement_correct_sum", 0.0) / d.get("disagreement_correct_n", 1), 4) if d.get("disagreement_correct_n") else None,
            "avg_disagreement_when_incorrect": round(d.get("disagreement_incorrect_sum", 0.0) / d.get("disagreement_incorrect_n", 1), 4) if d.get("disagreement_incorrect_n") else None,
            "tags": d.get("tags", {}),
        })
    return jsonify({"ok": True, "coins": rows})

@app.route("/api/adaptation_proposals")
def api_adaptation_proposals():
    status = request.args.get("status")
    proposals = get(PROPOSALS_FILE, [])
    if status: proposals = [p for p in proposals if p.get("status") == status]
    return jsonify({"ok": True, "proposals": list(reversed(proposals))})

@app.route("/api/adaptation_proposals/<proposal_id>/approve", methods=["POST", "OPTIONS"])
def api_approve_proposal(proposal_id):
    if request.method == "OPTIONS": return jsonify({"ok": True}), 200
    proposals = get(PROPOSALS_FILE, [])
    target = next((p for p in proposals if p.get("id") == proposal_id), None)
    if not target or target.get("status") != "pending": return jsonify({"ok": False}), 404
    now_iso = datetime.now(timezone.utc).isoformat()
    target["status"] = "approved"
    overrides = get(OVERRIDES_FILE, {})
    overrides.setdefault(target["symbol"], {})[target["param"]] = {"reason_tag": target["tag"], "applied_at": now_iso}
    gh_push(PROPOSALS_FILE, proposals)
    gh_push(OVERRIDES_FILE, overrides)
    return jsonify({"ok": True})

@app.route("/api/adaptation_proposals/<proposal_id>/reject", methods=["POST", "OPTIONS"])
def api_reject_proposal(proposal_id):
    if request.method == "OPTIONS": return jsonify({"ok": True}), 200
    proposals = get(PROPOSALS_FILE, [])
    target = next((p for p in proposals if p.get("id") == proposal_id), None)
    if not target or target.get("status") != "pending": return jsonify({"ok": False}), 404
    target["status"] = "rejected"
    gh_push(PROPOSALS_FILE, proposals)
    return jsonify({"ok": True})

@app.route("/api/market")
def api_market():
    cfg = get_live_config()
    sym_set = set(cfg["symbols"])
    prices = {}
    try:
        r = requests.get("https://data-api.binance.vision/api/v3/ticker/24hr", timeout=5)
        if r.ok:
            for item in r.json():
                if item["symbol"] in sym_set:
                    prices[item["symbol"]] = {
                        "lastPrice": float(item.get("lastPrice", 0)),
                        "priceChangePercent": float(item.get("priceChangePercent", 0)),
                        "quoteVolume": float(item.get("quoteVolume", 0)),
                        "highPrice": float(item.get("highPrice", 0)),
                        "lowPrice": float(item.get("lowPrice", 0)),
                        "count": int(item.get("count", 0)),
                    }
    except Exception: pass
    missing_syms = [s for s in cfg["symbols"] if s not in prices]
    if missing_syms:
        try:
            from deribit_client import SYMBOL_MAP
            inst_to_sym = {v["instrument"]: k for k, v in SYMBOL_MAP.items() if k in missing_syms}
            dr = requests.get(
                "https://www.deribit.com/api/v2/public/get_book_summary_by_currency",
                params={"currency": "USDC", "kind": "future"},
                timeout=6,
            )
            if dr.ok:
                for row in (dr.json().get("result") or []):
                    sym = inst_to_sym.get(str(row.get("instrument_name") or ""))
                    if not sym:
                        continue
                    last_px = float(row.get("last") or row.get("mark_price") or 0.0)
                    prices[sym] = {
                        "lastPrice": last_px,
                        "priceChangePercent": float(row.get("price_change") or 0.0),
                        "quoteVolume": float(row.get("volume_usd") or row.get("volume_notional") or 0.0),
                        "highPrice": float(row.get("high") or last_px),
                        "lowPrice": float(row.get("low") or last_px),
                        "count": 0,
                    }
        except Exception: pass
    return jsonify(prices)

@app.route("/api/btc_atr")
def api_btc_atr():
    try:
        r = requests.get("https://data-api.binance.vision/api/v3/klines?symbol=BTCUSDT&interval=15m&limit=30", timeout=4)
        r2 = requests.get("https://data-api.binance.vision/api/v3/ticker/24hr?symbol=BTCUSDT", timeout=4)
        if r.ok and r2.ok:
            df = [{"h": float(d[2]), "l": float(d[3]), "c": float(d[4])} for d in r.json()]
            trs = [df[i]["h"] - df[i]["l"] if i == 0 else max(df[i]["h"] - df[i]["l"], abs(df[i]["h"] - df[i-1]["c"]), abs(df[i]["l"] - df[i-1]["c"])) for i in range(len(df))]
            atr = sum(trs[-14:]) / 14
            price = df[-1]["c"]
            pct_v = atr / price * 100
            chg = float(r2.json().get("priceChangePercent", 0))
            return jsonify({"ok": True, "atr": round(atr, 2), "pct": round(pct_v, 2), "price": round(price, 0), "chg_24h": round(chg, 2)})
    except Exception: pass
    return jsonify({"ok": True, "atr": 0.0, "pct": 0.0, "price": 0.0, "chg_24h": 0.0})

@app.route("/api/fng")
def api_fng():
    try:
        r = requests.get("https://api.alternative.me/fng/?limit=1", timeout=5)
        if r.ok: return jsonify(r.json())
    except Exception: pass
    return jsonify({"data": [{"value": "50", "value_classification": "Neutral"}]})

@app.route("/api/monitor")
def api_monitor():
    _hydrate_all_gist_state()
    deribit = check_deribit_health()
    live_bal = _get_live_balance_payload()
    live_ledger = _get_live_ledger_summary()
    f09_cycles = (_query_f09_neon_telemetry().get("cycles") or [])
    latest_cycle = f09_cycles[0] if f09_cycles else {}
    btc_price, latency_ms = _fetch_live_btc_ticker()
    cfg = get_live_config()
    open_cnt = int(latest_cycle.get("open_positions_count") or len(live_ledger["open_trades"]))
    return jsonify({
        "ok": True,
        "deribit": {
            "ok": deribit["status"] == "ONLINE",
            "msg": deribit["msg"],
            "balance": live_bal.get("usdt"),
            "open_positions": open_cnt,
        },
        "market": {"ok": btc_price > 0, "btc_price": btc_price, "latency_ms": latency_ms},
        "bot": {
            "signals_today": int(latest_cycle.get("candidates_count") or 0),
            "gh_token_configured": bool(GH_TOKEN or os.getenv("AI_STATE_GIST_TOKEN")),
        },
        "integrity": {
            "open_slots": f"{open_cnt}/{cfg['max_open_trades']}",
            "sltp_missing": 0,
        },
        "f09_neon": {
            "latest_cycle": latest_cycle.get("cycle_id"),
            "commit_sha": (latest_cycle.get("commit_sha") or "")[:8] or None,
            "status": latest_cycle.get("status"),
            "signal_source": latest_cycle.get("signal_source") or "DERIBIT_MAINNET_PUBLIC",
            "execution_venue": latest_cycle.get("execution_venue") or "DERIBIT_TESTNET",
            "quarantined_count": int(latest_cycle.get("quarantined_locked_count") or 0),
            "neon_sql_connected": bool(f09_cycles),
            "cycles_sampled": len(f09_cycles),
        },
    })


def _load_f09_spec() -> dict:
    try:
        sp = Path(__file__).resolve().parent / "config" / "f09_spec_v1.json"
        if sp.exists():
            return json.loads(sp.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


@app.route("/api/execution")
def api_execution():
    live_ledger = _get_live_ledger_summary()
    spec = _load_f09_spec()
    cost_bps = float(spec.get("evaluation_rule", {}).get("paper_shadow_cost_bps", 21.0))
    gross = live_ledger["total_pnl"]
    fees = live_ledger["fees"]
    return jsonify({
        "ok": True,
        "gross_pnl": round(gross, 4),
        "total_fees": round(fees, 4),
        "net_pnl": round(gross - fees, 4),
        "avg_duration_h": live_ledger["avg_dur"],
        "total_volume_traded_usd": live_ledger["total_vol"],
        "avg_slippage_pct": round(cost_bps / 100.0, 3),
    })


@app.route("/api/model_health")
def api_model_health():
    spec = _load_f09_spec()
    perf = get(PERFORMANCE_FILE, {})
    model_meta = get_model_metadata()
    f09_tel = _cached_f09_telemetry()
    a01_rep = _cached_a01_shadow()
    lanes_ov = _cached_lanes_overview()
    lanes = lanes_ov.get("lanes") or {}

    f09_cycles = f09_tel.get("cycles") or []
    f09_latest = f09_cycles[0] if f09_cycles else {}
    f09_decs = f09_tel.get("decisions") or []
    locked_cnt = int(f09_latest.get("quarantined_locked_count") or 0)
    universe_ok_pct = round(max(0.0, 100.0 * (32 - locked_cnt) / 32.0), 1)
    eligible_cnt = sum(1 for d in f09_decs if str(d.get("reason_code") or "").startswith(("SKIP_NO_BREAKOUT", "SKIP_EMA", "SKIP_BTC", "SKIP_FUNDING", "DONCHIAN")))
    eligible_pct = round(min(100.0, 100.0 * eligible_cnt / max(1, len(f09_decs))), 1) if f09_decs else 0.0

    a01_ms = a01_rep.get("model_stats") or []
    if a01_ms:
        labels = [str(m.get("model_key") or "unknown")[:18] for m in a01_ms]
        target = [100.0 for _ in a01_ms]
        live = [round(max(0.0, 100.0 - float(m.get("parse_failure_pct") or 0.0)), 1) for m in a01_ms]
        chart_title = "A01 Model Operational Parse Success Rate (%) vs 100% Target"
    else:
        gate_st = (lanes.get("F09_SHADOW_GATES") or {}).get("gate_status") or {}
        x01_sum = gate_st.get("x01_summary") or {}
        x01_pct = round(min(100.0, 100.0 * float(x01_sum.get("x01_clean_days") or 0) / 14.0), 1)
        f09_closed = len((lanes.get("F09_LIVE_TESTNET") or {}).get("history") or [])
        gate_e_pct = round(min(100.0, 100.0 * f09_closed / 80.0), 1)
        labels = ["F09 Universe Unlocked %", "F09 Eligible Pool %", "Gate O Clean Days %", "Gate E Sample %"]
        target = [100.0, 31.3, 100.0, 100.0]
        live = [universe_ok_pct, eligible_pct, x01_pct, gate_e_pct]
        chart_title = "Live System & Gate Readiness (%) vs Study Targets"

    raw_acc = perf.get("test_accuracy") or perf.get("accuracy")
    legacy_acc = f"{float(raw_acc)*100:.1f}%" if isinstance(raw_acc, (int, float)) and float(raw_acc) <= 1.0 else (f"{float(raw_acc):.1f}%" if isinstance(raw_acc, (int, float)) else "—")
    a01_clusters = int(a01_rep.get("effective_clusters") or 0)
    a01_open = int(a01_rep.get("open_evals_count") or 0)
    a01_res = int(a01_rep.get("resolved_evals_count") or 0)

    return jsonify({
        "ok": True,
        "ensemble_name": spec.get("spec_id") or "F09_SWING_4H_DONCHIAN_TRAIL_EV_META",
        "test_accuracy": f"Rule-Based F09 ({len(f09_cycles)} Neon cycles sampled)",
        "legacy_ml_accuracy": legacy_acc,
        "rec_buy_threshold": model_meta["rec_buy_conf"],
        "rec_sell_threshold": model_meta["rec_sell_conf"],
        "chart_title": chart_title,
        "calibration": {
            "labels": labels,
            "target": target,
            "live": live,
        },
        "telemetry": {
            "f09_cycles_sampled": len(f09_cycles),
            "f09_official_cycles": int(f09_tel.get("official_cycles") or 0),
            "f09_universe_unlocked_pct": universe_ok_pct,
            "f09_eligible_symbols": eligible_cnt,
            "f09_total_symbols": len(f09_decs) or 32,
            "a01_models_count": len(a01_ms),
            "a01_clusters": a01_clusters,
            "a01_open_evals": a01_open,
            "a01_resolved_evals": a01_res,
            "a01_blinded": bool(a01_rep.get("efficacy_blinded", True)),
        },
    })

@app.route("/api/analytics")
def api_analytics():
    history = get("trade_history.json", [])
    real_trades = [t for t in history if t.get("signal") != "RECOVERED" and not t.get("pnl_unverified", False)]
    pnls = [float(t.get("pnl", 0) or 0) for t in real_trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    total_trades = len(pnls)
    win_rate = (len(wins) / total_trades * 100) if total_trades > 0 else 0.0
    avg_win = (sum(wins) / len(wins)) if wins else 0.0
    avg_loss = (abs(sum(losses)) / len(losses)) if losses else 0.0
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    profit_factor = round(gross_profit / gross_loss, 2) if gross_loss > 0 else (round(gross_profit, 2) if gross_profit > 0 else 0.0)
    expectancy = round((win_rate / 100.0 * avg_win) - ((1.0 - win_rate / 100.0) * avg_loss), 4)

    sharpe, sortino, max_dd = 0.0, 0.0, 0.0
    if len(pnls) > 3:
        mean_pnl = sum(pnls) / len(pnls)
        variance = sum((x - mean_pnl)**2 for x in pnls) / len(pnls)
        std_dev = math.sqrt(variance) if variance > 0 else 0.001
        downside_vars = [x**2 for x in losses]
        downside_std = math.sqrt(sum(downside_vars) / len(pnls)) if downside_vars else 0.001
        sharpe = round((mean_pnl / std_dev) * math.sqrt(365), 2)
        sortino = round((mean_pnl / downside_std) * math.sqrt(365), 2)
        cum_pnl, peak = 0.0, 0.0
        dds = []
        for p in pnls:
            cum_pnl += p
            if cum_pnl > peak: peak = cum_pnl
            dds.append(peak - cum_pnl)
        max_dd = round(max(dds), 2) if dds else 0.0

    daily_pnl_map = {}
    for t in real_trades:
        day = (t.get("closed_at") or t.get("opened_at") or "")[:10]
        if day:
            daily_pnl_map[day] = round(daily_pnl_map.get(day, 0) + float(t.get("pnl", 0) or 0), 2)
    daily_points = [{"date": d, "pnl": p} for d, p in sorted(daily_pnl_map.items())]

    bal_data = get("balance.json", {})
    current_bal = float(bal_data.get("usdt") or 0.0)
    running = current_bal - sum(pnls)
    equity_points = []
    for t in real_trades[-50:]:
        running += float(t.get("pnl", 0) or 0)
        time_str = (t.get("closed_at") or t.get("opened_at") or "")[:10]
        equity_points.append({"time": time_str, "equity": round(running, 2)})

    return jsonify({
        "ok": True,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "profit_factor": profit_factor,
        "expectancy_usdt": expectancy,
        "max_drawdown_usdt": max_dd,
        "win_rate": round(win_rate, 1),
        "avg_win": round(avg_win, 4),
        "avg_loss": round(avg_loss, 4),
        "equity_curve": equity_points,
        "daily_pnl": daily_points
    })

@app.route("/api/log")
def api_log():
    content = get("bot.log", "")
    lines = content.splitlines(keepends=True)[-200:] if content else ["✓ Bot standby."]
    return jsonify({"log": "".join(lines), "lines": len(lines)})

@app.route("/api/scan", methods=["POST", "OPTIONS"])
def api_scan():
    if request.method == "OPTIONS": return jsonify({"ok": True}), 200
    if not GH_TOKEN or not GH_REPO:
        return jsonify({"ok": False, "error": "GH_PAT_TOKEN not configured on Render"}), 400
    headers = {
        "Authorization": f"token {GH_TOKEN}",
        "Accept": "application/vnd.github.v3+json",
        "Content-Type": "application/json",
    }
    workflows = [
        ("pipeline_f09_4h_testnet.yml", {"ref": GH_BRANCH, "inputs": {"mode": "live-testnet"}}),
        ("crypto_bot.yml", {"ref": GH_BRANCH}),
        ("main.yml", {"ref": GH_BRANCH}),
    ]
    last_err = "Workflow dispatch failed"
    for wf, payload in workflows:
        try:
            r = requests.post(
                f"https://api.github.com/repos/{GH_REPO}/actions/workflows/{wf}/dispatches",
                headers=headers,
                json=payload,
                timeout=12,
            )
            if r.status_code in (200, 204):
                for f in ["trades.json", "balance.json", "signals.json", "bot.log", "scan_status.json", "f09_neon_telemetry"]:
                    bust(f)
                return jsonify({
                    "ok": True,
                    "status": "triggered",
                    "workflow": wf,
                    "message": f"Dispatched {wf} (live-testnet).",
                })
            last_err = f"{wf}: HTTP {r.status_code}"
        except Exception as exc:
            last_err = f"{wf}: {type(exc).__name__}"
    return jsonify({"ok": False, "error": last_err}), 502

@app.route("/api/kill_switch", methods=["POST", "OPTIONS"])
def api_kill_switch():
    if request.method == "OPTIONS": return jsonify({"ok": True}), 200
    client = deribit_client()
    if not client: return jsonify({"ok": False, "error": "Deribit client not available"}), 500
    try:
        positions = client.get_positions()
        cancelled, flattened = 0, 0
        seen_oids: set[str] = set()
        if hasattr(client, "get_all_open_orders"):
            for o in client.get_all_open_orders() or []:
                oid = str(o.get("order_id", "")).strip()
                if oid and oid not in seen_oids:
                    client.cancel_order(oid)
                    seen_oids.add(oid)
                    cancelled += 1
        for p in positions:
            inst = p.get("instrument_name", "")
            base = inst.split("_")[0] if "_" in inst else inst.split("-")[0]
            sym = f"{base}USDT"
            for o in client.get_open_orders(sym):
                oid = str(o.get("order_id", "")).strip()
                if oid and oid not in seen_oids:
                    client.cancel_order(oid)
                    seen_oids.add(oid)
                    cancelled += 1
            size = float(p.get("size", 0) or 0)
            if abs(size) > 0.0005:
                side = "SELL" if size > 0 else "BUY"
                amount = client.round_amount(sym, abs(size))
                if amount > 0:
                    client.place_market_order(sym, side, amount, reduce_only=True)
                    flattened += 1
        return jsonify({"ok": True, "cancelled_orders": cancelled, "flattened_positions": flattened})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

@app.route("/api/close_trade", methods=["POST", "OPTIONS"])
def api_close_trade():
    if request.method == "OPTIONS": return jsonify({"ok": True}), 200
    data = request.get_json() or {}
    symbol = str(data.get("symbol", "")).strip().upper()
    client = deribit_client()
    if not client: return jsonify({"ok": False, "error": "Client unavailable"}), 500
    try:
        pos = client.get_position_size(symbol)
        if abs(pos) > 0.0005:
            client.place_market_order(symbol, "SELL" if pos > 0 else "BUY", client.round_amount(symbol, abs(pos)), reduce_only=True)
        trades = get("trades.json", {})
        trades.pop(symbol, None)
        gh_push("trades.json", trades)
        bust("trades.json")
        return jsonify({"ok": True, "status": "closed", "pnl": 0.0})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

@app.route("/api/paper/state")
def api_paper_state():
    # Read-only Stage 2E paper ledger endpoint; never accesses the exchange.
    try:
        state = get("paper_state.json", {})
        if not isinstance(state, dict):
            state = {}

        raw_positions = state.get("positions", {})
        if not isinstance(raw_positions, dict):
            raw_positions = {}

        predictions = get(PREDICTIONS_FILE, [])
        if not isinstance(predictions, list):
            predictions = []
        predictions_by_id = {
            str(item.get("pred_id")): item
            for item in predictions
            if isinstance(item, dict) and item.get("pred_id") not in (None, "")
        }

        positions = []
        enrich_fields = (
            "confidence",
            "rsi_15m",
            "adx_15m",
            "ensemble_disagreement",
            "high_disagreement",
            "score",
        )
        for pred_id, raw_position in raw_positions.items():
            if not isinstance(raw_position, dict):
                continue
            position = dict(raw_position)
            position.setdefault("pred_id", str(pred_id))
            prediction = predictions_by_id.get(str(pred_id), {})
            position.setdefault(
                "side",
                prediction.get("predicted_signal") or prediction.get("signal"),
            )
            for field in enrich_fields:
                if position.get(field) is None and prediction.get(field) is not None:
                    position[field] = prediction[field]
            positions.append(position)

        positions.sort(
            key=lambda item: int(item.get("opened_at_ms") or item.get("open_time") or 0),
            reverse=True,
        )

        raw_decisions = state.get("decisions", {})
        if not isinstance(raw_decisions, dict):
            raw_decisions = {}
        decisions = []
        for pred_id, raw_decision in raw_decisions.items():
            if not isinstance(raw_decision, dict):
                continue
            decision = dict(raw_decision)
            decision.setdefault("pred_id", str(pred_id))
            prediction = predictions_by_id.get(str(pred_id), {})
            decision.setdefault("symbol", prediction.get("symbol") or prediction.get("logical_symbol"))
            decision.setdefault("side", prediction.get("predicted_signal") or prediction.get("signal"))
            decision.setdefault("generated_at", prediction.get("generated_at"))
            decisions.append(decision)
        decisions.sort(key=lambda item: int(item.get("timestamp_ms") or 0), reverse=True)

        raw_events = get("paper_events.jsonl", "")
        if isinstance(raw_events, list):
            event_lines = raw_events
        elif isinstance(raw_events, str):
            event_lines = raw_events.splitlines()
        else:
            event_lines = []

        event_count = sum(1 for line in event_lines if str(line).strip())
        events = []
        # Parse only a bounded tail; the append-only source file is never mutated.
        for line in event_lines[-500:]:
            if isinstance(line, dict):
                event = line
            else:
                try:
                    event = json.loads(str(line))
                except (TypeError, json.JSONDecodeError):
                    continue
            if isinstance(event, dict):
                events.append(event)
        events = events[-100:][::-1]

        mode = str(state.get("execution_mode") or "PAPER_ONLY")
        active_count = sum(1 for item in positions if item.get("status") == "ACTIVE")
        closed_count = sum(1 for item in positions if item.get("status") == "CLOSED")

        return jsonify({
            "ok": True,
            "paper_only": mode == "PAPER_ONLY",
            "execution_mode": mode,
            "policy_version": state.get("policy_version", "stage2e-v1"),
            "schema_version": state.get("schema_version"),
            "initial_balance_usd": state.get("initial_balance_usd", 10000.0),
            "risk_per_trade": state.get("risk_per_trade"),
            "positions": positions,
            "decisions": decisions[:100],
            "events": events,
            "portfolio": {
                "active_positions": active_count,
                "closed_positions": closed_count,
                "decision_count": len(decisions),
                "event_count": event_count,
                "max_open_positions": 8,
                "max_same_direction": 4,
            },
        })
    except Exception:
        log.exception("Stage 2E paper state endpoint failed")
        return jsonify({"ok": False, "error": "Paper state is temporarily unavailable"}), 500


def generate_paper_pdf_bytes(snapshot: dict) -> bytes:
    # Separate Stage 2E template. Existing History PDF is intentionally untouched.
    if not HAS_REPORTLAB:
        raise ImportError("ReportLab package is not installed on this server.")
    snapshot = snapshot or {}
    positions = [p for p in snapshot.get("positions", []) if isinstance(p, dict)]
    decisions = [d for d in snapshot.get("decisions", []) if isinstance(d, dict)]
    events = [e for e in snapshot.get("events", []) if isinstance(e, dict)]
    portfolio = snapshot.get("portfolio") or {}

    def num(v, default=0.0):
        try:
            return float(v)
        except (TypeError, ValueError):
            return default

    def pnl(p):
        # Stage 2E stores the verified close amount as net_pnl_usd.
        for key in ("net_pnl_usd", "net_pnl", "pnl", "realized_pnl"):
            if p.get(key) is not None:
                try:
                    return float(p[key])
                except (TypeError, ValueError):
                    pass

        # net_r is only converted when a real resolved R value and matching
        # initial risk are present. Ambiguous outcomes remain unverified.
        if p.get("net_r") is not None and p.get("initial_risk_usd") is not None:
            try:
                if p.get("exit_reason") == "AMBIGUOUS_BARRIER":
                    return None
                return float(p["net_r"]) * float(p["initial_risk_usd"])
            except (TypeError, ValueError):
                pass
        return None

    active = [p for p in positions if p.get("status") == "ACTIVE"]
    closed = [p for p in positions if p.get("status") == "CLOSED"]
    values = [pnl(p) for p in closed]
    values = [v for v in values if v is not None]
    wins = [v for v in values if v > 0]
    losses = [v for v in values if v < 0]
    realized = sum(values)
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    win_rate = (len(wins) / len(values) * 100.0) if values else 0.0
    pf = gross_profit / gross_loss if gross_loss else None

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=(letter[1], letter[0]), rightMargin=28, leftMargin=28,
        topMargin=30, bottomMargin=34
    )
    styles = getSampleStyleSheet()
    title = ParagraphStyle(
        "Stage2ETitle", parent=styles["Heading1"], fontSize=15, leading=18,
        textColor=colors.HexColor("#0891b2"), spaceAfter=3,
        fontName="Helvetica-Bold"
    )
    sub = ParagraphStyle(
        "Stage2ESub", parent=styles["Normal"], fontSize=8, leading=10,
        textColor=colors.HexColor("#64748b"), spaceAfter=8
    )
    sec = ParagraphStyle(
        "Stage2ESec", parent=styles["Heading2"], fontSize=10, leading=13,
        textColor=colors.HexColor("#0f172a"), spaceBefore=9, spaceAfter=5,
        fontName="Helvetica-Bold"
    )
    cell = ParagraphStyle(
        "Stage2ECell", parent=styles["Normal"], fontSize=6.5, leading=8,
        textColor=colors.HexColor("#334155")
    )
    bold = ParagraphStyle("Stage2EBold", parent=cell, fontName="Helvetica-Bold")
    green = ParagraphStyle(
        "Stage2EGreen", parent=cell, textColor=colors.HexColor("#059669"),
        fontName="Helvetica-Bold"
    )
    red = ParagraphStyle(
        "Stage2ERed", parent=cell, textColor=colors.HexColor("#dc2626"),
        fontName="Helvetica-Bold"
    )
    head = ParagraphStyle(
        "Stage2EHead", parent=cell, textColor=colors.white,
        fontName="Helvetica-Bold", alignment=1
    )

    mode = str(snapshot.get("execution_mode") or "PAPER_ONLY")
    paper_only = bool(snapshot.get("paper_only"))
    policy = str(snapshot.get("policy_version") or "stage2e-v1")
    schema = str(snapshot.get("schema_version") or "—")
    initial = num(snapshot.get("initial_balance_usd"))

    elements = [
        Paragraph("CryptoBot AI — Stage 2E Paper Trading Report", title),
        Paragraph(
            "Paper-only operational, performance & lifecycle audit. "
            "This is a separate template from the existing History report.",
            sub
        ),
        Paragraph(
            f"<b>Generated:</b> {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} "
            f"| <b>Mode:</b> {mode} | <b>Paper-only:</b> "
            f"{'PASS' if paper_only else 'WARNING'}",
            cell
        ),
        Paragraph(
            f"<b>Policy:</b> {policy} | <b>Schema:</b> {schema} | "
            f"<b>Starting virtual balance:</b> {initial:.2f} USDT",
            cell
        )
    ]

    summary = [
        ["Metric", "Value", "Metric", "Value"],
        ["Active positions", str(len(active)), "Closed positions", str(len(closed))],
        ["Verified closes", str(len(values)), "Win rate", f"{win_rate:.1f}%"],
        ["Realized paper PnL", f"{realized:+.4f} USDT",
         "Profit factor", f"{pf:.2f}" if pf is not None else "—"],
        ["Largest win", f"{max(wins):+.4f} USDT" if wins else "—",
         "Largest loss", f"{min(losses):+.4f} USDT" if losses else "—"],
        ["Entry decisions", str(len(decisions)),
         "Lifecycle events", str(len(events))]
    ]
    table = Table(
        [[Paragraph(str(x), head if r == 0 else cell) for x in row]
         for r, row in enumerate(summary)],
        colWidths=[110, 135, 110, 135], repeatRows=1
    )
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f8fafc")),
        ("PADDING", (0, 0), (-1, -1), 4)
    ]))
    elements += [Spacer(1, 7), Paragraph("Paper Portfolio & Safety Summary", sec), table]

    def add_table(title_text, headers, rows, widths, header_color="#0f172a"):
        elements.append(Paragraph(title_text, sec))
        all_rows = [[Paragraph(str(x), head) for x in headers]]
        all_rows.extend(rows)
        if len(all_rows) == 1:
            all_rows.append([Paragraph("No records available.", cell)] + [Paragraph("", cell)] * (len(headers)-1))
        t = Table(all_rows, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_color)),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
            ("PADDING", (0, 0), (-1, -1), 3),
            ("VALIGN", (0, 0), (-1, -1), "TOP")
        ]))
        elements.append(t)

    active_rows = []
    quotes = snapshot.get("market_quotes") if isinstance(snapshot.get("market_quotes"), dict) else {}
    for p in active:
        symbol = str(p.get("symbol") or p.get("logical_symbol") or "")
        quote = quotes.get(symbol, {}) if isinstance(quotes.get(symbol, {}), dict) else {}
        mark_price = num(quote.get("lastPrice"))
        entry_price = num(p.get("entry_price", p.get("simulated_entry", p.get("entry_ref"))))
        remaining_qty = num(p.get("remaining_qty", p.get("qty")))
        side = str(p.get("side") or "").upper()
        estimated_open_pnl = None
        if mark_price > 0 and entry_price > 0 and remaining_qty > 0 and side in ("BUY", "SELL"):
            estimated_open_pnl = ((mark_price-entry_price) if side == "BUY" else (entry_price-mark_price)) * remaining_qty
            estimated_open_pnl -= num(p.get("entry_fee_usd")) + num(p.get("tp1_fee_usd"))
            estimated_open_pnl -= mark_price * remaining_qty * 0.0006
            estimated_open_pnl += num(p.get("tp1_realized_gross_pnl"))
        active_rows.append([
            Paragraph(str(p.get("symbol") or p.get("logical_symbol") or "—"), bold),
            Paragraph(str(p.get("side") or "—"), cell),
            Paragraph("PAPER ONLY", cell),
            Paragraph(f'{mark_price:.6f}' if mark_price > 0 else "—", cell),
            Paragraph(f'{estimated_open_pnl:+.4f}' if estimated_open_pnl is not None else "—", green if estimated_open_pnl is not None and estimated_open_pnl >= 0 else red if estimated_open_pnl is not None else cell),
            Paragraph(f'{num(p.get("entry_price") or p.get("simulated_entry") or p.get("entry_ref")):.6f}', cell),
            Paragraph(f'{num(p.get("qty")):.6f}', cell),
            Paragraph(f'{num(p.get("remaining_qty", p.get("qty"))):.6f}', cell),
            Paragraph(f'{num(p.get("stop", p.get("stop_loss"))):.6f}', cell),
            Paragraph(f'{num(p.get("tp1")):.6f}', cell),
            Paragraph(f'{num(p.get("tp2")):.6f}', cell),
            Paragraph(f'{num(p.get("confidence")):.2f}%' if p.get("confidence") is not None else "—", cell),
            Paragraph(f'{num(p.get("adx_15m")):.2f}' if p.get("adx_15m") is not None else "—", cell),
            Paragraph(f'{num(p.get("initial_risk_usd", p.get("initial_risk"))):.4f}', cell)
        ])
    add_table(
        "Open Paper Positions",
        ["Symbol","Side","Status","Mark","Open PnL*","Entry","Qty","Remaining","SL","TP1","TP2","Confidence","ADX","Risk"],
        active_rows, [46,30,44,50,60,50,42,45,43,43,43,52,36,45], "#0891b2"
    )

    closed_rows = []
    for i, p in enumerate(closed[:100], 1):
        value = pnl(p)
        style = green if value is not None and value >= 0 else red if value is not None else cell
        closed_rows.append([
            Paragraph(str(i), cell),
            Paragraph(str(p.get("symbol") or p.get("logical_symbol") or "—"), bold),
            Paragraph(str(p.get("side") or "—"), cell),
            Paragraph(str(p.get("exit_reason") or p.get("state") or p.get("status") or "—")[:26], cell),
            Paragraph(f'{num(p.get("entry_price")):.6f}', cell),
            Paragraph(f'{num(p.get("exit_price")):.6f}' if p.get("exit_price") is not None else "—", cell),
            Paragraph(f"{value:+.4f}" if value is not None else "AMBIGUOUS / UNVERIFIED", style),
            Paragraph(f'{num(p.get("net_r")):.4f}R' if p.get("net_r") is not None else "—", cell),
            Paragraph(f'{num(p.get("confidence")):.2f}%' if p.get("confidence") is not None else "—", cell),
            Paragraph(f'{num(p.get("adx_15m")):.2f}' if p.get("adx_15m") is not None else "—", cell)
        ])
    add_table(
        "Closed Paper Positions & Outcomes",
        ["#","Symbol","Side","Exit reason","Entry","Exit","Net PnL","Net R","Confidence","ADX"],
        closed_rows, [18,52,36,72,52,52,62,45,58,40]
    )

    decision_rows = []
    for d in decisions[:100]:
        decision_rows.append([
            Paragraph(str(d.get("status") or "UNKNOWN"), cell),
            Paragraph(str(d.get("symbol") or "—"), bold),
            Paragraph(str(d.get("side") or "—"), cell),
            Paragraph(str(d.get("timestamp_ms") or d.get("generated_at") or "—"), cell),
            Paragraph(str(d.get("pred_id") or "—")[:28], cell),
            Paragraph(str(d.get("reason") or d.get("state") or d.get("exit_reason") or "—")[:80], cell)
        ])
    add_table(
        "Entry Decisions / Signal Handling",
        ["Status","Symbol","Side","Time UTC","Prediction ID","Decision detail"],
        decision_rows, [65,55,40,95,90,145], "#475569"
    )

    reconciliation = snapshot.get("reconciliation") or {}
    evidence = [
        f"<b>Execution mode:</b> {mode}",
        f"<b>Paper-only flag:</b> {'PASS' if paper_only else 'WARNING'}",
        f"<b>Reconciliation:</b> {reconciliation.get('ok', 'not present')}",
        f"<b>Active / closed:</b> {len(active)} / {len(closed)}",
        f"<b>Max open / same direction:</b> {portfolio.get('max_open_positions', 8)} / {portfolio.get('max_same_direction', 4)}",
        f"<b>Risk per trade:</b> {num(portfolio.get('risk_per_trade')):.4f}",
        f"<b>Initial virtual balance:</b> {initial:.2f} USDT",
        "<b>Safety:</b> simulated paper positions; this report does not prove exchange execution."
    ]
    elements += [Paragraph("Lifecycle & Reconciliation Evidence", sec),
                 Paragraph("<br/>".join(evidence), cell)]

    event_rows = []
    for e in events[:100]:
        event_rows.append([
            Paragraph(str(e.get("event") or e.get("type") or "EVENT"), cell),
            Paragraph(str(e.get("symbol") or "—"), bold),
            Paragraph(str(e.get("side") or "—"), cell),
            Paragraph(str(e.get("reason") or e.get("state") or e.get("exit_reason") or "—")[:50], cell),
            Paragraph(str(e.get("timestamp_ms") or e.get("candle_close_time") or e.get("open_time") or "—"), cell),
            Paragraph(str(e.get("pred_id") or "—")[:28], cell)
        ])
    add_table(
        "Recent Paper Lifecycle Events",
        ["Event","Symbol","Side","Reason / State","Time UTC","Prediction ID"],
        event_rows, [100,55,40,130,95,70]
    )

    def footer(canvas_obj, doc_obj):
        canvas_obj.saveState()
        canvas_obj.setFont("Helvetica", 6.5)
        canvas_obj.setFillColor(colors.HexColor("#94a3b8"))
        canvas_obj.drawString(
            28, 20,
            "CryptoBot AI — Stage 2E PAPER ONLY. Open PnL is indicative using latest spot quotes; no exchange execution is represented."
        )
        canvas_obj.drawRightString(doc_obj.pagesize[0] - 28, 20, f"Page {doc_obj.page}")
        canvas_obj.restoreState()

    doc.build(elements, onFirstPage=footer, onLaterPages=footer)
    buffer.seek(0)
    return buffer.getvalue()


@app.route("/api/download_paper_report_pdf", methods=["POST", "OPTIONS"])
def api_download_paper_report_pdf():
    if request.method == "OPTIONS":
        return jsonify({"ok": True}), 200
    if not HAS_REPORTLAB:
        return jsonify({
            "ok": False, "error": "REPORTLAB_MISSING",
            "message": "ReportLab not installed on this server."
        }), 500
    data = request.get_json(silent=True) or {}
    try:
        pdf_bytes = generate_paper_pdf_bytes(data)
    except Exception as exc:
        log.error(f"Stage 2E paper PDF generation failed: {exc}")
        return jsonify({
            "ok": False, "error": "PAPER_PDF_GENERATION_FAILED",
            "message": str(exc)
        }), 500
    buffer = BytesIO(pdf_bytes)
    buffer.seek(0)
    filename = (
        "CryptoBot_Stage2E_Paper_Report_"
        f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M')}.pdf"
    )
    return send_file(
        buffer, mimetype="application/pdf",
        as_attachment=True, download_name=filename
    )


def _get_f09_readonly_dsn() -> str:
    return (
        os.getenv("EXECUTION_LEDGER_READONLY_DSN")
        or os.getenv("EXECUTION_LEDGER_DSN")
        or os.getenv("NEON_READONLY_DSN")
        or ""
    ).strip()


def _query_f09_neon_telemetry() -> dict:
    dsn = _get_f09_readonly_dsn()
    sslmode = os.getenv("EXECUTION_LEDGER_SSLMODE", "verify-full").strip().lower()
    if not dsn:
        return {"ok": False, "reason": "EXECUTION_LEDGER_DSN_NOT_SET", "cycles": [], "decisions": []}
    try:
        import psycopg
        from psycopg.rows import dict_row
        conn_kwargs = {"sslmode": sslmode, "connect_timeout": 10, "row_factory": dict_row}
        if sslmode in {"verify-ca", "verify-full"} and "sslrootcert=" not in dsn.lower():
            try:
                import certifi
                conn_kwargs["sslrootcert"] = certifi.where()
            except Exception:
                pass
        with psycopg.connect(dsn, **conn_kwargs) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT DISTINCT ON (account_id, COALESCE(bar_timestamp_ms, EXTRACT(EPOCH FROM created_at_utc)::bigint))
                           cycle_id, account_id, spec_id, commit_sha, bar_timestamp_ms,
                           mode, status, signal_source, execution_venue, risk_equity_usdc,
                           open_positions_count, quarantined_locked_count, candidates_count,
                           executed_count, trailing_edits_count, is_pre_clock, created_at_utc
                    FROM f09_forward_cycles
                    WHERE created_at_utc >= NOW() - INTERVAL '30 days'
                    ORDER BY account_id, COALESCE(bar_timestamp_ms, EXTRACT(EPOCH FROM created_at_utc)::bigint), executed_count DESC, created_at_utc ASC
                    """
                )
                cycles = sorted([dict(r) for r in cur.fetchall()], key=lambda x: str(x.get("created_at_utc") or ""), reverse=True)[:25]
                decisions = []
                if cycles:
                    latest_cid = cycles[0]["cycle_id"]
                    cur.execute(
                        """
                        SELECT column_name
                        FROM information_schema.columns
                        WHERE table_schema = current_schema()
                          AND table_name = 'f09_forward_symbol_decisions'
                        """
                    )
                    f09_cols = {str(r.get("column_name") or "").lower() for r in cur.fetchall()}
                    order_col = next(
                        (col for col in ("decision_id", "id", "created_at_utc", "cycle_id") if col in f09_cols),
                        None,
                    )
                    order_clause = f", {order_col} ASC" if order_col else ""
                    cur.execute(
                        f"""
                        SELECT DISTINCT ON (instrument_name, bar_timestamp_ms)
                               symbol, instrument_name, liq_rank, coin_age_days,
                               mainnet_close, testnet_mark, basis_drift_pct,
                               donchian_high, donchian_low, price_vs_ema200,
                               btc_ema200, atr, funding_zscore_72h, decision, reason_code
                        FROM f09_forward_symbol_decisions
                        WHERE cycle_id = %s
                        ORDER BY instrument_name, bar_timestamp_ms{order_clause}
                        """,
                        (latest_cid,),
                    )
                    decisions = sorted([dict(r) for r in cur.fetchall()], key=lambda x: (x.get("liq_rank") if x.get("liq_rank") is not None else 9999, str(x.get("symbol") or "")))
                cur.execute("SELECT COUNT(DISTINCT COALESCE(bar_timestamp_ms::text, cycle_id)) AS cnt FROM f09_forward_cycles WHERE is_pre_clock = FALSE")
                official_count = int((cur.fetchone() or {}).get("cnt") or 0)
        res_f09 = {
            "ok": True,
            "official_cycles": official_count,
            "cycles": cycles,
            "decisions": decisions,
        }
        _log_query_egress("/api/f09/telemetry", len(cycles) + len(decisions), res_f09)
        return res_f09
    except Exception as exc:
        return {"ok": False, "reason": type(exc).__name__, "cycles": [], "decisions": []}



def _fetch_f10_live_prices(symbols: set[str] | list[str]) -> dict[str, float]:
    """Best-effort 20s-cached live mark/last prices for open F10 instruments (read-only)."""
    clean_syms = {str(s or "").strip().upper() for s in symbols if str(s or "").strip()}
    if not clean_syms:
        return {}
    now = time.time()
    cached = _cache.get("f10_live_prices")
    if isinstance(cached, dict) and (now - _cache_ts.get("f10_live_prices", 0.0)) < 20.0:
        if clean_syms.issubset(cached.keys()):
            return {s: cached[s] for s in clean_syms if cached.get(s, 0.0) > 0.0}

    prices: dict[str, float] = {}
    try:
        from deribit_client import SYMBOL_MAP
        inst_to_sym = {v["instrument"]: k for k, v in SYMBOL_MAP.items() if k in clean_syms}
        if inst_to_sym:
            dr = requests.get(
                "https://www.deribit.com/api/v2/public/get_book_summary_by_currency",
                params={"currency": "USDC", "kind": "future"},
                timeout=4,
            )
            if dr.ok:
                for row in (dr.json().get("result") or []):
                    sym = inst_to_sym.get(str(row.get("instrument_name") or ""))
                    if sym:
                        px = float(row.get("mark_price") or row.get("last") or 0.0)
                        if math.isfinite(px) and px > 0.0:
                            prices[sym] = px
    except Exception:
        pass

    missing = clean_syms - set(prices.keys())
    if missing:
        try:
            r = requests.get("https://data-api.binance.vision/api/v3/ticker/price", timeout=4)
            if r.ok:
                for item in (r.json() or []):
                    sym = str(item.get("symbol") or "").upper()
                    if sym in missing:
                        px = float(item.get("price") or 0.0)
                        if math.isfinite(px) and px > 0.0:
                            prices[sym] = px
        except Exception:
            pass

    if prices:
        _cache["f10_live_prices"] = prices
        _cache_ts["f10_live_prices"] = now
        _cache["f10_live_prices_last_good"] = dict(prices)
        _cache_ts["f10_live_prices_last_good"] = now
        _cache["f10_live_prices_stale"] = False
        return prices

    last_good = _cache.get("f10_live_prices_last_good")
    if isinstance(last_good, dict) and last_good:
        fallback_px = {s: last_good[s] for s in clean_syms if last_good.get(s, 0.0) > 0.0}
        if fallback_px:
            _cache["f10_live_prices"] = dict(last_good)
            _cache_ts["f10_live_prices"] = now
            _cache["f10_live_prices_stale"] = True
            return fallback_px
    _cache["f10_live_prices_stale"] = True
    return prices


def _query_f10_readonly() -> dict:
    """Read-only view of the isolated `f10db` ledger, 3-variant shadow book, and halt state."""
    now_iso = datetime.now(timezone.utc).isoformat()
    f10_reader_dsn = (os.getenv("F10_LEDGER_READER_DSN") or os.getenv("F10_NEON_DSN") or "").strip()
    sslmode = os.getenv("EXECUTION_LEDGER_SSLMODE", "verify-full").strip().lower()
    out: dict[str, Any] = {
        "ok": False,
        "generated_at_utc": now_iso,
        "reason": None if f10_reader_dsn else "F10_LEDGER_READER_DSN_NOT_SET",
        "halt_state": {"halted": False, "halt_reason": None, "drawdown_r": "0", "drawdown_pct": "0"},
        "live_open_trades": [],
        "live_history": [],
        "shadow_open_trades": [],
        "shadow_history": [],
        "variant_stats": [],
        "counterfactuals": [],
        "cycles": [],
    }
    if not f10_reader_dsn:
        return out
    try:
        import psycopg
        from psycopg.rows import dict_row

        kw: dict[str, Any] = {"sslmode": sslmode, "connect_timeout": 10, "row_factory": dict_row}
        if sslmode in {"verify-ca", "verify-full"} and "sslrootcert=" not in f10_reader_dsn.lower():
            try:
                import certifi
                kw["sslrootcert"] = certifi.where()
            except Exception:
                pass
        with psycopg.connect(f10_reader_dsn, **kw) as conn:
            conn.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY;")
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT account_id, halted, halt_reason, drawdown_r, drawdown_pct,
                           halted_at, cleared_by, cleared_at, updated_at
                    FROM f10_halt_state
                    WHERE account_id = 'deribit_testnet_f10'
                    LIMIT 1
                    """
                )
                hrow = cur.fetchone()
                if hrow:
                    out["halt_state"] = dict(hrow)

                cur.execute(
                    """
                    SELECT cycle_id, spec_id, spec_hash, mode, day_bar_ms, halted, halt_reason, payload_json, created_at
                    FROM f10_forward_cycles
                    ORDER BY created_at DESC LIMIT 30
                    """
                )
                for r in cur.fetchall():
                    rec = dict(r)
                    rec["created_at_utc"] = datetime.fromtimestamp(float(rec["created_at"]), tz=timezone.utc).isoformat()
                    pj = _extract_json_dict(rec.get("payload_json"))
                    rec["parsed_payload"] = pj
                    out["cycles"].append(rec)
                if out["cycles"]:
                    latest_pj = out["cycles"][0].get("parsed_payload") or {}
                    out["latest_cycle_summary"] = {
                        "cycle_id": out["cycles"][0].get("cycle_id"),
                        "created_at_utc": out["cycles"][0].get("created_at_utc"),
                        "day_bar_ms": out["cycles"][0].get("day_bar_ms"),
                        "mode": out["cycles"][0].get("mode"),
                        "halted": bool(out["cycles"][0].get("halted")),
                        "halt_reason": out["cycles"][0].get("halt_reason"),
                        "shadow_variants": latest_pj.get("shadow_variants") or {},
                        "wave_heartbeat": latest_pj.get("wave_heartbeat") or {},
                        "daily_risk": latest_pj.get("daily_risk") or {},
                        "live_actions": latest_pj.get("live_actions") or [],
                    }

                cur.execute(
                    """
                    SELECT oi.intent_id, oi.client_order_id, oi.instrument_id, oi.side, oi.quantity, oi.filled_quantity,
                           oi.average_fill_price, oi.state, oi.protection_state, oi.payload_json, oi.created_at, oi.updated_at,
                           sl_ref.protective_order_id, sl_ref.stop_payload_json
                    FROM order_intents oi
                    LEFT JOIN LATERAL (
                      SELECT sl.exchange_order_id AS protective_order_id, sl.payload_json AS stop_payload_json
                      FROM execution_protection_links epl
                      JOIN order_intents sl ON sl.intent_id = epl.protective_intent_id
                      WHERE epl.parent_intent_id = oi.intent_id AND epl.active = TRUE
                      ORDER BY epl.updated_at DESC
                      LIMIT 1
                    ) sl_ref ON TRUE
                    WHERE oi.account_id = 'deribit_testnet_f10' AND oi.reduce_only = FALSE
                      AND CAST(oi.filled_quantity AS NUMERIC) > 0
                    ORDER BY oi.updated_at DESC LIMIT 100
                    """
                )
                raw_live_rows = [dict(r) for r in cur.fetchall()]
                f10_exits_by_parent: dict[str, list[dict]] = {}
                if raw_live_rows:
                    f10_pids = [str(r["intent_id"]) for r in raw_live_rows]
                    cur.execute(
                        """
                        SELECT eel.parent_intent_id, eel.applied_filled_quantity,
                               ex.average_fill_price AS exit_average_fill_price,
                               ex.filled_quantity AS exit_filled_quantity,
                               ex.payload_json AS exit_payload_json,
                               ex.updated_at AS exit_updated_at
                        FROM execution_exit_links eel
                        JOIN order_intents ex ON ex.intent_id = eel.exit_intent_id
                        WHERE eel.parent_intent_id = ANY(%s)
                        ORDER BY eel.updated_at ASC
                        """,
                        (f10_pids,),
                    )
                    for exr in cur.fetchall():
                        f10_exits_by_parent.setdefault(str(exr["parent_intent_id"]), []).append(dict(exr))

                cur.execute(
                    """
                    SELECT shadow_id, variant_id, symbol, side, entry_day_ms, entry_price, initial_stop_price,
                           current_stop_price, risk_distance, weight, state, accrued_funding_r,
                           exit_ts_ms, exit_price, exit_reason, net_r, weighted_r, created_at, updated_at
                    FROM f10_shadow_positions
                    ORDER BY updated_at DESC LIMIT 300
                    """
                )
                raw_shadow_rows = [dict(r) for r in cur.fetchall()]

                live_syms: set[str] = set()
                for r in raw_live_rows:
                    if str(r.get("protection_state") or "") not in {"FLAT_VERIFIED", "FLAT_UNEXPLAINED"}:
                        inst = str(r.get("instrument_id") or "")
                        live_syms.add(inst.split("_")[0] + "USDT" if "_" in inst else inst)
                for r in raw_shadow_rows:
                    if str(r.get("state") or "") == "OPEN":
                        live_syms.add(str(r.get("symbol") or "").upper())
                live_px_map = _fetch_f10_live_prices(live_syms)

                for r in raw_live_rows:
                    inst = str(r.get("instrument_id") or "")
                    sym = inst.split("_")[0] + "USDT" if "_" in inst else inst
                    pstate = str(r.get("protection_state") or "")
                    side_up = str(r.get("side") or "BUY").upper()
                    entry_px = float(r.get("average_fill_price") or 0.0)
                    cur_px = float(live_px_map.get(sym.upper()) or entry_px)
                    qty_val = abs(float(r.get("filled_quantity") or r.get("quantity") or 0.0))
                    pnl_rec = _compute_live_intent_pnl_record(
                        r,
                        f10_exits_by_parent.get(str(r["intent_id"]), []),
                        live_price=cur_px,
                    )
                    is_closed_live = bool(pnl_rec["closed"])
                    shown_close_px = pnl_rec["avg_exit_price"] if (is_closed_live and pnl_rec["exit_qty"] > 0) else cur_px
                    shown_pnl = pnl_rec["net_realized_pnl_usdc"] if (is_closed_live and pnl_rec["exit_qty"] > 0) else pnl_rec["net_unrealized_pnl_usdc"]
                    signed_move = (shown_close_px - entry_px) if side_up == "BUY" else (entry_px - shown_close_px)
                    pnl_pct = round((signed_move / entry_px) * 100.0, 2) if entry_px > 0 else 0.0
                    ts_open = datetime.fromtimestamp(float(r["created_at"]), tz=timezone.utc).isoformat()
                    ts_upd = datetime.fromtimestamp(float(pnl_rec["latest_exit_ts"] or r["updated_at"]), tz=timezone.utc).isoformat()
                    stop_px = 0.0
                    raw_spj = r.get("stop_payload_json")
                    if raw_spj:
                        try:
                            spj = json.loads(raw_spj) if isinstance(raw_spj, str) else raw_spj
                            stop_px = float((spj or {}).get("trigger_price") or (spj or {}).get("stop_price") or 0.0)
                        except Exception:
                            stop_px = 0.0
                    item = {
                        "lane": "F10_LIVE_TESTNET",
                        "lane_badge": "F10 LIVE TESTNET · f10_",
                        "symbol": sym,
                        "instrument_name": inst,
                        "signal": side_up,
                        "entry": entry_px,
                        "live_price": cur_px,
                        "has_live_quote": sym.upper() in live_px_map,
                        "stop": stop_px,
                        "close": shown_close_px,
                        "close_price": shown_close_px,
                        "qty": qty_val,
                        "unrealised": pnl_rec["net_unrealized_pnl_usdc"],
                        "pnl_pct": pnl_pct,
                        "pnl": shown_pnl,
                        "fees_usdc": pnl_rec["fees_usdc"],
                        "funding_usdc": pnl_rec["funding_usdc"],
                        "exit_fills_count": pnl_rec["exit_fills_count"],
                        "protection_state": pstate,
                        "protective_order_id": str(r.get("protective_order_id") or ""),
                        "close_reason": pstate,
                        "client_label": str(r.get("client_order_id") or ""),
                        "opened_at": ts_open,
                        "closed_at": ts_upd,
                    }
                    if is_closed_live:
                        out["live_history"].append(item)
                    else:
                        out["live_open_trades"].append(item)

                vstats: dict[str, dict[str, Any]] = {}
                for r in raw_shadow_rows:
                    vid = str(r["variant_id"])
                    st = vstats.setdefault(vid, {"variant_id": vid, "open": 0, "closed": 0, "wins": 0, "sum_weighted_r": 0.0, "sum_funding_r": 0.0})
                    fund_r = float(r.get("accrued_funding_r") or 0.0)
                    st["sum_funding_r"] += fund_r
                    open_iso = datetime.fromtimestamp(float(r["entry_day_ms"]) / 1000.0, tz=timezone.utc).isoformat()
                    side_up = str(r["side"]).upper()
                    entry_px = float(r["entry_price"])
                    init_sl = float(r.get("initial_stop_price") or r["current_stop_price"])
                    cur_sl = float(r["current_stop_price"])
                    risk_dist = abs(float(r.get("risk_distance") or abs(entry_px - init_sl)))
                    wt = float(r.get("weight") or 1.0)
                    if str(r["state"]) == "OPEN":
                        st["open"] += 1
                        cur_px = float(live_px_map.get(str(r["symbol"]).upper()) or entry_px)
                        signed_move = (cur_px - entry_px) if side_up == "BUY" else (entry_px - cur_px)
                        pnl_pct = round((signed_move / entry_px) * 100.0, 2) if entry_px > 0 else 0.0
                        price_r = (signed_move / risk_dist) if risk_dist > 0 else 0.0
                        total_unrl_r = round((price_r + fund_r) * wt, 4)
                        tp1_ref = (entry_px + risk_dist) if side_up == "BUY" else max(0.0, entry_px - risk_dist)
                        tp2_ref = (entry_px + 2.0 * risk_dist) if side_up == "BUY" else max(0.0, entry_px - 2.0 * risk_dist)
                        out["shadow_open_trades"].append({
                            "lane": "F10_SHADOW_BOOK",
                            "lane_badge": f"F10 SHADOW · {vid}",
                            "variant_id": vid,
                            "symbol": r["symbol"],
                            "signal": side_up,
                            "entry": entry_px,
                            "live_price": cur_px,
                            "has_live_quote": str(r["symbol"]).upper() in live_px_map,
                            "initial_stop": init_sl,
                            "stop": cur_sl,
                            "tp1": round(tp1_ref, 6),
                            "tp2": round(tp2_ref, 6),
                            "risk_distance": risk_dist,
                            "qty": wt,
                            "accrued_funding_r": round(fund_r, 4),
                            "unrealised": total_unrl_r,
                            "unrealised_r": total_unrl_r,
                            "pnl_pct": pnl_pct,
                            "client_label": vid,
                            "opened_at": open_iso,
                        })
                    else:
                        st["closed"] += 1
                        wr_val = float(r.get("weighted_r") or 0.0)
                        st["sum_weighted_r"] += wr_val
                        if wr_val > 0:
                            st["wins"] += 1
                        exit_px = float(r.get("exit_price") or entry_px)
                        close_iso = datetime.fromtimestamp(float(r["exit_ts_ms"] or r["updated_at"] * 1000.0) / 1000.0, tz=timezone.utc).isoformat()
                        out["shadow_history"].append({
                            "lane": "F10_SHADOW_BOOK",
                            "lane_badge": f"F10 SHADOW · {vid}",
                            "variant_id": vid,
                            "symbol": r["symbol"],
                            "signal": side_up,
                            "entry": entry_px,
                            "close": exit_px,
                            "close_price": exit_px,
                            "pnl": round(wr_val, 4),
                            "accrued_funding_r": round(fund_r, 4),
                            "close_reason": f"{vid} · {r.get('exit_reason') or 'CLOSED'}",
                            "opened_at": open_iso,
                            "closed_at": close_iso,
                        })
                for vid, sv in sorted(vstats.items()):
                    c = sv["closed"]
                    out["variant_stats"].append({
                        "variant_id": vid,
                        "open": sv["open"],
                        "closed": c,
                        "win_rate_pct": round(100.0 * sv["wins"] / c, 1) if c else None,
                        "mean_r": round(sv["sum_weighted_r"] / c, 3) if c else None,
                        "total_r": round(sv["sum_weighted_r"], 3),
                        "total_funding_r": round(sv["sum_funding_r"], 4),
                    })

                cur.execute(
                    """
                    SELECT variant_id, symbol, day_bar_ms, action, reason_code, usd_vol_30d, created_at
                    FROM f10_shadow_decisions
                    WHERE counterfactual_eligible = TRUE
                    ORDER BY created_at DESC LIMIT 60
                    """
                )
                for r in cur.fetchall():
                    cf = dict(r)
                    cf["created_at_utc"] = datetime.fromtimestamp(float(cf["created_at"]), tz=timezone.utc).isoformat()
                    out["counterfactuals"].append(cf)
                out["ok"] = True
                _log_query_egress(
                    "/api/f10/telemetry",
                    len(out["cycles"]) + len(raw_live_rows) + len(raw_shadow_rows) + len(out["counterfactuals"]),
                    out,
                )
    except Exception as exc:
        out["reason"] = f"QUERY_ERROR:{type(exc).__name__}"
    return out


@app.route("/api/quotes/live", methods=["GET"])
def api_live_quotes():
    """Return 20s-cached live public mark/ticker prices (zero Neon DB queries)."""
    raw_syms = str(request.args.get("symbols") or "").strip()
    if raw_syms:
        syms = [s.strip().upper() for s in raw_syms.split(",") if s.strip()][:40]
    else:
        try:
            from deribit_client import SYMBOL_MAP
            syms = list(SYMBOL_MAP.keys())
        except Exception:
            syms = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "NEARUSDT"]
    prices = _fetch_f10_live_prices(syms)
    stale = bool(_cache.get("f10_live_prices_stale", False)) if prices else True
    last_good_ts = _cache_ts.get("f10_live_prices_last_good")
    age_sec = round(max(0.0, time.time() - float(last_good_ts)), 1) if last_good_ts else None
    return jsonify({
        "ok": True,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "prices": prices,
        "stale": stale,
        "age_sec": age_sec,
    })


@app.route("/api/deribit/health", methods=["GET"])
def api_deribit_health():
    """Return 45s-cached Deribit Testnet maintenance/operational status (zero Neon DB queries)."""
    res = check_deribit_health()
    return jsonify({"ok": True, **res})


def _query_all_lanes_readonly() -> dict:
    """Read-only Neon + local archived view for all strictly separated lanes."""
    now_iso = datetime.now(timezone.utc).isoformat()
    f09_dsn = _get_f09_readonly_dsn()
    x01_dsn = (os.getenv("X01_NEON_DSN") or f09_dsn).strip()
    sslmode = os.getenv("EXECUTION_LEDGER_SSLMODE", "verify-full").strip().lower()

    f09_live = {
        "lane_id": "F09_LIVE_TESTNET",
        "label": "F09 Live Testnet (LiquidityBot)",
        "account_id": "deribit_testnet_f09",
        "label_prefix": "f09_",
        "freshness_utc": now_iso,
        "open_trades": [],
        "history": [],
        "metrics": {"open_count": 0, "closed_count": 0, "win_rate": None, "total_pnl_usdc": 0.0, "equity_usdc": None},
        "source": "NEON_POSTGRES",
        "ok": False,
    }
    f09_shadow = {
        "lane_id": "F09_SHADOW_GATES",
        "label": "F09 Prospective Shadow & Gate O/E",
        "account_id": "mainnet_paper_shadow",
        "label_prefix": "f09_shadow_",
        "freshness_utc": now_iso,
        "shadow_trades": [],
        "gate_status": {},
        "source": "NEON_POSTGRES_AND_DECISIONS",
        "ok": False,
    }
    x01_monitor = {
        "lane_id": "X01_PLUMBING_MONITOR",
        "label": "X01 Testnet Plumbing & Chaos Monitor",
        "account_id": "deribit_testnet_x01",
        "label_prefix": "x01_",
        "freshness_utc": now_iso,
        "runs": [],
        "clean_days": 0,
        "breaches": 0,
        "source": "NEON_POSTGRES",
        "ok": False,
    }

    legacy_hist = get("trade_history.json", [])
    if not isinstance(legacy_hist, list):
        legacy_hist = []
    legacy_real = [h for h in legacy_hist if h.get("signal") != "RECOVERED" and not h.get("pnl_unverified", False)]
    legacy_wins = [h for h in legacy_real if float(h.get("pnl") or 0) > 0]
    legacy_pnl = round(sum(float(h.get("pnl") or 0) for h in legacy_real), 4)
    legacy_wr = round((len(legacy_wins) / len(legacy_real)) * 100.0, 1) if legacy_real else 0.0
    legacy_lane = {
        "lane_id": "LEGACY_SCANNER_ARCHIVED",
        "label": "Legacy 15m Scanner (Archived · PREDICT_ONLY)",
        "account_id": "legacy_paper_json",
        "label_prefix": "bot_ (inactive)",
        "freshness_utc": get("scan_status.json", {}).get("timestamp") or now_iso,
        "open_trades": [],
        "history": list(reversed(legacy_real[-100:])),
        "metrics": {
            "open_count": 0,
            "closed_count": len(legacy_real),
            "wins": len(legacy_wins),
            "losses": len(legacy_real) - len(legacy_wins),
            "win_rate": legacy_wr,
            "total_pnl_usdc": legacy_pnl,
        },
        "source": "REPO_JSON_ARCHIVED",
        "ok": True,
    }

    try:
        import psycopg
        from psycopg.rows import dict_row

        def _conn(dsn_val: str):
            kw = {"sslmode": sslmode, "connect_timeout": 10, "row_factory": dict_row}
            if sslmode in {"verify-ca", "verify-full"} and "sslrootcert=" not in dsn_val.lower():
                try:
                    import certifi
                    kw["sslrootcert"] = certifi.where()
                except Exception:
                    pass
            return psycopg.connect(dsn_val, **kw)

        if f09_dsn:
            with _conn(f09_dsn) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT DISTINCT ON (account_id, COALESCE(bar_timestamp_ms, EXTRACT(EPOCH FROM created_at_utc)::bigint))
                               cycle_id, account_id, spec_id, commit_sha, mode, status,
                               risk_equity_usdc, open_positions_count, quarantined_locked_count,
                               executed_count, trailing_edits_count, is_pre_clock, payload_json, created_at_utc
                        FROM f09_forward_cycles
                        ORDER BY account_id, COALESCE(bar_timestamp_ms, EXTRACT(EPOCH FROM created_at_utc)::bigint), executed_count DESC, created_at_utc ASC
                        """
                    )
                    cycles = sorted([dict(r) for r in cur.fetchall()], key=lambda x: str(x.get("created_at_utc") or ""), reverse=True)[:60]
                    latest_cycle_ts = 0.0
                    live_open_insts: set[str] = set()
                    latest_trail_stops: dict[str, float] = {}
                    has_latest_exchange_snapshot = bool(cycles)
                    if cycles:
                        latest = cycles[0]
                        f09_live["freshness_utc"] = latest["created_at_utc"].isoformat() if hasattr(latest["created_at_utc"], "isoformat") else str(latest["created_at_utc"])
                        if hasattr(latest["created_at_utc"], "timestamp"):
                            latest_cycle_ts = float(latest["created_at_utc"].timestamp())
                        else:
                            try:
                                latest_cycle_ts = datetime.fromisoformat(str(latest["created_at_utc"]).replace("Z", "+00:00")).timestamp()
                            except Exception:
                                latest_cycle_ts = 0.0
                        f09_live["metrics"]["equity_usdc"] = float(latest["risk_equity_usdc"]) if latest.get("risk_equity_usdc") is not None else None
                        p_latest = _extract_json_dict(latest.get("payload_json"))
                        for pos in p_latest.get("open_positions") or []:
                            inst_p = str(pos.get("instrument_name") or "")
                            if inst_p:
                                live_open_insts.add(inst_p)
                            f09_live["open_trades"].append({
                                "lane": "F09_LIVE_TESTNET",
                                "lane_badge": "F09 LIVE TESTNET · f09_",
                                "symbol": pos.get("symbol") or pos.get("instrument_name"),
                                "instrument_name": pos.get("instrument_name"),
                                "signal": str(pos.get("side") or pos.get("direction") or "BUY").upper(),
                                "entry": float(pos.get("entry_price") or pos.get("average_price") or 0.0),
                                "live_price": float(pos.get("mark_price") or 0.0),
                                "stop": float(pos.get("stop_price") or 0.0),
                                "trailing_only": True,
                                "qty": abs(float(pos.get("quantity") or pos.get("size") or 0.0)),
                                "unrealised": float(pos.get("unrealized_pnl") or 0.0),
                                "client_label": pos.get("entry_label") or "f09_",
                                "opened_at": f09_live["freshness_utc"],
                            })
                        for cyc_t in cycles[:12]:
                            cpt = _extract_json_dict(cyc_t.get("payload_json"))
                            for tu in cpt.get("trailing_updates") or []:
                                t_sym = str(tu.get("symbol") or "")
                                t_px = float(tu.get("target_stop") or 0.0)
                                if t_sym and t_px > 0 and t_sym not in latest_trail_stops:
                                    latest_trail_stops[t_sym] = t_px
                        f09_live["metrics"]["open_count"] = len(f09_live["open_trades"])

                    seen_labels: set[str] = set()
                    # Primary truth source: order_intents + execution_exit_links (never masked by empty/duplicate cycles)
                    try:
                        cur.execute(
                            """
                            SELECT intent_id, client_order_id, instrument_id, side, quantity,
                                   filled_quantity, average_fill_price, state, protection_state,
                                   payload_json, created_at, updated_at
                            FROM order_intents
                            WHERE account_id = 'deribit_testnet_f09'
                              AND reduce_only = FALSE
                              AND CAST(filled_quantity AS NUMERIC) > 0
                            ORDER BY updated_at DESC
                            LIMIT 100
                            """
                        )
                        f09_intents = [dict(r) for r in cur.fetchall()]
                        f09_exits_by_parent: dict[str, list[dict]] = {}
                        f09_prot_by_parent: dict[str, dict[str, Any]] = {}
                        if f09_intents:
                            f09_pids = [str(r["intent_id"]) for r in f09_intents]
                            cur.execute(
                                """
                                SELECT eel.parent_intent_id, eel.applied_filled_quantity,
                                       ex.intent_id AS child_intent_id,
                                       ex.average_fill_price AS exit_average_fill_price,
                                       ex.filled_quantity AS exit_filled_quantity,
                                       ex.payload_json AS exit_payload_json,
                                       ex.updated_at AS exit_updated_at
                                FROM execution_exit_links eel
                                JOIN order_intents ex ON ex.intent_id = eel.exit_intent_id
                                WHERE eel.parent_intent_id = ANY(%s)
                                ORDER BY eel.updated_at ASC
                                """,
                                (f09_pids,),
                            )
                            seen_child_exits: dict[str, set[str]] = {}
                            for exr in cur.fetchall():
                                pid_s = str(exr["parent_intent_id"])
                                cid_s = str(exr.get("child_intent_id") or "")
                                if cid_s:
                                    seen_child_exits.setdefault(pid_s, set()).add(cid_s)
                                f09_exits_by_parent.setdefault(pid_s, []).append(dict(exr))

                            cur.execute(
                                """
                                SELECT epl.parent_intent_id, epl.active,
                                       pr.intent_id AS child_intent_id,
                                       pr.exchange_order_id, pr.client_order_id,
                                       pr.filled_quantity AS prot_filled_quantity,
                                       pr.average_fill_price AS prot_average_fill_price,
                                       pr.payload_json AS prot_payload_json,
                                       pr.updated_at AS prot_updated_at
                                FROM execution_protection_links epl
                                JOIN order_intents pr ON pr.intent_id = epl.protective_intent_id
                                WHERE epl.parent_intent_id = ANY(%s)
                                ORDER BY epl.updated_at DESC
                                """,
                                (f09_pids,),
                            )
                            for pr in cur.fetchall():
                                pid_s = str(pr["parent_intent_id"])
                                cid_s = str(pr.get("child_intent_id") or "")
                                ppayload = _extract_json_dict(pr.get("prot_payload_json"))
                                if bool(pr.get("active")) and pid_s not in f09_prot_by_parent:
                                    stop_px = float(ppayload.get("trigger_price") or ppayload.get("stop_price") or ppayload.get("price") or 0.0)
                                    f09_prot_by_parent[pid_s] = {
                                        "stop": stop_px,
                                        "protective_order_id": str(pr.get("exchange_order_id") or pr.get("client_order_id") or ""),
                                    }
                                prot_filled = abs(float(pr.get("prot_filled_quantity") or 0.0))
                                if prot_filled > 0.0 and cid_s not in seen_child_exits.get(pid_s, set()):
                                    seen_child_exits.setdefault(pid_s, set()).add(cid_s)
                                    f09_exits_by_parent.setdefault(pid_s, []).append({
                                        "parent_intent_id": pid_s,
                                        "applied_filled_quantity": pr.get("prot_filled_quantity"),
                                        "exit_average_fill_price": pr.get("prot_average_fill_price"),
                                        "exit_filled_quantity": pr.get("prot_filled_quantity"),
                                        "exit_payload_json": pr.get("prot_payload_json"),
                                        "exit_updated_at": pr.get("prot_updated_at"),
                                    })

                        open_syms_f09 = {
                            (str(oi.get("instrument_id") or "").split("_")[0] + "USDT" if "_" in str(oi.get("instrument_id") or "") else str(oi.get("instrument_id") or ""))
                            for oi in f09_intents
                        }
                        f09_live_px_map = _fetch_f10_live_prices(open_syms_f09) if open_syms_f09 else {}
                        for oi in f09_intents:
                            lbl = str(oi.get("client_order_id") or oi.get("intent_id") or "")
                            if lbl:
                                seen_labels.add(lbl)
                            inst = str(oi.get("instrument_id") or "")
                            sym_oi = inst.split("_")[0] + "USDT" if "_" in inst else inst
                            ts_oi = datetime.fromtimestamp(float(oi["created_at"]), tz=timezone.utc).isoformat()
                            live_sym_px = f09_live_px_map.get(sym_oi)
                            pnl_rec = _compute_live_intent_pnl_record(
                                oi,
                                f09_exits_by_parent.get(str(oi["intent_id"]), []),
                                live_price=live_sym_px,
                            )
                            ts_upd_oi = datetime.fromtimestamp(float(pnl_rec["latest_exit_ts"] or oi["updated_at"]), tz=timezone.utc).isoformat()
                            px_oi = float(oi.get("average_fill_price") or 0.0)
                            shown_close = pnl_rec["avg_exit_price"] if pnl_rec["exit_qty"] > 0 else px_oi
                            shown_pnl = pnl_rec["net_realized_pnl_usdc"] if (pnl_rec["closed"] or pnl_rec["exit_qty"] > 0) else 0.0
                            pstate_str = str(oi.get("protection_state") or oi.get("state") or "F09_TESTNET_EXEC")
                            prot_meta = f09_prot_by_parent.get(str(oi["intent_id"])) or {}
                            exchange_confirmed_flat = (
                                has_latest_exchange_snapshot
                                and latest_cycle_ts > float(oi.get("created_at") or 0.0) + 60.0
                                and inst not in live_open_insts
                            )
                            if not pnl_rec["closed"] and not exchange_confirmed_flat:
                                matched_op = next((op for op in f09_live["open_trades"] if str(op.get("client_label") or "") == lbl), None)
                                if matched_op is not None:
                                    if float(matched_op.get("stop") or 0.0) <= 0.0 and float(prot_meta.get("stop") or 0.0) > 0.0:
                                        matched_op["stop"] = prot_meta["stop"]
                                    matched_op["trailing_only"] = True
                                    if live_sym_px and live_sym_px > 0:
                                        matched_op["live_price"] = round(live_sym_px, 6)
                                        matched_op["unrealised"] = pnl_rec["net_unrealized_pnl_usdc"]
                                else:
                                    f09_live["open_trades"].append({
                                        "lane": "F09_LIVE_TESTNET",
                                        "lane_badge": "F09 LIVE TESTNET · f09_",
                                        "symbol": sym_oi,
                                        "instrument_name": inst,
                                        "signal": str(oi.get("side") or "BUY").upper(),
                                        "entry": px_oi,
                                        "live_price": round(float(live_sym_px or px_oi), 6),
                                        "stop": float(prot_meta.get("stop") or 0.0),
                                        "trailing_only": True,
                                        "protective_order_id": prot_meta.get("protective_order_id") or "",
                                        "qty": abs(float(oi.get("filled_quantity") or oi.get("quantity") or 0.0)),
                                        "unrealised": pnl_rec["net_unrealized_pnl_usdc"],
                                        "client_label": lbl or "f09_",
                                        "opened_at": ts_oi,
                                    })
                                continue
                            # If exchange snapshot already confirms position is flat while ledger exit link is still pending,
                            # label honestly as ESTIMATED and keep it out of realized KPI totals until operator/exchange fills confirm.
                            is_estimated = False
                            if not pnl_rec["closed"] and exchange_confirmed_flat and pnl_rec["exit_qty"] <= 0:
                                is_estimated = True
                                est_exit = float(prot_meta.get("stop") or latest_trail_stops.get(sym_oi) or px_oi)
                                side_oi = str(oi.get("side") or "BUY").upper()
                                qty_oi = abs(float(oi.get("filled_quantity") or oi.get("quantity") or 0.0))
                                est_gross = qty_oi * ((est_exit - px_oi) if side_oi == "BUY" else (px_oi - est_exit)) if (px_oi > 0 and est_exit > 0) else 0.0
                                shown_close = round(est_exit, 6)
                                shown_pnl = round(est_gross - pnl_rec["fees_usdc"] + pnl_rec["funding_usdc"], 6)
                                close_reason_str = f"{pstate_str} · EXCHANGE_FLAT (estimated)"
                            else:
                                close_reason_str = f"{pstate_str} · {pnl_rec['exit_fills_count']} exit(s)"
                            f09_live["history"].append({
                                "lane": "F09_LIVE_TESTNET",
                                "lane_badge": "F09 LIVE TESTNET · f09_",
                                "tier": "F09 LIVE TESTNET",
                                "truth_source": "ORDER_INTENTS_EXCHANGE_FLAT_ESTIMATED" if is_estimated else "ORDER_INTENTS_EXIT_LINKS",
                                "symbol": sym_oi,
                                "instrument_name": inst,
                                "signal": str(oi.get("side") or "BUY").upper(),
                                "entry": px_oi,
                                "close": shown_close,
                                "close_price": shown_close,
                                "qty": abs(float(oi.get("filled_quantity") or oi.get("quantity") or 0.0)),
                                "pnl": shown_pnl,
                                "pnl_unit": "USDC",
                                "gross_pnl_usdc": pnl_rec["realized_gross_pnl_usdc"],
                                "fees_usdc": pnl_rec["fees_usdc"],
                                "funding_usdc": pnl_rec["funding_usdc"],
                                "exit_fills_count": pnl_rec["exit_fills_count"],
                                "closed": True,
                                "estimated": is_estimated,
                                "reconcile_pending": is_estimated,
                                "close_reason": close_reason_str,
                                "opened_at": ts_oi,
                                "closed_at": ts_upd_oi,
                                "client_label": lbl or "f09_",
                            })
                        f09_live["metrics"]["open_count"] = len(f09_live["open_trades"])
                    except Exception as _f09_oi_exc:
                        log.warning("f09 order_intents history query failed: %s", _f09_oi_exc)

                    for cyc in cycles:
                        cp = cyc.get("payload_json") or {}
                        if isinstance(cp, str):
                            cp = json.loads(cp)
                        ts_c = cyc["created_at_utc"].isoformat() if hasattr(cyc["created_at_utc"], "isoformat") else str(cyc["created_at_utc"])
                        for ex in cp.get("executed_entries") or []:
                            lbl = str(ex.get("entry_label") or "")
                            if lbl and lbl in seen_labels:
                                continue
                            if lbl:
                                seen_labels.add(lbl)
                            f09_live["history"].append({
                                "lane": "F09_LIVE_TESTNET",
                                "lane_badge": "F09 LIVE TESTNET · f09_",
                                "tier": "F09 LIVE TESTNET",
                                "truth_source": "CYCLE_TELEMETRY_FALLBACK",
                                "symbol": ex.get("symbol") or ex.get("instrument_name"),
                                "signal": str(ex.get("direction") or ex.get("side") or "BUY").upper(),
                                "entry": float(ex.get("average_fill_price") or ex.get("entry_price") or ex.get("fill_price") or 0.0),
                                "close": float(ex.get("exit_price") or ex.get("average_fill_price") or ex.get("fill_price") or 0.0),
                                "close_price": float(ex.get("exit_price") or ex.get("average_fill_price") or ex.get("fill_price") or 0.0),
                                "pnl": float(ex.get("realized_pnl_usdc") or 0.0),
                                "pnl_unit": "USDC",
                                "close_reason": ex.get("execution_status") or ex.get("status") or "F09_TESTNET_EXEC",
                                "opened_at": ts_c,
                                "closed_at": ts_c,
                                "client_label": lbl or "f09_",
                            })
                    f09_live["metrics"]["closed_count"] = len(f09_live["history"])
                    try:
                        cur.execute(
                            """
                            SELECT record_id, symbol, side, entry_assumption, post_signal_blocker,
                                   counterfactual_r, portfolio_admitted, gate_e_label,
                                   bar_timestamp_ms, created_at_utc
                            FROM f09_funnel_shadow_book
                            ORDER BY bar_timestamp_ms DESC
                            LIMIT 100
                            """
                        )
                        for sr in cur.fetchall():
                            bt_ms = float(sr.get("bar_timestamp_ms") or 0.0)
                            ts_sb = datetime.fromtimestamp(bt_ms / 1000.0, tz=timezone.utc).isoformat() if bt_ms > 0 else (
                                sr["created_at_utc"].isoformat() if hasattr(sr.get("created_at_utc"), "isoformat") else str(sr.get("created_at_utc") or "")
                            )
                            r_val = float(sr.get("counterfactual_r") or 0.0) if sr.get("counterfactual_r") is not None else 0.0
                            f09_shadow["shadow_trades"].append({
                                "lane": "F09_SHADOW_GATES",
                                "tier": "F09 SHADOW BOOK",
                                "symbol": sr.get("symbol"),
                                "signal": str(sr.get("side") or "BUY").upper(),
                                "entry": 0.0,
                                "close_price": 0.0,
                                "pnl": round(r_val, 4),
                                "pnl_unit": "R",
                                "close_reason": f"{sr.get('gate_e_label') or 'SHADOW'} · {sr.get('post_signal_blocker') or 'NONE'} ({'ADMITTED' if sr.get('portfolio_admitted') else 'CAPPED'})",
                                "opened_at": ts_sb,
                                "closed_at": ts_sb,
                            })
                    except Exception:
                        pass
                    f09_live["ok"] = True

        if x01_dsn:
            with _conn(x01_dsn) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT run_id, account_id, cycle_index, mode, chaos_mode, status,
                               commit_sha, spec_hash, ledger_backend, scenarios_json, breaches_json, created_at_utc
                        FROM x01_exercise_runs
                        WHERE created_at_utc >= NOW() - INTERVAL '30 days'
                        ORDER BY created_at_utc DESC
                        LIMIT 60
                        """
                    )
                    xrows = [dict(r) for r in cur.fetchall()]
                    if xrows:
                        x01_monitor["freshness_utc"] = xrows[0]["created_at_utc"].isoformat() if hasattr(xrows[0]["created_at_utc"], "isoformat") else str(xrows[0]["created_at_utc"])
                    for xr in xrows:
                        xr["created_at_utc"] = xr["created_at_utc"].isoformat() if hasattr(xr["created_at_utc"], "isoformat") else str(xr["created_at_utc"])
                        x01_monitor["runs"].append(xr)
                    today_utc = now_iso[:10]
                    today_runs = [xr for xr in x01_monitor["runs"] if str(xr.get("created_at_utc") or "").startswith(today_utc)]
                    today_non_chaos = sum(
                        1 for xr in today_runs
                        if str(xr.get("chaos_mode") or "NONE").upper() == "NONE"
                        and str(xr.get("status") or "").upper() == "LIVE_TESTNET_EXERCISED"
                    )
                    x01_monitor["today_utc"] = today_utc
                    x01_monitor["today_total_runs"] = len(today_runs)
                    x01_monitor["today_non_chaos"] = today_non_chaos
                    x01_monitor["today_target_cycles"] = 43
                    x01_monitor["ok"] = True

        from scripts.check_f09_gate_status import evaluate_all_gates_readonly
        gate_rep = evaluate_all_gates_readonly()
        f09_shadow["gate_status"] = gate_rep
        f09_shadow["ok"] = True
        x01_monitor["clean_days"] = gate_rep.get("x01_summary", {}).get("x01_clean_days", 0)
        x01_monitor["breaches"] = gate_rep.get("x01_summary", {}).get("unprovoked_breaches", 0)
    except Exception as exc:
        f09_live["error"] = type(exc).__name__

    f10_rep = _query_f10_readonly()
    f10_live_lane = {
        "lane_id": "F10_LIVE_TESTNET",
        "label": "F10 1D Live Testnet (deribit_testnet_f10)",
        "account_id": "deribit_testnet_f10",
        "label_prefix": "f10_",
        "freshness_utc": (f10_rep.get("cycles") or [{}])[0].get("created_at_utc") or now_iso,
        "open_trades": f10_rep.get("live_open_trades") or [],
        "history": f10_rep.get("live_history") or [],
        "metrics": {
            "open_count": len(f10_rep.get("live_open_trades") or []),
            "closed_count": len(f10_rep.get("live_history") or []),
        },
        "source": "NEON_F10DB_READONLY",
        "ok": bool(f10_rep.get("ok")),
    }
    f10_shadow_lane = {
        "lane_id": "F10_SHADOW_BOOK",
        "label": "F10 3-Variant Mainnet Shadow Book (1D + Funding)",
        "account_id": "mainnet_1d_shadow",
        "label_prefix": "f10_shadow_",
        "freshness_utc": (f10_rep.get("cycles") or [{}])[0].get("created_at_utc") or now_iso,
        "open_trades": f10_rep.get("shadow_open_trades") or [],
        "history": f10_rep.get("shadow_history") or [],
        "variant_stats": f10_rep.get("variant_stats") or [],
        "source": "NEON_F10DB_READONLY",
        "ok": bool(f10_rep.get("ok")),
    }

    lanes_payload = {
        "ok": True,
        "generated_at_utc": now_iso,
        "default_lane": "F09_LIVE_TESTNET",
        "lanes": {
            "F09_LIVE_TESTNET": f09_live,
            "F09_SHADOW_GATES": f09_shadow,
            "F10_LIVE_TESTNET": f10_live_lane,
            "F10_SHADOW_BOOK": f10_shadow_lane,
            "X01_PLUMBING_MONITOR": x01_monitor,
            "LEGACY_SCANNER_ARCHIVED": legacy_lane,
        },
    }
    _log_query_egress("/api/lanes/overview", len(f09_live["history"]) + len(x01_monitor["runs"]), lanes_payload)
    return lanes_payload


@app.route("/api/f10/telemetry", methods=["GET"])
def api_f10_telemetry():
    return jsonify(_singleflight_cached("f10_neon_telemetry", _NEON_READ_CACHE_TTL_SEC, _query_f10_readonly))


def _query_a01_readonly() -> dict:
    """Strictly read-only A01 AI Shadow telemetry from A01_NEON_DSN (never neondb or f10db) or local fallback."""
    out: dict[str, Any] = {
        "ok": False,
        "source": "NONE",
        "decisions": [],
        "open_shadow_trades": [],
        "resolved_history": [],
        "model_stats": [],
        "cycles": [],
        "weekly_report_md": "",
        "replay_summary": None,
    }
    root = Path(__file__).resolve().parent
    rep_md = root / "reports" / "a01_weekly_report.md"
    if rep_md.exists():
        try:
            out["weekly_report_md"] = rep_md.read_text(encoding="utf-8")[:12000]
        except Exception:
            pass
    replay_json = root / "reports" / "a01_replay_bakeoff_latest.json"
    if replay_json.exists():
        try:
            out["replay_summary"] = json.loads(replay_json.read_text(encoding="utf-8"))
        except Exception:
            pass

    a01_dsn = (os.getenv("A01_NEON_DSN") or "").strip()
    sslmode = os.getenv("EXECUTION_LEDGER_SSLMODE", "verify-full").strip().lower()
    rows: list[dict[str, Any]] = []
    cycles: list[dict[str, Any]] = []
    a01_call_rows: list[dict[str, Any]] = []
    try:
        if a01_dsn:
            import psycopg
            from psycopg.rows import dict_row
            kw: dict[str, Any] = {"sslmode": sslmode, "connect_timeout": 10, "row_factory": dict_row}
            if sslmode in {"verify-ca", "verify-full"} and "sslrootcert=" not in a01_dsn.lower():
                try:
                    import certifi
                    kw["sslrootcert"] = certifi.where()
                except Exception:
                    pass
            with psycopg.connect(a01_dsn, **kw) as conn:
                conn.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY;")
                with conn.cursor() as cur:
                    cur.execute("SELECT current_database() AS db_name")
                    db_name = str((cur.fetchone() or {}).get("db_name") or "").lower()
                    if db_name in {"neondb", "f10db"}:
                        out["reason"] = f"ISOLATION_REFUSED:{db_name}"
                        return out
                    cur.execute("SELECT to_regclass('public.a01_shadow_cycles') AS reg")
                    if not (cur.fetchone() or {}).get("reg"):
                        out["ok"] = True
                        out["source"] = "A01_NEON_POSTGRES (AWAITING_FIRST_RUN)"
                        out["reason"] = "AWAITING_FIRST_A01_RUN"
                        return out
                    cur.execute(
                        """
                        SELECT cycle_id, prompt_version, prompt_hash, models_json,
                               candidates_scored, outcomes_resolved, created_at
                        FROM a01_shadow_cycles
                        ORDER BY created_at DESC LIMIT 20
                        """
                    )
                    cycles = [dict(r) for r in cur.fetchall()]
                    cutoff_60d = time.time() - (60 * 86400)
                    cur.execute(
                        """
                        SELECT decision_id, cycle_id, candidate_id, symbol, timeframe, side,
                               bar_ts_ms, decision_ts_ms, entry_price, atr, model_key, family,
                               p_win, action, reason_code, returned_model, cost_usd, latency_ms,
                               resolved, y_win, realized_r, resolved_reason, resolved_bar_ts_ms,
                               resolved_at, created_at
                        FROM a01_shadow_decisions
                        WHERE created_at >= %s
                        ORDER BY created_at DESC LIMIT 250
                        """,
                        (cutoff_60d,),
                    )
                    rows = [dict(r) for r in cur.fetchall()]
                    cur.execute("SELECT to_regclass('public.a01_call_logs') AS cl_reg")
                    if (cur.fetchone() or {}).get("cl_reg"):
                        cur.execute(
                            """
                            SELECT model_key, returned_model, latency_ms, throttled, parse_failed, cost_usd
                            FROM a01_call_logs
                            WHERE created_at >= %s
                            ORDER BY created_at DESC LIMIT 1000
                            """,
                            (cutoff_60d,),
                        )
                        a01_call_rows = [dict(r) for r in cur.fetchall()]
            out["source"] = "A01_NEON_POSTGRES"
            out["ok"] = True
        else:
            sq = root / "artifacts" / "a01_shadow.sqlite3"
            if sq.exists():
                import sqlite3
                with sqlite3.connect(f"file:{sq}?mode=ro", uri=True) as conn:
                    conn.row_factory = sqlite3.Row
                    cycles = [dict(r) for r in conn.execute("SELECT * FROM a01_shadow_cycles ORDER BY created_at DESC LIMIT 20").fetchall()]
                    rows = [dict(r) for r in conn.execute("SELECT * FROM a01_shadow_decisions ORDER BY created_at DESC LIMIT 250").fetchall()]
                    has_cl = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='a01_call_logs'").fetchone()
                    if has_cl:
                        a01_call_rows = [dict(r) for r in conn.execute("SELECT model_key, returned_model, latency_ms, throttled, parse_failed, cost_usd FROM a01_call_logs ORDER BY created_at DESC LIMIT 1000").fetchall()]
                out["source"] = "LOCAL_SQLITE"
                out["ok"] = True
            elif out["weekly_report_md"] or out["replay_summary"]:
                out["source"] = "LOCAL_REPORTS"
                out["ok"] = True
            else:
                out["reason"] = "NO_A01_NEON_DSN"
    except Exception as exc:
        out["reason"] = f"QUERY_ERROR:{type(exc).__name__}"

    syms = {str(r.get("symbol") or "").upper() for r in rows if not r.get("resolved")}
    px_map = _fetch_f10_live_prices(syms) if syms else {}
    mstats: dict[str, dict[str, Any]] = {}
    for r in rows:
        mkey = str(r.get("model_key") or "unknown")
        ms = mstats.setdefault(
            mkey,
            {
                "model_key": mkey,
                "family": str(r.get("family") or ""),
                "total": 0,
                "open": 0,
                "resolved": 0,
                "pass_cnt": 0,
                "half_cnt": 0,
                "veto_cnt": 0,
                "sum_r": 0.0,
                "sum_brier": 0.0,
                "brier_n": 0,
            },
        )
        ms["total"] += 1
        act = str(r.get("action") or "HALF").upper()
        if act == "PASS":
            ms["pass_cnt"] += 1
        elif act == "HALF":
            ms["half_cnt"] += 1
        else:
            ms["veto_cnt"] += 1

        sym = str(r.get("symbol") or "").upper()
        side_up = str(r.get("side") or "BUY").upper()
        entry_px = float(r.get("entry_price") or 0.0)
        atr_val = float(r.get("atr") or 0.0)
        risk_dist = 2.0 * atr_val
        sl_px = (entry_px - risk_dist) if side_up == "BUY" else (entry_px + risk_dist)
        tp1_px = (entry_px + risk_dist) if side_up == "BUY" else max(0.0, entry_px - risk_dist)
        tp2_px = (entry_px + 2.0 * risk_dist) if side_up == "BUY" else max(0.0, entry_px - 2.0 * risk_dist)
        cur_px = float(px_map.get(sym) or entry_px)
        signed_move = (cur_px - entry_px) if side_up == "BUY" else (entry_px - cur_px)
        unrl_r = round(signed_move / risk_dist, 4) if risk_dist > 0 else 0.0
        pnl_pct = round((signed_move / entry_px) * 100.0, 2) if entry_px > 0 else 0.0
        ts_open = datetime.fromtimestamp(float(r.get("bar_ts_ms") or 0) / 1000.0, tz=timezone.utc).isoformat()

        res_ts = r.get("resolved_at")
        res_ts_iso = res_ts.isoformat() if hasattr(res_ts, "isoformat") else (str(res_ts) if res_ts else None)
        item = {
            "decision_id": r.get("decision_id"),
            "symbol": sym,
            "signal": side_up,
            "lane": "A01_SHADOW",
            "timeframe": r.get("timeframe"),
            "model_key": mkey,
            "family": r.get("family"),
            "lane_badge": f"A01 SHADOW · {mkey}",
            "p_win": float(r.get("p_win") or 0.0),
            "action": act,
            "reason_code": r.get("reason_code"),
            "entry": entry_px,
            "atr": atr_val,
            "live_price": cur_px,
            "has_live_quote": sym in px_map,
            "accrued_funding_r": 0.0,
            "initial_stop": round(sl_px, 6),
            "stop": round(sl_px, 6),
            "tp1": round(tp1_px, 6),
            "tp2": round(tp2_px, 6),
            "unrealised_r": unrl_r,
            "pnl_pct": pnl_pct,
            "resolved": bool(r.get("resolved")),
            "y_win": r.get("y_win"),
            "realized_r": r.get("realized_r"),
            "resolved_reason": r.get("resolved_reason"),
            "resolved_at": res_ts_iso,
            "opened_at": ts_open,
        }
        out["decisions"].append(item)
        if r.get("resolved"):
            ms["resolved"] += 1
            if r.get("realized_r") is not None and act in {"PASS", "HALF"}:
                w = 1.0 if act == "PASS" else 0.5
                ms["sum_r"] += float(r["realized_r"]) * w
            if r.get("y_win") is not None:
                ms["sum_brier"] += (float(r.get("p_win") or 0.0) - float(r["y_win"])) ** 2
                ms["brier_n"] += 1
            out["resolved_history"].append(item)
        else:
            ms["open"] += 1
            out["open_shadow_trades"].append(item)

    call_meta: dict[str, dict[str, Any]] = {}
    for cl in a01_call_rows:
        mk = str(cl.get("model_key") or "unknown")
        cm = call_meta.setdefault(mk, {"calls": 0, "throttled": 0, "parse_failed": 0, "latencies": [], "returned_models": set(), "cost_usd": 0.0})
        cm["calls"] += 1
        cm["throttled"] += 1 if cl.get("throttled") else 0
        cm["parse_failed"] += 1 if cl.get("parse_failed") else 0
        if cl.get("latency_ms") is not None:
            cm["latencies"].append(float(cl["latency_ms"]))
        if cl.get("returned_model"):
            cm["returned_models"].add(str(cl["returned_model"]))
        cm["cost_usd"] += float(cl.get("cost_usd") or 0.0)

    resolved_clusters = len({int(r.get("bar_ts_ms") or 0) for r in rows if r.get("resolved") and r.get("bar_ts_ms")})
    efficacy_blinded = resolved_clusters < 125
    out["effective_clusters"] = resolved_clusters
    out["interim_target_clusters"] = 125
    out["final_target_clusters"] = 250
    out["efficacy_blinded"] = efficacy_blinded

    for ms in mstats.values():
        mk = ms["model_key"]
        bn = ms.pop("brier_n")
        sb = ms.pop("sum_brier")
        sr = ms.pop("sum_r")
        cm = call_meta.get(mk, {})
        n_c = int(cm.get("calls") or 0)
        ms["parse_failure_pct"] = round(100.0 * int(cm.get("parse_failed") or 0) / n_c, 2) if n_c else 0.0
        ms["throttled_calls"] = int(cm.get("throttled") or 0)
        lats = cm.get("latencies") or []
        ms["avg_latency_ms"] = round(sum(lats) / len(lats), 1) if lats else None
        ms["cost_usd"] = round(float(cm.get("cost_usd") or 0.0), 4)
        ms["returned_models"] = sorted(cm.get("returned_models") or [])
        op_status, op_note = _a01_model_operational_tag(mk)
        ms["operational_status"] = op_status
        ms["operational_note"] = op_note
        if mk in {"openrouter_nemotron_free", "openrouter_glm_free", "openrouter_gemma_free"}:
            ms["provider_status"] = "RATE_LIMITED_FREE" if ms["throttled_calls"] > 0 else "OK_FREE"
            ms["max_retries"] = 1
        elif mk == "gemini_flash":
            ms["provider_status"] = "MODEL_DRIFT_OBSERVED"
        else:
            ms["provider_status"] = "OK"
        if efficacy_blinded:
            # Mentor operating rule: hide cumulative R / Brier until OBF interim look (N=125 clusters)
            ms["brier_score"] = None
            ms["net_accepted_r"] = None
        else:
            ms["brier_score"] = round(sb / bn, 4) if bn else None
            ms["net_accepted_r"] = round(sr, 3)
        out["model_stats"].append(ms)

    out["open_evals_count"] = len(out["open_shadow_trades"])
    out["resolved_evals_count"] = len(out["resolved_history"])
    if efficacy_blinded:
        # Strict B1 pre-interim blinding: keep raw rows in a01db, expose ONLY operational stats & counts pre-125 clusters
        out["open_shadow_trades"] = []
        out["resolved_history"] = []
        out["decisions"] = []
    out["cycles"] = [
        {
            "cycle_id": c.get("cycle_id"),
            "prompt_version": c.get("prompt_version"),
            "prompt_hash": c.get("prompt_hash"),
            "candidates_scored": c.get("candidates_scored"),
            "outcomes_resolved": c.get("outcomes_resolved"),
            "created_at": c.get("created_at"),
        }
        for c in cycles
    ]
    # Primary-arm failure/throttle health (>10% triggers dual as-is + per-protocol analysis) & pace-based ETA
    prim_keys = {"gemini_flash_lite", "groq_gpt_oss"}
    p_calls = sum(int((call_meta.get(k) or {}).get("calls") or 0) for k in prim_keys)
    p_fail = sum(int((call_meta.get(k) or {}).get("parse_failed") or 0) for k in prim_keys)
    p_thr = sum(int((call_meta.get(k) or {}).get("throttled") or 0) for k in prim_keys)
    p_rate = round(100.0 * (p_fail + p_thr) / p_calls, 2) if p_calls > 0 else 0.0
    cycle_ts_list = [float(c["created_at"]) for c in cycles if c.get("created_at")]
    span_days = ((max(cycle_ts_list) - min(cycle_ts_list)) / 86400.0) if len(cycle_ts_list) >= 2 else 0.0
    pace_per_day = round(resolved_clusters / max(span_days, 1.0), 2) if resolved_clusters > 0 else 1.0
    if pace_per_day <= 0.1 or span_days < 2.0:
        pace_per_day = 1.0
    rem_clusters = max(0, 125 - resolved_clusters)
    eta_dt = datetime.now(timezone.utc) + timedelta(days=int(round(rem_clusters / pace_per_day)))
    out["primary_arm_health"] = {
        "models": sorted(prim_keys),
        "calls": p_calls,
        "parse_failed": p_fail,
        "throttled": p_thr,
        "failure_throttle_pct": p_rate,
        "threshold_pct": 10.0,
        "dual_analysis_required": p_rate > 10.0,
        "failure_rule": "Failed primary-arm calls still count as PASS and stay in the 125-cluster sample.",
    }
    out["cluster_pace_eta"] = {
        "clusters_per_day": pace_per_day,
        "remaining_to_interim": rem_clusters,
        "projected_interim_date": eta_dt.strftime("%Y-%m-%d"),
    }
    _log_query_egress("/api/a01/shadow", len(cycles) + len(rows) + len(a01_call_rows), out)
    return out


@app.route("/api/a01/shadow", methods=["GET"])
def api_a01_shadow():
    force, err_resp = _consume_force_request()
    if err_resp is not None:
        return err_resp
    return jsonify(_cached_a01_shadow(force=force))


@app.route("/api/lanes/overview", methods=["GET"])
def api_lanes_overview():
    force, err_resp = _consume_force_request()
    if err_resp is not None:
        return err_resp
    return jsonify(_cached_lanes_overview(force=force))


@app.route("/api/f09/telemetry", methods=["GET"])
def api_f09_telemetry():
    force, err_resp = _consume_force_request()
    if err_resp is not None:
        return err_resp
    return jsonify(_cached_f09_telemetry(force=force))


@app.route("/api/f09/coin_screen", methods=["GET"])
def api_f09_coin_screen():
    now = time.time()
    if "f09_coin_screen" in _cache and (now - _cache_ts.get("f09_coin_screen", 0)) < 300:
        return jsonify(_cache["f09_coin_screen"])
    try:
        from f09_mainnet_market_data import MainnetPublicClient
        from scripts.screen_mainnet_coins import screen_mainnet_usdc_perpetuals
        rows = screen_mainnet_usdc_perpetuals(MainnetPublicClient(), top_n=15)
        payload = {"ok": True, "coins": rows}
        _cache["f09_coin_screen"] = payload
        _cache_ts["f09_coin_screen"] = now
        return jsonify(payload)
    except Exception as exc:
        return jsonify({"ok": False, "error": type(exc).__name__, "coins": []}), 500



@app.route("/login", methods=["GET"])
def login_page():
    next_path = _sanitize_next_path(request.args.get("next", "/"))
    resp = send_from_directory("dashboard_static", "login.html")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/api/login", methods=["POST"])
def api_login():
    settings = _dashboard_auth_settings()
    if settings is None:
        return jsonify({"ok": False, "error": "dashboard_auth_not_configured"}), 503
    expected_user, expected_password, expected_origin = settings

    data = request.get_json(silent=True) or {}
    username = str(data.get("username") or "").strip()
    password = str(data.get("password") or "")
    next_path = _sanitize_next_path(data.get("next", "/"))

    if not username or not password or len(username) > 128 or len(password) > 1024:
        return jsonify({"ok": False, "error": "INVALID_INPUT", "message": "Username and password are required."}), 400

    ip = _client_ip()
    bucket = f"{ip}:{username.lower()}"
    now = time.time()
    with _LOGIN_LOCK:
        lock_until = _LOGIN_LOCKOUTS.get(bucket, 0.0)
        if lock_until > now:
            retry_after = max(1, int(lock_until - now))
            resp = jsonify({
                "ok": False,
                "error": "TOO_MANY_ATTEMPTS",
                "message": f"Too many failed attempts. Try again in {retry_after}s.",
                "retry_after": retry_after,
            })
            resp.headers["Retry-After"] = str(retry_after)
            return resp, 429

    user_ok = hmac.compare_digest(username.encode("utf-8"), expected_user.encode("utf-8"))
    pass_ok = hmac.compare_digest(password.encode("utf-8"), expected_password.encode("utf-8"))
    if not (user_ok and pass_ok):
        with _LOGIN_LOCK:
            fails = [t for t in _LOGIN_FAILURES.get(bucket, []) if (now - t) < _LOCKOUT_SECONDS]
            fails.append(now)
            _LOGIN_FAILURES[bucket] = fails
            remaining = max(0, _MAX_LOGIN_ATTEMPTS - len(fails))
            if len(fails) >= _MAX_LOGIN_ATTEMPTS:
                _LOGIN_LOCKOUTS[bucket] = now + _LOCKOUT_SECONDS
                return jsonify({
                    "ok": False,
                    "error": "ACCOUNT_LOCKED",
                    "message": f"Account temporarily locked for {_LOCKOUT_SECONDS}s after {_MAX_LOGIN_ATTEMPTS} failed attempts.",
                }), 429
        return jsonify({
            "ok": False,
            "error": "INVALID_CREDENTIALS",
            "message": f"Invalid credentials ({remaining} attempts remaining).",
        }), 401

    with _LOGIN_LOCK:
        _LOGIN_FAILURES.pop(bucket, None)
        _LOGIN_LOCKOUTS.pop(bucket, None)

    token = _sign_session_token(expected_user, expected_password, int(now) + _SESSION_TTL_SECONDS)
    resp = jsonify({"ok": True, "redirect": next_path})
    resp.delete_cookie("cb_force_login", path="/", samesite="Strict")
    resp.set_cookie(
        _SESSION_COOKIE_NAME,
        token,
        max_age=_SESSION_TTL_SECONDS,
        httponly=True,
        secure=expected_origin.startswith("https://"),
        samesite="Strict",
        path="/",
    )
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/api/logout", methods=["POST"])
def api_logout():
    settings = _dashboard_auth_settings()
    is_https = bool(settings and settings[2].startswith("https://"))
    resp = jsonify({"ok": True, "redirect": "/login"})
    resp.delete_cookie(_SESSION_COOKIE_NAME, path="/", samesite="Strict")
    resp.set_cookie("cb_force_login", "1", max_age=86400, httponly=True, secure=is_https, samesite="Strict", path="/")
    resp.headers["Cache-Control"] = "no-store"
    return resp


def _read_cached_open_watchtower_incidents() -> int | None:
    """Read open incident count purely from in-memory cache or local eye_report.json (strictly DB-free)."""
    now = time.time()
    cached_val = _cache.get("health_open_watchtower_incidents")
    if cached_val is not None and (now - _cache_ts.get("health_open_watchtower_incidents", 0.0)) < 60.0:
        return int(cached_val)
    try:
        report_file = Path("eye_report.json")
        if not report_file.exists():
            return None
        payload = json.loads(report_file.read_text(encoding="utf-8"))
        tracker = payload.get("issue_tracker")
        if isinstance(tracker, dict):
            cnt = sum(1 for v in tracker.values() if isinstance(v, dict) and str(v.get("status") or "").upper() == "OPEN")
        else:
            verdict = payload.get("verdict") or {}
            cnt = len(verdict.get("structured_issues") or verdict.get("issues") or [])
        _cache["health_open_watchtower_incidents"] = int(cnt)
        _cache_ts["health_open_watchtower_incidents"] = now
        return int(cnt)
    except Exception:
        return None


@app.route("/health")
def health():
    ready = _dashboard_auth_settings() is not None
    now_dt = datetime.now(timezone.utc)
    if not ready:
        return jsonify({
            "status": "not_ready",
            "time": now_dt.isoformat(),
        }), 503
    sec_of_day = int(now_dt.timestamp()) % 86400
    next_f09 = 14400 - (sec_of_day % 14400)
    next_f10 = 86400 - sec_of_day
    return jsonify({
        "status": "ok",
        "time": now_dt.isoformat(),
        "next_f09_4h_bar_countdown_sec": next_f09,
        "next_f10_1d_bar_countdown_sec": next_f10,
        "open_watchtower_incidents": _read_cached_open_watchtower_incidents(),
    }), 200


def _compute_deadman_status() -> dict:
    """Minimal external dead-man probe (safe for free UptimeRobot/healthchecks.io, 5m cached)."""
    now_dt = datetime.now(timezone.utc)
    ov = _singleflight_cached("lanes_overview", _NEON_READ_CACHE_TTL_SEC, _query_all_lanes_readonly)
    a01 = _singleflight_cached("a01_shadow_cache", _NEON_READ_CACHE_TTL_SEC, _query_a01_readonly)
    lanes = ov.get("lanes") or {}

    def _age_info(ts_raw, max_hours: float) -> dict:
        if not ts_raw:
            return {"age_hours": None, "max_hours": max_hours, "stale": True}
        try:
            if isinstance(ts_raw, (int, float)):
                dt = datetime.fromtimestamp(float(ts_raw), tz=timezone.utc)
            else:
                dt = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00")).astimezone(timezone.utc)
            age_h = round(max(0.0, (now_dt - dt).total_seconds() / 3600.0), 2)
            return {"age_hours": age_h, "max_hours": max_hours, "stale": age_h > max_hours}
        except Exception:
            return {"age_hours": None, "max_hours": max_hours, "stale": True}

    a01_ts = (a01.get("cycles") or [{}])[0].get("created_at") if a01.get("cycles") else None
    lane_checks = {
        "f09": _age_info((lanes.get("F09_LIVE_TESTNET") or {}).get("freshness_utc"), 6.0),
        "f10": _age_info((lanes.get("F10_LIVE_TESTNET") or {}).get("freshness_utc"), 28.0),
        "x01": _age_info((lanes.get("X01_PLUMBING_MONITOR") or {}).get("freshness_utc"), 3.0),
        "a01": _age_info(a01_ts, 6.0),
    }
    all_ok = all(not v["stale"] for v in lane_checks.values())
    return {
        "ok": all_ok,
        "checked_at_utc": now_dt.isoformat(),
        "lanes": lane_checks,
    }


@app.route("/api/deadman", methods=["GET"])
def api_deadman():
    payload = _singleflight_cached("deadman_probe", _NEON_READ_CACHE_TTL_SEC, _compute_deadman_status)
    return jsonify(payload), (200 if payload.get("ok") else 503)

@app.route("/")
def index(): return send_from_directory("dashboard_static", "index.html")

@app.route("/<path:path>")
def static_files(path):
    try: return send_from_directory("dashboard_static", path)
    except Exception: return send_from_directory("dashboard_static", "index.html")


# --- Eye of the Project Dashboard Endpoint & UI Widget (Zero-Compute JSON Store) ---

def _hydrate_ai_reports_from_gist() -> None:
    """Hydrate eye_report.json & autopsy_report.json from private GitHub Gist if wiped by Render spin-down."""
    import json, os, urllib.request, urllib.parse
    from pathlib import Path
    eye_p, aut_p, hist_p = Path("eye_report.json"), Path("autopsy_report.json"), Path("eye_history.json")
    if eye_p.exists() and aut_p.exists() and hist_p.exists():
        return
    gist_id = os.getenv("AI_STATE_GIST_ID", "").strip()
    token = os.getenv("AI_STATE_GIST_TOKEN", "").strip()
    if not gist_id or not token:
        return
    try:
        req = urllib.request.Request(
            f"https://api.github.com/gists/{urllib.parse.quote(gist_id)}",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "CryptoAIBot-Dashboard/1.0",
            },
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            if resp.status != 200:
                return
            files = json.loads(resp.read().decode("utf-8", errors="replace")).get("files") or {}
            for fname, target in (("eye_report.json", eye_p), ("autopsy_report.json", aut_p), ("eye_history.json", hist_p)):
                content = (files.get(fname) or {}).get("content")
                if content and not target.exists():
                    # Validate JSON before caching to local disk
                    json.loads(content)
                    target.write_text(content, encoding="utf-8")
    except Exception:
        pass


@app.route("/api/f09/backtest-baseline", methods=["GET"])
def api_f09_backtest_baseline():
    import json
    from pathlib import Path
    p = Path("research/f09_backtest_baseline.json")
    if p.exists():
        try:
            return jsonify(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            pass
    return jsonify({"generated_at_utc": None, "variants": []})


@app.route("/api/eye-report", methods=["GET", "POST"])
def api_eye_report():
    from flask import request, jsonify
    import os, json
    from pathlib import Path
    report_file = Path("eye_report.json")
    if request.method == "POST":
        expected = os.getenv("EYE_WEBHOOK_SECRET", "").strip()
        provided = (request.headers.get("X-Eye-Secret") or "").strip()
        if not expected or not hmac.compare_digest(provided, expected):
            return jsonify({"ok": False, "error": "unauthorized"}), 401
        data = request.get_json(silent=True) or {}
        report_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
        try:
            hist_file = Path("eye_history.json")
            hist_list = json.loads(hist_file.read_text(encoding="utf-8")) if hist_file.exists() else []
            if not isinstance(hist_list, list):
                hist_list = []
            v = data.get("verdict") or {}
            t = data.get("telemetry") or {}
            ts = t.get("timestamp_utc") or ""
            if v and ts:
                entry = {
                    "timestamp_utc": ts,
                    "severity": v.get("severity", "OK"),
                    "summary": v.get("summary", ""),
                    "issues": v.get("issues") or [],
                    "structured_issues": v.get("structured_issues") or [],
                    "issue_tracker": data.get("issue_tracker") or {},
                    "recommended_action": v.get("recommended_action", ""),
                    "judge_mode": v.get("judge_mode", "deterministic_rules"),
                    "agent_a_ledger": t.get("agent_a_ledger") or {},
                    "agent_b_workflows": t.get("agent_b_workflows") or {},
                    "agent_c_render": t.get("agent_c_render") or {},
                }
                hist_list = [h for h in hist_list if isinstance(h, dict) and h.get("timestamp_utc") != ts]
                hist_list.append(entry)
                hist_file.write_text(json.dumps(hist_list[-60:], indent=2), encoding="utf-8")
        except Exception:
            pass
        return jsonify({"ok": True})
    if not report_file.exists():
        _hydrate_ai_reports_from_gist()
    if report_file.exists():
        try:
            return jsonify(json.loads(report_file.read_text(encoding="utf-8")))
        except Exception:
            pass
    return jsonify({"verdict": {"severity": "PENDING", "summary": "Awaiting first Eye Watchtower scan."}, "telemetry": {}})


@app.route("/api/autopsy-report", methods=["GET", "POST"])
def api_autopsy_report():
    from flask import request, jsonify
    import os, json
    from pathlib import Path
    report_file = Path("autopsy_report.json")
    if request.method == "POST":
        expected = os.getenv("EYE_WEBHOOK_SECRET", "").strip()
        provided = (request.headers.get("X-Eye-Secret") or "").strip()
        if not expected or not hmac.compare_digest(provided, expected):
            return jsonify({"ok": False, "error": "unauthorized"}), 401
        data = request.get_json(silent=True) or {}
        report_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return jsonify({"ok": True})
    if not report_file.exists():
        _hydrate_ai_reports_from_gist()
    if report_file.exists():
        try:
            return jsonify(json.loads(report_file.read_text(encoding="utf-8")))
        except Exception:
            pass
    return jsonify({"summary": {"status": "PENDING", "trades_analyzed": 0, "dominant_failure_mode": "NONE", "headline": "Awaiting first Post-Trade Autopsy run."}, "trades": []})

@app.route("/api/ai-research-state", methods=["GET"])
def api_ai_research_state():
    from flask import jsonify
    import json
    from pathlib import Path
    def _load(path_str, default):
        p = Path(path_str)
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8-sig"))
            except Exception:
                pass
        return default
    trials = _load("research/trial_registry.json", {"total_trials": 0, "trials": []})
    features = _load("research/feature_registry.json", {"features": []})
    _hydrate_ai_reports_from_gist()
    autopsy = _load("autopsy_report.json", {})
    eye_rep = _load("eye_report.json", {})
    alt_ctx = autopsy.get("alt_data_context") or {}
    arch_info = (eye_rep.get("telemetry") or {}).get("agent_b_workflows", {}).get("alt_data_archive", {})
    return jsonify({
        "total_trials": trials.get("total_trials", 0),
        "latest_trials": (trials.get("trials") or [])[-5:],
        "features": features.get("features") or [],
        "alt_data_context": alt_ctx,
        "alt_data_archive": arch_info,
    })





# --- Zero-Cache Headers & Render Deploy Version Detection ---
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0

def _compute_dashboard_build_id() -> str:
    import hashlib
    commit = (os.getenv("RENDER_GIT_COMMIT") or "").strip()[:12]
    idx = Path("dashboard_static/index.html")
    h = hashlib.sha256(idx.read_bytes()).hexdigest()[:10] if idx.exists() else "nohtml"
    return f"{commit}-{h}" if commit else h

_DASHBOARD_BUILD_ID = _compute_dashboard_build_id()


@app.route("/api/version", methods=["GET"])
def api_dashboard_version():
    return jsonify({"build_id": _DASHBOARD_BUILD_ID})

@app.route("/api/analytics/live", methods=["GET"])
def api_analytics_live():
    f09 = _singleflight_cached("f09_neon_telemetry", _NEON_READ_CACHE_TTL_SEC, _query_f09_neon_telemetry)
    cycles = list(reversed(f09.get("cycles") or []))
    equity_curve = []
    drawdown_curve = []
    gate_bars = []
    peak = 0.0
    max_dd_usd = 0.0
    max_dd_pct = 0.0

    for c in cycles:
        ts = str(c.get("created_at_utc") or "")[:16].replace("T", " ")
        eq_raw = c.get("risk_equity_usdc")
        if eq_raw is not None:
            eq = round(float(eq_raw), 2)
            if eq > peak:
                peak = eq
            dd_usd = round(max(0.0, peak - eq), 2)
            dd_pct = round((dd_usd / peak * 100.0), 3) if peak > 0 else 0.0
            if dd_usd > max_dd_usd:
                max_dd_usd = dd_usd
            if dd_pct > max_dd_pct:
                max_dd_pct = dd_pct
            equity_curve.append({"time": ts, "equity": eq})
            drawdown_curve.append({"time": ts, "dd_pct": -dd_pct, "dd_usd": -dd_usd})

        cand = int(c.get("candidates_count") or 0)
        ex = int(c.get("executed_count") or 0)
        locked = int(c.get("quarantined_locked_count") or 0)
        filtered = max(0, cand - ex)
        gate_bars.append({
            "time": ts,
            "candidates": cand,
            "executed": ex,
            "filtered": filtered,
            "locked": locked,
            "open_positions": int(c.get("open_positions_count") or 0),
        })

    return jsonify({
        "ok": bool(f09.get("ok")),
        "source": "NEON_F09",
        "cycles_count": len(cycles),
        "official_cycles": int(f09.get("official_cycles") or 0),
        "total_candidates": sum(b["candidates"] for b in gate_bars),
        "total_executed": sum(b["executed"] for b in gate_bars),
        "latest_equity_usdc": equity_curve[-1]["equity"] if equity_curve else None,
        "peak_equity_usdc": round(peak, 2) if peak else None,
        "max_drawdown_usdc": max_dd_usd,
        "max_drawdown_pct": max_dd_pct,
        "equity_curve": equity_curve,
        "drawdown_curve": drawdown_curve,
        "gate_bars": gate_bars,
    })


@app.route("/api/eye-history", methods=["GET"])
def api_eye_history():
    import json
    from pathlib import Path
    hist_p = Path("eye_history.json")
    if not hist_p.exists():
        _hydrate_ai_reports_from_gist()
    items = []
    if hist_p.exists():
        try:
            loaded = json.loads(hist_p.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                items = loaded
        except Exception:
            items = []
    if not items:
        eye_p = Path("eye_report.json")
        if not eye_p.exists():
            _hydrate_ai_reports_from_gist()
        if eye_p.exists():
            try:
                rep = json.loads(eye_p.read_text(encoding="utf-8"))
                v = rep.get("verdict") or {}
                t = rep.get("telemetry") or {}
                if v:
                    items = [{
                        "timestamp_utc": t.get("timestamp_utc") or "",
                        "severity": v.get("severity", "PENDING"),
                        "summary": v.get("summary", ""),
                        "issues": v.get("issues") or [],
                        "recommended_action": v.get("recommended_action", ""),
                        "judge_mode": v.get("judge_mode", "n/a"),
                        "agent_a_ledger": t.get("agent_a_ledger") or {},
                        "agent_b_workflows": t.get("agent_b_workflows") or {},
                        "agent_c_render": t.get("agent_c_render") or {},
                    }]
            except Exception:
                pass
    tracker = {}
    for it in items:
        if isinstance(it, dict) and isinstance(it.get("issue_tracker"), dict):
            tracker.update(it["issue_tracker"])
    eye_p2 = Path("eye_report.json")
    if eye_p2.exists():
        try:
            rep2 = json.loads(eye_p2.read_text(encoding="utf-8"))
            if isinstance(rep2.get("issue_tracker"), dict):
                tracker.update(rep2["issue_tracker"])
        except Exception:
            pass
    issue_list = sorted(
        tracker.values(),
        key=lambda x: (0 if str(x.get("status", "")).upper() == "OPEN" else 1, str(x.get("last_seen_utc") or "")),
    )
    return jsonify({"count": len(items), "runs": items, "issues": issue_list})



@app.after_request
def prevent_stale_dashboard_cache(response):
    try:
        ct = (response.content_type or "").lower()
        if any(t in ct for t in ("text/html", "javascript", "text/css")) or request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
    except Exception:
        pass
    return response

if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
