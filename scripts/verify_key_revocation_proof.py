"""Stage 7A: Non-destructive old Deribit Testnet credential revocation proof.

Prompts for the old exposed client_id and client_secret with visible '*' masking,
sends one read-only OAuth client_credentials probe to test.deribit.com, verifies
that Deribit explicitly rejects the credential (and not a parameter error), and
writes a secret-free evidence ZIP bundle.
"""
from __future__ import annotations

import hashlib
import json
try:
    import msvcrt
except ImportError:  # Linux / macOS CI runners
    msvcrt = None  # type: ignore[assignment]
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

TESTNET_AUTH_URL = "https://test.deribit.com/api/v2/public/auth"
OUT_DIR = Path(r"D:\Chrome downloads\chatgpt_downloads")
AUTH_REJECT_CODES = {13004, 13009, 13010, 13020, 13021, 13025}


def read_masked_secret(prompt_text: str) -> str:
    if not sys.stdin.isatty():
        raise RuntimeError("Interactive console required for masked credential entry.")
    while True:
        sys.stdout.write(prompt_text)
        sys.stdout.flush()
        chars: list[str] = []
        while True:
            ch = msvcrt.getwch()
            if ch in ("\r", "\n"):
                sys.stdout.write("\n")
                sys.stdout.flush()
                break
            if ch == "\x03":
                raise KeyboardInterrupt()
            if ch in ("\x08", "\x7f"):
                if chars:
                    chars.pop()
                    sys.stdout.write("\b \b")
                    sys.stdout.flush()
                continue
            if ch in ("\x00", "\xe0"):
                msvcrt.getwch()
                continue
            chars.append(ch)
            sys.stdout.write("*")
            sys.stdout.flush()
        val = "".join(chars).strip()
        if val:
            return val
        print("  [EMPTY] Input cannot be blank.")


def evaluate_auth_response(*, http_status: int, payload: dict, client_id_fingerprint: str) -> dict:
    ts = datetime.now(timezone.utc).isoformat()
    result_obj = payload.get("result")
    if isinstance(result_obj, dict) and result_obj.get("access_token"):
        return {
            "status": "CRITICAL_OLD_KEY_STILL_ACTIVE",
            "revoked_verified": False,
            "checked_at_utc": ts,
            "endpoint": TESTNET_AUTH_URL,
            "client_id_sha256_prefix": client_id_fingerprint,
            "http_status": http_status,
            "detail": "Deribit returned an access_token; credential is NOT revoked.",
        }
    err = payload.get("error")
    if not isinstance(err, dict):
        return {
            "status": "UNEXPECTED_RESPONSE_NOT_VERIFIED",
            "revoked_verified": False,
            "checked_at_utc": ts,
            "endpoint": TESTNET_AUTH_URL,
            "client_id_sha256_prefix": client_id_fingerprint,
            "http_status": http_status,
            "detail": "Response omitted standard JSON-RPC error object.",
        }
    code = err.get("code")
    msg = str(err.get("message") or "").strip()
    lower_msg = msg.lower()
    if code == -32602 or "invalid_params" in lower_msg:
        return {
            "status": "INVALID_PARAMS_NOT_REVOCATION_PROOF",
            "revoked_verified": False,
            "checked_at_utc": ts,
            "endpoint": TESTNET_AUTH_URL,
            "client_id_sha256_prefix": client_id_fingerprint,
            "http_status": http_status,
            "rpc_error_code": code,
            "rpc_error_message": msg[:120],
        }
    is_auth_denied = (
        code in AUTH_REJECT_CODES
        or any(tok in lower_msg for tok in ("invalid_credentials", "unauthorized", "revoked", "disabled", "not_found"))
    )
    return {
        "status": "PASS_OLD_KEY_AUTH_REJECTED" if is_auth_denied else "UNCLASSIFIED_ERROR_NOT_VERIFIED",
        "revoked_verified": bool(is_auth_denied),
        "checked_at_utc": ts,
        "endpoint": TESTNET_AUTH_URL,
        "client_id_sha256_prefix": client_id_fingerprint,
        "http_status": http_status,
        "rpc_error_code": code,
        "rpc_error_message": msg[:120],
    }


def probe_old_credential(client_id: str, client_secret: str) -> dict:
    fp = hashlib.sha256(f"deribit-testnet-client-id:{client_id}".encode("utf-8")).hexdigest()[:12]
    query = urllib.parse.urlencode({
        "grant_type": "client_credentials",
        "client_id": client_id,
        "client_secret": client_secret,
    })
    req = urllib.request.Request(f"{TESTNET_AUTH_URL}?{query}", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            http_status = int(resp.status)
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as http_err:
        http_status = int(http_err.code)
        raw = http_err.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"error": {"code": http_status, "message": raw[:120]}}
    return evaluate_auth_response(http_status=http_status, payload=body, client_id_fingerprint=fp)


def main() -> int:
    cid = read_masked_secret("Enter OLD exposed Deribit Testnet client_id [shows *]: ")
    csec = read_masked_secret("Enter OLD exposed Deribit Testnet client_secret [shows *]: ")
    try:
        report = probe_old_credential(cid, csec)
    finally:
        cid = ""
        csec = ""

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_zip = OUT_DIR / f"CryptoBot_Stage7A_OldKey_Revocation_Proof_{ts}.zip"
    res_json = json.dumps(report, indent=2, sort_keys=True) + "\n"
    res_txt = (
        f"CryptoBot Stage 7A Old Testnet Credential Revocation Proof\n"
        f"Status: {report['status']}\n"
        f"Revoked Verified: {report['revoked_verified']}\n"
        f"Checked UTC: {report['checked_at_utc']}\n"
        f"Client ID SHA-256 Prefix: {report['client_id_sha256_prefix']}\n"
        f"HTTP Status: {report['http_status']} | RPC Code: {report.get('rpc_error_code')} ({report.get('rpc_error_message')})\n"
        f"Raw Secrets Stored: False\n"
    )
    entries = {
        "Result.json": res_json.encode("utf-8"),
        "Result.txt": res_txt.encode("utf-8"),
    }
    manifest = "\n".join(f"{hashlib.sha256(b).hexdigest()}  {k}" for k, b in sorted(entries.items())) + "\n"
    entries["MANIFEST_SHA256.txt"] = manifest.encode("utf-8")
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for k, b in entries.items():
            zf.writestr(k, b)

    print(f"\nSTATUS: {report['status']}")
    print(f"PROOF_ZIP: {out_zip}")
    print(res_json)
    return 0 if report["revoked_verified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
