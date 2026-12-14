import json
import os
import certifi
import psycopg
import requests
from psycopg.rows import dict_row

os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("PGSSLROOTCERT", certifi.where())

BASELINE_QUERIES = {
    "D1_account_risk_snapshots": """
        SELECT account_id, source, to_timestamp(observed_at) AS ts, equity
        FROM account_risk_snapshots
        WHERE account_id='deribit_testnet_f09'
        ORDER BY observed_at DESC
        LIMIT 20;
    """,
    "D2_writer_snapshot_privileges": """
        SELECT has_table_privilege('cryptobot_writer','public.account_risk_snapshots','INSERT') AS can_insert_snapshot,
               has_table_privilege('cryptobot_writer','public.risk_capture_leases','UPDATE')   AS can_update_capture_lease;
    """,
}

def check_deribit_doge_readonly() -> dict:
    base = (os.getenv("DERIBIT_BASE_URL") or "https://test.deribit.com/api/v2").rstrip("/")
    cid = (os.getenv("DERIBIT_TESTNET_READONLY_CLIENT_ID") or "").strip()
    csec = (os.getenv("DERIBIT_TESTNET_READONLY_CLIENT_SECRET") or "").strip()
    if not cid or not csec:
        return {"error": "missing_readonly_deribit_creds"}

    auth = requests.get(
        f"{base}/public/auth",
        params={"grant_type": "client_credentials", "client_id": cid, "client_secret": csec},
        timeout=15,
    ).json()
    token = ((auth.get("result") or {}).get("access_token") or "").strip()
    if not token:
        return {"error": "auth_failed", "detail": auth.get("error")}

    headers = {"Authorization": f"Bearer {token}"}

    def rpc(method: str, params: dict):
        r = requests.get(f"{base}/{method}", params=params, headers=headers, timeout=15).json()
        return r.get("result") if "result" in r else {"error": r.get("error")}

    positions = rpc("private/get_positions", {"currency": "USDC", "kind": "future"})
    doge_pos = [p for p in (positions or []) if isinstance(p, dict) and p.get("instrument_name") == "DOGE_USDC-PERPETUAL"]
    open_orders = rpc("private/get_open_orders_by_instrument", {"instrument_name": "DOGE_USDC-PERPETUAL"})
    recent_trades = rpc("private/get_user_trades_by_instrument", {"instrument_name": "DOGE_USDC-PERPETUAL", "count": 10})
    order_state = rpc("private/get_order_state", {"order_id": "USDC-210049258304255413"})

    return {
        "doge_positions": doge_pos,
        "doge_open_orders": open_orders,
        "kb01_order_state": order_state,
        "doge_recent_trades": (recent_trades or {}).get("trades", recent_trades) if isinstance(recent_trades, dict) else recent_trades,
    }

def main() -> int:
    print("=== DERIBIT_DOGE_READONLY_STATE ===")
    print(json.dumps(check_deribit_doge_readonly(), indent=2, default=str))

    dsn = (
        os.getenv("EXECUTION_LEDGER_READONLY_DSN")
        or os.getenv("NEON_READONLY_DSN")
        or os.getenv("EXECUTION_LEDGER_DSN")
        or ""
    ).strip()
    if not dsn:
        raise RuntimeError("Missing Neon DSN")

    with psycopg.connect(dsn, sslmode="verify-full", autocommit=True, row_factory=dict_row) as conn:
        conn.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY;")
        role_row = conn.execute("SELECT current_user AS db_user;").fetchone()
        print(f"\n=== DB_ROLE: {role_row['db_user']} ===")
        for name, sql in BASELINE_QUERIES.items():
            rows = conn.execute(sql).fetchall()
            print(f"\n=== {name} (count={len(rows)}) ===")
            print(json.dumps(rows, indent=2, default=str))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
