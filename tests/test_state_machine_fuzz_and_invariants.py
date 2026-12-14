import ast
import pathlib
import pytest

from execution_storage import ExecutionLedger
from exchange_reliability import CircuitBreaker
from deribit_execution_gateway import ExecutionGatewayBlocked, create_deribit_execution_gateway


class _FakeDeribitExchange:
    allow_mutations = True
    base = "https://test.deribit.com/api/v2"

    def __init__(self) -> None:
        self.open_orders: list[dict] = []

    def get_all_open_orders(self) -> list[dict]:
        return list(self.open_orders)

    def get_user_trades_by_order(self, order_id: str, **kwargs) -> list[dict]:
        return []


def test_ast_in_memory_gateway_restricted_to_canary_oob_path():
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    offenders: list[str] = []
    for py_file in repo_root.rglob("*.py"):
        if "tests" in py_file.parts or ".venv" in py_file.parts or ".git" in py_file.parts:
            continue
        raw = py_file.read_bytes()
        if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
            continue
        try:
            text = raw.decode("utf-8-sig")
            tree = ast.parse(text, filename=str(py_file))
        except (UnicodeDecodeError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func_name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
                if func_name == "ExecutionLedger" and node.args:
                    first = node.args[0]
                    if isinstance(first, ast.Constant) and first.value == ":memory:":
                        if py_file.name not in {"run_f09_canary.py", "run_f09_testnet_live.py"}:
                            offenders.append(f"{py_file.relative_to(repo_root)}:{node.lineno}")
    assert offenders == [], f"Unexpected :memory: ExecutionLedger usage outside run_f09_canary.py: {offenders}"


def test_pre_entry_guard_blocks_when_unlinked_reduce_only_order_open():
    ledger = ExecutionLedger(":memory:")
    breaker = CircuitBreaker()
    gw = create_deribit_execution_gateway(
        ledger, breaker, account_id="deribit_testnet_f09", owner_id="test-orphan", ttl_seconds=120.0
    )
    ex = _FakeDeribitExchange()
    ex.open_orders = [{
        "order_id": "USDC-SLMS-ORPHAN-1",
        "instrument_name": "DOGE_USDC-PERPETUAL",
        "reduce_only": True,
        "order_state": "untriggered",
    }]
    gw.bind_exchange_client(ex)
    try:
        with pytest.raises(ExecutionGatewayBlocked, match="Unlinked open reduce-only order"):
            gw.submit_order(
                "/private/buy",
                {"instrument_name": "DOGE_USDC-PERPETUAL", "amount": 10.0, "label": "f09e_test_orphan_blk"},
                lambda: {"order": {"order_id": "should-not-submit"}},
            )
    finally:
        gw.close()
