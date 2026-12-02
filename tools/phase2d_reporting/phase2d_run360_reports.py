"""Read-only Run #360 Phase 2D cost sensitivity and official checkpoint reporting."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

EXPERIMENT_ID = "PHASE2D-HARDENED-20260924-F08"
OBS_SHA256 = "96de62dc3afe400f73455aeb02f80a4554ab8f2d5e61cd984b0211cfb7e87909"
LEDGER_SHA256 = "9aff6b5f07aa4bdfef6d257c77dfbe0d66ef9f2f3597f77bcd7c1c55e2f01446"
CHECKPOINT_EVENT = "F08_CHECKPOINT_EVALUATED"
STOP_ATR = 2.5
CLEAN = {"TP", "SL", "EXPIRED"}
SCENARIOS = {
    "fee_only_0_06pct_each_side": 0.0012,
    "fee_plus_5bps_slippage_each_side": 0.0022,
}
REGIME_CUTOFFS = [0.456749443111475, 0.7998676866544822]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_hash(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise ValueError(f"{label} is missing: {path}")
    actual = sha256_file(path)
    if actual.lower() != expected.lower():
        raise ValueError(f"{label} SHA-256 mismatch: expected {expected}, got {actual}; refusing to report.")
    return actual


def number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}")
            records.append(record)
    return records


def load_regime(path: Path) -> dict[str, Any]:
    reference = json.loads(path.read_text(encoding="utf-8"))
    if reference.get("status") != "FROZEN_RECONSTRUCTED_REFERENCE":
        raise ValueError("Regime reference status mismatch")
    if reference.get("experiment_id") != EXPERIMENT_ID:
        raise ValueError("Regime reference experiment ID mismatch")
    cuts = reference.get("atr_pct_tercile_cutoffs")
    if not isinstance(cuts, list) or len(cuts) != 2:
        raise ValueError("Expected two frozen ATR% regime cutoffs")
    parsed = [number(x) for x in cuts]
    if any(x is None for x in parsed):
        raise ValueError("Regime cutoffs must be finite")
    if parsed[0] >= parsed[1]:
        raise ValueError("Regime cutoffs must be strictly increasing")
    if any(abs(float(parsed[i]) - REGIME_CUTOFFS[i]) > 1e-12 for i in range(2)):
        raise ValueError("Frozen regime cutoffs differ from the expected reference")
    return reference


def load_observations(path: Path, expected_sha256: str = OBS_SHA256):
    digest = verify_hash(path, expected_sha256, "Run #360 observations")
    raw = read_jsonl(path)
    type_counts = Counter()
    statuses = Counter()
    exclusions = Counter()
    eligible = []

    for index, row in enumerate(raw, 1):
        rtype = str(row.get("record_type", "<missing>"))
        type_counts[rtype] += 1
        if rtype != "observation":
            exclusions["non_observation_record"] += 1
            continue
        if row.get("experiment_id") != EXPERIMENT_ID:
            raise ValueError(f"Unexpected experiment ID at observation {index}")

        model = str(row.get("model", ""))
        status = str(row.get("status", ""))
        statuses[f"{model}:{status}"] += 1

        if model not in {"candidate", "production"}:
            exclusions["unknown_model"] += 1
            continue
        if status == "AMBIGUOUS" or row.get("net_r") is None:
            exclusions[f"ambiguous_or_null:{model}"] += 1
            continue
        if status not in CLEAN:
            exclusions[f"non_clean_status:{model}:{status}"] += 1
            continue

        entry, atr = number(row.get("entry")), number(row.get("atr"))
        gross, legacy_net = number(row.get("gross_r")), number(row.get("net_r"))
        open_time = number(row.get("open_time"))
        if None in (entry, atr, gross, legacy_net, open_time):
            exclusions[f"invalid_required_fields:{model}"] += 1
            continue
        if entry <= 0 or atr <= 0:
            exclusions[f"non_positive_entry_or_atr:{model}"] += 1
            continue
        if abs((gross - legacy_net) - 0.12) > 1e-6:
            exclusions[f"legacy_net_relation_mismatch:{model}"] += 1
            continue

        atr_fraction = atr / entry
        atr_pct = 100.0 * atr_fraction
        if not math.isfinite(atr_pct) or atr_pct <= 0:
            exclusions[f"invalid_atr_pct:{model}"] += 1
            continue

        item = {
            "id": row.get("id", ""),
            "observation_key": row.get("observation_key", ""),
            "model": model,
            "symbol": row.get("symbol", ""),
            "status": status,
            "signal": str(row.get("signal", "")).upper(),
            "open_time": int(open_time),
            "entry": entry,
            "atr": atr,
            "atr_pct": atr_pct,
            "gross_atr": gross,
            "legacy_net_atr": legacy_net,
        }
        for scenario, trip_cost_pct in SCENARIOS.items():
            cost_atr = trip_cost_pct / atr_fraction
            net_atr = gross - cost_atr
            item[f"{scenario}_cost_atr"] = cost_atr
            item[f"{scenario}_net_atr"] = net_atr
            item[f"{scenario}_true_r"] = net_atr / STOP_ATR
        eligible.append(item)

    metadata = {
        "source_file": path.name,
        "source_sha256": digest,
        "source_bytes": path.stat().st_size,
        "jsonl_record_count": len(raw),
        "record_type_counts": dict(type_counts),
        "model_status_counts": dict(statuses),
        "eligible_clean_resolved_count": len(eligible),
        "exclusion_counts": dict(exclusions),
    }

    # Strict counts for the authoritative Run #360 input, not for synthetic tests.
    if digest == OBS_SHA256:
        if len(raw) != 14749 or type_counts["observation"] != 14746 or type_counts["event"] != 3:
            raise ValueError("Run #360 observation line/record counts do not match the handover.")
        actual = Counter(r["model"] for r in eligible)
        if actual != Counter({"candidate": 2864, "production": 11858}):
            raise ValueError(f"Run #360 clean resolved counts differ from expectation: {dict(actual)}")
    return eligible, metadata


def load_checkpoints(path: Path, expected_sha256: str = LEDGER_SHA256):
    digest = verify_hash(path, expected_sha256, "Run #360 experiment ledger")
    raw = read_jsonl(path)
    by_blocks = {}
    event_counts = Counter()
    for row in raw:
        event = row.get("event")
        if event:
            event_counts[event] += 1
        if event != CHECKPOINT_EVENT:
            continue
        if row.get("experiment_id") != EXPERIMENT_ID:
            raise ValueError("Checkpoint experiment ID mismatch")
        blocks = int(row.get("checkpoint_blocks", -1))
        if blocks in by_blocks:
            raise ValueError(f"Duplicate official checkpoint for {blocks} blocks")
        for field in ("candidate_ci", "production_ci", "difference_ci"):
            interval = row.get(field)
            if not isinstance(interval, list) or len(interval) != 2:
                raise ValueError(f"Invalid checkpoint interval: {field}")
            if any(number(v) is None for v in interval):
                raise ValueError(f"Non-finite checkpoint interval: {field}")
        if not isinstance(row.get("coverage"), dict):
            raise ValueError("Official checkpoint lacks coverage metadata")
        by_blocks[blocks] = row

    if sorted(by_blocks) != [15, 20]:
        raise ValueError(f"Expected official C15 and C20 events; found {sorted(by_blocks)}")
    if digest == LEDGER_SHA256 and (len(raw) != 72 or event_counts[CHECKPOINT_EVENT] != 2):
        raise ValueError("Run #360 experiment ledger counts differ from the handover")

    metadata = {
        "source_file": path.name,
        "source_sha256": digest,
        "source_bytes": path.stat().st_size,
        "jsonl_record_count": len(raw),
        "event_counts": dict(event_counts),
    }
    return [by_blocks[15], by_blocks[20]], metadata


def summarize_costs(rows, obs_meta, regime):
    cut1, cut2 = [float(x) for x in regime["atr_pct_tercile_cutoffs"]]
    for row in rows:
        row["atr_regime"] = "LOW" if row["atr_pct"] < cut1 else ("MID" if row["atr_pct"] < cut2 else "HIGH")

    models = {}
    for model in ("candidate", "production"):
        selected = [r for r in rows if r["model"] == model]
        scenarios = {}
        for scenario, trip_cost in SCENARIOS.items():
            scenarios[scenario] = {
                "round_trip_cost_pct": 100.0 * trip_cost,
                "mean_cost_atr": mean([r[f"{scenario}_cost_atr"] for r in selected]),
                "mean_net_atr": mean([r[f"{scenario}_net_atr"] for r in selected]),
                "mean_true_r": mean([r[f"{scenario}_true_r"] for r in selected]),
            }
        regimes = {}
        for name in ("LOW", "MID", "HIGH"):
            group = [r for r in selected if r["atr_regime"] == name]
            regimes[name] = {
                "n": len(group),
                "mean_atr_pct": mean([r["atr_pct"] for r in group]),
                "legacy_net_atr_mean": mean([r["legacy_net_atr"] for r in group]),
                "scenarios": {
                    sc: {
                        "mean_net_atr": mean([r[f"{sc}_net_atr"] for r in group]),
                        "mean_true_r": mean([r[f"{sc}_true_r"] for r in group]),
                    } for sc in SCENARIOS
                },
            }
        models[model] = {
            "n_clean_resolved": len(selected),
            "legacy_net_atr_mean": mean([r["legacy_net_atr"] for r in selected]),
            "gross_atr_mean": mean([r["gross_atr"] for r in selected]),
            "median_atr_pct": median([r["atr_pct"] for r in selected]),
            "scenarios": scenarios,
            "by_frozen_atr_regime": regimes,
        }

    return {
        "report_type": "Descriptive cost sensitivity; not a promotion gate",
        "experiment_id": EXPERIMENT_ID,
        "source": obs_meta,
        "units": "gross_r/net_r are ATR multiples; true risk-R = net ATR / 2.5 ATR stop distance",
        "cost_assumptions": {
            "fee_only_0_06pct_each_side": "0.06% fee per side; 0.12% round trip",
            "fee_plus_5bps_slippage_each_side": "0.06% fee plus 5 bps slippage per side; 0.22% round trip",
            "warning": "Assumptions only; not actual venue fees, fills, or P&L.",
        },
        "regime_reference": {
            "status": regime["status"],
            "cutoffs_percentage_points": [cut1, cut2],
            "warning": "Descriptive grouping only. F08 gate and stored ledgers remain unchanged.",
        },
        "models": models,
    }


def checkpoint_report(events, metadata):
    checkpoints = []
    for event in events:
        intervals = {}
        for field, label in (
            ("candidate_ci", "candidate"),
            ("production_ci", "production"),
            ("difference_ci", "candidate_minus_production"),
        ):
            values = [float(x) for x in event[field]]
            intervals[label] = {
                "ci_net_atr": values,
                "ci_true_r": [x / STOP_ATR for x in values],
            }
        checkpoints.append({
            "checkpoint_blocks": int(event["checkpoint_blocks"]),
            "decision": event["decision"],
            "timestamp": event.get("timestamp"),
            "cutoff_resolved_at": event.get("cutoff_resolved_at"),
            "paired_blocks": event.get("paired_blocks"),
            "candidate_clean_n": event.get("candidate_clean_n"),
            "production_clean_n": event.get("production_clean_n"),
            "bootstrap_rounds": event.get("bootstrap_rounds"),
            "bootstrap_seed": event.get("bootstrap_seed"),
            "confidence_level": event.get("confidence_level"),
            "alpha_spent_this_look": event.get("alpha_spent_this_look"),
            "candidate_profitable": event.get("candidate_profitable"),
            "candidate_beats_production": event.get("candidate_beats_production"),
            "early_harm": event.get("early_harm"),
            "coverage": event["coverage"],
            "intervals": intervals,
            "warning": "Stored official checkpoint event; this tool does not recompute bootstrap results.",
        })
    return {
        "report_type": "Read-only extraction of official fixed checkpoints",
        "experiment_id": EXPERIMENT_ID,
        "source": metadata,
        "checkpoints": checkpoints,
    }


def safe_report_dir(root: Path, output: Path) -> Path:
    reports_root = (root / "reports").resolve()
    target = output.resolve()
    try:
        target.relative_to(reports_root)
    except ValueError as exc:
        raise ValueError(f"Report output must be under {reports_root}") from exc
    return target


def f(value):
    return "n/a" if value is None else f"{float(value):+.4f}"


def write_reports(root: Path):
    obs_path = root / "evidence" / "phase2d" / "run360" / "phase2d_observations.jsonl"
    ledger_path = root / "evidence" / "phase2d" / "run360" / "experiment_ledger.jsonl"
    regime_path = root / "phase2d_regime_reference.json"
    output_dir = safe_report_dir(root, root / "reports" / "phase2d_run360")

    # Validate all three input sources before writing any report.
    rows, obs_meta = load_observations(obs_path)
    events, ledger_meta = load_checkpoints(ledger_path)
    regime = load_regime(regime_path)
    cost = summarize_costs(rows, obs_meta, regime)
    checkpoints = checkpoint_report(events, ledger_meta)

    names = [
        "phase2d_run360_cost_sensitivity.json",
        "phase2d_run360_cost_sensitivity.md",
        "phase2d_run360_cost_sensitivity.csv",
        "phase2d_run360_official_checkpoints.json",
        "phase2d_run360_official_checkpoints.md",
    ]
    for name in names:
        if (output_dir / name).exists():
            raise FileExistsError(f"Refusing to overwrite report: {output_dir / name}")

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / names[0]).write_text(json.dumps(cost, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    lines = [
        "# Phase 2D Run #360 — cost sensitivity", "",
        f"- Experiment: `{EXPERIMENT_ID}`",
        f"- Input observations SHA-256: `{obs_meta['source_sha256']}`",
        f"- Clean resolved observations: {len(rows):,}",
        f"- Frozen ATR% cutoff points: {cut1 if (cut1 := regime['atr_pct_tercile_cutoffs'][0]) else cut1}, {regime['atr_pct_tercile_cutoffs'][1]}",
        "- Descriptive assumptions only; this is not actual execution P&L or a promotion gate.",
        "- Legacy `net_r` is treated as an ATR multiple; true risk-R is net ATR / 2.5.", "",
        "## Overall model summary", "",
        "| Model | Clean n | Legacy net ATR mean | Median ATR% | Fee-only net ATR (true R) | Fee + slip net ATR (true R) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model in ("candidate", "production"):
        data = cost["models"][model]
        fee = data["scenarios"]["fee_only_0_06pct_each_side"]
        slip = data["scenarios"]["fee_plus_5bps_slippage_each_side"]
        lines.append(
            f"| {model} | {data['n_clean_resolved']:,} | {f(data['legacy_net_atr_mean'])} "
            f"| {data['median_atr_pct']:.4f}% | {f(fee['mean_net_atr'])} ({f(fee['mean_true_r'])}) "
            f"| {f(slip['mean_net_atr'])} ({f(slip['mean_true_r'])}) |"
        )
    lines += ["", "## Frozen regime breakdown (descriptive only)", "",
        "| Model | Regime | n | Mean ATR% | Legacy net ATR | Fee-only net ATR (true R) | Fee + slip net ATR (true R) |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for model in ("candidate", "production"):
        for regime_name in ("LOW", "MID", "HIGH"):
            g = cost["models"][model]["by_frozen_atr_regime"][regime_name]
            fee = g["scenarios"]["fee_only_0_06pct_each_side"]
            slip = g["scenarios"]["fee_plus_5bps_slippage_each_side"]
            atr_pct = "n/a" if g["mean_atr_pct"] is None else f"{g['mean_atr_pct']:.4f}%"
            lines.append(
                f"| {model} | {regime_name} | {g['n']:,} | {atr_pct} "
                f"| {f(g['legacy_net_atr_mean'])} | {f(fee['mean_net_atr'])} ({f(fee['mean_true_r'])}) "
                f"| {f(slip['mean_net_atr'])} ({f(slip['mean_true_r'])}) |"
            )
    lines += ["", "## Cost assumptions and limitations", "",
        "Fee-only: 0.06% per side (0.12% round trip). Fee plus slippage: 0.06% fee + 5 bps slippage per side (0.22% round trip).",
        "These are sensitivities, not recorded venue fees or actual fills. No trimming or winsorization was applied.",
        "Ambiguous/unresolved outcomes and invalid required fields were excluded. Frozen regimes are descriptive only.", ""]
    (output_dir / names[1]).write_text("\n".join(lines), encoding="utf-8", newline="\n")

    csv_fields = ["id", "observation_key", "model", "symbol", "status", "signal", "open_time",
        "entry", "atr", "atr_pct", "atr_regime", "gross_atr", "legacy_net_atr"]
    for scenario in SCENARIOS:
        csv_fields += [f"{scenario}_cost_atr", f"{scenario}_net_atr", f"{scenario}_true_r"]
    with (output_dir / names[2]).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    (output_dir / names[3]).write_text(json.dumps(checkpoints, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    checkpoint_lines = [
        "# Phase 2D Run #360 — official checkpoint events", "",
        f"- Input experiment ledger SHA-256: `{ledger_meta['source_sha256']}`",
        "- Reads the official stored events. It does not recompute bootstrap results.",
        "- Original interval endpoints are net ATR; true risk-R endpoints equal net ATR / 2.5.", "",
    ]
    for event in checkpoints["checkpoints"]:
        checkpoint_lines += [
            f"## C{event['checkpoint_blocks']} — {event['decision']}", "",
            f"- Cutoff resolved: `{event['cutoff_resolved_at']}`",
            f"- Paired blocks: {event['paired_blocks']}; candidate clean n: {event['candidate_clean_n']}; production clean n: {event['production_clean_n']}",
            f"- Bootstrap rounds: {event['bootstrap_rounds']}; seed: {event['bootstrap_seed']}; confidence: {event['confidence_level']}; alpha spent: {event['alpha_spent_this_look']}",
            f"- Coverage ready: `{event['coverage'].get('ready')}`", "",
            "| Interval | Net ATR CI | True risk-R CI |", "|---|---:|---:|",
        ]
        for label in ("candidate", "production", "candidate_minus_production"):
            interval = event["intervals"][label]
            a, b = interval["ci_net_atr"]
            c, d = interval["ci_true_r"]
            checkpoint_lines.append(f"| {label} | [{a:+.6f}, {b:+.6f}] | [{c:+.6f}, {d:+.6f}] |")
        checkpoint_lines.append("")
    (output_dir / names[4]).write_text("\n".join(checkpoint_lines), encoding="utf-8", newline="\n")

    return {
        "output_directory": str(output_dir),
        "observation_source_sha256": obs_meta["source_sha256"],
        "ledger_source_sha256": ledger_meta["source_sha256"],
        "jsonl_record_count": obs_meta["jsonl_record_count"],
        "clean_resolved_count": len(rows),
        "candidate_count": cost["models"]["candidate"]["n_clean_resolved"],
        "production_count": cost["models"]["production"]["n_clean_resolved"],
        "checkpoints": [
            {"blocks": c["checkpoint_blocks"], "decision": c["decision"],
             "coverage_ready": c["coverage"].get("ready")}
            for c in checkpoints["checkpoints"]
        ],
        "outputs": [str(output_dir / name) for name in names],
    }


def main():
    root = Path(__file__).resolve().parents[2]
    print(json.dumps(write_reports(root), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())