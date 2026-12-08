from pathlib import Path
import unittest


ROOT = Path(__file__).parents[1]


class TestPaperExecutionWorkflow(unittest.TestCase):
    def test_paper_workflow_is_explicitly_paper_only(self):
        workflow = (
            ROOT / ".github" / "workflows" / "paper_execution.yml"
        ).read_text(encoding="utf-8")

        self.assertNotIn("cron: '9 * * * *'", workflow)
        self.assertIn("workflow_dispatch:", workflow)
        self.assertNotIn("cron: '9,24,39,54 * * * *'", workflow)
        self.assertIn("python paper_execution_v2.py", workflow)
        self.assertIn("[[ ! -s paper_state_v2.json ]]", workflow)
        self.assertIn("Stage 2E v2 did not write paper_state_v2.json", workflow)
        self.assertIn("schema_version", workflow)
        self.assertIn("policy_version", workflow)
        self.assertIn("execution_mode", workflow)
        self.assertIn("if [[ ! -f paper_events_v2.jsonl ]]; then", workflow)
        self.assertIn(": > paper_events_v2.jsonl", workflow)
        self.assertIn("git add -f paper_state_v2.json paper_events_v2.jsonl", workflow)
        self.assertIn("Stage 2E state/ledger are persisted and unchanged.", workflow)
        self.assertNotIn("2>/dev/null || true", workflow)
        self.assertIn("permissions:\n  contents: write", workflow)
        self.assertNotIn("deribit", workflow.lower())
        self.assertNotIn("execute_trade", workflow)
        self.assertNotIn("place_market_order", workflow)
        self.assertNotIn("DERIBIT_", workflow)


if __name__ == "__main__":
    unittest.main()

