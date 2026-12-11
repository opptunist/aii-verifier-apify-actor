"""End-to-end tests for Aii-Verifier Apify Actor, SHA-256 receipts, REST routes, and MCP server."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from starlette.testclient import TestClient

from aii_verifier.receipts_core import verify_records
from aii_verifier.service import audit_receipt_input, evaluate_batch
from src.main import create_http_app, main


class TestServiceAndReceipts(unittest.TestCase):
    def test_heterogeneous_batch_and_tamper_detection(self):
        items = [
            {
                "id": "rag-bad",
                "question": "What percentage is the middle stock band?",
                "evidence": "Low stocks are the bottom 30%, medium are the middle 40%, and high are the top 30%.",
                "answer": "30",
                "gold": "40",
            },
            {
                "id": "rag-good",
                "question": "What percentage is the middle stock band?",
                "evidence": "Low stocks are the bottom 30%, medium are the middle 40%, and high are the top 30%.",
                "answer": "40",
                "gold": "40",
            },
            {
                "id": "tool-bad-delta",
                "question": "What is the percent change from 480 to 612?",
                "tool": "finance",
                "args": {"kind": "percent_change", "old_value": 480, "new_value": 132},
            },
            {
                "id": "custom-tool-good",
                "question": "Book flight for 2 passengers on 2026-12-15",
                "tool": "book_flight",
                "args": {"depart_date": "2026-12-15", "passengers": 2},
                "dateKeys": ["depart_date"],
                "numericKeys": ["passengers"],
            },
        ]
        res = evaluate_batch(items, mode="auto", default_model_id="test-model", emit_receipts=True)
        summary = res["summary"]
        self.assertEqual(summary["total_items"], 4)
        self.assertEqual(summary["rag_items"], 2)
        self.assertEqual(summary["tool_items"], 2)
        self.assertEqual(summary["certified_count"], 2)
        self.assertEqual(summary["refused_count"], 2)
        self.assertEqual(summary["caught_containment_false_positives"], 1)
        self.assertTrue(summary["receipt_chain_ok"])

        self.assertEqual(res["results"][0]["status"], "AMBIGUOUS")
        self.assertEqual(res["results"][0]["better"], "40%")
        self.assertTrue(res["results"][0]["caught_containment_false_positive"])
        self.assertEqual(res["results"][1]["status"], "CERTIFIED")
        self.assertEqual(res["results"][2]["status"], "UNGROUNDED")
        self.assertEqual(res["results"][3]["status"], "CERTIFIED")

        receipts = res["receipts"]
        self.assertTrue(verify_records(receipts)["ok"])

        tampered = [dict(r) for r in receipts]
        tampered[1]["model_id"] = "evil-model"
        bad = audit_receipt_input(tampered)
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["first_failing_seq"], 1)

        reordered = [receipts[1], receipts[0]]
        bad_order = audit_receipt_input(reordered)
        self.assertFalse(bad_order["ok"])
        self.assertEqual(bad_order["first_failing_seq"], 0)


class TestApifyBatchActorRun(unittest.IsolatedAsyncioTestCase):
    async def test_local_actor_batch_run_pushes_dataset_and_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            kvs_dir = Path(tmp) / "key_value_stores" / "default"
            kvs_dir.mkdir(parents=True, exist_ok=True)
            input_payload = {
                "mode": "auto",
                "modelId": "ci-audit-model",
                "emitReceipts": True,
                "requireAllCertified": False,
                "items": [
                    {
                        "id": "demo-wrong-slot",
                        "question": "What percentage is the middle stock band?",
                        "evidence": "Low stocks are the bottom 30%, medium are the middle 40%, and high are the top 30%.",
                        "answer": "30",
                        "gold": "40",
                    },
                    {
                        "id": "demo-certified",
                        "question": "What percentage is the middle stock band?",
                        "evidence": "Low stocks are the bottom 30%, medium are the middle 40%, and high are the top 30%.",
                        "answer": "40",
                        "gold": "40",
                    },
                ],
            }
            (kvs_dir / "INPUT.json").write_text(json.dumps(input_payload), encoding="utf-8")

            env_patch = {
                "APIFY_LOCAL_STORAGE_DIR": tmp,
                "APIFY_DEFAULT_KEY_VALUE_STORE_ID": "default",
                "APIFY_DEFAULT_DATASET_ID": "default",
                "APIFY_META_ORIGIN": "API",
            }
            with patch.dict(os.environ, env_patch, clear=False):
                with patch("apify.Actor.charge", new_callable=AsyncMock) as mock_charge:
                    mock_charge.return_value = type("CR", (), {"charged_count": 1, "event_charge_limit_reached": False})()
                    with self.assertRaises(SystemExit) as exit_ctx:
                        await main()
                    self.assertEqual(exit_ctx.exception.code, 0)

                    events = [(c.args[0], c.kwargs.get("count", 1)) for c in mock_charge.call_args_list]
                    self.assertIn(("actor-start", 1), events)
                    self.assertIn(("item-verified", 2), events)

            output_file = kvs_dir / "OUTPUT"
            self.assertTrue(output_file.exists())
            output_data = json.loads(output_file.read_text(encoding="utf-8"))
            self.assertEqual(output_data["summary"]["total_items"], 2)
            self.assertEqual(output_data["summary"]["certified_count"], 1)
            self.assertEqual(output_data["summary"]["refused_count"], 1)
            self.assertTrue(output_data["summary"]["receipt_chain_ok"])

            ds_dir = Path(tmp) / "datasets" / "default"
            ds_files = sorted(
                p for p in ds_dir.glob("*.json") if not p.name.endswith("__metadata__.json")
            )
            self.assertEqual(len(ds_files), 2)

            # Verify emitted receipt chain can be audited back via a real fresh `python -m src.main` run.
            emitted_receipts = [json.loads(p.read_text(encoding="utf-8"))["receipt"] for p in ds_files]
            with tempfile.TemporaryDirectory() as tmp2:
                kvs_dir2 = Path(tmp2) / "key_value_stores" / "default"
                kvs_dir2.mkdir(parents=True, exist_ok=True)
                (kvs_dir2 / "INPUT.json").write_text(
                    json.dumps({"mode": "audit_receipts", "verifyReceiptChain": emitted_receipts}),
                    encoding="utf-8",
                )
                sub_env = dict(os.environ)
                sub_env["APIFY_LOCAL_STORAGE_DIR"] = tmp2
                sub_env["APIFY_DEFAULT_KEY_VALUE_STORE_ID"] = "default"
                sub_env["APIFY_DEFAULT_DATASET_ID"] = "default"
                sub_env["APIFY_META_ORIGIN"] = "API"
                proc = subprocess.run(
                    [sys.executable, "-m", "src.main"],
                    cwd=str(ROOT),
                    env=sub_env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
                audit_out = json.loads((kvs_dir2 / "OUTPUT").read_text(encoding="utf-8"))
                self.assertTrue(audit_out["receipt_audit"]["ok"])
                self.assertEqual(audit_out["receipt_audit"]["verified_count"], 2)


class TestHttpAndMcpStandbyServer(unittest.TestCase):
    def test_rest_and_mcp_streamable_http_endpoints(self):
        app = create_http_app()
        with patch("apify.Actor.charge", new_callable=AsyncMock) as mock_charge:
            mock_charge.return_value = type("CR", (), {"charged_count": 1, "event_charge_limit_reached": False})()
            with TestClient(app) as client:
                # 1. Standby readiness probe should succeed without charging.
                probe = client.get("/", headers={"x-apify-container-server-readiness-probe": "1"})
                self.assertEqual(probe.status_code, 200)
                self.assertTrue(probe.json()["readiness_probe"])
                mock_charge.assert_not_called()

                # 2. REST /api/verify with X-Actor-Request-ID attributes charge to caller request_id.
                r1 = client.post(
                    "/api/verify",
                    headers={"X-Actor-Request-ID": "req-rest-1"},
                    json={
                        "question": "What percentage is the middle stock band?",
                        "evidence": "Low 30%, medium is the middle 40%, high 30%.",
                        "answer": "30",
                    },
                )
                self.assertEqual(r1.status_code, 200)
                body1 = r1.json()
                self.assertEqual(body1["status"], "AMBIGUOUS")
                self.assertEqual(body1["better"], "40%")
                self.assertEqual(mock_charge.call_args.kwargs.get("request_id"), "req-rest-1")

                # 3. REST /api/verify-tool
                r2 = client.post(
                    "/api/verify-tool",
                    headers={"X-Actor-Request-ID": "req-rest-2"},
                    json={
                        "question": "Calculate percent change from 480 to 612",
                        "tool": "finance",
                        "args": {"kind": "percent_change", "old_value": 480, "new_value": 132},
                    },
                )
                self.assertEqual(r2.status_code, 200)
                self.assertEqual(r2.json()["status"], "UNGROUNDED")
                self.assertEqual(mock_charge.call_args.kwargs.get("request_id"), "req-rest-2")

                # 4. MCP Streamable HTTP /mcp handshake + tools/list + tools/call
                mcp_headers = {
                    "Accept": "application/json, text/event-stream",
                    "Content-Type": "application/json",
                    "X-Actor-Request-ID": "req-mcp-1",
                }
                init_resp = client.post(
                    "/mcp",
                    headers=mcp_headers,
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": {},
                            "clientInfo": {"name": "test-client", "version": "1.0"},
                        },
                    },
                )
                self.assertEqual(init_resp.status_code, 200)

                list_resp = client.post(
                    "/mcp",
                    headers=mcp_headers,
                    json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                )
                self.assertEqual(list_resp.status_code, 200)
                list_text = list_resp.text
                for tool_name in (
                    "verify_rag_answer",
                    "verify_tool_call_gate",
                    "audit_rag_batch",
                    "verify_receipt_chain",
                ):
                    self.assertIn(tool_name, list_text)

                call_resp = client.post(
                    "/mcp",
                    headers=mcp_headers,
                    json={
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {
                            "name": "verify_rag_answer",
                            "arguments": {
                                "question": "What percentage is the middle stock band?",
                                "evidence": "Low 30%, medium is the middle 40%, high 30%.",
                                "answer": "40",
                            },
                        },
                    },
                )
                self.assertEqual(call_resp.status_code, 200)
                self.assertIn("CERTIFIED", call_resp.text)
                self.assertEqual(mock_charge.call_args.kwargs.get("request_id"), "req-mcp-1")


if __name__ == "__main__":
    unittest.main()
