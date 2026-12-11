"""Dual-mode Apify Actor & Hosted MCP Server for Aii-Verifier.

Runs cleanly in two modes:
1. Standard Apify Actor run (`apify call` / Console Start / API run):
   Verifies batches of RAG outputs, tool-call arguments, or SHA-256 receipt chains,
   pushes structured verdicts to the default Dataset, writes `OUTPUT` to Key-Value Store,
   and charges Pay-Per-Event usage via `Actor.charge`.
2. Standby / Server Actor & Hosted MCP (`/mcp` + REST `/api/verify`, `/api/verify-tool`):
   Serves Streamable HTTP MCP tools and JSON REST endpoints on `ACTOR_WEB_SERVER_PORT` /
   `ACTOR_STANDBY_PORT` (default 4321), handles Apify readiness probes on `GET /`, and
   attributes Pay-Per-Event charges to each caller via `X-Actor-Request-ID`.
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import uvicorn
from apify import Actor
from fastmcp import FastMCP
from fastmcp.server.dependencies import get_http_headers
from starlette.requests import Request
from starlette.responses import JSONResponse

from aii_verifier.receipts_core import GENESIS
from aii_verifier.service import (
    audit_receipt_input,
    evaluate_batch,
    evaluate_rag_item,
    evaluate_tool_item,
)


def _current_request_id() -> Optional[str]:
    """Read X-Actor-Request-ID from the current HTTP/MCP request if available."""
    try:
        headers = get_http_headers() or {}
    except Exception:
        return None
    for key, val in headers.items():
        if key.lower() == "x-actor-request-id" and val:
            return str(val).strip()
    return None


def _request_id_from_starlette(request: Request) -> Optional[str]:
    val = request.headers.get("x-actor-request-id") or request.headers.get("X-Actor-Request-ID")
    return val.strip() if val else None


async def _charge_event(
    event_name: str,
    *,
    count: int = 1,
    request_id: Optional[str] = None,
    suffix: Optional[str] = None,
) -> Dict[str, Any]:
    """Record a Pay-Per-Event charge when running inside Apify Actor / Standby context."""
    if count <= 0:
        return {"event": event_name, "requested": 0, "charged": 0}
    idem_key: Optional[str] = None
    if request_id:
        idem_key = f"{request_id}:{event_name}" if suffix is None else f"{request_id}:{event_name}:{suffix}"
    result = await Actor.charge(
        event_name,
        count=count,
        idempotency_key=idem_key,
        request_id=request_id,
    )
    charged = getattr(result, "charged_count", count)
    limit_reached = bool(getattr(result, "event_charge_limit_reached", False))
    return {
        "event": event_name,
        "requested": count,
        "charged": charged,
        "limit_reached": limit_reached,
    }


def build_mcp_server() -> FastMCP:
    """Create the FastMCP server with Aii-Verifier grounding, tool-gate, and receipt tools."""
    mcp = FastMCP(
        name="Aii-Verifier Grounding & Tool-Call Gate",
        instructions=(
            "Deterministic fail-closed RAG sufficiency verifier, pre-execution tool-call "
            "provenance gate, and SHA-256 hash-chained audit receipt verifier."
        ),
    )

    @mcp.tool()
    async def verify_rag_answer(
        question: str,
        evidence: str,
        answer: str,
        model_id: str = "rag-under-test",
        gold: Optional[str] = None,
        prev_hash: Optional[str] = None,
        seq: int = 0,
    ) -> Dict[str, Any]:
        """Verify whether `answer` is strictly supported by `evidence` for `question`.

        Rejects wrong-slot numbers/dates (`AMBIGUOUS`), verbatim prompt echoes (`ECHO`), and
        ungrounded values (`ABSENT`). Returns `CERTIFIED` only when uniquely bound, plus a
        naive substring containment comparison and SHA-256 hash-chained receipt.
        """
        req_id = _current_request_id()
        result = evaluate_rag_item(
            question=question,
            evidence=evidence,
            answer=answer,
            gold=gold,
            has_gold=gold is not None,
            model_id=model_id,
            emit_receipt=True,
            seq=seq,
            prev_hash=prev_hash or GENESIS,
        )
        result["billing"] = await _charge_event("item-verified", count=1, request_id=req_id)
        return result

    @mcp.tool()
    async def verify_tool_call_gate(
        question: str,
        tool: str,
        args: Dict[str, Any],
        numeric_keys: Optional[List[str]] = None,
        date_keys: Optional[List[str]] = None,
        literal_keys: Optional[List[str]] = None,
        model_id: str = "agent-under-test",
    ) -> Dict[str, Any]:
        """Validate tool selection and argument provenance before executing a downstream tool call.

        Fails closed with `WRONG_TOOL`, `UNGROUNDED`, or `INVALID_ARGS` when an agent hallucinates
        dates, numbers, computed deltas, overflow repeat counts, or mismatched tool names.
        """
        req_id = _current_request_id()
        result = evaluate_tool_item(
            question=question,
            tool=tool,
            args=args,
            numeric_keys=numeric_keys or (),
            date_keys=date_keys or (),
            literal_keys=literal_keys or (),
            model_id=model_id,
            emit_receipt=True,
        )
        result["billing"] = await _charge_event("tool-verified", count=1, request_id=req_id)
        return result

    @mcp.tool()
    async def audit_rag_batch(
        items: List[Dict[str, Any]],
        model_id: str = "rag-under-test",
    ) -> Dict[str, Any]:
        """Audit a batch of `{question, evidence, answer, gold?}` rows or tool calls.

        Returns overall certification rate, how many wrong answers naive substring containment
        would have falsely certified, per-item verdicts, and a verified SHA-256 receipt chain.
        """
        if not isinstance(items, list) or not items:
            raise ValueError("items must be a non-empty list of objects")
        req_id = _current_request_id()
        audit = evaluate_batch(items, mode="auto", default_model_id=model_id, emit_receipts=True)
        rag_n = audit["summary"]["rag_items"]
        tool_n = audit["summary"]["tool_items"]
        charges: List[Dict[str, Any]] = []
        if rag_n > 0:
            charges.append(
                await _charge_event("item-verified", count=rag_n, request_id=req_id, suffix="rag")
            )
        if tool_n > 0:
            charges.append(
                await _charge_event("tool-verified", count=tool_n, request_id=req_id, suffix="tool")
            )
        audit["billing"] = charges
        return audit

    @mcp.tool()
    async def verify_receipt_chain(records: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Cryptographically verify a sequence of Aii-Verifier SHA-256 receipt records.

        Detects record tampering, field edits, sequence gaps, deletions, or reordering and
        pinpoints the exact first failing `seq`.
        """
        req_id = _current_request_id()
        verdict = audit_receipt_input(records)
        verdict["billing"] = await _charge_event("receipt-audited", count=1, request_id=req_id)
        return verdict

    @mcp.custom_route("/", methods=["GET"])
    async def root_health(request: Request) -> JSONResponse:
        # Handle Apify Standby container readiness probe cleanly with zero charge.
        is_probe = "x-apify-container-server-readiness-probe" in {
            k.lower() for k in request.headers.keys()
        }
        return JSONResponse(
            {
                "status": "ok",
                "service": "aii-rag-grounding-verifier",
                "mcp_path": "/mcp",
                "readiness_probe": is_probe,
                "endpoints": ["GET /health", "POST /api/verify", "POST /api/verify-tool", "POST /mcp"],
            },
            status_code=200,
        )

    @mcp.custom_route("/health", methods=["GET"])
    async def health(_request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "service": "aii-rag-grounding-verifier"}, status_code=200)

    @mcp.custom_route("/api/verify", methods=["POST"])
    async def api_verify(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "invalid JSON request body"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "request body must be a JSON object"}, status_code=400)

        req_id = _request_id_from_starlette(request)
        if isinstance(body.get("items"), list):
            audit = evaluate_batch(
                body["items"],
                mode=str(body.get("mode", "auto") or "auto"),
                default_model_id=str(body.get("model_id", "rag-under-test") or "rag-under-test"),
                emit_receipts=bool(body.get("emit_receipts", True)),
            )
            rag_n = audit["summary"]["rag_items"]
            tool_n = audit["summary"]["tool_items"]
            charges = []
            if rag_n > 0:
                charges.append(
                    await _charge_event("item-verified", count=rag_n, request_id=req_id, suffix="rag")
                )
            if tool_n > 0:
                charges.append(
                    await _charge_event("tool-verified", count=tool_n, request_id=req_id, suffix="tool")
                )
            audit["billing"] = charges
            return JSONResponse(audit, status_code=200)

        result = evaluate_rag_item(
            question=str(body.get("question", "") or ""),
            evidence=str(body.get("evidence", "") or ""),
            answer=str(body.get("answer", "") or ""),
            gold=body.get("gold"),
            has_gold="gold" in body,
            model_id=str(body.get("model_id", "rag-under-test") or "rag-under-test"),
            emit_receipt=bool(body.get("emit_receipt", True)),
            seq=int(body.get("seq", 0) or 0),
            prev_hash=str(body.get("prev_hash") or GENESIS),
        )
        result["billing"] = await _charge_event("item-verified", count=1, request_id=req_id)
        return JSONResponse(result, status_code=200)

    @mcp.custom_route("/api/verify-tool", methods=["POST"])
    async def api_verify_tool(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "invalid JSON request body"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "request body must be a JSON object"}, status_code=400)

        req_id = _request_id_from_starlette(request)
        result = evaluate_tool_item(
            question=str(body.get("question", "") or ""),
            tool=str(body.get("tool", "") or ""),
            args=body.get("args"),
            numeric_keys=body.get("numeric_keys") or body.get("numericKeys") or (),
            date_keys=body.get("date_keys") or body.get("dateKeys") or (),
            literal_keys=body.get("literal_keys") or body.get("literalKeys") or (),
            model_id=str(body.get("model_id", "agent-under-test") or "agent-under-test"),
            emit_receipt=bool(body.get("emit_receipt", True)),
        )
        result["billing"] = await _charge_event("tool-verified", count=1, request_id=req_id)
        return JSONResponse(result, status_code=200)

    return mcp


def create_http_app():
    """Return the Starlette/ASGI app serving `/mcp` (Streamable HTTP) and REST routes."""
    server = build_mcp_server()
    return server.http_app(path="/mcp", stateless_http=True, transport="http")


async def run_batch_mode(actor_input: Dict[str, Any]) -> Dict[str, Any]:
    """Execute a standard batch Apify Actor verification or receipt-audit run."""
    mode = str(actor_input.get("mode", "auto") or "auto").strip()
    model_id = str(actor_input.get("modelId", "rag-under-test") or "rag-under-test").strip()
    emit_receipts = bool(actor_input.get("emitReceipts", True))
    require_all_certified = bool(actor_input.get("requireAllCertified", False))

    await _charge_event("actor-start", count=1)

    if mode == "audit_receipts" or (
        actor_input.get("verifyReceiptChain") is not None and not actor_input.get("items")
    ):
        chain_payload = actor_input.get("verifyReceiptChain")
        chain_result = audit_receipt_input(chain_payload)
        await _charge_event("receipt-audited", count=1)
        output_doc = {"mode": "audit_receipts", "receipt_audit": chain_result}
        await Actor.push_data([{"kind": "receipt_audit", **chain_result}])
        await Actor.set_value("OUTPUT", output_doc)
        status_msg = (
            f"Receipt chain verified cleanly ({chain_result.get('verified_count')} records)."
            if chain_result.get("ok")
            else f"Receipt chain FAILED at seq {chain_result.get('first_failing_seq')}: "
            f"{chain_result.get('reason')}"
        )
        await Actor.set_status_message(status_msg)
        return output_doc

    items = actor_input.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("Input must include a non-empty `items` array or `verifyReceiptChain` payload.")

    evaluation = evaluate_batch(
        items,
        mode=mode,
        default_model_id=model_id,
        emit_receipts=emit_receipts,
    )
    summary = evaluation["summary"]

    rag_count = summary["rag_items"]
    tool_count = summary["tool_items"]
    if rag_count > 0:
        await _charge_event("item-verified", count=rag_count, suffix="batch-rag")
    if tool_count > 0:
        await _charge_event("tool-verified", count=tool_count, suffix="batch-tool")

    chain_audit = None
    if actor_input.get("verifyReceiptChain") is not None:
        chain_audit = audit_receipt_input(actor_input["verifyReceiptChain"])
        await _charge_event("receipt-audited", count=1)

    await Actor.push_data(evaluation["results"])
    output_doc: Dict[str, Any] = {
        "mode": mode,
        "summary": summary,
        "chain_verification": evaluation["chain_verification"],
    }
    if chain_audit is not None:
        output_doc["external_receipt_audit"] = chain_audit

    await Actor.set_value("OUTPUT", output_doc)
    await Actor.set_status_message(
        f"Verified {summary['total_items']} items: "
        f"{summary['certified_count']} CERTIFIED, {summary['refused_count']} REFUSED "
        f"(caught {summary['caught_containment_false_positives']} naive-containment false positives)."
    )

    if require_all_certified and summary["refused_count"] > 0:
        await Actor.fail(
            status_message=(
                f"Fail-closed gate rejected {summary['refused_count']} of "
                f"{summary['total_items']} items."
            )
        )
    return output_doc


async def run_standby_server() -> None:
    """Launch the ASGI server for Apify Standby / MCP requests."""
    port = int(
        os.environ.get("ACTOR_STANDBY_PORT")
        or os.environ.get("ACTOR_WEB_SERVER_PORT")
        or getattr(Actor.configuration, "web_server_port", 4321)
        or 4321
    )
    Actor.log.info(f"Starting Aii-Verifier Standby & MCP server on 0.0.0.0:{port} (MCP path /mcp)")
    app = create_http_app()
    config = uvicorn.Config(app, host="0.0.0.0", port=port, log_level="info")
    server = uvicorn.Server(config)
    await server.serve()


def _is_standby_mode(actor_input: Optional[Dict[str, Any]]) -> bool:
    meta_origin = os.environ.get("APIFY_META_ORIGIN") or str(
        getattr(Actor.configuration, "meta_origin", "") or ""
    )
    if meta_origin.upper() == "STANDBY":
        return True
    return bool(isinstance(actor_input, dict) and actor_input.get("startServer"))


async def main() -> None:
    async with Actor:
        actor_input = await Actor.get_input() or {}
        if _is_standby_mode(actor_input):
            await run_standby_server()
        else:
            await run_batch_mode(actor_input)


if __name__ == "__main__":
    asyncio.run(main())
