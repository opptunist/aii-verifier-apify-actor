# AI Grounding Verifier & Tool-Call Gate (Aii-Verifier)

> **"Grounding is not sufficiency. A verifier that cannot fail is not a verifier."**

Deterministic, zero-LLM-cost **RAG Sufficiency Gate**, **Pre-Execution Agent Tool-Call Gate**, and **Tamper-Evident SHA-256 Audit Receipt Engine** built as both a **Batch Apify Actor** and a **Hosted Standby / MCP Server (`/mcp`)**.

---

## Why Teams & Agents Need This

Most RAG pipelines check whether a candidate answer appears as a substring in the retrieved passage (`"containment"`). When a passage contains multiple numbers, dates, bands, or entities, naive containment certifies wrong-slot guesses as "grounded":

- **Passage:** *"Low stocks are the bottom 30%, medium are the middle 40%, and high are the top 30%."*
- **Question:** *"What percentage is the middle stock band?"*
- **Model outputs `"30"`:** Naive containment says **PASS** (false positive!). **Aii-Verifier returns `AMBIGUOUS`** with `better: "40"` and catches the hallucination in `<1 ms` with zero extra LLM calls.

On `aii-verifier`'s multi-numeral benchmark (`22` items, `33` decoys), naive substring containment certifies **100%** of wrong decoys, while Aii-Verifier rejects **84.8%** of decoys (`28/33`) at **76.2%** certified precision (`72.7%` coverage), and reaches **100.0% (`20/20`)** on isolated multi-numeral test sets.

---

## 4 Capabilities Included

1. **RAG Answer Sufficiency Gate (`verify_rag_answer` / `rag_verify`)**
   - Infers expected answer slot (`year`, `percent`, `number`, `proper`, or `any`).
   - Scores candidate binding via distance weighting + **head-noun attachment**.
   - Returns `CERTIFIED`, `AMBIGUOUS` (with `better` suggestion), `ECHO` (wholesale prompt copy), or `ABSENT`, alongside `caught_containment_false_positive`.
2. **Pre-Execution Tool-Call Provenance Gate (`verify_tool_call_gate` / `tool_verify`)**
   - Validates built-in agent tools (`date_op`, `check`, `convert`, `finance`, `base_op`, `prec`, `calc`) or **any custom tool** via `numericKeys`, `dateKeys`, and `literalKeys`.
   - Blocks hallucinated dates, computed-delta substitutions, overflow counts, and mismatched tool routing (`WRONG_TOOL`, `UNGROUNDED`, `INVALID_ARGS`, `CERTIFIED`) *before* your tool executes.
3. **Batch Refusal Audit (`audit_rag_batch` / `auto`)**
   - Audits entire datasets of `{question, evidence, answer, gold?}` rows and computes containment error counts vs gate verdicts.
4. **Tamper-Evident SHA-256 Receipt Chains (`verify_receipt_chain` / `audit_receipts`)**
   - Links `question_sha256`, `evidence_sha256`, `answer_sha256`, `model_id`, `seq`, `ts`, and `prev_hash` cleanly so tampering, reordering, or deletions are pinpointed at the exact first failing `seq`.

---

## Pay-Per-Event Pricing

| Event | Trigger | Price (USD) |
| :--- | :--- | :---: |
| `actor-start` | Batch Actor run initialization (not charged on MCP Standby calls) | `$0.0005` |
| `item-verified` | Per RAG answer verified | `$0.002` |
| `tool-verified` | Per agent tool call verified | `$0.002` |
| `receipt-audited` | Per SHA-256 receipt chain verification | `$0.005` |

---

## Using as a Hosted MCP Server (`/mcp`)

When Standby mode is enabled, connect Claude Desktop, Cursor, Windsurf, or any MCP client to this Actor's Standby MCP URL (`https://<actor-standby-url>/mcp`) with your Apify API token.

Exposed MCP tools:
- `verify_rag_answer(question, evidence, answer, model_id?, gold?, prev_hash?, seq?)`
- `verify_tool_call_gate(question, tool, args, numeric_keys?, date_keys?, literal_keys?, model_id?)`
- `audit_rag_batch(items, model_id?)`
- `verify_receipt_chain(records)`

Also exposes REST JSON endpoints: `GET /health`, `POST /api/verify`, and `POST /api/verify-tool`.

---

## Source & Author

Built by **Aswin V (`@opptunist`)** · Apache-2.0 License · Portfolio: [opptunist.github.io/opptunist](https://opptunist.github.io/opptunist/)
