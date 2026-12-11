"""Tests for aii_verifier.tool_gate (Pillar-2 tool-call grounding gate)."""
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from aii_verifier import (  # noqa: E402
    INVALID_ARGS,
    TOOL_CERTIFIED,
    UNGROUNDED,
    WRONG_TOOL,
    ToolVerdict,
    verify_generic_spans,
    verify_tool_call,
)


class TestBuiltInToolGating(unittest.TestCase):
    def test_valid_calc_and_convert_certify(self):
        v1 = verify_tool_call("847293 multiplied by 6154", "calc", {"expr": "847293*6154"})
        self.assertEqual(v1.status, TOOL_CERTIFIED)
        self.assertTrue(v1.ok)

        v2 = verify_tool_call("72 degrees Fahrenheit in Celsius", "convert", {"value": 72, "from_unit": "f", "to_unit": "c"})
        self.assertEqual(v2.status, TOOL_CERTIFIED)
        self.assertTrue(v2.ok)

    def test_rejects_natural_language_in_calc_for_reroute(self):
        v = verify_tool_call("9 stone 5 pounds in kilograms using 0.45359237 kg per pound", "calc", {"expr": "0.45359237 kg per pound"})
        self.assertEqual(v.status, WRONG_TOOL)
        self.assertTrue(v.reroute)
        self.assertFalse(v.ok)

    def test_rejects_date_op_without_iso_dates(self):
        v = verify_tool_call("72 degrees Fahrenheit in Celsius", "date_op", {"op": "add_days", "a": "2022-05-01", "n": 72})
        self.assertEqual(v.status, WRONG_TOOL)
        self.assertTrue(v.reroute)

    def test_rejects_hallucinated_shot_date_in_date_op(self):
        v = verify_tool_call("age in days on 2026-11-29 for a person born 1999-12-31", "date_op", {"op": "days_between", "a": "2026-11-29", "b": "2026-11-30"})
        self.assertEqual(v.status, UNGROUNDED)
        self.assertIn("2026-11-30", v.ungrounded)

    def test_rejects_percent_change_computed_delta(self):
        v = verify_tool_call("percent change from 480 to 612", "finance", {"kind": "percent_change", "old_value": 480, "new_value": 132})
        self.assertEqual(v.status, UNGROUNDED)
        self.assertIn("132", v.ungrounded)

    def test_rejects_non_financial_query_routed_to_finance(self):
        v = verify_tool_call("9 stone 5 pounds in kilograms using 0.45359237 kg per pound", "finance", {"kind": "compound_minus_simple", "principal": 9.05, "rate_pct": 8, "years": 2})
        self.assertEqual(v.status, WRONG_TOOL)
        self.assertTrue(v.reroute)

    def test_rejects_hallucinated_modulus_on_plain_power(self):
        v = verify_tool_call("2 to the power of 100", "base_op", {"op": "modpow", "a": 2, "b": 100, "m": 1000000007})
        self.assertEqual(v.status, WRONG_TOOL)
        self.assertTrue(v.reroute)

    def test_rejects_excessive_repeat_count_in_prec(self):
        v = verify_tool_call("the integer 9007199254740993 represented as a double", "prec", {"op": "sum_repeat", "vals": [9007199254740993], "count": 1000000000000000})
        self.assertEqual(v.status, UNGROUNDED)

    def test_accepts_as_double_on_precision_integer(self):
        v = verify_tool_call("the integer 9007199254740993 represented as a double", "prec", {"op": "as_double", "vals": [9007199254740993]})
        self.assertEqual(v.status, TOOL_CERTIFIED)

    def test_rejects_check_on_non_validity_prompt(self):
        v = verify_tool_call("days between 2024-02-29 and 2027-11-15", "check", {"kind": "iso", "value": "2024-02-29"})
        self.assertEqual(v.status, WRONG_TOOL)

    def test_invalid_args_shape_fails_closed(self):
        v = verify_tool_call("anything", "calc", "not-a-dict")  # type: ignore[arg-type]
        self.assertEqual(v.status, INVALID_ARGS)
        self.assertFalse(v.ok)


class TestGenericSpanVerification(unittest.TestCase):
    def test_custom_tool_passes_when_grounded(self):
        v = verify_generic_spans(
            "Transfer 250 USD on 2026-12-06 to acct-99",
            "ledger_post",
            {"amount": 250, "date": "2026-12-06", "account": "acct-99"},
            numeric_keys=["amount"],
            date_keys=["date"],
            literal_keys=["account"],
        )
        self.assertEqual(v.status, TOOL_CERTIFIED)
        json.dumps(v.to_dict())

    def test_custom_tool_rejects_ungrounded_number(self):
        v = verify_generic_spans(
            "Transfer 250 USD on 2026-12-06",
            "ledger_post",
            {"amount": 999},
            numeric_keys=["amount"],
        )
        self.assertEqual(v.status, UNGROUNDED)
        self.assertIsInstance(v, ToolVerdict)


if __name__ == "__main__":
    unittest.main(verbosity=2)
