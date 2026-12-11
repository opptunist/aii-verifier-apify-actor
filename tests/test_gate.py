"""Tests for aii_verifier. Run: python -m unittest discover -s tests -v

Every test here could fail. That is the point: a check that cannot fail is not a check.
"""
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from aii_verifier import judge  # noqa: E402
from aii_verifier.gate import (ABSENT, AMBIGUOUS, CERTIFIED, ECHO,  # noqa: E402
                               required_type)

STOCK = ("Low stocks are the bottom 30%, medium are the middle 40%, and high are the top 30%.")
EBPF = ("The eBPF virtual machine consists of eleven 64-bit registers with 32-bit subregisters.")
PAXOS = "The Paxos protocol was first submitted in 1989 by Leslie Lamport and published in 1998."


class TestTypeInference(unittest.TestCase):
    def test_year(self):
        self.assertEqual(required_type("In which year was Paxos first submitted?"), "year")

    def test_percent(self):
        self.assertEqual(required_type("What percentage is the middle band?"), "percent")

    def test_number_from_association_phrasing(self):
        self.assertEqual(required_type("which number is associated with the phrase: \"middle 40\"?"),
                         "number")

    def test_how_many_is_a_number(self):
        self.assertEqual(required_type("How many bits wide are the registers?"), "number")


class TestWrongSlot(unittest.TestCase):
    """The failure this package exists to stop: several numerals, one answer."""

    def test_middle_band_is_certified(self):
        v = judge("What percentage is the middle stock band?", STOCK, "40")
        self.assertEqual(v.status, CERTIFIED)
        self.assertTrue(v.ok)

    def test_bottom_band_is_not_certified(self):
        v = judge("What percentage is the middle stock band?", STOCK, "30")
        self.assertNotEqual(v.status, CERTIFIED)
        self.assertFalse(v.ok)

    def test_register_width_is_certified(self):
        v = judge("How many bits wide are the eBPF registers?", EBPF, "64")
        self.assertEqual(v.status, CERTIFIED)

    def test_subregister_width_is_not_certified(self):
        v = judge("How many bits wide are the eBPF registers?", EBPF, "32")
        self.assertNotEqual(v.status, CERTIFIED)

    def test_first_submission_year_is_certified(self):
        v = judge("In which year was the Paxos protocol first submitted?", PAXOS, "1989")
        self.assertEqual(v.status, CERTIFIED)

    def test_publication_year_is_not_certified(self):
        v = judge("In which year was the Paxos protocol first submitted?", PAXOS, "1998")
        self.assertNotEqual(v.status, CERTIFIED)


class TestEcho(unittest.TestCase):
    """A model that repeats the sentence has not answered the question."""

    def test_echo_is_rejected(self):
        v = judge("In which year was Paxos first submitted?", PAXOS,
                  "1989 by Leslie Lamport")
        self.assertEqual(v.status, ECHO)

    def test_wholesale_sentence_copy_is_rejected(self):
        v = judge("In which year was Paxos first submitted?", PAXOS,
                  "The Paxos protocol was first submitted in 1989 by Leslie Lamport")
        self.assertEqual(v.status, ECHO)

    def test_bare_answer_passes(self):
        v = judge("In which year was Paxos first submitted?", PAXOS, "1989")
        self.assertEqual(v.status, CERTIFIED)


class TestAbsent(unittest.TestCase):
    def test_empty_answer(self):
        self.assertEqual(judge("What is the middle band?", STOCK, "").status, ABSENT)

    def test_answer_not_in_evidence(self):
        v = judge("What percentage is the middle band?", STOCK, "99")
        self.assertEqual(v.status, ABSENT)

    def test_no_candidate_of_required_type(self):
        v = judge("In which year was it published?", "No dates appear in this text at all.", "1989")
        self.assertEqual(v.status, ABSENT)


class TestAmbiguity(unittest.TestCase):
    def test_uninformative_question_refuses(self):
        v = judge("and what is the value?", STOCK, "40")
        self.assertNotEqual(v.status, CERTIFIED,
                            "a question that binds nothing must not produce a certification")

    def test_candidates_are_reported_for_audit(self):
        v = judge("What percentage is the middle band?", STOCK, "40")
        self.assertGreaterEqual(len(v.candidates), 2)
        self.assertIn("40%", v.candidates)


class TestDeterminism(unittest.TestCase):
    def test_same_input_same_verdict(self):
        a = judge("What percentage is the middle band?", STOCK, "40")
        b = judge("What percentage is the middle band?", STOCK, "40")
        self.assertEqual(a.status, b.status)
        self.assertEqual(a.support, b.support)

    def test_to_dict_is_json_safe(self):
        v = judge("What percentage is the middle band?", STOCK, "40")
        json.dumps(v.to_dict())


class TestBenchmark(unittest.TestCase):
    """The bundled benchmark must keep meeting its floor, or the package is lying."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, ROOT)
        import benchmark
        cls.b = benchmark
        data = os.path.join(ROOT, "data", "benchmark.jsonl")
        cls.items = benchmark.load(data)
        cls.summary = benchmark.summarise(benchmark.run(cls.items), cls.items)

    def test_data_is_nontrivial(self):
        self.assertGreaterEqual(len(self.items), 20)
        self.assertTrue(all(it["candidates"] >= 2 for it in self.items),
                        "every item must offer more than one candidate answer")

    def test_target_is_not_always_first(self):
        not_first = sum(1 for it in self.items if it["position"] > 0)
        self.assertGreater(not_first, len(self.items) // 4)

    def test_precision_floor(self):
        self.assertGreaterEqual(self.summary["precision_pct"], 70.0,
                                "certified precision fell below the shipped floor")

    def test_decoy_rejection_floor(self):
        self.assertGreaterEqual(self.summary["decoy_rejection_pct"], 75.0)

    def test_containment_is_the_straw_man(self):
        """Containment accepts everything, which is why its precision is worthless here."""
        self.assertEqual(self.summary["containment_accepts_pct"], 100.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
