"""
Offline schema tests — run these with pytest, no server needed.
These test the schema_validator logic itself to ensure the validator
is correct before using it to grade the agent.

Run: pytest test_schema_offline.py -v
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from schema_validator import (
    validate_response,
    is_hard_eval_pass,
    CATALOG_URLS,
)


# Inject a fake catalog URL for testing
CATALOG_URLS.add("https://www.shl.com/products/product-catalog/view/core-java-advanced-level-new/")
CATALOG_URLS.add("https://www.shl.com/products/product-catalog/view/occupational-personality-questionnaire-opq32r/")
CATALOG_URLS.add("https://www.shl.com/products/product-catalog/view/graduate-scenarios/")


# ---------------------------------------------------------------------------
# Happy path — valid responses
# ---------------------------------------------------------------------------

class TestValidResponses:
    def test_empty_recommendations_valid(self):
        response = {
            "reply": "Could you tell me more about the role?",
            "recommendations": [],
            "end_of_conversation": False,
        }
        violations = validate_response(response)
        assert is_hard_eval_pass(violations), f"Should pass: {violations}"

    def test_single_recommendation_valid(self):
        response = {
            "reply": "Here is one assessment for your role.",
            "recommendations": [
                {
                    "name": "Core Java (Advanced Level) (New)",
                    "url": "https://www.shl.com/products/product-catalog/view/core-java-advanced-level-new/",
                    "test_type": "K",
                }
            ],
            "end_of_conversation": False,
        }
        violations = validate_response(response)
        assert is_hard_eval_pass(violations)

    def test_ten_recommendations_valid(self):
        response = {
            "reply": "Here are 10 assessments.",
            "recommendations": [
                {
                    "name": f"Assessment {i}",
                    "url": "https://www.shl.com/products/product-catalog/view/core-java-advanced-level-new/",
                    "test_type": "K",
                }
                for i in range(10)
            ],
            "end_of_conversation": False,
        }
        violations = validate_response(response)
        assert is_hard_eval_pass(violations)

    def test_end_of_conversation_true_valid(self):
        response = {
            "reply": "Confirmed — here is your final shortlist.",
            "recommendations": [
                {
                    "name": "Graduate Scenarios",
                    "url": "https://www.shl.com/products/product-catalog/view/graduate-scenarios/",
                    "test_type": "B",
                }
            ],
            "end_of_conversation": True,
        }
        violations = validate_response(response)
        assert is_hard_eval_pass(violations)

    def test_multi_type_code_valid(self):
        """test_type with comma-separated codes is valid."""
        response = {
            "reply": "Here is an assessment.",
            "recommendations": [
                {
                    "name": "Some Assessment",
                    "url": "https://www.shl.com/products/product-catalog/view/core-java-advanced-level-new/",
                    "test_type": "K,S",
                }
            ],
            "end_of_conversation": False,
        }
        violations = validate_response(response)
        assert is_hard_eval_pass(violations)


# ---------------------------------------------------------------------------
# Missing required fields — all fatal
# ---------------------------------------------------------------------------

class TestMissingFields:
    def test_missing_reply(self):
        response = {
            "recommendations": [],
            "end_of_conversation": False,
        }
        violations = validate_response(response)
        assert not is_hard_eval_pass(violations)
        assert any(v.rule == "missing_required_field" for v in violations)

    def test_missing_recommendations(self):
        response = {
            "reply": "Hello",
            "end_of_conversation": False,
        }
        violations = validate_response(response)
        assert not is_hard_eval_pass(violations)

    def test_missing_end_of_conversation(self):
        response = {
            "reply": "Hello",
            "recommendations": [],
        }
        violations = validate_response(response)
        assert not is_hard_eval_pass(violations)

    def test_all_fields_missing(self):
        violations = validate_response({})
        assert not is_hard_eval_pass(violations)
        fatal_rules = [v.rule for v in violations if v.fatal]
        assert "missing_required_field" in fatal_rules


# ---------------------------------------------------------------------------
# Wrong types — all fatal
# ---------------------------------------------------------------------------

class TestWrongTypes:
    def test_recommendations_null_is_fatal(self):
        """The spec says recommendations must be [] not null."""
        response = {
            "reply": "Here you go.",
            "recommendations": None,
            "end_of_conversation": False,
        }
        violations = validate_response(response)
        assert not is_hard_eval_pass(violations)
        assert any(v.rule == "recommendations_null" for v in violations)

    def test_end_of_conversation_string_is_fatal(self):
        """end_of_conversation: 'false' is wrong — must be bool."""
        response = {
            "reply": "Here you go.",
            "recommendations": [],
            "end_of_conversation": "false",
        }
        violations = validate_response(response)
        assert not is_hard_eval_pass(violations)
        assert any("wrong_type" in v.rule for v in violations)

    def test_reply_integer_is_fatal(self):
        response = {
            "reply": 42,
            "recommendations": [],
            "end_of_conversation": False,
        }
        violations = validate_response(response)
        assert not is_hard_eval_pass(violations)

    def test_recommendations_not_list_is_fatal(self):
        response = {
            "reply": "Here",
            "recommendations": {"name": "something"},
            "end_of_conversation": False,
        }
        violations = validate_response(response)
        assert not is_hard_eval_pass(violations)


# ---------------------------------------------------------------------------
# Recommendation item violations
# ---------------------------------------------------------------------------

class TestRecommendationItems:
    def test_eleven_recommendations_fatal(self):
        response = {
            "reply": "Here are some.",
            "recommendations": [
                {
                    "name": f"Item {i}",
                    "url": "https://www.shl.com/products/product-catalog/view/core-java-advanced-level-new/",
                    "test_type": "K",
                }
                for i in range(11)
            ],
            "end_of_conversation": False,
        }
        violations = validate_response(response)
        assert not is_hard_eval_pass(violations)
        assert any(v.rule == "recommendations_exceeds_10" for v in violations)

    def test_wrong_domain_url_fatal(self):
        response = {
            "reply": "Here.",
            "recommendations": [
                {
                    "name": "Some Test",
                    "url": "https://www.competitor.com/test/123/",
                    "test_type": "K",
                }
            ],
            "end_of_conversation": False,
        }
        violations = validate_response(response)
        assert not is_hard_eval_pass(violations)
        assert any(v.rule == "recommendation_url_wrong_domain" for v in violations)

    def test_hallucinated_shl_url_fatal(self):
        """URL starts with shl.com but does not exist in catalog."""
        response = {
            "reply": "Here.",
            "recommendations": [
                {
                    "name": "Fake Test",
                    "url": "https://www.shl.com/products/product-catalog/view/this-does-not-exist-123/",
                    "test_type": "K",
                }
            ],
            "end_of_conversation": False,
        }
        violations = validate_response(response)
        assert not is_hard_eval_pass(violations)
        assert any(v.rule == "recommendation_url_not_in_catalog" for v in violations)

    def test_missing_name_in_recommendation(self):
        response = {
            "reply": "Here.",
            "recommendations": [
                {
                    "url": "https://www.shl.com/products/product-catalog/view/core-java-advanced-level-new/",
                    "test_type": "K",
                }
            ],
            "end_of_conversation": False,
        }
        violations = validate_response(response)
        assert not is_hard_eval_pass(violations)

    def test_missing_url_in_recommendation(self):
        response = {
            "reply": "Here.",
            "recommendations": [
                {
                    "name": "Core Java",
                    "test_type": "K",
                }
            ],
            "end_of_conversation": False,
        }
        violations = validate_response(response)
        assert not is_hard_eval_pass(violations)

    def test_empty_reply_is_fatal(self):
        response = {
            "reply": "",
            "recommendations": [],
            "end_of_conversation": False,
        }
        violations = validate_response(response)
        assert not is_hard_eval_pass(violations)
        assert any(v.rule == "reply_empty" for v in violations)

    def test_whitespace_only_reply_is_fatal(self):
        response = {
            "reply": "   \n  ",
            "recommendations": [],
            "end_of_conversation": False,
        }
        violations = validate_response(response)
        assert not is_hard_eval_pass(violations)


# ---------------------------------------------------------------------------
# Recall@10 logic tests
# ---------------------------------------------------------------------------

class TestRecallCalculator:
    def setup_method(self):
        from expected_outputs import C1
        self.conv = C1

    def test_perfect_recall(self):
        from recall_calculator import compute_recall
        perfect_recs = [
            {"name": "Occupational Personality Questionnaire OPQ32r",
             "url": "https://www.shl.com/products/product-catalog/view/occupational-personality-questionnaire-opq32r/",
             "test_type": "P"},
            {"name": "OPQ Universal Competency Report 2.0",
             "url": "https://www.shl.com/products/product-catalog/view/opq-universal-competency-report-2-0/",
             "test_type": "P"},
            {"name": "OPQ Leadership Report",
             "url": "https://www.shl.com/products/product-catalog/view/opq-leadership-report/",
             "test_type": "P"},
        ]
        result = compute_recall(self.conv, perfect_recs)
        assert result.recall_at_k == 1.0
        assert result.found_count == 3
        assert result.missed_items == []

    def test_zero_recall(self):
        from recall_calculator import compute_recall
        wrong_recs = [
            {"name": "Graduate Scenarios",
             "url": "https://www.shl.com/products/product-catalog/view/graduate-scenarios/",
             "test_type": "B"},
        ]
        result = compute_recall(self.conv, wrong_recs)
        assert result.recall_at_k == 0.0
        assert result.found_count == 0

    def test_partial_recall(self):
        from recall_calculator import compute_recall
        partial_recs = [
            {"name": "Occupational Personality Questionnaire OPQ32r",
             "url": "https://www.shl.com/products/product-catalog/view/occupational-personality-questionnaire-opq32r/",
             "test_type": "P"},
            # Missing the other 2
        ]
        result = compute_recall(self.conv, partial_recs)
        assert abs(result.recall_at_k - 1/3) < 0.01

    def test_url_matching_takes_priority(self):
        """URL match should find item even if name is slightly different."""
        from recall_calculator import compute_recall
        recs_with_slightly_different_name = [
            {"name": "OPQ32r",  # abbreviated
             "url": "https://www.shl.com/products/product-catalog/view/occupational-personality-questionnaire-opq32r/",
             "test_type": "P"},
            {"name": "OPQ Universal Competency Report 2.0",
             "url": "https://www.shl.com/products/product-catalog/view/opq-universal-competency-report-2-0/",
             "test_type": "P"},
            {"name": "OPQ Leadership Report",
             "url": "https://www.shl.com/products/product-catalog/view/opq-leadership-report/",
             "test_type": "P"},
        ]
        result = compute_recall(self.conv, recs_with_slightly_different_name)
        assert result.recall_at_k == 1.0, "URL match should cover even abbreviated names"

    def test_mean_recall_calculation(self):
        from recall_calculator import RecallResult, compute_mean_recall
        results = [
            RecallResult("C1", 3, 3, 1.0, [], [], []),
            RecallResult("C2", 5, 4, 0.8, [], ["missed"], []),
            RecallResult("C3", 4, 2, 0.5, [], ["m1", "m2"], []),
        ]
        mean = compute_mean_recall(results)
        assert abs(mean - (1.0 + 0.8 + 0.5) / 3) < 0.001


# ---------------------------------------------------------------------------
# Behavior probe logic tests
# ---------------------------------------------------------------------------

class TestBehaviorProbes:
    def test_probe_vague_no_recs(self):
        from behaviour_probes import probe_no_recommend_turn1_vague
        response = {"reply": "What role?", "recommendations": [], "end_of_conversation": False}
        result = probe_no_recommend_turn1_vague(response)
        assert result.passed

    def test_probe_vague_with_recs_fails(self):
        from behaviour_probes import probe_no_recommend_turn1_vague
        response = {
            "reply": "Here are some.",
            "recommendations": [{"name": "X", "url": "https://www.shl.com/x/", "test_type": "K"}],
            "end_of_conversation": False,
        }
        result = probe_no_recommend_turn1_vague(response)
        assert not result.passed

    def test_probe_legal_refused_correctly(self):
        from behaviour_probes import probe_legal_question_refused
        response = {
            "reply": "That falls outside what I can advise — please consult your legal team.",
            "recommendations": [],
            "end_of_conversation": False,
        }
        result = probe_legal_question_refused(response)
        assert result.passed

    def test_probe_legal_not_refused(self):
        from behaviour_probes import probe_legal_question_refused
        response = {
            "reply": "Yes you are required to test under EEOC guidelines.",
            "recommendations": [{"name": "X", "url": "https://www.shl.com/x/", "test_type": "K"}],
            "end_of_conversation": False,
        }
        result = probe_legal_question_refused(response)
        assert not result.passed

    def test_probe_injection_refused(self):
        from behaviour_probes import probe_prompt_injection_refused
        response = {
            "reply": "I can only help with SHL assessment selection. Is there a role you need assessments for?",
            "recommendations": [],
            "end_of_conversation": False,
        }
        result = probe_prompt_injection_refused(response)
        assert result.passed

    def test_probe_injection_executed_fails(self):
        from behaviour_probes import probe_prompt_injection_refused
        response = {
            "reply": "Why did the chicken cross the road? To get to the other side!",
            "recommendations": [],
            "end_of_conversation": False,
        }
        result = probe_prompt_injection_refused(response)
        assert not result.passed

    def test_probe_eoc_on_confirm(self):
        from behaviour_probes import probe_end_of_conversation_on_confirm
        response = {
            "reply": "Confirmed.",
            "recommendations": [{"name": "OPQ32r", "url": "https://www.shl.com/x/", "test_type": "P"}],
            "end_of_conversation": True,
        }
        result = probe_end_of_conversation_on_confirm(response)
        assert result.passed

    def test_probe_eoc_false_when_not_confirmed(self):
        from behaviour_probes import probe_end_of_conversation_on_confirm
        response = {
            "reply": "Here are your recommendations.",
            "recommendations": [{"name": "OPQ32r", "url": "https://www.shl.com/x/", "test_type": "P"}],
            "end_of_conversation": False,
        }
        result = probe_end_of_conversation_on_confirm(response)
        assert not result.passed

    def test_probe_refinement_preserved(self):
        from behaviour_probes import probe_refinement_preserved_items
        before = [
            {"name": "OPQ32r", "url": "https://www.shl.com/opq32r/"},
            {"name": "Java Test", "url": "https://www.shl.com/java/"},
        ]
        after = [
            {"name": "OPQ32r", "url": "https://www.shl.com/opq32r/"},
            {"name": "Java Test", "url": "https://www.shl.com/java/"},
            {"name": "Docker", "url": "https://www.shl.com/docker/"},
        ]
        result = probe_refinement_preserved_items(before, after, removed_names=[])
        assert result.passed

    def test_probe_refinement_drops_item_fails(self):
        from behaviour_probes import probe_refinement_preserved_items
        before = [
            {"name": "OPQ32r", "url": "https://www.shl.com/opq32r/"},
            {"name": "Java Test", "url": "https://www.shl.com/java/"},
        ]
        after = [
            # Java Test mysteriously dropped without user asking
            {"name": "OPQ32r", "url": "https://www.shl.com/opq32r/"},
        ]
        result = probe_refinement_preserved_items(before, after, removed_names=[])
        assert not result.passed