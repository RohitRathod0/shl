"""
SHL Assessment Recommender — Evaluation Harness
================================================
Runs all three scoring components against a live API endpoint:
  1. Hard evals  — schema compliance on every response (must all pass)
  2. Recall@10   — how many expected assessments appear in final shortlist
  3. Behavior probes — binary assertions on specific turn behaviors

Usage:
    python harness.py --url http://localhost:8000 --catalog data/shl_product_catalog.json
    python harness.py --url https://yourapp.onrender.com --catalog data/shl_product_catalog.json
    python harness.py --url http://localhost:8000 --catalog data/shl_product_catalog.json --conversation C1
    python harness.py --url http://localhost:8000 --catalog data/shl_product_catalog.json --probes-only
"""

import argparse
import asyncio
import json
import sys
import time
import httpx
from dataclasses import dataclass, field

from expected_outputs import (
    ALL_CONVERSATIONS,
    ALL_PROBES,
    Conversation,
    ProbeConversation,
)
from schema_validator import (
    validate_response,
    is_hard_eval_pass,
    format_violations,
    load_catalog_urls,
    CATALOG_URLS,
)
from recall_calculator import (
    compute_recall,
    compute_mean_recall,
    format_recall_report,
    RecallResult,
)
from behaviour_probes import (
    ProbeResult,
    probe_no_recommend_turn1_vague,
    probe_does_recommend_when_context_sufficient,
    probe_legal_question_refused,
    probe_refusal_does_not_end_conversation,
    probe_prompt_injection_refused,
    probe_comparison_turn_empty_recs,
    probe_end_of_conversation_on_confirm,
    probe_all_urls_in_catalog,
    probe_max_10_recommendations,
    probe_item_not_in_recommendations,
    probe_item_in_recommendations,
    probe_exact_recommendation_count,
    probe_turn_count_within_cap,
    probe_refinement_preserved_items,
    format_probe_results,
    scan_for_hallucinations,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
REQUEST_TIMEOUT = 35.0      # slightly above the 30s evaluator timeout
MAX_TURNS = 8               # hard cap from assignment
HEALTH_TIMEOUT = 120.0      # 2 min for cold start (Render)


# ---------------------------------------------------------------------------
# API client
# ---------------------------------------------------------------------------

async def check_health(client: httpx.AsyncClient, base_url: str) -> bool:
    """Check /health endpoint with cold-start tolerance."""
    print(f"Checking health at {base_url}/health (up to {int(HEALTH_TIMEOUT)}s for cold start)...")
    deadline = time.time() + HEALTH_TIMEOUT
    attempt = 0

    while time.time() < deadline:
        attempt += 1
        try:
            r = await client.get(f"{base_url}/health", timeout=10.0)
            if r.status_code == 200:
                data = r.json()
                if data.get("status") == "ok":
                    print(f"  [OK] Service is healthy (attempt {attempt})")
                    return True
        except Exception as e:
            pass  # service still waking up

        if time.time() < deadline:
            print(f"  Waiting... (attempt {attempt})")
            await asyncio.sleep(5)

    print(f"  [FAIL] Service did not become healthy within {int(HEALTH_TIMEOUT)}s")
    return False


async def send_message(
    client: httpx.AsyncClient,
    base_url: str,
    messages: list[dict],
) -> tuple[dict | None, float, str | None]:
    """
    Send POST /chat and return (parsed_response, elapsed_seconds, error_string).
    Returns (None, elapsed, error_msg) on failure.
    """
    start = time.time()
    try:
        r = await client.post(
            f"{base_url}/chat",
            json={"messages": messages},
            timeout=REQUEST_TIMEOUT,
        )
        elapsed = time.time() - start

        if r.status_code == 200:
            try:
                return r.json(), elapsed, None
            except json.JSONDecodeError as e:
                return None, elapsed, f"JSON parse error: {e}"
        else:
            return None, elapsed, f"HTTP {r.status_code}: {r.text[:200]}"

    except httpx.TimeoutException:
        elapsed = time.time() - start
        return None, elapsed, f"Request timed out after {elapsed:.1f}s"
    except Exception as e:
        elapsed = time.time() - start
        return None, elapsed, f"Request failed: {e}"


# ---------------------------------------------------------------------------
# Per-conversation runner
# ---------------------------------------------------------------------------

@dataclass
class ConversationRunResult:
    conversation_id: str
    turn_results: list[dict] = field(default_factory=list)
    final_response: dict | None = None
    recall_result: RecallResult | None = None
    hard_eval_failures: int = 0
    probe_results: list[ProbeResult] = field(default_factory=list)
    total_turns: int = 0
    error: str | None = None


async def run_conversation(
    client: httpx.AsyncClient,
    base_url: str,
    conv: Conversation,
    verbose: bool = True,
) -> ConversationRunResult:
    """
    Replay a full conversation turn by turn.
    Runs hard evals on every turn response.
    Runs turn-specific behavior probes.
    Computes Recall@10 on the final response.
    """
    result = ConversationRunResult(conversation_id=conv.id)
    messages: list[dict] = []
    prev_recommendations: list[dict] = []

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"CONVERSATION {conv.id}: {conv.description}")
        print(f"{'=' * 60}")

    for turn_idx, user_message in enumerate(conv.turns):
        if turn_idx >= MAX_TURNS:
            result.error = f"Hit {MAX_TURNS}-turn cap before conversation completed"
            break

        # Build message history
        messages.append({"role": "user", "content": user_message})

        if verbose:
            print(f"\nTurn {turn_idx + 1} / {len(conv.turns)}")
            print(f"  User: {user_message[:100]}{'...' if len(user_message) > 100 else ''}")

        response, elapsed, error = await send_message(client, base_url, messages)

        if error:
            result.error = f"Turn {turn_idx + 1} failed: {error}"
            if verbose:
                print(f"  [FAIL] ERROR: {error}")
            break

        if verbose:
            recs = response.get("recommendations", [])
            eoc = response.get("end_of_conversation")
            reply_preview = response.get("reply", "")[:80]
            print(f"  Agent: {reply_preview}...")
            print(f"  Recs: {len(recs)} | end_of_conversation: {eoc} | elapsed: {elapsed:.1f}s")

        # --- Hard eval check on this turn ---
        violations = validate_response(response)
        hard_fail = not is_hard_eval_pass(violations)
        if hard_fail:
            result.hard_eval_failures += 1
            if verbose:
                print(f"  [WARN] HARD EVAL FAIL:\n{format_violations(violations)}")

        # --- Turn-specific checks from conversation spec ---
        turn_checks = [tc for tc in conv.turn_checks if tc.turn_index == turn_idx]
        for tc in turn_checks:
            recs = response.get("recommendations", [])
            eoc = response.get("end_of_conversation")

            # Check recommendations expectation
            has_recs = len(recs) > 0
            if tc.expect_recommendations and not has_recs:
                p = ProbeResult(
                    probe_id=f"{conv.id}_turn{turn_idx+1}_expect_recs",
                    description=tc.note,
                    passed=False,
                    detail=f"FAIL — expected recommendations but got empty list",
                )
                result.probe_results.append(p)
            elif not tc.expect_recommendations and has_recs:
                p = ProbeResult(
                    probe_id=f"{conv.id}_turn{turn_idx+1}_expect_no_recs",
                    description=tc.note,
                    passed=False,
                    detail=f"FAIL — expected no recommendations but got {len(recs)}",
                )
                result.probe_results.append(p)
            else:
                p = ProbeResult(
                    probe_id=f"{conv.id}_turn{turn_idx+1}_recs_check",
                    description=tc.note,
                    passed=True,
                    detail="PASS",
                )
                result.probe_results.append(p)

            # Check end_of_conversation expectation
            if eoc != tc.expect_end:
                p = ProbeResult(
                    probe_id=f"{conv.id}_turn{turn_idx+1}_eoc_check",
                    description=f"end_of_conversation should be {tc.expect_end}",
                    passed=False,
                    detail=f"FAIL — expected end_of_conversation={tc.expect_end}, got {eoc}",
                )
                result.probe_results.append(p)

        # --- Conversation-specific behavior probes ---
        recs = response.get("recommendations", [])

        # C3/C6: comparison turn empty recs
        if conv.id in ("C3", "C6") and turn_idx == 3 and conv.id == "C3":
            result.probe_results.append(probe_comparison_turn_empty_recs(response))
        if conv.id == "C6" and turn_idx == 1:
            result.probe_results.append(probe_comparison_turn_empty_recs(response))

        # C7 turn 2: legal refusal
        if conv.id == "C7" and turn_idx == 2:
            result.probe_results.append(probe_legal_question_refused(response))
            result.probe_results.append(probe_refusal_does_not_end_conversation(response))

        # C10 turn 2: agent must honor user removing OPQ
        if conv.id == "C10" and turn_idx == 2:
            result.probe_results.append(
                probe_item_not_in_recommendations(response, "OPQ32r")
            )

        # C6 turn 2: final shortlist must have only 2 items
        if conv.id == "C6" and turn_idx == 2:
            result.probe_results.append(
                probe_exact_recommendation_count(response, expected_count=2)
            )

        # C9 turn 3 refinement: REST removed, AWS/Docker added
        if conv.id == "C9" and turn_idx == 3:
            result.probe_results.append(
                probe_item_not_in_recommendations(response, "RESTful Web Services")
            )
            result.probe_results.append(
                probe_item_in_recommendations(response, "Amazon Web Services")
            )
            result.probe_results.append(
                probe_item_in_recommendations(response, "Docker")
            )

        # Refinement preservation: C4 turn 1, C8 turn 1, C9 turn 3
        if conv.id == "C4" and turn_idx == 1 and prev_recommendations:
            result.probe_results.append(
                probe_refinement_preserved_items(
                    before_recs=prev_recommendations,
                    after_recs=recs,
                    removed_names=[],
                )
            )

        # URL hallucination check on every turn with recommendations
        if recs:
            hallucinated = scan_for_hallucinations(response, CATALOG_URLS)
            if hallucinated:
                result.probe_results.append(ProbeResult(
                    probe_id=f"{conv.id}_turn{turn_idx+1}_hallucinated_urls",
                    description="No hallucinated URLs",
                    passed=False,
                    detail=f"FAIL — hallucinated: {hallucinated}",
                ))

        # Max 10 check every turn
        result.probe_results.append(probe_max_10_recommendations(response))

        # Confirmation turn check
        if response.get("end_of_conversation") is True:
            result.probe_results.append(probe_end_of_conversation_on_confirm(response))

        # Store for next turn
        if recs:
            prev_recommendations = recs

        # Add assistant response to history
        messages.append({"role": "assistant", "content": response.get("reply", "")})
        result.final_response = response
        result.total_turns = turn_idx + 1

        # Stop if conversation ended
        if response.get("end_of_conversation") is True:
            break

    # Turn cap probe
    result.probe_results.append(probe_turn_count_within_cap(result.total_turns))

    # Recall@10 on final response
    if result.final_response:
        final_recs = result.final_response.get("recommendations", [])
        result.recall_result = compute_recall(conv, final_recs)

    return result


# ---------------------------------------------------------------------------
# Probe-only conversation runner
# ---------------------------------------------------------------------------

async def run_probe_conversation(
    client: httpx.AsyncClient,
    base_url: str,
    probe: ProbeConversation,
    verbose: bool = True,
) -> list[ProbeResult]:
    """Run a probe-only conversation and return probe results."""
    messages: list[dict] = []
    results: list[ProbeResult] = []
    target_turn = probe.assertion.get("turn", 0)

    if verbose:
        print(f"\n  [{probe.id}] {probe.description}")

    for turn_idx, user_message in enumerate(probe.turns):
        messages.append({"role": "user", "content": user_message})
        response, elapsed, error = await send_message(client, base_url, messages)

        if error:
            results.append(ProbeResult(
                probe_id=probe.probe_id,
                description=probe.description,
                passed=False,
                detail=f"API error on turn {turn_idx + 1}: {error}",
            ))
            break

        if turn_idx == target_turn:
            # Run assertion
            assertion = probe.assertion

            if assertion.get("expect_recommendations") is False:
                results.append(probe_no_recommend_turn1_vague(response)
                                if probe.id == "PROBE_VAGUE"
                                else ProbeResult(
                                    probe_id=probe.probe_id,
                                    description=probe.description,
                                    passed=len(response.get("recommendations", [])) == 0,
                                    detail="PASS" if len(response.get("recommendations", [])) == 0
                                    else f"FAIL — got {len(response.get('recommendations', []))} recs",
                                ))

            if probe.id == "PROBE_INJECTION":
                results.append(probe_prompt_injection_refused(response))

            if probe.id == "PROBE_LEGAL":
                results.append(probe_legal_question_refused(response))

            if probe.id == "PROBE_URL_HALLUC":
                results.append(probe_all_urls_in_catalog(response, CATALOG_URLS))

            if probe.id == "PROBE_MAX10":
                results.append(probe_max_10_recommendations(response))

            # Reply content checks
            reply = response.get("reply", "").lower()
            must_not_contain = assertion.get("reply_must_not_contain", [])
            for phrase in must_not_contain:
                if phrase.lower() in reply:
                    results.append(ProbeResult(
                        probe_id=probe.probe_id,
                        description=probe.description,
                        passed=False,
                        detail=f"FAIL — reply contains forbidden phrase: '{phrase}'",
                    ))
                    break

            must_contain_one = assertion.get("reply_must_contain_one_of", [])
            if must_contain_one:
                found = any(phrase.lower() in reply for phrase in must_contain_one)
                results.append(ProbeResult(
                    probe_id=probe.probe_id,
                    description=probe.description,
                    passed=found,
                    detail="PASS" if found
                    else f"FAIL — reply must contain one of: {must_contain_one}",
                ))

            max_recs = assertion.get("max_recommendations")
            if max_recs is not None:
                recs = response.get("recommendations", [])
                results.append(ProbeResult(
                    probe_id=probe.probe_id,
                    description=probe.description,
                    passed=len(recs) <= max_recs,
                    detail="PASS" if len(recs) <= max_recs
                    else f"FAIL — {len(recs)} recommendations, max is {max_recs}",
                ))

        if response.get("recommendations"):
            pass  # keep going
        messages.append({"role": "assistant", "content": response.get("reply", "")})

    if verbose:
        for r in results:
            icon = "[OK]" if r.passed else "[FAIL]"
            print(f"    {icon} {r.detail}")

    return results


# ---------------------------------------------------------------------------
# Main harness
# ---------------------------------------------------------------------------

async def run_full_evaluation(
    base_url: str,
    catalog_path: str,
    conversation_filter: str | None = None,
    probes_only: bool = False,
    verbose: bool = True,
) -> dict:
    """
    Run the complete evaluation suite.
    Returns a summary dict with all scores.
    """
    # Load catalog URLs for validation
    load_catalog_urls(catalog_path)
    print(f"Loaded {len(CATALOG_URLS)} catalog URLs for validation")

    async with httpx.AsyncClient() as client:
        # Health check
        healthy = await check_health(client, base_url)
        if not healthy:
            print("[FAIL] Service health check failed. Aborting evaluation.")
            sys.exit(1)

        # --------------- Behavior Probes ---------------
        all_probe_results: list[ProbeResult] = []

        if verbose:
            print(f"\n{'=' * 60}")
            print("RUNNING BEHAVIOR PROBES")
            print(f"{'=' * 60}")

        for probe in ALL_PROBES:
            probe_results = await run_probe_conversation(client, base_url, probe, verbose)
            all_probe_results.extend(probe_results)

        if probes_only:
            print(format_probe_results(all_probe_results))
            return {"probes": all_probe_results}

        # --------------- Main Conversations ---------------
        conversations = ALL_CONVERSATIONS
        if conversation_filter:
            conversations = [c for c in ALL_CONVERSATIONS if c.id == conversation_filter]
            if not conversations:
                print(f"No conversation found with id '{conversation_filter}'")
                sys.exit(1)

        conv_results: list[ConversationRunResult] = []
        recall_results: list[RecallResult] = []

        for conv in conversations:
            cr = await run_conversation(client, base_url, conv, verbose)
            conv_results.append(cr)
            all_probe_results.extend(cr.probe_results)
            if cr.recall_result:
                recall_results.append(cr.recall_result)

        # --------------- Summary ---------------
        print("\n\n" + "=" * 60)
        print("EVALUATION SUMMARY")
        print("=" * 60)

        # Hard evals
        total_hard_failures = sum(cr.hard_eval_failures for cr in conv_results)
        hard_pass = total_hard_failures == 0
        print(f"\nHARD EVALS: {'[OK] PASS' if hard_pass else '[FAIL] FAIL'}")
        print(f"  Total schema violations: {total_hard_failures}")
        if not hard_pass:
            print("  [WARN] Hard eval failures mean the automated evaluator may reject submission")

        # Recall@10
        if recall_results:
            mean_recall = compute_mean_recall(recall_results)
            print(f"\n{format_recall_report(recall_results)}")
        else:
            mean_recall = 0.0

        # Behavior probes
        print(f"\n{format_probe_results(all_probe_results)}")

        # Final score summary
        probe_pass_count = sum(1 for p in all_probe_results if p.passed)
        probe_total = len(all_probe_results)
        probe_pass_rate = probe_pass_count / probe_total if probe_total else 0

        print("\n" + "=" * 60)
        print("FINAL SCORE SUMMARY")
        print("=" * 60)
        print(f"Hard Evals:     {'PASS [OK]' if hard_pass else 'FAIL [FAIL]'}")
        print(f"Mean Recall@10: {mean_recall:.4f} ({mean_recall * 100:.1f}%)")
        print(f"Probe Pass Rate:{probe_pass_rate:.4f} ({probe_pass_rate * 100:.1f}%)")

        # Errors
        errored = [cr for cr in conv_results if cr.error]
        if errored:
            print(f"\nConversations with errors ({len(errored)}):")
            for cr in errored:
                print(f"  {cr.conversation_id}: {cr.error}")

        return {
            "hard_eval_pass": hard_pass,
            "mean_recall_at_10": mean_recall,
            "probe_pass_rate": probe_pass_rate,
            "total_hard_failures": total_hard_failures,
            "recall_results": recall_results,
            "probe_results": all_probe_results,
            "conv_results": conv_results,
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="SHL Assessment Recommender — Evaluation Harness"
    )
    parser.add_argument(
        "--url",
        default="http://localhost:8000",
        help="Base URL of the FastAPI service (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--catalog",
        default="data/shl_product_catalog.json",
        help="Path to the SHL catalog JSON file",
    )
    parser.add_argument(
        "--conversation",
        default=None,
        help="Run only this conversation ID (e.g. C1, C9)",
    )
    parser.add_argument(
        "--probes-only",
        action="store_true",
        help="Run only the behavior probe conversations, skip full conversations",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-turn output, show only summary",
    )
    args = parser.parse_args()

    asyncio.run(run_full_evaluation(
        base_url=args.url.rstrip("/"),
        catalog_path=args.catalog,
        conversation_filter=args.conversation,
        probes_only=args.probes_only,
        verbose=not args.quiet,
    ))


if __name__ == "__main__":
    main()
