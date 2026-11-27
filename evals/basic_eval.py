
import json
from pathlib import Path

from app.agent import run_agent
from evals.llm_judge import judge_answer


CASES_PATH = Path(__file__).parent / "cases.json"


def load_cases() -> list[dict]:
    with open(CASES_PATH, "r", encoding="utf-8") as file:
        cases = json.load(file)

    ids = [case["id"] for case in cases]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate evaluation case IDs")

    return cases


def evaluate_case(case: dict) -> dict:
    # ------------------------------------------
    # 1. Run the real support agent
    # ------------------------------------------
    result = run_agent(case["question"])

    answer = result["answer"]
    trace = result["trace"]

    tools_used = [
        step["tool"]
        for step in trace
        if step.get("tool")
    ]

    # ------------------------------------------
    # 2. Existing deterministic evaluation
    # ------------------------------------------
    tools_correct = all(
        tool in tools_used
        for tool in case["expected_tools"]
    )

    answer_correct = all(
        expected.lower() in answer.lower()
        for expected in case["expected_answer_contains"]
    )

    # Assumes trace contains only tool calls.
    tool_calls = len(tools_used)

    efficient = (
        tool_calls <= case["max_tool_calls"]
    )

    deterministic_passed = (
        tools_correct
        and answer_correct
        and efficient
    )

    # ------------------------------------------
    # 3. New LLM-as-Judge evaluation
    # ------------------------------------------
    reference_facts = case.get("reference_facts", [])

    judge_result = None
    judge_status = "NOT_RUN"
    judge_error = None

    if reference_facts:
        try:
            judge_result = judge_answer(
                question=case["question"],
                answer=answer,
                reference_facts=reference_facts,
            )

            judge_passed = (
                judge_result.correct
                and judge_result.complete
            )

            judge_status = (
                "PASS" if judge_passed else "FAIL"
            )

        except Exception as error:
            # Never treat an API or parsing error
            # as a successful evaluation.
            judge_status = "ERROR"
            judge_error = type(error).__name__

    # ------------------------------------------
    # 4. Determine overall case status
    # ------------------------------------------
    if not deterministic_passed:
        status = "FAIL"
    elif judge_status in ("FAIL", "ERROR"):
        status = "FAIL"
    elif judge_status == "NOT_RUN":
        status = "PARTIAL"
    else:
        status = "PASS"

    return {
        "id": case["id"],
        "status": status,
        "tools_used": tools_used,
        "tool_calls": tool_calls,
        "deterministic": {
            "passed": deterministic_passed,
            "tools_correct": tools_correct,
            "answer_keyword_check": answer_correct,
            "efficient": efficient,
        },
        "judge_status": judge_status,
        "judge_result": (
            judge_result.model_dump()
            if judge_result is not None
            else None
        ),
        "judge_error": judge_error,
    }


def main():
    cases = load_cases()
    results = []

    print("\n--- AGENT EVALUATION ---")

    for case in cases:
        print(f"\nEvaluating: {case['id']}")

        result = evaluate_case(case)
        results.append(result)

        print("Status:", result["status"])
        print("Tools:", result["tools_used"])
        print(
            "Deterministic:",
            result["deterministic"]["passed"]
        )
        print("LLM Judge:", result["judge_status"])

        judge = result["judge_result"]

        if judge is not None:
            print("Correct:", judge["correct"])
            print("Complete:", judge["complete"])
            print("Reason:", judge["reason"])
            print("Missing facts:", judge["missing_facts"])

        if result["judge_error"]:
            print("Judge error:", result["judge_error"])

    # ------------------------------------------
    # 5. Final summary
    # ------------------------------------------
    passed = sum(
        r["status"] == "PASS"
        for r in results
    )

    partial = sum(
        r["status"] == "PARTIAL"
        for r in results
    )

    failed = sum(
        r["status"] == "FAIL"
        for r in results
    )

    print("\n--- SUMMARY ---")
    print("Total:", len(results))
    print("Fully passed:", passed)
    print("Partially evaluated:", partial)
    print("Failed:", failed)

    if partial:
        print(
            "\nWARNING: Some cases have no "
            "reference facts and were not "
            "evaluated by the LLM judge."
        )

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
