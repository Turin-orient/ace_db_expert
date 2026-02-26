"""
test_dynamic_playbook.py
========================
Quick verification that the DynamicPlaybook engine works:
  1. Initialize empty playbook
  2. Load legacy playbook text
  3. Route a query to correct chapter
  4. Retrieve relevant rules
  5. Assemble a positionally-optimised prompt
  6. Apply curator operations (ADD)
  7. Save / reload persistence
  8. Export back to legacy text format
"""
import os
import sys
import json
import tempfile

# Add ace-v to path so imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from playbook_engine import DynamicPlaybook


def main():
    print("=" * 60)
    print("TEST: DynamicPlaybook (Multi-tier Memory Engine)")
    print("=" * 60)

    # ====== 1. Create empty playbook ======
    print("\n[1] Creating empty DynamicPlaybook ...")
    dp = DynamicPlaybook()
    assert len(dp) == 0, "Should start empty"
    print(f"    ✅ Empty playbook created: {dp}")

    # ====== 2. Load from legacy text ======
    legacy_text = """## STRATEGIES & INSIGHTS
[fin-00001] helpful=5 harmful=0 :: When analyzing financial statements, always check for off-balance-sheet items.
[fin-00002] helpful=3 harmful=1 :: Use the DuPont identity to decompose ROE into margin, turnover and leverage.

## FORMULAS & CALCULATIONS
[calc-00001] helpful=8 harmful=0 :: NPV = sum of CF_t / (1+r)^t for t=0..n.  Always use the period rate, not the annual rate.
[calc-00002] helpful=2 harmful=0 :: IRR is the rate r that makes NPV=0. Use bisection or Newton's method.

## COMMON MISTAKES TO AVOID
[err-00001] helpful=6 harmful=0 :: Do not confuse nominal and real interest rates when discounting.
[err-00002] helpful=4 harmful=0 :: Always convert percentages to decimals before calculation.

## OTHERS
[misc-00001] helpful=1 harmful=0 :: When in doubt, show all intermediate steps.
"""
    print("\n[2] Loading legacy playbook text ...")
    dp.load_from_text(legacy_text)
    assert len(dp) == 7, f"Expected 7 rules, got {len(dp)}"
    print(f"    ✅ Imported {len(dp)} rules")

    # ====== 3. Route a query ======
    print("\n[3] Testing Tier 2 routing ...")
    chapters = dp.route("What is the present value of these cash flows?", top_k=2)
    print(f"    Routed to chapters: {chapters}")
    assert len(chapters) == 2, "Should return 2 chapters"
    # Formulas/calculations or strategies should be top
    print(f"    ✅ Routing works")

    # ====== 4. Retrieve rules ======
    print("\n[4] Testing Tier 3 retrieval ...")
    results = dp.retrieve("How to calculate NPV?", chapters=chapters, top_k=3)
    print(f"    Retrieved {len(results)} rules:")
    for r in results:
        print(f"      [{r['id']}] score={r['score']:.3f} :: {r['content'][:60]}...")
    assert len(results) > 0, "Should retrieve at least 1 rule"
    # NPV rule should be the top hit
    assert any("NPV" in r["content"] for r in results), "NPV rule should be retrieved"
    print(f"    ✅ Retrieval works, NPV rule found")

    # ====== 5. Assemble prompt ======
    print("\n[5] Testing prompt assembly (positional optimisation) ...")
    prompt = dp.assemble_prompt(
        question="Calculate the NPV of the following project with r=10%.",
        task_context="Year 1: $100, Year 2: $150, Year 3: $200. Initial investment: $300.",
        reflection="(empty)",
        top_k=3,
    )
    print(f"    Prompt length: {len(prompt)} chars")
    # Check structure markers
    assert "SYSTEM RULES (IMMUTABLE)" in prompt, "Missing Tier 1 core rules"
    assert "PRIMARY TASK" in prompt, "Missing HEAD section"
    assert "ANSWER THE QUESTION" in prompt, "Missing TAIL section"
    assert "NPV" in prompt, "NPV rule should appear in prompt"
    print(f"    ✅ Prompt assembled with positional optimisation")
    print(f"    Preview (first 300 chars):\n    {prompt[:300]}...")

    # ====== 6. Curator operations ======
    print("\n[6] Testing curator operations (ADD) ...")
    ops = [
        {"type": "ADD", "section": "common_mistakes_to_avoid",
         "content": "Remember to annualise returns before comparing across different holding periods."},
        {"type": "ADD", "section": "strategies_and_insights",
         "content": "For DCF analysis, use WACC as the discount rate for firm-level valuations."},
    ]
    applied = dp.apply_curator_operations(ops)
    assert applied == 2, f"Expected 2 applied, got {applied}"
    assert len(dp) == 9, f"Expected 9 rules, got {len(dp)}"
    print(f"    ✅ Applied {applied} operations, total rules: {len(dp)}")

    # ====== 7. Save / reload ======
    print("\n[7] Testing persistence (save → load) ...")
    with tempfile.TemporaryDirectory() as tmpdir:
        dp.save(tmpdir)
        dp2 = DynamicPlaybook(persist_dir=tmpdir)
        assert len(dp2) == len(dp), f"Loaded {len(dp2)} rules, expected {len(dp)}"
        print(f"    ✅ Saved and reloaded {len(dp2)} rules")

    # ====== 8. Export to legacy text ======
    print("\n[8] Testing export to legacy format ...")
    exported = dp.export_to_text()
    assert "## STRATEGIES & INSIGHTS" in exported
    assert "## COMMON MISTAKES TO AVOID" in exported
    lines_with_bullets = [l for l in exported.split("\n") if l.strip().startswith("[")]
    assert len(lines_with_bullets) == 9, f"Expected 9 bullet lines, got {len(lines_with_bullets)}"
    print(f"    ✅ Exported {len(lines_with_bullets)} bullets to legacy text format")

    # ====== 9. Stats ======
    print("\n[9] Testing get_stats() ...")
    stats = dp.get_stats()
    print(f"    Stats: {json.dumps(stats, indent=2)}")
    assert stats["total_bullets"] == 9
    print(f"    ✅ Stats OK")

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED ✅")
    print("=" * 60)


if __name__ == "__main__":
    main()
