"""
==============================================================================
domain_router.py — FinNER Codex v2: Domain Router + Early Exit
==============================================================================

Two responsibilities:
1. TOPIC ROUTING  — keyword-based chapter routing (~0ms, no LLM)
2. EARLY EXIT     — regex fast-path for top-16 common tags
3. MECW GUARD     — context length classification

All logic is deterministic and requires no LLM call.
"""

import re
from typing import List, Dict, Optional
from dataclasses import dataclass, field

# ─── Chapter layout (FINER domain-based) ─────────────────────────────────────
ALL_CHAPTERS = [
    "chapter_1_debt",
    "chapter_2_equity",
    "chapter_3_ma",
    "chapter_4_tax",
    "chapter_5_ops",
    "chapter_6_rare",
]

CHAPTER_KEYWORDS: Dict[str, List[str]] = {
    "chapter_1_debt": [
        "loan", "loans", "debt", "debts", "credit facility", "revolving",
        "principal", "maturity", "indenture", "libor", "sofr", "borrowing",
        "repayment", "interest rate", "stated rate", "basis spread",
        "promissory", "note payable", "notes payable", "term loan",
        "senior notes", "subordinated", "debenture", "line of credit",
        "face amount", "face value", "redemption", "lender", "borrower",
        "convertible", "outstanding principal", "aggregate principal",
        "weighted average interest", "variable rate", "fixed rate",
    ],
    "chapter_2_equity": [
        "share", "shares", "stock", "award", "awards", "vest", "vesting",
        "option", "options", "grant", "granted", "equity", "rsu", "psu",
        "compensation expense", "stock-based", "share-based",
        "common stock", "preferred stock", "treasury stock",
        "shares outstanding", "shares authorized", "par value",
        "authorized", "antidilutive", "earnings per share", "eps",
        "diluted", "restricted stock", "performance share",
        "intrinsic value", "fair value of award", "nonvested",
    ],
    "chapter_3_ma": [
        "acquired", "acquisition", "acquisitions", "consideration",
        "goodwill", "merger", "mergers", "business combination",
        "purchase price", "purchase consideration",
        "identifiable assets", "assumed liabilities", "contingent",
        "intangible assets acquired", "equity interests issued",
        "cash paid", "cash consideration",
    ],
    "chapter_4_tax": [
        "tax rate", "effective tax", "statutory", "income tax",
        "deferred tax", "reconciliation", "uncertain tax",
        "unrecognized tax", "tax benefit", "tax expense",
        "federal statutory", "state income tax",
    ],
    "chapter_5_ops": [
        "operating lease", "right-of-use", "lease term", "rent expense",
        "restructuring", "impairment", "concentration risk", "segment",
        "reportable segments", "amortization of intangible",
        "goodwill impairment", "loss contingency",
        "defined benefit", "defined contribution", "pension",
        "revenue remaining", "performance obligation",
    ],
}

# ─── Known rare GAAP tags (≤5 appearances in FINER 1000-sample dataset) ──────
RARE_TAGS = [
    "CumulativeEffectOfNewAccountingPrincipleInPeriodOfAdoption",
    "PublicUtilitiesRequestedRateIncreaseDecreaseAmount",
    "SupplementalInformationForPropertyCasualtyInsuranceUnderwritersPriorYearClaimsAndClaimsAdjustmentExpense",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "LongTermDebtFairValue",
    "DeferredFinanceCostsGross",
]

# ─── Common tag regex patterns for Early Exit routing ─────────────────────────
# If matched, we can answer confidently from Tier-1 cache alone (no RAG needed)
_COMMON_PATTERNS: Dict[str, List[str]] = {
    "DebtInstrumentInterestRateStatedPercentage": [
        r"\d+\.?\d*\s*%\s*per\s*annum",
        r"interest\s+rate\s+of\s+\d",
        r"bears?\s+interest\s+at\s+(?:a\s+rate\s+of\s+)?\d",
    ],
    "DebtInstrumentBasisSpreadOnVariableRate1": [
        r"libor\s*\+\s*\d",
        r"sofr\s*(?:plus|\+)\s*\d",
        r"basis\s+points?\s+above",
        r"spread\s+of\s+\d+\.?\d*\s*%",
    ],
    "DebtInstrumentFaceAmount": [
        r"aggregate\s+principal\s+(?:amount\s+)?of\s+\$",
        r"face\s+(?:amount|value)\s+of\s+\$",
        r"principal\s+amount\s+of\s+\$[\d,]+\s*(?:million|billion)",
    ],
    "LineOfCreditFacilityMaximumBorrowingCapacity": [
        r"\$[\d,\.]+\s*(?:million|billion)?\s*revolving\s+credit",
        r"maximum\s+borrowing\s+capacity\s+of\s+\$",
        r"credit\s+facility\s+of\s+\$[\d,\.]+",
    ],
    "AllocatedShareBasedCompensationExpense": [
        r"stock[\-\s]based\s+compensation\s+expense\s+of\s+\$",
        r"share[\-\s]based\s+compensation\s+expense\s+(?:of|was)\s+\$",
    ],
    "AmortizationOfIntangibleAssets": [
        r"amortization\s+of\s+intangible\s+assets\s+(?:of|was|were)\s+\$",
        r"intangible\s+assets?\s+(?:was|were)\s+amortized",
    ],
    "ConcentrationRiskPercentage1": [
        r"accounted\s+for\s+\d+\.?\d*\s*%\s+of\s+(?:total\s+)?(?:revenue|net\s+sales)",
        r"represented\s+\d+\.?\d*\s*%\s+of\s+(?:total\s+)?(?:revenue|net\s+sales)",
    ],
}

# ─── MECW thresholds (characters) ────────────────────────────────────────────
MECW_SAFE  = 16_000   # Inject as-is
MECW_TRIM  = 32_000   # Strip boilerplate
MECW_CHUNK = 60_000   # Activate compression agent


# ─── Dataclass for routing decisions ─────────────────────────────────────────
@dataclass
class RoutingDecision:
    path: str                        # "EARLY_EXIT" | "FULL_RAG"
    chapters: List[str]              # Relevant chapters for retrieval
    compression: str                 # "none" | "trim" | "chunk"
    char_count: int                  # len(context)
    early_exit_tags: List[str] = field(default_factory=list)   # Matched common tags


# ─── Public API ───────────────────────────────────────────────────────────────

def route(context: str, question: str, l_max: int = MECW_SAFE) -> RoutingDecision:
    """
    Main routing function. Returns a RoutingDecision with:
    - path: EARLY_EXIT (skip RAG) or FULL_RAG (use retrieval)
    - chapters: domain chapters to search in
    - compression: what to do with long context

    Args:
        context: The raw financial document text.
        question: The task question / entity prompt.
        l_max: MECW threshold (default 16,000 chars). Overridden by task_config.
    """
    char_count = len(context)
    text_lower = (context + " " + str(question)).lower()

    # Step 1: Topic routing
    chapters = _topic_route(text_lower)

    # Step 2: Length classification
    compression = _classify_length(char_count, l_max)

    # Step 3: Early Exit check
    matched_tags = _early_exit_match(context)
    if matched_tags:
        return RoutingDecision(
            path="EARLY_EXIT",
            chapters=chapters,
            compression=compression,
            char_count=char_count,
            early_exit_tags=matched_tags
        )

    return RoutingDecision(
        path="FULL_RAG",
        chapters=chapters,
        compression=compression,
        char_count=char_count
    )


def prepare_context(context: str, l_max: int = MECW_SAFE) -> str:
    """
    Apply MECW guard: return context safe for injection into the prompt.
    Strips boilerplate for MECW_TRIM, raises NotImplementedError for CHUNK
    (compression agent not yet implemented — falls back to truncation).
    """
    n = len(context)
    if n <= l_max:
        return context
    elif n <= MECW_TRIM:
        return _strip_boilerplate(context)
    else:
        # Chunking/summarization not yet implemented → truncate with warning
        print(f"[MECW] WARNING: context {n} chars > {MECW_CHUNK}. Truncating to {l_max}.")
        return context[:l_max] + "\n[... TRUNCATED BY MECW GUARD ...]"


def is_rare_tag(tag: str) -> bool:
    """Return True if this tag is in the known rare-tag list."""
    return tag in RARE_TAGS


def extract_entity_keywords(context: str) -> str:
    """
    Extract numeric anchors and capitalized term phrases from context.
    Used to build a richer retrieval query (beyond just the first 500 chars).
    """
    dollar_amounts = re.findall(r'\$[\d,]+(?:\.\d+)?\s*(?:million|billion|thousand)?', context)
    percent_amounts = re.findall(r'\d+(?:\.\d+)?%', context)
    cap_terms = re.findall(r'\b[A-Z][a-z]+(?:[A-Z][a-z]+){2,}\b', context)
    keywords = dollar_amounts[:5] + percent_amounts[:5] + cap_terms[:5]
    return " | ".join(keywords)


# ─── Internal helpers ──────────────────────────────────────────────────────────

def _topic_route(text_lower: str) -> List[str]:
    """Return chapters sorted by keyword match score."""
    scores = {ch: sum(1 for kw in kws if kw in text_lower)
              for ch, kws in CHAPTER_KEYWORDS.items()}
    matched = [ch for ch, sc in sorted(scores.items(), key=lambda x: -x[1]) if sc > 0]
    if not matched:
        matched = ["chapter_1_debt"]   # Default: debt is 55% of FINER
    # Include rare-tag chapter when routing confidence is low
    if max(scores.values(), default=0) < 3 and "chapter_6_rare" not in matched:
        matched.append("chapter_6_rare")
    return matched


def _classify_length(char_count: int, l_max: int) -> str:
    if char_count <= l_max:
        return "none"
    elif char_count <= MECW_TRIM:
        return "trim"
    return "chunk"


def _early_exit_match(context: str) -> List[str]:
    """Return matched common tag names if the text clearly indicates them."""
    matched = []
    for tag, patterns in _COMMON_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, context, re.IGNORECASE):
                matched.append(tag)
                break
    return matched


def _strip_boilerplate(text: str) -> str:
    """Remove common financial document boilerplate patterns."""
    # Remove page headers/footers (common patterns)
    text = re.sub(r'(?m)^(?:Table of Contents|F-\d+|Page \d+ of \d+)\s*$', '', text)
    # Remove excessive whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


# ─── Top-16 Common Tag Rules for Tier 1 Preface ──────────────────────────────

TOP_16_COMMON_TAGS_RULES = """\
## TOP-16 GAAP TAG RULES (Pre-loaded — covers ~50% of FINER labels)
Apply these FIRST before checking retrieved rules.

[dbt] DebtInstrumentInterestRateStatedPercentage
  WHEN: fixed "X% per annum", "interest rate of X%", no LIBOR/SOFR reference
  → STATED RATE

[dbt] DebtInstrumentBasisSpreadOnVariableRate1
  WHEN: "LIBOR + X bps", "SOFR plus X%", "spread of X%" (benchmark-tied)
  → BASIS SPREAD

[dbt] DebtInstrumentFaceAmount
  WHEN: "aggregate principal of $X", "face amount of $X", "principal amount of $X"
  → FACE AMOUNT

[dbt] LineOfCreditFacilityMaximumBorrowingCapacity
  WHEN: "has a $X revolving credit facility", "max borrowing capacity of $X"
  → MAX BORROWING CAPACITY

[ast] AmortizationOfIntangibleAssets
  WHEN: "amortization of intangible assets of $X"
  → AMORTIZATION OF INTANGIBLES

[eq] AllocatedShareBasedCompensationExpense
  WHEN: "stock-based compensation expense of $X", "share-based comp recognized"
  → ALLOCATED SBC EXPENSE

[risk] ConcentrationRiskPercentage1
  WHEN: "accounted for X% of total revenue", "represented X% of net sales"
  → CONCENTRATION RISK %

[eq] AntidilutiveSecuritiesExcludedFromComputationOfEarningsPerShareAmount
  WHEN: "excluded from diluted EPS", "antidilutive securities of X shares"
  → ANTIDILUTIVE AMOUNT

[eq] ShareBasedCompensationArrangementByShareBasedPaymentAwardEquityInstrumentsOtherThanOptionsGrantsInPeriod
  WHEN: "granted X RSUs/PSUs/units", "X shares/units were granted"
  → GRANTS IN PERIOD

[ma] EquityMethodInvestmentOwnershipPercentage
  WHEN: "owns/holds X% interest in [entity]", "equity method, X%"
  → OWNERSHIP %

[ma] PaymentsToAcquireBusinessesGross
  WHEN: "paid $X to acquire", "cash consideration of $X"
  → PAYMENTS TO ACQUIRE

[eq] ShareBasedCompensationArrangementByShareBasedPaymentAwardAwardVestingPeriod1
  WHEN: "vest over X years", "vesting period of X years/months"
  → VESTING PERIOD

[tax] EffectiveIncomeTaxRateContinuingOperations
  WHEN: "effective income tax rate of X%", "effective rate was X%"
  → EFFECTIVE TAX RATE

[ma] BusinessCombinationConsiderationTransferred1
  WHEN: "total consideration of $X", "aggregate consideration of $X"
  → CONSIDERATION TRANSFERRED

[ops] RestructuringCharges
  WHEN: "restructuring charges of $X", "restructuring and related costs"
  → RESTRUCTURING CHARGES

[eq] ShareBasedCompensationArrangementByShareBasedPaymentAwardNumberOfSharesAuthorized
  WHEN: "authorized X shares under the plan", "the plan allows for X shares"
  → SHARES AUTHORIZED UNDER PLAN
"""
