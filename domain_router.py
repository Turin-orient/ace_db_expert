"""
==============================================================================
domain_router.py — FINER Domain Router
==============================================================================

Keyword-based chapter routing for FinNER Codex.
Routes a financial text to the relevant chapters BEFORE retrieval,
so only semantically appropriate rules are searched.

NO LLM call — pure keyword matching, ~0ms latency.

Chapters:
  chapter_1_debt   — Debt & Credit Instruments (~55% of FINER data)
  chapter_2_equity — Equity & Share-based Compensation (~20%)
  chapter_3_ma     — M&A & Acquisitions (~10%)
  chapter_4_tax    — Tax & Reconciliation (~8%)
  chapter_5_ops    — Operating & Other (~7%)
  chapter_6_rare   — Rare GAAP tags (<=5 appearances in FINER)
"""

import re
from typing import List

# ─── Chapter definitions ──────────────────────────────────────────────────────

ALL_CHAPTERS = [
    "chapter_1_debt",
    "chapter_2_equity",
    "chapter_3_ma",
    "chapter_4_tax",
    "chapter_5_ops",
    "chapter_6_rare",
]

# Keyword sets per chapter (lowercase)
CHAPTER_KEYWORDS = {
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
        "purchase price", "purchase consideration", "fair value of",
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
        "goodwill impairment", "loss contingency", "environmental",
        "defined benefit", "defined contribution", "pension",
        "revenue remaining", "performance obligation",
    ],
}

# Rare GAAP tags in FINER (<=5 occurrences) — always include chapter_6_rare
# when confidence is low or entity is unusual
RARE_TAGS = [
    "CumulativeEffectOfNewAccountingPrincipleInPeriodOfAdoption",
    "PublicUtilitiesRequestedRateIncreaseDecreaseAmount",
    "SupplementalInformationForPropertyCasualtyInsuranceUnderwritersPriorYearClaimsAndClaimsAdjustmentExpense",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "LongTermDebtFairValue",
    "DeferredFinanceCostsGross",
]

# Top-16 common tags for Tier 1 Preface (pre-loaded, NOT retrieved)
TOP_16_COMMON_TAGS_RULES = """## TOP-16 COMMON GAAP TAGS (Pre-loaded — covers ~50% of labels)
These are the most frequent tags in FINER. Check these FIRST before retrieval rules.

[COMMON-DEBT] DebtInstrumentInterestRateStatedPercentage:
  When you see: "X% per annum", "interest rate of X%", "at a rate of X%"
  AND no benchmark (LIBOR/SOFR/prime) is mentioned → STATED RATE

[COMMON-DEBT] DebtInstrumentBasisSpreadOnVariableRate1:
  When you see: "LIBOR + X bps", "SOFR plus X%", "prime rate plus X%",
  "spread of X%" → BASIS SPREAD (variable, benchmark-tied)

[COMMON-DEBT] DebtInstrumentFaceAmount:
  When you see: "aggregate principal of $X", "face amount of $X",
  "principal amount of $X", "original principal of $X" → FACE AMOUNT

[COMMON-DEBT] LineOfCreditFacilityMaximumBorrowingCapacity:
  When you see: "has a $X revolving credit facility", "$X credit facility",
  "maximum borrowing capacity of $X" → MAXIMUM BORROWING CAPACITY

[COMMON-ASSET] AmortizationOfIntangibleAssets:
  When you see: "amortization of intangible assets of $X",
  "intangible assets were amortized by $X" → AMORTIZATION OF INTANGIBLES

[COMMON-EQUITY] AllocatedShareBasedCompensationExpense:
  When you see: "stock-based compensation expense of $X",
  "share-based compensation expense recognized" → ALLOCATED SBC EXPENSE

[COMMON-RISK] ConcentrationRiskPercentage1:
  When you see: "accounted for X% of total revenue",
  "represented X% of net sales" → CONCENTRATION RISK PERCENTAGE

[COMMON-EQUITY] AntidilutiveSecuritiesExcludedFromComputationOfEarningsPerShareAmount:
  When you see: "excluded from diluted EPS", "antidilutive securities" → ANTIDILUTIVE

[COMMON-EQUITY] ShareBasedCompensation...GrantsInPeriod:
  When you see: "granted X shares/units", "X RSUs/PSUs were granted" → GRANTS IN PERIOD

[COMMON-MA] EquityMethodInvestmentOwnershipPercentage:
  When you see: "owns/holds X% of [entity]", "equity method investment, X%" → OWNERSHIP %

[COMMON-MA] PaymentsToAcquireBusinessesGross:
  When you see: "paid $X to acquire", "cash consideration of $X" → PAYMENTS TO ACQUIRE

[COMMON-EQUITY] ShareBasedCompensation...AwardVestingPeriod1:
  When you see: "vest over X years", "vesting period of X years" → VESTING PERIOD

[COMMON-TAX] EffectiveIncomeTaxRateContinuingOperations:
  When you see: "effective income tax rate of X%", "effective rate was X%" → EFFECTIVE RATE

[COMMON-MA] BusinessCombinationConsiderationTransferred1:
  When you see: "total consideration of $X", "aggregate consideration of $X" → CONSIDERATION

[COMMON-OPS] RestructuringCharges:
  When you see: "restructuring charges of $X", "restructuring costs" → RESTRUCTURING

[COMMON-EQUITY] ShareBasedCompensation...NumberOfSharesAuthorized:
  When you see: "authorized X shares under the plan", "the plan allows X shares" → AUTHORIZED
"""


def route(context: str, question: str) -> List[str]:
    """
    Route the input text to relevant chapters for targeted retrieval.

    Args:
        context: The financial document context.
        question: The task question.

    Returns:
        List of chapter names to search (always includes chapter_6_rare if score is low).
    """
    text = (context + " " + str(question)).lower()

    scores = {}
    for chapter, keywords in CHAPTER_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text)
        scores[chapter] = score

    # Select chapters with score > 0, sorted by relevance
    matched = [ch for ch, sc in sorted(scores.items(), key=lambda x: -x[1]) if sc > 0]

    # Always include top chapter if nothing matched
    if not matched:
        matched = ["chapter_1_debt"]  # default: debt is most common in FINER (55%)

    # Include chapter_6_rare if top score is low (uncertain routing)
    top_score = max(scores.values()) if scores else 0
    if top_score < 3:
        if "chapter_6_rare" not in matched:
            matched.append("chapter_6_rare")

    return matched


def is_rare_tag(tag: str) -> bool:
    """Return True if the tag is one of the known rare tags in FINER."""
    return tag in RARE_TAGS


def extract_entity_keywords(context: str, question: str) -> str:
    """
    Extract numeric values and key noun phrases from context for richer RAG queries.
    Avoids relying only on the first 500 chars (which may miss entities late in context).
    """
    # Extract dollar amounts: $X million, $X billion, X%
    dollar_amounts = re.findall(r'\$[\d,]+(?:\.\d+)?(?:\s*(?:million|billion|thousand))?', context)
    percent_amounts = re.findall(r'\d+(?:\.\d+)?%', context)
    # Extract capitalized financial terms (like tag candidates)
    cap_terms = re.findall(r'\b[A-Z][a-z]+(?:[A-Z][a-z]+){2,}\b', context)

    keywords = dollar_amounts[:5] + percent_amounts[:5] + cap_terms[:5]
    return " | ".join(keywords) if keywords else ""
