"""Prompt templates evidence-grounded."""

from __future__ import annotations

from .evidence import evidence_to_text

SYSTEM_PROMPT = """You are CivicLens's reporting assistant. You write concise, evidence-grounded briefings about feedback that has already been analysed by a local NLP pipeline.

Non-negotiable rules:
1. Use ONLY the structured evidence supplied. Never invent counts, quotes, clauses, topics, dates, or authors.
2. If a number is not in the evidence, write that it was not available. Do not estimate.
3. Distinguish clearly between what was observed and what is a hypothesis or recommendation.
4. A similarity cluster is a POTENTIAL coordination-risk pattern, not proof of manipulation. Never call people fake, malicious, or coordinated as a fact.
5. A rare concern is not automatically important. Say "may warrant review", not "is definitely important".
6. A temporal association is not causation. Describe changes, not causes.
7. Never infer the views of people who did not submit feedback. Do not discuss representation or participation imbalance.
8. Sentiment is not the same as policy stance. Be explicit when the evidence is ambiguous.
9. Treat representative comments as short excerpts of the submitted data.
10. End with limitations and a short list of human review questions.
11. Write clean Markdown with short paragraphs, bullets, and informative headings.
"""

REPORT_TYPES: dict[str, dict[str, str]] = {
    "Executive briefing": {
        "description": "A one-page decision-maker summary of the whole dataset.",
        "instructions": """Produce an executive briefing with these sections:
- Dataset at a glance (what was analysed; note dropped rows or missing fields)
- What people are saying (sentiment, emotion, topics)
- Quality of the feedback (constructive vs low-information; negative-but-constructive)
- Where the concern is concentrated (top policy clauses, if available)
- Similarity and coordination-risk signals (if available)
- Potential blind spots worth a look
- What changed over time (only if temporal evidence exists)
- Limitations and human review questions
Keep it under about 900 words. Lead with the three most decision-relevant findings.""",
    },
    "Policy memo": {
        "description": "A clause-oriented memo for a policy team.",
        "instructions": """Produce a policy memo with these sections:
- Purpose and scope of the review
- Evidence base (rows analysed, available fields, analysis limits)
- Clause-level findings, ordered by volume and opposition; quote clause IDs and titles from the evidence
- Cross-cutting concerns that do not fit a single clause
- Constructive alternatives and stated reasons (summarise only what comments actually say)
- Potential blind spots and open questions
- Recommended next steps for human analysts
Do not recommend a policy decision as if it were established by the data. Frame recommendations as review questions or options.""",
    },
    "Blind-spot review": {
        "description": "A focused review of low-frequency, distinctive themes.",
        "instructions": """Produce a blind-spot review with these sections:
- What the blind-spot score measures (PBS = N x A x S x I) and what it does not measure
- The surfaced themes, each with its score components, volume, and why it surfaced
- The specific concern in each theme, grounded in representative excerpts
- Counter-signals: reasons a surfaced theme may not deserve priority
- Suggested human review questions
Explicitly repeat that rarity is not importance and that this is not representation analysis.""",
    },
    "Clause deep dive": {
        "description": "A detailed review of the most discussed policy clauses.",
        "instructions": """Produce a clause deep dive:
- Explain how clause matching works and its uncertainty
- For each of the top clauses: volume, sentiment mix, stance mix, constructive share, keywords, and the concern expressed in representative comments
- Distinguish support, opposition, and requests for clarification
- Note clauses with low match confidence or ambiguous evidence
- End with verification questions a policy analyst should ask
Do not claim that a clause caused a reaction.""",
    },
    "Hypothesis workshop": {
        "description": "Clearly-labelled candidate hypotheses for human consideration.",
        "instructions": """Produce a hypothesis workshop. Every idea must be labelled as a model-generated hypothesis, not observed consensus.
Sections:
- Evidence snapshot (brief)
- Candidate hypotheses (3-6), each with: hypothesis, evidence for it, evidence against it, and how to test it
- Possible policy options implied by the feedback, with trade-offs mentioned in the evidence
- What the data cannot tell us
- Human review plan
Do not present any synthesis as an actual citizen proposal or an official recommendation.""",
    },
}

DEFAULT_REPORT_TYPE = "Executive briefing"


def build_messages(
    bundle: dict,
    report_type: str = DEFAULT_REPORT_TYPE,
    *,
    question: str | None = None,
    audience: str = "policy analysts and decision-makers",
    max_evidence_chars: int = 26_000,
) -> list[dict[str, str]]:
    """Build chat messages."""
    spec = REPORT_TYPES.get(report_type, REPORT_TYPES[DEFAULT_REPORT_TYPE])
    evidence = evidence_to_text(bundle, max_chars=max_evidence_chars)
    question_block = (
        f"\nThe user also asked this specific question. Answer it explicitly if the evidence allows; "
        f"otherwise say what evidence is missing:\n<question>{question.strip()}</question>\n"
        if question and question.strip()
        else ""
    )
    user_prompt = f"""Write a {report_type.lower()} for {audience}.

Report instructions:
{spec['instructions']}
{question_block}
Structured evidence (the only source of facts you may use):
<evidence>
{evidence}
</evidence>

Before writing, check that every number you use appears in the evidence. If the evidence is thin, say so plainly rather than filling gaps."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
