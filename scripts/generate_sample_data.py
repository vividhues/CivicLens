"""Regenerate synthetic demo."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

OUTPUT = Path(__file__).resolve().parent.parent / "data" / "sample" / "civic_feedback.csv"
ROWS = 391

REGIONS = [
    "Bihar", "Karnataka", "Andhra Pradesh", "Madhya Pradesh", "Punjab",
    "West Bengal", "Tamil Nadu", "Maharashtra", "Haryana", "Rajasthan",
    "Telangana", "Assam", "Uttar Pradesh", "Gujarat", "Odisha",
]
CATEGORIES = [
    "Women farmer", "Marginal farmer", "Smallholder farmer", "Tenant farmer",
    "Agricultural worker", "Farmer cooperative",
]
CHANNELS = ["Public meeting", "Online portal", "Common Service Centre", "Email", "Post"]
CLOSERS = {
    "positive": "Please implement it quickly.",
    "neutral": "The guidelines should clarify this before the window opens.",
    "negative": "This needs to be fixed before the pilot begins.",
}

# Clause_id comment sentiment
TEMPLATES: list[tuple[str, list[tuple[str, str]]]] = [
    ("1.1", [
        ("The direct income support will help {region} farmers cover rising input costs.", "positive"),
        ("The income support is welcome, but the amount may not keep pace with input costs in {region}.", "neutral"),
        ("Cash transfers without a plan to reduce input costs will not help farmers in {region}.", "negative"),
    ]),
    ("1.2", [
        ("A pilot for 2026-27 with an 18-month review is a sensible way to test the scheme.", "positive"),
        ("The pilot should be extended beyond {region} before the 18-month review, or the evidence will be thin.", "neutral"),
        ("A time-limited pilot creates uncertainty for farmers in {region}; make the scheme permanent.", "negative"),
    ]),
    ("1.3", [
        ("Linking payments to verification and available funds is responsible budgeting.", "positive"),
        ("'Subject to availability of funds' is vague; farmers in {region} need a payment calendar.", "neutral"),
        ("Payments cannot depend on funds being available at the last minute; guarantee the budget.", "negative"),
    ]),
    ("2.1", [
        ("The two-hectare eligibility limit is a practical way to reach smallholders in {region}.", "positive"),
        ("The two-hectare cut-off is a blunt rule for small and marginal farmers in {region}.", "neutral"),
        ("Limiting eligibility to two hectares will exclude many genuine farmers in {region}.", "negative"),
    ]),
    ("2.2", [
        ("Excluding holdings above two hectares keeps the scheme focused on smallholders.", "positive"),
        ("Farmers just above two hectares in {region} will be treated like large landowners.", "neutral"),
        ("The two-hectare ceiling punishes family farms in {region}; raise it to five hectares.", "negative"),
    ]),
    ("2.3", [
        ("Aadhaar-linked land records and a bank account are reasonable verification requirements.", "positive"),
        ("Aadhaar-linked land records are often outdated after inheritance in {region}.", "neutral"),
        ("Requiring Aadhaar, land records and a self-declaration will exclude tenant farmers in {region}.", "negative"),
    ]),
    ("2.4", [
        ("Allowing tenant farmers with a registered lease to apply is an important inclusion.", "positive"),
        ("Most tenants in {region} have only oral leases and cannot meet the tenancy certificate rule.", "neutral"),
        ("Requiring a registered lease shuts out sharecroppers in {region} who farm without formal papers.", "negative"),
    ]),
    ("3.1", [
        ("Six thousand rupees per hectare up to twelve thousand per household is meaningful support.", "positive"),
        ("It is unclear whether the six thousand rupees is per year or per crop season in {region}.", "neutral"),
        ("The per-hectare amount is too low to cover the input costs farmers in {region} face.", "negative"),
    ]),
    ("3.2", [
        ("Direct benefit transfer within 45 days is the right way to pay farmers in {region}.", "positive"),
        ("Payments in {region} took more than four months last year; the 45-day rule needs a penalty.", "neutral"),
        ("The 45-day promise is not credible after repeated delays in {region}.", "negative"),
    ]),
    ("3.3", [
        ("The 30 percent earmark for women farmers is an important step in {region}.", "positive"),
        ("The 30 percent earmark needs district-level monitoring so women in {region} actually benefit.", "neutral"),
        ("An earmark without joint titles or banking support will not reach women farmers in {region}.", "negative"),
    ]),
    ("3.4", [
        ("Using the subsidy for seeds, fertilizer and irrigation fits what farmers in {region} need.", "positive"),
        ("The subsidy should not be treated as a substitute for crop insurance or credit in {region}.", "neutral"),
        ("Input subsidies without insurance leave farmers in {region} exposed to crop failure.", "negative"),
    ]),
    ("4.1", [
        ("An online portal with a mobile-friendly version will make applying easier in {region}.", "positive"),
        ("The online-only portal will exclude older farmers in {region} who need paper forms.", "neutral"),
        ("Many farmers in {region} have no internet; the portal cannot be the only route.", "negative"),
    ]),
    ("4.2", [
        ("Common Service Centres can help applicants in {region} who lack internet access.", "positive"),
        ("CSC operators in {region} charge extra fees and need a published fixed rate.", "neutral"),
        ("CSC staff in {region} are untrained and unavailable during harvest; the model will fail.", "negative"),
    ]),
    ("4.3", [
        ("A clear 31 March deadline gives farmers in {region} time to prepare applications.", "positive"),
        ("The 31 March deadline falls during harvest in {region}; extend the window by six weeks.", "neutral"),
        ("Closing on 31 March will exclude farmers in {region} who receive land records late.", "negative"),
    ]),
    ("4.4", [
        ("An acknowledgement number and online tracking will make the process transparent.", "positive"),
        ("Applicants in {region} need an SMS acknowledgement, not only a portal login.", "neutral"),
        ("Tracking on the portal is useless for farmers in {region} without smartphones.", "negative"),
    ]),
    ("5.1", [
        ("A district grievance committee that responds within 30 days is a good safeguard.", "positive"),
        ("The district committee in {region} takes months to respond; publish a tracking number.", "neutral"),
        ("The grievance committee in {region} is inaccessible and has never resolved a complaint.", "negative"),
    ]),
    ("5.2", [
        ("Informing rejected applicants in writing with an appeal route is fair and transparent.", "positive"),
        ("Rejection letters in {region} do not explain the appeal route clearly enough.", "neutral"),
        ("Rejected farmers in {region} are not told the real reason or how to appeal.", "negative"),
    ]),
    ("5.3", [
        ("Escalating unresolved complaints to the state nodal officer gives farmers a second chance.", "positive"),
        ("The escalation path to the state nodal officer is not published in {region}.", "neutral"),
        ("Escalation to a distant nodal officer will not help complainants in {region}.", "negative"),
    ]),
    ("6.1", [
        ("An annual audit of payments, eligibility and rejections is a strong accountability measure.", "positive"),
        ("The annual audit should sample rejected applications in {region}, not only approved payments.", "neutral"),
        ("An annual audit is too infrequent to catch errors in {region} during the pilot.", "negative"),
    ]),
    ("6.2", [
        ("A public dashboard with district-wise data will strengthen trust in {region}.", "positive"),
        ("The dashboard should publish approval and rejection data for each district in {region}.", "neutral"),
        ("A dashboard without beneficiary-level data will hide exclusion errors in {region}.", "negative"),
    ]),
    ("6.3", [
        ("Independent social audits with farmer participation will keep the scheme honest.", "positive"),
        ("Social audits in {region} need funding and a fixed calendar to be meaningful.", "neutral"),
        ("Social audits in only ten percent of districts will miss problems in {region}.", "negative"),
    ]),
    ("7.1", [
        ("Continuing support for existing beneficiaries for one year provides a fair transition.", "positive"),
        ("Existing beneficiaries in {region} need automatic migration, not a fresh application.", "neutral"),
        ("Ending support after one year will abruptly hurt existing beneficiaries in {region}.", "negative"),
    ]),
    ("7.2", [
        ("Reviewing the scheme after 18 months with an interim report is a good approach.", "positive"),
        ("The 18-month review is too late; publish an interim report after the first season.", "neutral"),
        ("Waiting 18 months to review will leave problems in {region} uncorrected for too long.", "negative"),
    ]),
    ("8.1", [
        ("Encouraging crop diversification, soil testing and efficient irrigation is valuable.", "positive"),
        ("Promoting millet without a water plan will worsen groundwater depletion in {region}.", "neutral"),
        ("Environmental safeguards are only advisory and will be ignored by farmers in {region}.", "negative"),
    ]),
    ("8.2", [
        ("Processing organic and rainfed farmers under the same rules with advisory support is fair.", "positive"),
        ("Organic and rainfed farmers in {region} need premium prices, not only advisory support.", "neutral"),
        ("Treating organic and rainfed farmers like conventional farms ignores their higher costs.", "negative"),
    ]),
    ("9.1", [
        ("Defining operational landholding as the area actually cultivated is clear and fair.", "positive"),
        ("The operational landholding definition is unclear for leased and sharecropped land in {region}.", "neutral"),
        ("The operational landholding definition will be used to exclude tenants in {region}.", "negative"),
    ]),
    ("9.2", [
        ("Defining a smallholder farmer as having up to two hectares matches the eligibility rule.", "positive"),
        ("The smallholder definition should reflect local land productivity, not only hectares.", "neutral"),
        ("The two-hectare definition of smallholder is too narrow for {region}.", "negative"),
    ]),
    ("9.3", [
        ("Defining household as the applicant, spouse and dependent children is sensible.", "positive"),
        ("The household definition may exclude extended families that farm together in {region}.", "neutral"),
        ("The household cap will split joint families in {region} and reduce the support they receive.", "negative"),
    ]),
]


def build_frame(rows: int = ROWS) -> pd.DataFrame:
    start = pd.Timestamp("2026-01-05 09:00:00")
    records = []
    for index in range(rows):
        clause_id, variants = TEMPLATES[index % len(TEMPLATES)]
        text, sentiment = variants[(index // len(TEMPLATES) + index) % len(variants)]
        region = REGIONS[index % len(REGIONS)]
        comment = text.format(region=region)
        if index % 3 != 2:
            comment += " " + CLOSERS[sentiment]
        if sentiment == "positive":
            rating = 5 if index % 2 else 4
        elif sentiment == "negative":
            rating = 1 if index % 2 else 2
        else:
            rating = 3
        records.append(
            {
                "comment_id": f"CM-{index + 1:04d}",
                "comment": comment,
                "date": (start + pd.Timedelta(minutes=270 * index)).strftime("%Y-%m-%d %H:%M:%S"),
                "author_id": f"USR-{index + 1:04d}",
                "region": region,
                "respondent_category": CATEGORIES[(index // 3) % len(CATEGORIES)],
                "channel": CHANNELS[(index // 2) % len(CHANNELS)],
                "policy_clause": clause_id,
                "rating": rating,
                "sentiment_label": sentiment,
            }
        )
    return pd.DataFrame(records)


if __name__ == "__main__":
    frame = build_frame()
    frame.to_csv(OUTPUT, index=False, encoding="utf-8")
    print(f"Wrote {len(frame)} synthetic rows to {OUTPUT}")
