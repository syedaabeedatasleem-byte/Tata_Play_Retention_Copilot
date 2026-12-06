"""Tata Play Retention and Support Copilot.

Runs ticket classification, ticket extraction, policy Q&A,
and retention brief generation using the offline or live LLM client.
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd
from llm_client import call_llm


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
POLICY_DIR = ROOT / "data" / "policies"
TICKET_FILE = ROOT / "data" / "raw" / "tickets.csv"
PRIORITY_FILE = OUTPUT_DIR / "retention_priority.csv"
SUBSCRIBER_FILE = ROOT / "data" / "clean" / "subscribers.csv"
RECHARGE_FILE = ROOT / "data" / "clean" / "recharges.csv"

CATEGORIES = {"billing", "signal", "plan_change", "cancellation"}


def load_policy_context():
    """Load all policy text files into one context."""
    sections = []
    for path in sorted(POLICY_DIR.glob("*.txt")):
        sections.append(
            f"POLICY FILE: {path.name}\n{path.read_text(encoding='utf-8')}"
        )
    if not sections:
        raise FileNotFoundError(f"No policy files found in {POLICY_DIR}")
    return "\n\n".join(sections)


def load_tickets():
    """Load and validate support tickets."""
    if not TICKET_FILE.exists():
        raise FileNotFoundError(TICKET_FILE)
    tickets = pd.read_csv(TICKET_FILE)
    required = {"ticket_id", "subscriber_id", "text", "true_category"}
    missing = required - set(tickets.columns)
    if missing:
        raise ValueError(f"Ticket data is missing columns: {sorted(missing)}")
    return tickets


def classify_tickets():
    """Classify every support ticket and save the results."""
    tickets = load_tickets()

    system = (
        "TICKET CLASSIFIER\n"
        "You are a customer support ticket classifier. "
        "Classify each ticket into exactly one category: "
        "billing, signal, plan_change, cancellation. "
        "Return only the category name. Do not include explanations."
    )

    predictions = []
    for text in tickets["text"].fillna(""):
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": f"Classify this support ticket:\n{text}"}
        ]
        prediction = call_llm(messages, temperature=0, max_tokens=50)
        prediction = prediction.strip().lower()

        if prediction not in CATEGORIES:
            prediction = "billing"

        predictions.append(prediction)

    result = tickets.copy()
    result["predicted_category"] = predictions
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / "ticket_classification.csv"
    result.to_csv(output, index=False)

    readable = result[result["text"].fillna("").str.strip() != "..."]
    accuracy = (
        (readable["predicted_category"] == readable["true_category"]).mean()
        if len(readable) else 0
    )

    print("\nTICKET CLASSIFICATION")
    print("Total tickets:", len(result))
    print("Readable tickets:", len(readable))
    print("Readable accuracy:", round(float(accuracy), 4))
    print("Saved:", output)


def extract_ticket(ticket_text):
    """Extract structured fields and validate the returned JSON."""
    system = """
TICKET EXTRACTOR

Extract information from the customer ticket.
Return only valid JSON with these exact fields:
subscriber_id, category, urgency, wants_refund.

subscriber_id must be a TP number or null.
category must be billing, signal, plan_change, or cancellation.
urgency must be an integer from 1 to 5.
wants_refund must be true or false.
"""
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": ticket_text}
    ]

    for attempt in range(2):
        response = call_llm(messages, temperature=0, max_tokens=150)
        try:
            result = json.loads(response)
            assert set(result) == {
                "subscriber_id", "category", "urgency", "wants_refund"
            }
            assert result["category"] in CATEGORIES
            assert isinstance(result["urgency"], int)
            assert 1 <= result["urgency"] <= 5
            assert isinstance(result["wants_refund"], bool)
            sid = result["subscriber_id"]
            assert sid is None or (
                isinstance(sid, str) and re.fullmatch(r"TP\d{5}", sid)
            )
            return result
        except (ValueError, AssertionError, TypeError):
            if attempt == 0:
                messages.extend([
                    {"role": "assistant", "content": response},
                    {
                        "role": "user",
                        "content": "VALIDATION ERROR: Return corrected valid JSON only."
                    }
                ])

    raise ValueError("Ticket extraction failed validation after retry.")


def extract_all_tickets():
    """Extract structured information from every ticket."""
    tickets = load_tickets()
    records = []

    for _, row in tickets.iterrows():
        record = extract_ticket(str(row["text"]))
        record["ticket_id"] = row["ticket_id"]
        records.append(record)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / "ticket_extractions.jsonl"
    with output.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("\nTICKET EXTRACTION")
    print("Tickets processed:", len(records))
    print("Saved:", output)


def ask_policy(question, context=None):
    """Answer a question using only the supplied policy context."""
    if context is None:
        context = load_policy_context()

    system = """
POLICY ASSISTANT

You are a customer support policy assistant.
Answer using only the supplied context.
Do not invent policy rules.
If the context does not contain the answer, clearly say so.
Be concise and helpful.
"""
    user = f"CONTEXT:\n{context}\n\nQUESTION:\n{question}"
    return call_llm(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ],
        temperature=0,
        max_tokens=300
    )


def run_policy_examples():
    """Run three example policy questions."""
    context = load_policy_context()
    questions = [
        "What should a customer do if their recharge fails?",
        "What is the cancellation policy?",
        "What support is available for signal problems?"
    ]

    print("\nPOLICY ASSISTANT")
    for question in questions:
        print("\nQUESTION:", question)
        print("ANSWER:", ask_policy(question, context))


def generate_retention_briefs():
    """Generate briefs for the five highest-priority subscribers."""
    for path in [PRIORITY_FILE, SUBSCRIBER_FILE, RECHARGE_FILE]:
        if not path.exists():
            raise FileNotFoundError(path)

    priority = pd.read_csv(PRIORITY_FILE).head(5)
    subscribers = pd.read_csv(SUBSCRIBER_FILE)
    recharges = pd.read_csv(RECHARGE_FILE)

    required = {
        "subscriber_id", "churn_probability",
        "segment_name", "revenue_at_risk_inr"
    }
    missing = required - set(priority.columns)
    if missing:
        raise ValueError(f"Priority data missing columns: {sorted(missing)}")

    subscriber_fields = subscribers[
        ["subscriber_id", "tenure_months"]
    ].drop_duplicates("subscriber_id")

    failed = (
        recharges[recharges["status"].astype(str).str.lower() == "failed"]
        .groupby("subscriber_id")
        .size()
        .rename("n_failed_6m")
        .reset_index()
    )

    brief_data = priority.merge(
        subscriber_fields, on="subscriber_id", how="left"
    ).merge(failed, on="subscriber_id", how="left")

    brief_data["n_failed_6m"] = (
        brief_data["n_failed_6m"].fillna(0).astype(int)
    )

    records = []
    for _, row in brief_data.iterrows():
        probability = float(row["churn_probability"])
        risk_band = "High" if probability >= 0.65 else "Medium"

        user = f"""
subscriber_id: {row['subscriber_id']}
risk_band: {risk_band}
tenure_months: {row['tenure_months']}
failed_recharges_6m: {row['n_failed_6m']}

POLICY CONTEXT:
{load_policy_context()}

Prepare a concise retention brief in JSON.
Include subscriber_id, risk_band, key_risk, and recommended_action.
Use only the supplied policy context for the recommended action.
"""
        response = call_llm(
            [
                {
                    "role": "system",
                    "content": (
                        "RETENTION BRIEF. Create a concise subscriber "
                        "retention brief using the supplied subscriber "
                        "details and policy context."
                    )
                },
                {"role": "user", "content": user}
            ],
            temperature=0,
            max_tokens=300
        )

        records.append({
            "subscriber_id": str(row["subscriber_id"]),
            "churn_probability": probability,
            "risk_band": risk_band,
            "brief": response
        })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / "retention_briefs.jsonl"
    with output.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("\nRETENTION BRIEFS")
    print("Briefs generated:", len(records))
    print("Saved:", output)


def main():
    parser = argparse.ArgumentParser(
        description="Tata Play Retention and Support Copilot"
    )
    parser.add_argument(
        "--task",
        choices=["all", "classify", "extract", "policy", "retention"],
        default="all",
        help="Select a Part D task (default: all)"
    )
    args = parser.parse_args()

    if args.task in ("all", "classify"):
        classify_tickets()
    if args.task in ("all", "extract"):
        extract_all_tickets()
    if args.task in ("all", "policy"):
        run_policy_examples()
    if args.task in ("all", "retention"):
        generate_retention_briefs()


if __name__ == "__main__":
    main()
