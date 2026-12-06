
"""Reconstructed deterministic offline mock LLM."""

import json
import re

URL = "https://mock-llm.local/v1/chat/completions"
_call_count = 0


class MockResponse:
    """Represent an HTTP response."""

    def __init__(self, status_code, data):
        """Initialize the response."""
        self.status_code = status_code
        self._data = data
        self.text = json.dumps(data)

    def json(self):
        """Return response data."""
        return self._data


def reset():
    """Reset the request counter."""
    global _call_count
    _call_count = 0


def _response(content, finish_reason="stop"):
    """Create a chat completion response."""
    return MockResponse(200, {
        "choices": [{
            "message": {"role": "assistant", "content": content},
            "finish_reason": finish_reason
        }]
    })


def _content(messages, role):
    """Get message content for a role."""
    for message in messages:
        if message.get("role") == role:
            return str(message.get("content", ""))
    return ""


def _generate(messages, payload):
    """Generate deterministic responses for project tasks."""
    system = _content(messages, "system").upper()
    user = _content(messages, "user")

    if "TICKET CLASSIFIER" in system:
        text = user.lower()
        if any(x in text for x in ["cancel", "disconnect", "terminate"]):
            return "cancellation"
        if any(x in text for x in ["plan", "upgrade", "downgrade", "package"]):
            return "plan_change"
        if any(x in text for x in ["signal", "picture", "channel", "screen"]):
            return "signal"
        return "billing"

    if "TICKET EXTRACTOR" in system:
        match = re.search(r"TP\d{5}", user.upper())
        category = "billing"
        low = user.lower()

        if any(x in low for x in ["cancel", "disconnect"]):
            category = "cancellation"
        elif any(x in low for x in ["signal", "picture"]):
            category = "signal"
        elif any(x in low for x in ["plan", "upgrade"]):
            category = "plan_change"

        return json.dumps({
            "subscriber_id": match.group(0) if match else None,
            "category": category,
            "urgency": 3,
            "wants_refund": any(x in low for x in ["refund", "money back"])
        })

    if "POLICY ASSISTANT" in system:
        if "CONTEXT:" in user:
            context = user.split("CONTEXT:", 1)[1].split("QUESTION:", 1)[0].strip()
            question = user.split("QUESTION:", 1)[-1].strip()
            if context:
                return (
                    "Based only on the supplied context, please follow the "
                    "applicable policy. Question: " + question
                )
        return "The supplied policy context is insufficient to answer."

    if "RETENTION BRIEF" in system:
        subscriber = "Unknown"
        risk = "Unknown"
        tenure = "Unknown"

        for line in user.splitlines():
            if line.startswith("subscriber_id:"):
                subscriber = line.split(":", 1)[1].strip()
            elif line.startswith("risk_band:"):
                risk = line.split(":", 1)[1].strip()
            elif line.startswith("tenure_months:"):
                tenure = line.split(":", 1)[1].strip()

        return json.dumps({
            "subscriber_id": subscriber,
            "risk_band": risk,
            "brief": (
                f"Prioritise a policy-compliant retention contact for "
                f"{subscriber}. Review support needs and tenure ({tenure} months). "
                f"Risk band: {risk}."
            )
        })

    return "Hello! This is the offline mock assistant."


def post(url, headers=None, json=None):
    """Simulate an offline chat-completion API request."""
    global _call_count
    _call_count += 1

    if url != URL:
        return MockResponse(404, {"error": "Not found"})

    headers = headers or {}
    if not headers.get("Authorization") or not headers.get("Content-Type"):
        return MockResponse(401, {"error": "Unauthorized"})

    if _call_count % 9 == 0:
        return MockResponse(429, {"error": "Rate limit exceeded"})

    payload = json or {}
    messages = payload.get("messages", [])
    answer = _generate(messages, payload)

    max_tokens = payload.get("max_tokens", 300)
    if max_tokens <= 3:
        answer = " ".join(answer.split()[:max_tokens])
        return _response(answer, "length")

    return _response(answer)
