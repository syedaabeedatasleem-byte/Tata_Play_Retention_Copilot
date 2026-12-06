
"""Client for the offline mock LLM or optional live OpenRouter API."""

import os
import time
import requests
import mock_llm


BASE_DELAY = 0.05
MODEL = "openai/gpt-4o-mini"
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"


def call_llm(messages, temperature=0, max_tokens=300):
    """Send chat messages, retry rate limits, and return response text."""

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    mode = os.getenv("LLM_MODE", "mock").lower()

    if mode == "live":
        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is missing. Live mode requires an API key."
            )

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

        post_function = requests.post
        url = LIVE_URL

    else:
        headers = {
            "Authorization": "Bearer offline-demo",
            "Content-Type": "application/json"
        }

        post_function = mock_llm.post
        url = mock_llm.URL

    for attempt in range(4):
        response = post_function(
            url,
            headers=headers,
            json=payload
        )

        if response.status_code == 429 and attempt < 3:
            time.sleep(BASE_DELAY * (2 ** attempt))
            continue

        if response.status_code != 200:
            raise RuntimeError(
                f"LLM request failed: HTTP {response.status_code} - "
                f"{response.text}"
            )

        result = response.json()
        choice = result["choices"][0]
        finish_reason = choice.get("finish_reason")

        if finish_reason == "length":
            print("Warning: Response may be incomplete because max_tokens was reached.")

        return choice["message"]["content"]

    raise RuntimeError("LLM request failed after 3 rate-limit retries.")
