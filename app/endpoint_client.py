"""Session 4 - Client for the deployed Vertex AI endpoint."""

from typing import Any

import requests
from google.auth.transport.requests import AuthorizedSession

from src.constants import ENDPOINT_URL, GCP_PROJECT_ID, MAX_NEW_TOKENS
from src.gcp_auth import get_credentials

MAX_ATTEMPTS = 2  # the endpoint sometimes drops a connection without response

# The handler already defaults to the evaluated decoding (temperature 0.7, top_p 0.9) and caps
# max_new_tokens at the same value
DEFAULT_GENERATION_PARAMETERS: dict[str, Any] = {"max_new_tokens": MAX_NEW_TOKENS}


def get_session() -> AuthorizedSession:
    """HTTP session authenticated with the Application Default Credentials (no gcloud CLI needed)."""
    return AuthorizedSession(get_credentials(GCP_PROJECT_ID))


def predict(fact: str, parameters: dict[str, Any] | None = None, timeout: int = 120) -> str:
    """Send one banal fact to the endpoint and return the generated LinkedIn post."""
    body = {
        "instances": [{"message": fact}],
        "parameters": {**DEFAULT_GENERATION_PARAMETERS, **(parameters or {})},
    }
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = get_session().post(ENDPOINT_URL, json=body, timeout=timeout)
            break
        except requests.ConnectionError:
            if attempt == MAX_ATTEMPTS:
                raise
    response.raise_for_status()
    predictions = response.json()["predictions"]
    # Some container versions wrap the handler output once more
    if isinstance(predictions, dict) and "predictions" in predictions:
        predictions = predictions["predictions"]
    first = predictions[0]
    return first["response"] if isinstance(first, dict) else str(first)
