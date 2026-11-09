"""Application Default Credentials billed to the course project.

The local ADC may carry another quota project (where some APIs are disabled),
so every Google client of this repo gets credentials with an explicit quota project.
"""

import google.auth
from google.auth.credentials import Credentials


def get_credentials(project_id: str) -> Credentials:
    credentials, _ = google.auth.default(
        scopes=["https://www.googleapis.com/auth/cloud-platform"], quota_project_id=project_id
    )
    return credentials
