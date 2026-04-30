import requests
import os
from azure.identity import DefaultAzureCredential, ManagedIdentityCredential
from dotenv import load_dotenv

load_dotenv()

from transcribe.settings import (
    AZURE_SUBSCRIPTION_ID,
    AZURE_RESOURCE_GROUP,
    AZURE_CONTAINERAPPS_JOB_NAME,
)

def get_azure_credential():
    # Azure App Service sets this automatically
    if os.getenv("WEBSITE_SITE_NAME"):
        print("[azure-auth] Using ManagedIdentityCredential")
        return ManagedIdentityCredential()

    # local/dev
    print("[azure-auth] Using DefaultAzureCredential")
    return DefaultAzureCredential(exclude_interactive_browser_credential=True)

def enqueue_transcription_job(job_id: str) -> None:
    credential = get_azure_credential()
    token = credential.get_token("https://management.azure.com/.default").token

    url = (
        f"https://management.azure.com/subscriptions/{AZURE_SUBSCRIPTION_ID}"
        f"/resourceGroups/{AZURE_RESOURCE_GROUP}"
        f"/providers/Microsoft.App/jobs/{AZURE_CONTAINERAPPS_JOB_NAME}"
        f"/start?api-version=2025-07-01"
    )

    response = requests.post(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        json={},
        timeout=30,
    )

    if response.status_code not in (200, 202):
        raise RuntimeError(
            f"Failed to start Azure Container Apps Job for transcription {job_id}: "
            f"{response.status_code} {response.text}"
        )