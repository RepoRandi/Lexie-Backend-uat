import os
from dotenv import load_dotenv
load_dotenv()

SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_SERVICE_ROLE_KEY = os.environ["SUPABASE_SERVICE_KEY"]

GCS_BUCKET = os.environ["GCS_BUCKET_NAME"]
REPLICATE_API_TOKEN = os.environ["REPLICATE_API_TOKEN"]

TRANSCRIPTION_MODELS = {"canary", "whisper"}
SUPPORTED_AUDIO_FORMATS = {".wav", ".mp3", ".m4a", ".mp4", ".mpeg", ".mpga", ".webm"}

SEGMENT_SECONDS = 25 * 60
JOB_LEASE_MINUTES = 15
WORKER_IDLE_SLEEP_SECONDS = 3

# Azure Container Apps Job trigger settings
AZURE_SUBSCRIPTION_ID = os.environ["AZURE_SUBSCRIPTION_ID"]
AZURE_RESOURCE_GROUP = os.environ["AZURE_RESOURCE_GROUP"]
AZURE_CONTAINERAPPS_JOB_NAME = os.environ["AZURE_CONTAINERAPPS_JOB_NAME"]