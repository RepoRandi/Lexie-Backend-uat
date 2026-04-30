from google.cloud import storage
from transcribe.settings import GCS_BUCKET

gcs_client = storage.Client()

def upload_uploadfile_to_gcs(upload_file, destination_path: str) -> str:
    bucket = gcs_client.bucket(GCS_BUCKET)
    blob = bucket.blob(destination_path)

    upload_file.file.seek(0)
    blob.upload_from_file(
        upload_file.file,
        content_type=upload_file.content_type or "application/octet-stream",
        rewind=True,
    )

    return blob.generate_signed_url(version="v4", expiration=3600, method="GET")

def download_gcs_to_filename(gcs_path: str, local_path: str) -> None:
    bucket = gcs_client.bucket(GCS_BUCKET)
    blob = bucket.blob(gcs_path)
    blob.download_to_filename(local_path)

def upload_filename_to_gcs(local_path: str, destination_path: str) -> str:
    bucket = gcs_client.bucket(GCS_BUCKET)
    blob = bucket.blob(destination_path)
    blob.upload_from_filename(local_path)
    return blob.generate_signed_url(version="v4", expiration=3600, method="GET")