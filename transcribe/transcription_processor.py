import os
import uuid
import tempfile
from supabase import create_client

from transcribe.settings import SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY
from transcribe.gcs_service import download_gcs_to_filename, upload_filename_to_gcs
from transcribe.audio_utils import (
    get_audio_duration_seconds,
    split_audio_file,
    cleanup_audio_split_result,
    AudioProcessingError,
)
from transcribe.replicate_service import transcribe_segment

PROCESSOR_ID = f"transcription-processor-{uuid.uuid4()}"
supabase = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)


def call_rpc(name: str, params: dict):
    return supabase.rpc(name, params).execute()


def update_job(job_id: str, **fields):
    supabase.table("transcription_jobs").update(fields).eq("id", job_id).execute()


def upsert_segment(job_id: str, segment_index: int, **fields):
    payload = {
        "job_id": job_id,
        "segment_index": segment_index,
        **fields,
    }
    supabase.table("transcription_segments") \
        .upsert(payload, on_conflict="job_id,segment_index") \
        .execute()


def heartbeat(job_id: str):
    call_rpc("heartbeat_transcription_job", {
        "p_job_id": job_id,
        "p_worker_id": PROCESSOR_ID
    })


def claim_next_job():
    res = call_rpc("claim_next_transcription_job", {"p_worker_id": PROCESSOR_ID})
    rows = res.data or []
    return rows[0] if rows else None


def process_one_job(job: dict):
    job_id = job["id"]
    local_audio_path = None
    split_result = None

    try:
        update_job(job_id, current_stage="downloading_from_gcs", progress_percent=5)

        suffix = os.path.splitext(job.get("original_filename") or "audio.bin")[1] or ".bin"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            local_audio_path = tmp.name

        download_gcs_to_filename(job["audio_gcs_path"], local_audio_path)
        heartbeat(job_id)

        update_job(job_id, current_stage="probing_audio", progress_percent=10)
        duration = get_audio_duration_seconds(local_audio_path)
        update_job(job_id, duration_seconds=duration)
        heartbeat(job_id)

        update_job(job_id, current_stage="segmenting", progress_percent=15)

        split_result = split_audio_file(local_audio_path)
        segments = split_result.segments

        update_job(
            job_id,
            segment_count=len(segments),
            current_stage="transcribing_segments",
            progress_percent=20,
        )

        all_text = []

        for idx, seg_path, start_sec, end_sec in segments:
            heartbeat(job_id)

            seg_gcs_path = f"transcriptions/segments/{job_id}/segment_{idx:03d}.mp3"
            seg_signed_url = upload_filename_to_gcs(seg_path, seg_gcs_path)

            upsert_segment(
                job_id,
                idx,
                segment_gcs_path=seg_gcs_path,
                segment_gcs_signed_url=seg_signed_url,
                start_second=start_sec,
                end_second=end_sec,
                status="processing",
            )

            text = transcribe_segment(job["model"], seg_signed_url)

            upsert_segment(
                job_id,
                idx,
                status="completed",
                transcript_text=text,
            )

            all_text.append(text)

            partial_text = "\n\n".join(t for t in all_text if t and t.strip())
            update_job(
                job_id,
                processed_segments=idx,
                partial_text=partial_text,
                progress_percent=20 + int(idx / max(len(segments), 1) * 70),
                current_stage=f"transcribing_segment_{idx}",
            )

        final_text = "\n\n".join(t for t in all_text if t and t.strip()).strip()

        update_job(
            job_id,
            status="completed",
            current_stage="completed",
            progress_percent=100,
            partial_text=final_text,
            final_text=final_text,
            lease_expires_at=None,
            error_message=None,
        )

    except AudioProcessingError as e:
        update_job(
            job_id,
            status="failed",
            current_stage="failed_audio_processing",
            progress_percent=100,
            error_message=str(e),
            lease_expires_at=None,
        )
        raise

    except Exception as e:
        update_job(
            job_id,
            status="failed",
            current_stage="failed",
            progress_percent=100,
            error_message=str(e),
            lease_expires_at=None,
        )
        raise

    finally:
        if split_result is not None:
            try:
                cleanup_audio_split_result(split_result)
            except Exception:
                pass

        try:
            if local_audio_path and os.path.exists(local_audio_path):
                os.remove(local_audio_path)
        except Exception:
            pass


def main():
    job = claim_next_job()
    if not job:
        return 0

    process_one_job(job)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())