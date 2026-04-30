import asyncio
import threading
from google.api_core.client_options import ClientOptions
from google.cloud.speech_v2 import SpeechClient
from google.cloud.speech_v2.types import cloud_speech
from shared.config.env_config import GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION
from shared.config.logger import get_logger

logger = get_logger(__name__)

# Chirp 3 is only GA in multi-region locations "us" and "eu".
# Map GOOGLE_CLOUD_LOCATION to the nearest supported multi-region.
_CHIRP3_REGION_MAP = {
    "global": "us",
    "us-central1": "us",
    "us-east1": "us",
    "us-east4": "us",
    "us-west1": "us",
    "us-west4": "us",
    "northamerica-northeast1": "us",
    "europe-west1": "eu",
    "europe-west2": "eu",
    "europe-west3": "eu",
    "europe-west4": "eu",
    "asia-northeast1": "us",
    "asia-southeast1": "us",
    "asia-south1": "us",
}

_raw_loc = (GOOGLE_CLOUD_LOCATION or "global").strip().lower()
CHIRP3_LOCATION = _CHIRP3_REGION_MAP.get(_raw_loc, "us")

logger.info(
    f"Chirp 3 multi-region: {CHIRP3_LOCATION} "
    f"(derived from GOOGLE_CLOUD_LOCATION={GOOGLE_CLOUD_LOCATION!r})"
)


class LiveTranscriber:
    """Streams audio to Google Cloud Speech V2 (Chirp 3) and yields results.

    Chirp 3 requires a multi-region endpoint (``us`` or ``eu``).
    See https://cloud.google.com/speech-to-text/v2/docs/chirp-model#regional_availability
    """

    def __init__(self, language_code: str = "en-GB",
                 denoise: bool = False):
        self.client = SpeechClient(
            client_options=ClientOptions(
                api_endpoint=f"{CHIRP3_LOCATION}-speech.googleapis.com",
            )
        )

        self.recognizer = (
            f"projects/{GOOGLE_CLOUD_PROJECT}"
            f"/locations/{CHIRP3_LOCATION}"
            f"/recognizers/_"
        )

        # Chirp 3 StreamingRecognize only supports a subset of features.
        # NOT supported in streaming: word timestamps, speaker diarization.
        # The browser AudioWorklet sends raw PCM16 at 16kHz mono (no headers),
        # so we must use ExplicitDecodingConfig instead of AutoDetect.
        config_kwargs = dict(
            explicit_decoding_config=cloud_speech.ExplicitDecodingConfig(
                encoding=cloud_speech.ExplicitDecodingConfig.AudioEncoding.LINEAR16,
                sample_rate_hertz=16000,
                audio_channel_count=1,
            ),
            model="chirp_3",
            language_codes=[language_code],
            features=cloud_speech.RecognitionFeatures(
                enable_automatic_punctuation=True,
            ),
        )

        if denoise:
            config_kwargs["denoiser_config"] = cloud_speech.DenoiserConfig(
                denoise_audio=True,
                snr_threshold=0.0,
            )

        self.config = cloud_speech.RecognitionConfig(**config_kwargs)

        self.streaming_config = cloud_speech.StreamingRecognitionConfig(
            config=self.config,
            streaming_features=cloud_speech.StreamingRecognitionFeatures(
                interim_results=True,
            ),
        )

    async def stream(self, audio_queue: asyncio.Queue):
        """Async generator yielding transcription results from Chirp 3."""
        loop = asyncio.get_running_loop()
        sync_queue = asyncio.Queue()

        def request_generator():
            yield cloud_speech.StreamingRecognizeRequest(
                recognizer=self.recognizer,
                streaming_config=self.streaming_config,
            )
            while True:
                future = asyncio.run_coroutine_threadsafe(audio_queue.get(), loop)
                chunk = future.result()
                if chunk is None:
                    break
                yield cloud_speech.StreamingRecognizeRequest(audio=chunk)

        def run_streaming():
            try:
                responses = self.client.streaming_recognize(
                    requests=request_generator()
                )
                for response in responses:
                    for result in response.results:
                        if not result.alternatives:
                            continue
                        alt = result.alternatives[0]
                        msg = {
                            "text": alt.transcript,
                            "final": result.is_final,
                        }
                        if result.language_code:
                            msg["language"] = result.language_code

                        asyncio.run_coroutine_threadsafe(
                            sync_queue.put(msg),
                            loop,
                        )
            except Exception as e:
                logger.error(f"Chirp 3 streaming error: {e}")
                asyncio.run_coroutine_threadsafe(
                    sync_queue.put({"error": str(e)}), loop
                )
            finally:
                asyncio.run_coroutine_threadsafe(sync_queue.put(None), loop)

        thread = threading.Thread(target=run_streaming, daemon=True)
        thread.start()

        while True:
            item = await sync_queue.get()
            if item is None:
                break
            if "error" in item:
                raise RuntimeError(item["error"])
            yield item
