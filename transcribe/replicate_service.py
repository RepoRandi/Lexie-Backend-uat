import os
import replicate
from transcribe.settings import REPLICATE_API_TOKEN

os.environ["REPLICATE_API_TOKEN"] = REPLICATE_API_TOKEN

def get_transcription_model_and_input(model: str, audio_url: str):
    if model == "canary":
        return "nvidia/canary-qwen-2.5b:afba731fc7a4082730943a246233b09c7fa3dfb2c24b07fe199c1408a7c8cb2f", {"audio": audio_url}
    if model == "whisper":
        return "openai/whisper:8099696689d249cf8b122d833c36ac3f75505c666a395ca40ef26f68e7d3d16e", {"audio": audio_url}
    raise ValueError(f"Unsupported model: {model}")

def transcribe_segment(model: str, segment_url: str) -> str:
    model_id, model_input = get_transcription_model_and_input(model, segment_url)
    output = replicate.run(model_id, input=model_input)

    if isinstance(output, str):
        return output.strip()
    if isinstance(output, dict):
        return str(output.get("text", "")).strip()
    if isinstance(output, list):
        return " ".join(str(x) for x in output).strip()
    return str(output).strip()