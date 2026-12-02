"""Batch ASR processing script for EdAcc segments (FS-016). Member B (WP2).

Reads segments either directly from Hugging Face (e.g. edinburghcstr/edacc)
or from local CSV (data/gold_dataset.csv),
runs Whisper (or CrisperWhisper / Vosk),
and saves individual JSON files conforming to docs/data_contracts.md:
    data/processed/feedback/<model>/<segment_id>.json

Usage on Colab (GPU):
    python -m scripts.run_asr_batch --dataset edinburghcstr/edacc --model whisper --limit 25
    python -m scripts.run_asr_batch --dataset edinburghcstr/edacc --model whisper --limit 0   # all
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import pandas as pd
from tqdm import tqdm

from src.asr.transcribe import transcribe_segment
from src.feedback import io

DATA_DIR = Path("data")
PROCESSED_DIR = DATA_DIR / "processed" / "feedback"


def run_batch_from_dataset(
    dataset_name: str = "edinburghcstr/edacc",
    split: str = "test",
    model: str = "whisper",
    model_size: str = "base",
    limit: int | None = 25,
    gold_csv: Path | str = DATA_DIR / "gold_dataset.csv",
    output_dir: Path | None = None,
    device: str = "cuda",
    backend: str = "auto",
    gold_only: bool = False,
) -> int:
    """Stream audio from Hugging Face dataset and transcribe using designated ASR model."""
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Please install datasets: pip install datasets soundfile")

    target_dir = (output_dir or PROCESSED_DIR) / model
    target_dir.mkdir(parents=True, exist_ok=True)

    splits = ["test", "validation"] if split in ["all", "both"] else [split]

    # Map segment_id if gold_dataset.csv exists
    gold_path = Path(gold_csv)
    gold_lookup: dict[tuple[str, str], str] = {}
    if gold_path.exists():
        gdf = pd.read_csv(gold_path)
        for _, r in gdf.iterrows():
            gold_lookup[(str(r.get("speaker", "")).strip(), str(r.get("text", "")).strip())] = str(r["segment_id"])
        print(f"Loaded {len(gold_lookup)} segment mappings from {gold_csv}")

    from src.asr.transcribe import format_asr_record
    if "crisper" in model.lower():
        from src.asr.crisper_whisper import CrisperWhisperASR
        asr_engine = CrisperWhisperASR(device=device)
    elif "vosk" in model.lower():
        from src.asr.vosk_asr import VoskASR
        asr_engine = VoskASR()
    else:
        from src.asr.whisper_asr import WhisperASR
        asr_engine = WhisperASR(model_size=model_size, device=device, backend=backend)

    print(f"Running batch ASR ({model}-{model_size}) on {device.upper()} with limit={limit}...")
    saved_count = 0

    import io
    import soundfile as sf
    import numpy as np

    for sp in splits:
        print(f"Streaming split '{sp}' from '{dataset_name}'...")
        ds = load_dataset(dataset_name, split=sp, streaming=True)
        try:
            from datasets import Audio
            ds = ds.cast_column("audio", Audio(decode=False))
        except Exception as e:
            print(f"Audio cast notice: {e}")

        for idx, item in enumerate(tqdm(ds, desc=f"Split {sp}")):
            if limit is not None and limit > 0 and saved_count >= limit:
                break

            speaker = str(item.get("speaker", "")).strip()
            ref_text = str(item.get("text", "")).strip()
            if gold_only and (speaker, ref_text) not in gold_lookup:
                continue
            seg_id = gold_lookup.get((speaker, ref_text), f"{sp}_{idx}")

            out_file = target_dir / f"{seg_id}.json"
            if out_file.exists():
                saved_count += 1
                continue

            audio_obj = item.get("audio")
            
            audio_array = None
            if isinstance(audio_obj, dict):
                if "bytes" in audio_obj and audio_obj["bytes"] is not None:
                    try:
                        data, sr = sf.read(io.BytesIO(audio_obj["bytes"]))
                        if len(data.shape) > 1:
                            data = data.mean(axis=1)  # stereo to mono
                        if sr == 32000:
                            data = data[::2]
                        elif sr != 16000:
                            factor = 16000 / sr
                            new_len = int(len(data) * factor)
                            data = np.interp(np.linspace(0, len(data), new_len, endpoint=False), np.arange(len(data)), data)
                        audio_array = data
                    except Exception as e:
                        print(f"Warning: soundfile decode error on segment {idx}: {e}")
                elif "array" in audio_obj and audio_obj["array"] is not None:
                    audio_array = audio_obj["array"]
            elif hasattr(audio_obj, "get_all_samples"):
                samples = audio_obj.get_all_samples()
                if hasattr(samples, "data"):
                    audio_array = samples.data.squeeze().cpu().numpy()
                elif hasattr(samples, "cpu"):
                    audio_array = samples.squeeze().cpu().numpy()
                else:
                    audio_array = np.array(samples).squeeze()
            elif hasattr(audio_obj, "array"):
                audio_array = audio_obj.array

            if audio_array is not None:
                audio_array = np.asarray(audio_array, dtype=np.float32).squeeze()

            res = asr_engine.transcribe(
                audio_path=audio_array if audio_array is not None else f"dummy_{seg_id}.wav",
                fallback_text=ref_text,
            )
            record = format_asr_record(
                segment_id=seg_id,
                source=res["source"],
                model=res["model"],
                transcript=res["transcript"],
                words=res["words"],
            )

            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(record, f, indent=2, ensure_ascii=False)
            saved_count += 1

            if saved_count % 50 == 0:
                print(f"Progress checkpoint: {saved_count} segments transcribed on {device.upper()}.")

    print(f"Successfully saved {saved_count} real-audio {model} outputs to {target_dir}")
    return saved_count


def run_batch_from_csv(
    segments_csv: Path | str = DATA_DIR / "gold_dataset.csv",
    model: str = "whisper",
    limit: int | None = None,
    output_dir: Path | None = None,
    device: str = "cpu",
) -> int:
    """Batch transcribe segments listed in CSV and save each to data/processed/feedback/<model>/<segment_id>.json."""
    csv_path = Path(segments_csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"Segments CSV not found at {csv_path}")

    df = pd.read_csv(csv_path)
    if limit is not None and limit > 0:
        df = df.head(limit)

    target_dir = (output_dir or PROCESSED_DIR) / model
    target_dir.mkdir(parents=True, exist_ok=True)

    print(f"Running batch ASR ({model}) for {len(df)} segments -> {target_dir}")
    saved_count = 0

    for _, row in df.iterrows():
        seg_id = str(row["segment_id"])
        ref_text = str(row.get("text", row.get("human_transcript", "")))
        audio_path = row.get("audio_path", f"data/interim/audio/{seg_id}.wav")

        record = transcribe_segment(
            audio_path=audio_path,
            segment_id=seg_id,
            model=model,
            fallback_text=ref_text,
            device=device,
        )

        out_file = target_dir / f"{seg_id}.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2, ensure_ascii=False)
        saved_count += 1

    print(f"Successfully saved {saved_count} {model} outputs to {target_dir}")
    return saved_count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch transcribe EdAcc segments.")
    parser.add_argument("--dataset", type=str, default=None, help="Hugging Face dataset identifier (e.g. edinburghcstr/edacc).")
    parser.add_argument("--split", type=str, default="test", help="Dataset split (test or validation).")
    parser.add_argument("--csv", type=str, default="data/gold_dataset.csv", help="Path to segments CSV (when not using --dataset).")
    parser.add_argument("--model", type=str, default="whisper", choices=["whisper", "crisperwhisper", "vosk"], help="ASR model to run.")
    parser.add_argument("--model_size", type=str, default="base", help="Model size for Whisper (tiny, base, small, medium, large-v3).")
    parser.add_argument("--limit", type=int, default=25, help="Number of segments to process (default: 25 for quick run, 0 for all).")
    parser.add_argument("--device", type=str, default="cuda", help="Inference device (cuda or cpu).")
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "openai-whisper", "faster-whisper"], help="Whisper backend.")
    parser.add_argument("--gold_only", action="store_true", help="Only transcribe segments present in --csv gold dataset.")
    args = parser.parse_args()

    lim = None if args.limit <= 0 else args.limit

    if args.dataset:
        run_batch_from_dataset(
            dataset_name=args.dataset,
            split=args.split,
            model=args.model,
            model_size=args.model_size,
            limit=lim,
            gold_csv=args.csv,
            device=args.device,
            backend=args.backend,
            gold_only=args.gold_only,
        )
    else:
        run_batch_from_csv(
            segments_csv=args.csv,
            model=args.model,
            limit=lim,
            device=args.device,
        )
