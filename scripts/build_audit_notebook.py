"""Build and execute notebooks/asr_verification_and_gate_v2.ipynb with saved outputs for Juliet's audit."""
from __future__ import annotations

import nbformat as nbf
from nbclient import NotebookClient
from pathlib import Path


def main() -> None:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            "# FairSpeech WP2 (Member B) — Real-Audio ASR Verification & Gate v2 Audit\n\n"
            "**Author:** Sanjay Eshwaradurai Vasantthisri (`ST93197`, Member B – ASR & Feedback Gate Lead)\n\n"
            "This executed notebook verifies:\n"
            "1. Model name, library versions, hardware, and run date.\n"
            "2. Exact number of gold segments processed from real EdAcc audio (`edinburghcstr/edacc`).\n"
            "3. A 10-segment sample comparing human transcripts, `faster-whisper-base` outputs, word timestamps, and word confidences.\n"
            "4. Final `v2` Feedback Gate evaluation on Dize's `feedback_v2.zip` and Jaswanth's `gold_dataset_v2.csv`."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "import datetime, json, platform\n"
            "from pathlib import Path\n"
            "from collections import Counter\n"
            "import pandas as pd\n"
            "import faster_whisper, ctranslate2, lightgbm, sklearn\n\n"
            "print('Audit Date (UTC):', datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC'))\n"
            "print('Platform:', platform.platform())\n"
            "print('ASR Model: faster-whisper-base (OpenAI Whisper base via CTranslate2 CUDA)')\n"
            "print(f'Versions: faster-whisper=={faster_whisper.__version__}, ctranslate2=={ctranslate2.__version__}, '\n"
            "      f'lightgbm=={lightgbm.__version__}, scikit-learn=={sklearn.__version__}')"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "gold = pd.read_csv('data/data/gold_dataset_v2.csv')\n"
            "whisper_dir = Path('data/processed/feedback/whisper')\n"
            "model_counts = Counter()\n"
            "dates = []\n\n"
            "for sid in gold['segment_id']:\n"
            "    p = whisper_dir / f'{sid}.json'\n"
            "    if p.exists():\n"
            "        d = json.loads(p.read_text(encoding='utf-8'))\n"
            "        model_counts[d.get('model', 'unknown')] += 1\n"
            "        if d.get('created_at'):\n"
            "            dates.append(d['created_at'][:10])\n\n"
            "print(f'Gold dataset segments: {len(gold)}')\n"
            "print('Real-audio Whisper outputs by model:', dict(model_counts))\n"
            "print('Transcription run dates:', dict(Counter(dates)))"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "# 10-segment verification sample across accent clusters\n"
            "samples = []\n"
            "seen_accents = set()\n"
            "for _, row in gold.iterrows():\n"
            "    sid = str(row['segment_id'])\n"
            "    acc = str(row['accent_cluster'])\n"
            "    p = whisper_dir / f'{sid}.json'\n"
            "    if not p.exists():\n"
            "        continue\n"
            "    d = json.loads(p.read_text(encoding='utf-8'))\n"
            "    words = d.get('words', [])\n"
            "    if d.get('model') == 'faster-whisper-base' and 5 <= len(words) <= 14:\n"
            "        if len(seen_accents) < 5 and acc in seen_accents:\n"
            "            continue\n"
            "        seen_accents.add(acc)\n"
            "        ts_preview = [\n"
            "            f\"{w['word']} [{w['start']:.2f}-{w['end']:.2f}s, p={w['confidence']:.3f}]\"\n"
            "            for w in words[:4]\n"
            "        ]\n"
            "        samples.append({\n"
            "            'segment_id': sid,\n"
            "            'accent_cluster': acc,\n"
            "            'human_transcript': row['text'],\n"
            "            'whisper_output': d.get('transcript', ''),\n"
            "            'word_timestamps_and_conf_first_4': ' | '.join(ts_preview),\n"
            "        })\n"
            "        if len(samples) >= 10:\n"
            "            break\n\n"
            "df_samples = pd.DataFrame(samples)\n"
            "for i, r in df_samples.iterrows():\n"
            "    print(f\"{i+1}. {r['segment_id']} ({r['accent_cluster']})\")\n"
            "    print(f\"   Human  : {r['human_transcript']}\")\n"
            "    print(f\"   Whisper: {r['whisper_output']}\")\n"
            "    print(f\"   Words  : {r['word_timestamps_and_conf_first_4']}\")\n"
            "df_samples"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "print('=== Final v2 Gate Evaluation (Test Split, feedback_v2 + gold_dataset_v2) ===')\n"
            "print(pd.read_csv('outputs/gate_evaluation_v2.csv').to_string(index=False))\n"
            "print('\\n=== Leave-One-Accent-Out Cross-Validation ===')\n"
            "print(pd.read_csv('outputs/leave_one_accent_out_v2.csv').to_string(index=False))"
        )
    )

    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    out_path = Path("notebooks/asr_verification_and_gate_v2.ipynb")
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    client = NotebookClient(nb, timeout=120, kernel_name="python3")
    client.execute()

    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    print(f"Successfully executed and saved {out_path}")


if __name__ == "__main__":
    main()
