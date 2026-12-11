"""
Build a VoxCPM training dataset from audio files paired with same-name .srt subtitles.

For every audio file under --input-dir (searched recursively) that has a subtitle with the
same stem next to it (e.g. ``talk01.wav`` + ``talk01.srt``), each subtitle cue is cut out of
the audio and saved as its own wav clip. All clips are shuffled randomly, then split into a
train manifest and an optional dev (validation) manifest.

Output layout:
    <output-dir>/wavs/<source>_<0001>.wav
    <output-dir>/train.jsonl          {"audio": "...", "text": "..."}
    <output-dir>/val.jsonl            only written when --dev-size > 0

Examples:
    python scripts/srt_to_jsonl.py --input-dir D:/raw/speakerA --output-dir data
    python scripts/srt_to_jsonl.py --input-dir D:/raw/speakerA --output-dir data --dev-size 8
    python scripts/srt_to_jsonl.py --input-dir D:/raw/speakerB --output-dir data_b \
        --dev-size 5 --seed 123 --dataset-id 1
    # short / fast speech: merge neighbouring cues into segments of up to 15 s
    python scripts/srt_to_jsonl.py --input-dir D:/raw/speakerA --output-dir data --merge-to 15
"""

import argparse
import json
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aac", ".wma"}

TIME_RE = re.compile(
    r"(\d+):(\d{1,2}):(\d{1,2})[,.](\d{1,3})\s*-->\s*(\d+):(\d{1,2}):(\d{1,2})[,.](\d{1,3})"
)
TAG_RE = re.compile(r"<[^>]+>|\{[^}]*\}")  # <i>, <font ...>, {\an8} ...
CJK_RE = re.compile(r"[\u3000-\u30ff\u3400-\u9fff\uf900-\ufaff\uff00-\uffef]")


def parse_args():
    p = argparse.ArgumentParser(description="Audio + same-name SRT -> sliced clips + VoxCPM jsonl manifests")
    p.add_argument("--input-dir", required=True, help="Folder containing audio files and same-name .srt files (recursive)")
    p.add_argument("--output-dir", default="data", help="Where wavs/, train.jsonl and val.jsonl are written (default: data)")
    p.add_argument("--dev-size", type=int, default=0, help="Number of clips held out into val.jsonl (default: 0 = none)")
    p.add_argument("--seed", type=int, default=42, help="Random seed for shuffling (default: 42)")
    p.add_argument("--sample-rate", type=int, default=0, help="Resample clips to this rate (default: 0 = keep original)")
    p.add_argument("--pad", type=float, default=0.1,
                   help="Seconds of padding added before/after each cue, never overlapping neighbour cues (default: 0.1)")
    p.add_argument("--min-duration", type=float, default=1.0, help="Drop clips shorter than this many seconds (default: 1.0)")
    p.add_argument("--max-duration", type=float, default=20.0, help="Drop clips longer than this many seconds (0 = no limit, default: 20)")
    p.add_argument("--merge-to", type=float, default=0.0,
                   help="Merge consecutive cues into segments up to this many seconds (0 = off). Try 12-15 for short/fast speech")
    p.add_argument("--merge-gap", type=float, default=0.8,
                   help="Only merge cues separated by at most this much silence, in seconds (default: 0.8)")
    p.add_argument("--dataset-id", type=int, default=None, help="Optional dataset_id written into every record")
    p.add_argument("--absolute-paths", action="store_true", help="Write absolute audio paths into the jsonl")
    return p.parse_args()


def to_seconds(h, m, s, ms) -> float:
    ms = ms.ljust(3, "0")  # "5" -> 500 ms
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def join_lines(lines):
    text = ""
    for line in lines:
        if not text:
            text = line
        elif CJK_RE.match(line[0]) or CJK_RE.match(text[-1]):
            text += line
        else:
            text += " " + line
    return text


PUNCT_END = tuple("，。！？；：、,.!?;:…")


def merge_cues(cues, merge_to: float, max_gap: float):
    """Greedily merge consecutive cues into longer segments.

    Neighbouring cues are joined while the silence between them is <= max_gap seconds and the
    merged segment stays <= merge_to seconds. A comma is inserted where a cue has no trailing
    punctuation, so the pause between the original cues is still reflected in the text.
    """
    if merge_to <= 0 or not cues:
        return cues
    merged = []
    cur_s, cur_e, cur_t = cues[0]
    for s, e, t in cues[1:]:
        if s - cur_e <= max_gap and e - cur_s <= merge_to:
            if not cur_t.endswith(PUNCT_END):
                cur_t += "，" if CJK_RE.match(cur_t[-1]) else ","
            cur_t = join_lines([cur_t, t])
            cur_e = max(cur_e, e)
        else:
            merged.append((cur_s, cur_e, cur_t))
            cur_s, cur_e, cur_t = s, e, t
    merged.append((cur_s, cur_e, cur_t))
    return merged


def read_text(path: Path) -> str:
    for enc in ("utf-8-sig", "gb18030", "utf-16"):
        try:
            return path.read_text(encoding=enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise ValueError(f"Cannot decode subtitle file: {path}")


def parse_srt(path: Path):
    """Return a list of (start_sec, end_sec, text), sorted by start time."""
    # Line-based (not blank-line based) so odd line endings like \r\r\n or missing blank lines still parse.
    lines = [l.strip() for l in re.split(r"\r\n|\r|\n", read_text(path))]
    lines = [l for l in lines if l]
    time_idx = [i for i, l in enumerate(lines) if TIME_RE.search(l)]

    cues = []
    for n, i in enumerate(time_idx):
        g = TIME_RE.search(lines[i]).groups()
        start, end = to_seconds(*g[:4]), to_seconds(*g[4:])
        stop = time_idx[n + 1] if n + 1 < len(time_idx) else len(lines)
        body = lines[i + 1:stop]
        if n + 1 < len(time_idx) and body and body[-1].isdigit():
            body = body[:-1]  # the next cue's index number
        body = [TAG_RE.sub("", b).strip() for b in body]
        text = join_lines([b for b in body if b])
        if end > start and text:
            cues.append((start, end, text))
    cues.sort(key=lambda c: c[0])
    return cues


def load_audio(path: Path, ffmpeg_sr: int = 48000):
    """Load audio as mono float32.

    soundfile handles wav/flac/mp3/ogg directly. Anything it can't open (m4a, aac, wma, ...)
    is decoded by calling ffmpeg directly, resampled to ``ffmpeg_sr``.
    """
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return data.mean(axis=1), sr
    except Exception as sf_err:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            sys.exit(
                f"\n[error] Cannot read {path}\n"
                f"        soundfile: {sf_err}\n"
                f"        Formats like m4a/aac need ffmpeg. Install it and make sure `ffmpeg -version` works\n"
                f"        (e.g. `winget install Gyan.FFmpeg`, then reopen the terminal), or convert the file to wav."
            )
        proc = subprocess.run(
            [ffmpeg, "-v", "error", "-nostdin", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(ffmpeg_sr), "-"],
            capture_output=True,
        )
        if proc.returncode != 0 or not proc.stdout:
            msg = proc.stderr.decode("utf-8", errors="replace").strip()
            sys.exit(f"\n[error] ffmpeg failed to decode {path}:\n{msg}")
        return np.frombuffer(proc.stdout, dtype=np.float32).copy(), ffmpeg_sr


def find_srt(audio: Path):
    for cand in audio.parent.iterdir():
        if cand.is_file() and cand.suffix.lower() == ".srt" and cand.stem == audio.stem:
            return cand
    return None


def main():
    args = parse_args()
    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    wav_dir = out_dir / "wavs"
    if not in_dir.is_dir():
        sys.exit(f"Input folder not found: {in_dir}")
    if args.dev_size < 0:
        sys.exit("--dev-size must be >= 0")
    wav_dir.mkdir(parents=True, exist_ok=True)

    audios = sorted(p for p in in_dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
    if not audios:
        sys.exit(f"No audio files found in {in_dir}")

    stats = {"files": 0, "no_srt": 0, "too_short": 0, "too_long": 0, "out_of_range": 0, "clips": 0}
    total_sec = 0.0
    records = []

    for audio_path in audios:
        srt_path = find_srt(audio_path)
        if srt_path is None:
            print(f"[skip] no matching .srt for {audio_path}")
            stats["no_srt"] += 1
            continue

        cues = parse_srt(srt_path)
        if not cues:
            print(f"[skip] no valid cues in {srt_path}")
            continue
        n_raw = len(cues)
        cues = merge_cues(cues, args.merge_to, args.merge_gap)

        audio, sr = load_audio(audio_path, ffmpeg_sr=args.sample_rate or 48000)
        out_sr = args.sample_rate or sr
        audio_len = len(audio) / sr
        # Unique, filesystem-safe prefix (includes sub-folders so same stems in different folders don't clash)
        rel = audio_path.relative_to(in_dir).with_suffix("")
        prefix = re.sub(r"[^\w\-]+", "_", "_".join(rel.parts)).strip("_") or "clip"
        stats["files"] += 1
        kept = 0

        for i, (start, end, text) in enumerate(cues):
            if end > audio_len + 0.5:  # subtitle runs past the audio: timing is wrong, text would not match
                stats["out_of_range"] += 1
                continue
            # Pad, but never into the previous/next cue
            lo = cues[i - 1][1] if i > 0 else 0.0
            hi = cues[i + 1][0] if i + 1 < len(cues) else audio_len
            s = max(start - args.pad, min(lo, start), 0.0)
            e = min(end + args.pad, max(hi, end), audio_len)
            dur = e - s
            if dur < args.min_duration:
                stats["too_short"] += 1
                continue
            if args.max_duration > 0 and dur > args.max_duration:
                stats["too_long"] += 1
                continue

            clip = audio[int(round(s * sr)): int(round(e * sr))]
            if out_sr != sr:
                import librosa

                clip = librosa.resample(clip, orig_sr=sr, target_sr=out_sr)

            kept += 1
            clip_path = wav_dir / f"{prefix}_{kept:04d}.wav"
            sf.write(str(clip_path), clip, out_sr, subtype="PCM_16")

            path_str = (clip_path.resolve() if args.absolute_paths else clip_path).as_posix()
            rec = {"audio": path_str, "text": text, "duration": round(len(clip) / out_sr, 3)}
            if args.dataset_id is not None:
                rec["dataset_id"] = args.dataset_id
            records.append(rec)
            total_sec += len(clip) / out_sr

        stats["clips"] += kept
        merged_note = f" (merged from {n_raw} cues)" if len(cues) != n_raw else ""
        print(f"[ok] {audio_path.name}: {kept}/{len(cues)} segments kept{merged_note}")

    if not records:
        sys.exit("No clips were produced.")

    random.Random(args.seed).shuffle(records)
    dev_n = min(args.dev_size, len(records) - 1)
    if dev_n < args.dev_size:
        print(f"[warn] only {len(records)} clips; dev size reduced to {dev_n}")
    dev, train = records[:dev_n], records[dev_n:]

    def write(path: Path, rows):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write(out_dir / "train.jsonl", train)
    if dev:
        write(out_dir / "val.jsonl", dev)
    elif (out_dir / "val.jsonl").exists():
        (out_dir / "val.jsonl").unlink()  # don't leave a stale dev set from a previous run

    print("\n===== Summary =====")
    print(f"Audio files used : {stats['files']}  (no srt: {stats['no_srt']})")
    print(f"Clips            : {stats['clips']}  (dropped too short: {stats['too_short']}, too long: {stats['too_long']}, "
          f"past audio end: {stats['out_of_range']})")
    print(f"Total duration   : {total_sec / 60:.1f} min")
    print(f"Train            : {len(train)} -> {out_dir / 'train.jsonl'}")
    if dev:
        print(f"Dev              : {len(dev)} -> {out_dir / 'val.jsonl'}")
    else:
        print("Dev              : 0 (set val_manifest: null in the config)")


if __name__ == "__main__":
    main()
