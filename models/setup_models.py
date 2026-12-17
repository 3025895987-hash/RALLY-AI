"""Download pinned checkpoints and prepare the models used by the video pipeline."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import time

from extract_weights import FILES, OUTPUTS, ROOT as RACKETS, digest, extract

ROOT = Path(__file__).resolve().parent
TRACK = 'https://huggingface.co/aadeshroy05/tennis-tracknet-weights/resolve/372157da265d20dda90856d148ec37576fb196f9/'
PERSON = 'https://huggingface.co/unileon-robotics/YOLO8-ONNX/resolve/66e5888954d3454da709847e77b36df31f756aa9/'
RACKET = 'https://huggingface.co/linfeng302/RacketVision-Models/resolve/a3760773233a0988c9605259743fbdd87c59d3a3/checkpoints/'
TRACK_SOURCE = 'c735bc1a1b13a35f179c6492f778ef4ebb9bffd512a96f4d970b32e076653076'
TRACK_NPZ = 'ea586bdee3f231f3b685772fcec141a019c4c1e25561c1d2f67a35c02ef8cc14'
YOLO = 'fa2c856b0effedce4f49fffd121f438247a64c8f633bf0e6d5e5960e869ccc5a'
SIZES = {'pose': 106524759, 'det': 411293859}
BLOCK = 8 * 1024 * 1024


def valid(path, sha, *, required=False):
    if path.is_file() and digest(path) == sha:
        return True
    if required:
        raise ValueError(f'Missing file or SHA-256 mismatch: {path}')
    return False


def download(path, url, size, sha, offline):
    if valid(path, sha, required=offline):
        return
    if not shutil.which('curl'):
        raise RuntimeError('Install curl or supply the checkpoints locally and use --offline.')
    print(f'Downloading {path.name} ({size / 1e6:.1f} MB)', flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Separate ranges can resume independently after an interrupted download.
    def fetch(start):
        part = path.with_name(f'{path.name}.{start}.part')
        end = min(start + BLOCK, size)
        for attempt in range(6):
            done = part.stat().st_size if part.exists() else 0
            if done == end - start:
                return part
            if done > end - start:
                part.unlink()
                done = 0
            with part.open('ab') as out:
                proc = subprocess.run([
                    'curl', '-q', '-fsSL', '--proto', '=https', '--proto-redir', '=https',
                    '--connect-timeout', '20', '--max-time', '360', '--speed-limit', '4096',
                    '--speed-time', '45', '--range', f'{start + done}-{end - 1}',
                    '--max-filesize', str(end - start - done), url,
                ], stdout=out, stderr=subprocess.PIPE)
            if part.stat().st_size == end - start:
                return part
            if attempt < 5:
                time.sleep(min(2 ** attempt, 10))
        raise RuntimeError(f'Download failed: {path.name} at byte {start} (curl {proc.returncode}). '
                           'Run again to resume or supply the file locally.')

    offsets = range(0, size, BLOCK)
    parts = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for part in pool.map(fetch, offsets):
            parts.append(part)
            if len(parts) % 5 == 0 or len(parts) == len(offsets):
                print(f'{path.name}: {len(parts)}/{len(offsets)} blocks', flush=True)
    staged = path.with_name(path.name + '.part')
    with staged.open('wb') as out:
        for part in parts:
            with part.open('rb') as source:
                shutil.copyfileobj(source, out)
    for part in parts:
        part.unlink()
    valid(staged, sha, required=True)
    staged.replace(path)


def setup(offline=False, check=False):
    ball = ROOT / 'tracknet.npz'
    if not valid(ball, TRACK_NPZ, required=check):
        from probe import convert_weights
        source = ROOT / 'tracknet_model.pt'
        download(source, TRACK + source.name, 42886919, TRACK_SOURCE, offline)
        convert_weights()
        valid(ball, TRACK_NPZ, required=True)
    person = ROOT / 'yolov8n.onnx'
    download(person, PERSON + person.name, 12809106, YOLO, offline or check)
    manifest = {}
    for tag, (filename, sha, _) in FILES.items():
        output = RACKETS / f'{tag}.npz'
        if not valid(output, OUTPUTS[output.name], required=check):
            download(RACKETS / filename, RACKET + filename, SIZES[tag], sha, offline)
            extract(tag)
        manifest.update({filename: sha, output.name: OUTPUTS[output.name]})
    index = RACKETS / 'sha256.json'
    if index.is_file():
        try:
            if json.loads(index.read_bytes()) == manifest:
                return
        except ValueError:
            pass
    if check:
        raise ValueError(f'Missing or invalid manifest: {index}')
    tmp = index.with_suffix('.json.part')
    tmp.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    tmp.replace(index)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline', action='store_true', help='Only use local checkpoints.')
    parser.add_argument('--check', action='store_true', help='Verify the runtime files without modifying them.')
    args = parser.parse_args()
    try:
        setup(args.offline, args.check)
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        raise SystemExit(str(exc)) from exc
    print('TrackNet, YOLOv8n and RacketPose verified.')
