"""Figure meshes for the corpus characters, with snapshots and a contact sheet.

    python run_corpus.py [NAME ...] [--url http://172.17.0.1:8000] [--faces 25000]

For each character (all of ``clothes_reduce/corpus`` by default) one request goes to the flux-server
``/v1/3d/geometry`` endpoint at a time, the answer goes through ``triposg_figure.figure_mesh``, and
``oglc-view`` takes four snapshots.  Everything lands in ``corpus/NAME/work/triposg/``:
``front.png`` (the photograph sent, which the server cuts out), ``raw.glb``, ``figure.glb``, ``result.json`` (seconds per
stage, face counts, open edges), ``snap_*.png`` and ``sheet.png``; ``corpus/triposg_sheet.png`` stacks the sheets.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cleanup
import numpy as np
import trimesh
import triposg_figure
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
CLOTHES = HERE.parent / 'clothes_reduce'
CORPUS = CLOTHES / 'corpus'
VIEWER = Path(sys.executable).parent / 'oglc-view'
SNAP = (640, 960)


def front_picture(name: str, destination: Path) -> None:
    """Write the front view of ``name``'s photograph to ``destination`` as it is: the server cuts the figure out.

    The mask ``photo.foreground`` makes drops any pixel that is the backdrop colour scaled evenly (a shadow, to
    it), which takes grey chain mail and a white sleeve off a grey or white backdrop.
    """
    sys.path[:0] = [str(HERE.parent / 'photo_figure'), str(CLOTHES)]
    import photo_figure

    _, photos, _ = photo_figure.sheet_views(str(CORPUS / name / 'person.png'))
    Image.fromarray(np.asarray(photos['front'], np.uint8), 'RGB').save(destination)


def request_geometry(url: str, picture: Path, destination: Path, **options) -> dict[str, str]:
    """POST ``picture`` to the geometry endpoint, write the GLB, and return the response headers."""
    fields = [item for key, value in options.items() for item in ('-F', f'{key}={value}')]
    headers = destination.with_suffix('.hdr')
    done = subprocess.run(
        ['curl', '-s', '-m', '1200', '-D', str(headers), '-o', str(destination), '-w', '%{http_code}',
         '-F', f'image=@{picture}', *fields, f'{url}/v1/3d/geometry'],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    if done.stdout.strip() != '200':
        body = destination.read_bytes()[:300].decode('utf-8', 'replace') if destination.exists() else ''
        raise RuntimeError(f'geometry request answered {done.stdout.strip() or done.stderr.strip()}: {body}')
    pairs = (line.split(':', 1) for line in headers.read_text().splitlines() if ':' in line)
    return {key.strip().lower(): value.strip() for key, value in pairs}


def snapshots(glb: Path, prefix: Path) -> list[Path]:
    """Four ``oglc-view`` captures framed from the mesh bounds: whole figure front and back, feet, head."""
    mesh = trimesh.load(glb, force='mesh', process=False)
    low, high = mesh.bounds
    middle, height = 0.5 * (low + high), float(high[1] - low[1])
    views = {
        'front': ((middle[0], middle[1], middle[2] + 1.9 * height), (middle[0], middle[1], middle[2])),
        'back': ((middle[0], middle[1], middle[2] - 1.9 * height), (middle[0], middle[1], middle[2])),
        'feet': ((middle[0], low[1] + 0.12 * height, middle[2] + 0.7 * height), (middle[0], low[1] + 0.10 * height, middle[2])),
        'head': ((middle[0], high[1] - 0.07 * height, middle[2] + 0.45 * height), (middle[0], high[1] - 0.08 * height, middle[2])),
    }  # fmt: skip
    written = []
    for view, (eye, target) in views.items():
        path = prefix.with_name(f'{prefix.name}_{view}.png')
        subprocess.run(
            [str(VIEWER), str(glb), '--no-recenter', '--eye', ','.join(f'{v:.4f}' for v in eye),
             '--look-at', ','.join(f'{v:.4f}' for v in target), '--size', f'{SNAP[0]}x{SNAP[1]}', '--capture', str(path)],
            capture_output=True, timeout=240, check=False,
        )  # fmt: skip
        written.append(path)
    return written


def open_edges(positions: np.ndarray, faces: np.ndarray) -> tuple[int, float]:
    """The number of open boundary loops of a mesh and their total length, with vertices at one position taken as one."""
    positions, faces = cleanup._weld(positions, faces)
    split_positions, split_faces = cleanup.split_pinches(positions, faces)
    loops = cleanup._boundary_loops(split_faces)
    return len(loops), float(sum(cleanup._perimeter(split_positions, loop) for loop in loops))


def sheet(name: str, front: Path, snaps: list[Path], destination: Path) -> None:
    """The photograph beside the snapshots, with the name on it."""
    pictures = [Image.open(front).convert('RGB')] + [
        Image.open(p).convert('RGB') for p in snaps if p.exists()
    ]
    pictures = [p.resize((int(p.width * SNAP[1] / p.height), SNAP[1])) for p in pictures]
    canvas = Image.new('RGB', (sum(p.width for p in pictures), SNAP[1]), 'white')
    x = 0
    for picture in pictures:
        canvas.paste(picture, (x, 0))
        x += picture.width
    ImageDraw.Draw(canvas).text((8, 8), name, fill='black')
    canvas.save(destination)


def run(name: str, url: str, faces: int, reuse: bool = False) -> dict:
    """One character, start to finish; the result is also written to ``result.json``."""
    work = CORPUS / name / 'work' / 'triposg'
    work.mkdir(parents=True, exist_ok=True)
    result: dict = {'name': name}
    try:
        if reuse and (work / 'raw.glb').exists():
            result.update(
                json.loads((work / 'result.json').read_text()) if (work / 'result.json').exists() else {}
            )
        else:
            front_picture(name, work / 'front.png')
            started = time.time()
            headers = request_geometry(
                url, work / 'front.png', work / 'raw.glb', depth=9, steps=20, chunk=100000
            )
            result['request_seconds'] = round(time.time() - started, 1)
            result['timing'] = headers.get('x-timing', '')
            result['raw_faces'] = int(headers.get('x-faces', 0))
        started = time.time()
        raw = trimesh.load(work / 'raw.glb', force='mesh', process=False)
        positions, triangles, normals = triposg_figure.figure_mesh(
            np.asarray(raw.vertices, float), np.asarray(raw.faces), faces
        )
        trimesh.Trimesh(positions, triangles, vertex_normals=normals, process=False).export(
            work / 'figure.glb'
        )
        result['cleanup_seconds'] = round(time.time() - started, 1)
        result['faces'] = len(triangles)
        result['open_loops'], result['open_length'] = open_edges(
            np.asarray(positions, float), np.asarray(triangles)
        )
        snaps = snapshots(work / 'figure.glb', work / 'snap')
        sheet(name, work / 'front.png', snaps, work / 'sheet.png')
    except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired) as err:
        result['error'] = f'{type(err).__name__}: {err}'
    staged = work / 'result.json.part'
    staged.write_text(json.dumps(result, indent=1))
    staged.replace(work / 'result.json')  # a reader never sees half a file
    return result


def contact_sheet(names: list[str]) -> None:
    """Stack the per-character sheets into ``corpus/triposg_sheet.png``."""
    rows = [
        Image.open(CORPUS / n / 'work' / 'triposg' / 'sheet.png')
        for n in names
        if (CORPUS / n / 'work' / 'triposg' / 'sheet.png').exists()
    ]
    if not rows:
        return
    scale = 0.4
    rows = [r.resize((int(r.width * scale), int(r.height * scale))) for r in rows]
    canvas = Image.new('RGB', (max(r.width for r in rows), sum(r.height for r in rows)), 'white')
    y = 0
    for row in rows:
        canvas.paste(row, (0, y))
        y += row.height
    canvas.save(CORPUS / 'triposg_sheet.png')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('names', nargs='*')
    parser.add_argument('--url', default='http://172.17.0.1:8000')
    parser.add_argument('--faces', type=int, default=25_000)
    parser.add_argument('--reuse', action='store_true', help='keep an existing raw.glb and skip its request')
    arguments = parser.parse_args()
    names = arguments.names or sorted(p.name for p in CORPUS.iterdir() if (p / 'person.png').exists())
    for name in names:
        result = run(name, arguments.url, arguments.faces, arguments.reuse)
        print(json.dumps(result), flush=True)
    contact_sheet(names)


if __name__ == '__main__':
    main()
