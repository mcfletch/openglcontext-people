"""Stages of the figure pipeline run for one corpus character, each writing into ``corpus/<name>/work`` and a result into ``work/<stage>.json``.

    python pipeline.py NAME [STAGE ...]      stages: reduce

The stages call the project's scripts as subprocesses so that each starts from a clean interpreter.
"""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable
FIT = os.path.join(os.path.dirname(HERE), 'image_fit_scan')
ENV = dict(os.environ, PYOPENGL_PLATFORM='egl', EGL_PLATFORM='surfaceless', LIBGL_ALWAYS_SOFTWARE='1', NORMALS='0')


def paths(name):
    root = os.path.join(HERE, 'corpus', name); work = os.path.join(root, 'work'); os.makedirs(work, exist_ok=True)
    return root, work


def run(command, cwd, log):
    start = time.time(); done = subprocess.run(command, cwd=cwd, env=ENV, capture_output=True, text=True)
    open(log, 'w').write(done.stdout + done.stderr)
    return done.returncode, time.time() - start, done.stdout + done.stderr


def reduce_stage(name, budget=1500):
    """The garment reduced to ``budget`` triangles and registered to its sheet: work/garment.glb."""
    root, work = paths(name); sheet = os.path.join(root, 'clothes.png'); base = os.path.join(work, 'g'); result = {'stage': 'reduce', 'budget': budget}
    code, t, out = run([PY, 'reduce.py', os.path.join(root, 'garment.glb'), str(budget), base, work, '--sheet', sheet], HERE, os.path.join(work, 'reduce.log'))
    result['ok'] = code == 0; result['seconds'] = round(t, 1)
    for line in out.splitlines():
        for key in ('shell', 'reduced'):
            if line.startswith(key) and '{' in line: result[key] = eval(line[line.index('{'):])
        if line.startswith('outer shell'): result['outer_shell'] = line
    if code == 0:
        code, t2, out2 = run([PY, os.path.join(HERE, 'photo_bake.py'), base, base + '_photo', '--sheet', sheet], FIT, os.path.join(work, 'photo_bake.log'))
        result['ok'] = code == 0; result['seconds'] += round(t2, 1)
    if result['ok']:
        os.replace(base + '_mesh.npz', base + '_photo_mesh.npz') if False else None
        import shutil; shutil.copy(base + '_mesh.npz', base + '_photo_mesh.npz')
        code, t3, out3 = run([PY, 'pack.py', base + '_photo', os.path.join(work, 'garment.glb')], HERE, os.path.join(work, 'pack.log')); result['ok'] = code == 0
    json.dump(result, open(os.path.join(work, 'reduce.json'), 'w'), indent=1, default=str); return result


def fit_stage(name):
    """The body and pose fitted to the garment scan, over a search of gender and muscle: work/fit.npy, fit.json and a render."""
    root, work = paths(name); result = {'stage': 'fit'}
    code, t, out = run([PY, 'figurefit.py', os.path.join(root, 'garment.glb'), os.path.join(work, 'fit')], HERE, os.path.join(work, 'fit.log'))
    result['ok'] = code == 0; result['seconds'] = round(t, 1)
    if code == 0:
        info = json.load(open(os.path.join(work, 'fit', 'fit.json'))); result.update(info)
        code, t2, _ = run([PY, 'peek.py', os.path.join(work, 'fit_view.png'), os.path.join(work, 'fit', 'fit_state.npz'), '--regions', 'front,right'], HERE, os.path.join(work, 'peek.log'))
    json.dump(result, open(os.path.join(work, 'fit.json'), 'w'), indent=1, default=str); return result


STAGES = {'reduce': reduce_stage, 'fit': fit_stage}

if __name__ == '__main__':
    name = sys.argv[1]
    for stage in sys.argv[2:] or ['reduce']:
        r = STAGES[stage](name); print(name, stage, 'ok' if r['ok'] else 'FAILED', r.get('seconds'), flush=True)
