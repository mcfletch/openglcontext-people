"""Stages of the figure pipeline run for one corpus character, each writing into ``corpus/<name>/work`` and a result into ``work/<stage>.json``.

    python pipeline.py NAME [STAGE ...]      stages: attributes reduce fit worn sleeves dress evaluate

The stages call the project's scripts as subprocesses so that each starts from a clean interpreter.
"""
import json, os, subprocess, sys, time

import attributes

HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable
FIT = os.path.join(os.path.dirname(HERE), 'image_fit_scan')
ENV = dict(os.environ, PYOPENGL_PLATFORM='egl', EGL_PLATFORM='surfaceless', LIBGL_ALWAYS_SOFTWARE='1', NORMALS='0')


def paths(name):
    root = os.path.join(HERE, 'corpus', name); work = os.path.join(root, 'work'); os.makedirs(work, exist_ok=True)
    return root, work


def run(command, cwd, log, env=None):
    start = time.time(); done = subprocess.run(command, cwd=cwd, env=env or ENV, capture_output=True, text=True)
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
    held = os.path.join(work, 'overrides.json')                         # Settings fields a person or the driver has fixed for this character
    chosen = {}
    for source in ('attributes.json', 'overrides.json'):                  # what the model saw in the photograph, then what a person or the driver fixed
        if os.path.exists(os.path.join(work, source)):
            found = json.load(open(os.path.join(work, source))); chosen.update(attributes.fit_settings(found) if source == 'attributes.json' else found)
    code, t, out = run([PY, 'figurefit.py', os.path.join(root, 'garment.glb'), os.path.join(work, 'fit'), os.path.join(root, 'clothes.png'), os.path.join(root, 'person.png')], HERE, os.path.join(work, 'fit.log'),
                        dict(ENV, FIT_OVERRIDES=json.dumps(chosen)))
    result['ok'] = code == 0; result['seconds'] = round(t, 1)
    if code == 0:
        info = json.load(open(os.path.join(work, 'fit', 'fit.json'))); result.update(info)
        code, t2, _ = run([PY, 'peek.py', os.path.join(work, 'fit_view.png'), os.path.join(work, 'fit', 'fit_state.npz'), '--regions', 'front,right'], HERE, os.path.join(work, 'peek.log'))
    json.dump(result, open(os.path.join(work, 'fit.json'), 'w'), indent=1, default=str); return result


def worn_stage(name):
    """How far along each arm the person's photograph shows it covered: work/worn.json, which the sleeves stage reads."""
    root, work = paths(name); code, t, _ = run([PY, 'arms.py', name], HERE, os.path.join(work, 'worn.log')); return {'stage': 'worn', 'ok': code == 0, 'seconds': round(t, 1)}


def sleeves_stage(name):
    """The reduced garment with its sleeves rebuilt as tubes, cut to what the photograph shows covered: work/garment-sleeves.glb and its sidecar."""
    root, work = paths(name); base = os.path.join(work, 'g_photo'); out = os.path.join(work, 'gs'); result = {'stage': 'sleeves'}
    command = [PY, 'sleeves.py', base, out, '--fit', os.path.join(work, 'fit')]
    if os.path.exists(os.path.join(work, 'worn.json')):
        import numpy as np
        command += ['--worn', os.path.join(work, 'worn.json'), '--scale', str(float(np.load(os.path.join(work, 'fit', 'fit.npy'))[0]))]
    code, t, text = run(command, HERE, os.path.join(work, 'sleeves.log')); result['ok'] = code == 0; result['seconds'] = round(t, 1)
    result['sleeves'] = [l for l in text.splitlines() if l.startswith('sleeve')]
    if code == 0:
        code, _, _ = run([PY, 'pack.py', out, os.path.join(work, 'garment-sleeves.glb')], HERE, os.path.join(work, 'pack2.log')); result['ok'] = code == 0
        import shutil; shutil.copy(out + '_sleeves.json', os.path.join(work, 'garment-sleeves_sleeves.json'))
    json.dump(result, open(os.path.join(work, 'sleeves.json'), 'w'), indent=1); return result


def dress_stage(name):
    """The garment on the fitted figure, bound and audited: work/figure.glb and the audit findings."""
    root, work = paths(name); fit = json.load(open(os.path.join(work, 'fit', 'fit.json'))); s = fit['settings']; result = {'stage': 'dress'}
    look = json.load(open(os.path.join(work, 'attributes.json'))) if os.path.exists(os.path.join(work, 'attributes.json')) else {}
    char = {'gender': s['gender'], 'age': s['age'], 'muscle': s['muscle'], 'hair': look.get('hair', 'none'), 'hair_colour': look.get('hair_colour', 'black'), 'eyes': 'brown', 'boots': None, 'braid': False, 'paint_hair': False, 'recolour_iris': False, 'extra_details': list(s['extra_details'])}
    json.dump(char, open(os.path.join(work, 'char.json'), 'w'))
    garment = os.path.join(work, 'garment-sleeves.glb' if os.path.exists(os.path.join(work, 'garment-sleeves.glb')) else 'garment.glb')
    env = dict(ENV, CHAR=os.path.join(work, 'char.json')); start = time.time()
    done = subprocess.run([PY, 'dress.py', garment, os.path.join(work, 'fit', 'fit.npy'), os.path.join(work, 'figure.glb'), '--state', os.path.join(work, 'figure_state.npz')], cwd=HERE, env=env, capture_output=True, text=True)
    open(os.path.join(work, 'dress.log'), 'w').write(done.stdout + done.stderr); result['ok'] = done.returncode == 0; result['seconds'] = round(time.time() - start, 1)
    result['audit'] = [l for l in done.stdout.splitlines() if l.startswith(('ok ', 'FAIL'))]; result['audit_fail'] = sum(l.startswith('FAIL') for l in result['audit'])
    json.dump(result, open(os.path.join(work, 'dress.json'), 'w'), indent=1); return result


def attributes_stage(name):
    """The person's gender and age group from the photograph, by a vision-language model: work/attributes.json, which the fit stage reads."""
    root, work = paths(name); code, t, _ = run([PY, 'attributes.py', name], HERE, os.path.join(work, 'attributes.log')); return {'stage': 'attributes', 'ok': code == 0, 'seconds': round(t, 1)}


def evaluate_stage(name):
    root, work = paths(name); code, t, text = run([PY, 'evaluate.py', name], HERE, os.path.join(work, 'evaluate.log')); return {'ok': code == 0}


STAGES = {'attributes': attributes_stage, 'reduce': reduce_stage, 'fit': fit_stage, 'worn': worn_stage, 'sleeves': sleeves_stage, 'dress': dress_stage, 'evaluate': evaluate_stage}

if __name__ == '__main__':
    name = sys.argv[1]
    for stage in sys.argv[2:] or ['reduce']:
        r = STAGES[stage](name); print(name, stage, 'ok' if r['ok'] else 'FAILED', r.get('seconds'), flush=True)
        if not r['ok']: sys.exit(1)                                          # a later stage would read what this one did not write
