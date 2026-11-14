"""A corpus of characters from the local image service: each a clothes-only scan, its clothes-only sheet and the person's sheet.

    python corpus.py build SERVICE_DIR       (writes corpus/<name>/ from the service's outputs)
    python corpus.py list

The service's test runner makes, for each character, a clothes-only edit of the person's image and TRELLIS jobs on both, as consecutive jobs.  The
character is named by the prompt the person's image was made from.
"""
import glob, json, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__)); CORPUS = os.path.join(HERE, 'corpus')

def build(service):
    sidecar = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(os.path.join(service, 'outputs', '*.json'))}
    jobs = {}
    for d in sorted(os.listdir(os.path.join(service, 'outputs', '3d'))):
        path = os.path.join(service, 'outputs', '3d', d, 'job.json')
        if os.path.exists(path):
            j = json.load(open(path)); jobs[d] = (os.path.basename(str(j.get('source'))).rsplit('.', 1)[0], j.get('created', 0), j.get('status'))
    invisible = lambda image: image in sidecar and 'invisible' in sidecar[image].get('prompt', '')
    clothes = [(d, s) for d, (s, c, st) in jobs.items() if invisible(s) and st == 'done' and os.path.exists(os.path.join(service, 'outputs', '3d', d, 'base.glb'))]
    found = {}
    for d, edit in clothes:
        # the person's job: the next job created within two minutes whose source is not an edit
        later = [(c, p) for p, (s, c, st) in jobs.items() if c > jobs[d][1] and c - jobs[d][1] < 120 and not invisible(s) and s in sidecar and st == 'done']
        if not later: continue
        person_job = min(later)[1]; person_image = jobs[person_job][0]; text = sidecar[person_image].get('prompt', '')
        found[d] = dict(clothes_job=d, clothes_image=edit, person_job=person_job, person_image=person_image, prompt=text.split(' Full body character')[0])
    os.makedirs(CORPUS, exist_ok=True)
    for d, info in found.items():
        name = info['prompt'].split(',')[0][:0] or d
        out = os.path.join(CORPUS, d); os.makedirs(out, exist_ok=True)
        base = os.path.join(service, 'outputs', '3d', d, 'base.glb')
        for src, dst in ((base, 'garment.glb'), (os.path.join(service, 'outputs', info['clothes_image'] + '.png'), 'clothes.png'), (os.path.join(service, 'outputs', info['person_image'] + '.png'), 'person.png')):
            if os.path.exists(src) and not os.path.exists(os.path.join(out, dst)): shutil.copy(src, os.path.join(out, dst))
        json.dump(info, open(os.path.join(out, 'meta.json'), 'w'), indent=1)
    print(len(found), 'characters')
    for d, info in found.items(): print(d, info['prompt'][:110])

if __name__ == '__main__':
    if sys.argv[1] == 'build': build(sys.argv[2])
    else:
        for d in sorted(os.listdir(CORPUS)):
            m = os.path.join(CORPUS, d, 'meta.json')
            if os.path.exists(m): print(d, json.load(open(m))['prompt'][:100])
