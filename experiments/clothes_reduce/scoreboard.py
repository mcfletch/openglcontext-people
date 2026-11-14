"""A table of every corpus character's stage results (``corpus/<name>/work/*.json``): the numbers the pipeline is judged by.

    python scoreboard.py [--json]
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); CORPUS = os.path.join(HERE, 'corpus')


def load(name, stage):
    path = os.path.join(CORPUS, name, 'work', stage + '.json')
    return json.load(open(path)) if os.path.exists(path) else None


def rows():
    out = []
    for name in sorted(os.listdir(CORPUS)):
        if not os.path.isdir(os.path.join(CORPUS, name)): continue
        row = {'name': name}; r = load(name, 'reduce')
        if r:
            row['reduce'] = 'ok' if r.get('ok') else 'FAIL'; red = r.get('reduced') or {}
            row.update(iou=red.get('iou_min'), depth95=red.get('depth_p95'), normal=red.get('normal_mean'), budget=r.get('budget'))
        f = load(name, 'fit')
        if f:
            row['fit'] = 'ok' if f.get('ok') else 'FAIL'; rep = f.get('report') or {}; s = f.get('settings') or {}
            row.update(gender=s.get('gender'), muscle=s.get('muscle'), weight=s.get('weight'), cost=rep.get('cost'), poke=rep.get('poke'), fill=rep.get('fill'), cloth=rep.get('cloth'), floor=rep.get('floor'))
        e = load(name, 'evaluate')
        if e:
            row.update({k: e.get(k) for k in ('iou_front', 'iou_back')})
            skin = [e[k] for k in ('skin_front', 'skin_back') if e.get(k) is not None]; row['skin'] = max(skin) if skin else None
        d = load(name, 'dress')
        if d: row['audit_fail'] = d.get('audit_fail')
        out.append(row)
    return out


def fmt(v, width, digits=2):
    if v is None: return ' ' * (width - 1) + '-'
    if isinstance(v, str): return v.rjust(width)
    return ('%.*f' % (digits, v)).rjust(width)


if __name__ == '__main__':
    table = rows()
    if '--json' in sys.argv: print(json.dumps(table, indent=1)); sys.exit()
    cols = [('name', 10, 0), ('reduce', 6, 0), ('budget', 6, 0), ('iou', 6, 3), ('depth95', 8, 3), ('normal', 7, 1), ('fit', 4, 0), ('gender', 6, 1), ('muscle', 6, 1), ('cost', 7, 0), ('poke', 5, 2), ('fill', 5, 3), ('cloth', 5, 2), ('floor', 5, 1), ('iou_front', 9, 3), ('iou_back', 8, 3), ('skin', 5, 3), ('audit_fail', 10, 0)]
    print(' '.join(c[0].rjust(c[1]) for c in cols))
    for r in table: print(' '.join(fmt(r.get(c[0]), c[1], c[2]) for c in cols))
