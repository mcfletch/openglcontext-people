"""Which evaluator picks a character's gender: the fit cost or the silhouette overlap with the person's photograph?

The corpus characters' genders are known from the prompts their images were made from, so the evaluators can be checked against them.
"""
import json, os
TRUTH = {'archer': 0, 'baker': 0, 'boy': 1, 'dancer': 0, 'farmer': 1, 'fighter': 1, 'forge': 1, 'guard': 1, 'healer': 0, 'innkeeper': 1, 'merchant': 0, 'northman': 1,
         'ranger': 1, 'runner': 0, 'scholar': 1, 'smith': 0, 'traveller': 0, 'redhead': 0}
HERE = os.path.dirname(os.path.abspath(__file__))

def pick(results, key, best=min):
    """The gender (0 or 1) of the candidate ``best`` of ``key`` selects."""
    return int(best(results, key=lambda r: r[key])['gender'])

if __name__ == '__main__':
    scores = {k: [0, 0] for k in ('cost', 'iou', 'iou-extra', 'extra')}; n = 0
    print('%-10s truth %-28s %-28s' % ('name', 'cost picks', 'iou picks'))
    for name, truth in sorted(TRUTH.items()):
        path = os.path.join(HERE, 'corpus', name, 'work', 'fit', 'fit.json')
        if not os.path.exists(path): continue
        r = json.load(open(path))['results']
        if 'iou' not in r[0]: continue
        n += 1
        for key, chosen in (('cost', pick(r, 'cost')), ('iou', pick(r, 'iou', max)), ('extra', pick(r, 'extra'))):
            scores[key][0] += chosen == truth
        print('%-10s %-5d cost=%d iou=%d  %s' % (name, truth, pick(r, 'cost'), pick(r, 'iou', max), ' '.join('g%.0f/m%.1f c%.0f i%.3f' % (c['gender'], c['muscle'], c['cost'], c['iou']) for c in r)))
    print({k: '%d/%d' % (v[0], n) for k, v in scores.items() if k != 'iou-extra'})
