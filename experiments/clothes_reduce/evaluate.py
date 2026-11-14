"""Scores of a fitted figure against the photographs it was made from.

    python evaluate.py NAME          (reads corpus/NAME/work/fit/fit_state.npz and corpus/NAME/person.png, writes work/evaluate.json)

The body and the garment, as fitted, are drawn as silhouettes from the cameras of the person's sheet and compared with the person's silhouette there.
The cameras are fitted to the silhouettes (as in the pipeline), so the overlap says how well the shapes agree; the camera's scale says how far off the
figure's height is, and the share of the photographed person outside the figure says where the fit is too small.
"""
import json, os, sys, types
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'image_fit_scan'))
import photo, views as V


def silhouettes(name):
    """{view: {iou, missing, extra, scale}} for the fitted figure of corpus character ``name``."""
    root = os.path.join(HERE, 'corpus', name); state = np.load(os.path.join(root, 'work', 'fit', 'fit_state.npz'))
    return silhouette_scores(state['body_P'], state['body_T'], state['scanned_P'], state['scanned_T'], os.path.join(root, 'person.png'))


def fitted_views(body_P, body_T, garment_P, garment_T, person):
    """({view: View with its camera fitted to the body and garment silhouette}, the sheet's pixels, the number of views) for the person's sheet ``person``."""
    parts = [types.SimpleNamespace(name='body', rest_positions=body_P, triangles=body_T), types.SimpleNamespace(name='garment', rest_positions=garment_P, triangles=garment_T)]
    pix = np.asarray(Image.open(person).convert('RGB'), np.float32); H, W = pix.shape[:2]; V.W, V.H = W, H
    count = photo.view_count(pix); fg = photo.foreground(pix, count); edge = W // count
    top = max(p.rest_positions[:, 1].max() for p in parts); floor = min(p.rest_positions[:, 1].min() for p in parts)
    views = {}
    for k, vname in enumerate(['front', 'back'][:count]):
        lo, hi = (k * edge, (k + 1) * edge if k < count - 1 else W); ys, xs = np.nonzero(fg[:, lo:hi] > 0)
        if not len(ys): continue
        scale = (ys.max() - ys.min()) / (top - floor); views[vname] = V.View(vname, pix, fg, slice(lo, hi), scale, lo + 0.5 * (xs.min() + xs.max()), ys.max() + floor * scale)
    return views, pix, parts


def fitted_front(body_P, body_T, garment_P, garment_T, person):
    """(the front View with its camera refined, the sheet's pixels): the camera that lays the fitted body over the person's front photograph."""
    views, pix, parts = fitted_views(body_P, body_T, garment_P, garment_T, person)
    views['front'].refine(parts, verbose=False)
    return views['front'], pix


def silhouette_scores(body_P, body_T, garment_P, garment_T, person):
    """{view: {iou, missing, extra, scale_change, iou_before}} for a body and a garment drawn in the cameras of the person's sheet ``person``."""
    views, pix, parts = fitted_views(body_P, body_T, garment_P, garment_T, person); out = {}
    for vname, view in views.items():
        sil0 = view.silhouette(parts); view.refine(parts, verbose=False); sil = view.silhouette(parts); mask = view.mask()
        out[vname] = {'iou': float((sil & mask).sum() / max((sil | mask).sum(), 1)), 'missing': float((mask & ~sil).sum() / max(mask.sum(), 1)), 'extra': float((sil & ~mask).sum() / max(sil.sum(), 1)),
                      'scale_change': float(view.adjust[0]), 'iou_before': float((sil0 & mask).sum() / max((sil0 | mask).sum(), 1))}
    return out


def skin_showing(name):
    """{'skin_front', 'skin_back'}: the share of the garment's pixels in those views where the dressed figure's body shows through, or {} before the figure is dressed."""
    state = os.path.join(HERE, 'corpus', name, 'work', 'figure_state.npz')
    if not os.path.exists(state): return {}
    import showing
    shown = showing.of_state(state, views=('front', 'back'))
    return {'skin_' + view: share for view, share in shown.items()}


if __name__ == '__main__':
    name = sys.argv[1]; result = silhouettes(name)
    flat = {'name': name, 'silhouettes': result, 'iou_front': result.get('front', {}).get('iou'), 'iou_back': result.get('back', {}).get('iou'), **skin_showing(name)}
    json.dump(flat, open(os.path.join(HERE, 'corpus', name, 'work', 'evaluate.json'), 'w'), indent=1); print(name, {k: {a: round(b, 3) for a, b in v.items()} for k, v in result.items()}, {k: round(v, 3) for k, v in flat.items() if k.startswith('skin')})
