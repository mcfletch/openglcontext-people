"""The photographs the bake projects from: each a photo, its class labels, an orthographic camera and a facing direction."""
import numpy as np
import char
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

W, H = 1216, 832
DIRECTIONS = {'front': (0, 0, 1), 'back': (0, 0, -1), 'left': (1, 0, 0), 'right': (-1, 0, 0)}

def classify(seg):
    """Labels from a FLUX flat-colour map: 0 background, 1 skin, 2 hair, 3 clothing."""
    s = np.asarray(seg.convert('RGB'), np.float32)
    d_bg = np.linalg.norm(s - 255, axis=2); d_skin = np.linalg.norm(s - np.array([0, 255, 255]), axis=2); d_hair = np.linalg.norm(s - np.array([110, 75, 20]), axis=2)
    lab = np.full(s.shape[:2], 3, np.uint8)
    lab[d_bg < 90] = 0; lab[d_skin < 110] = 1; lab[d_hair < 60] = 2
    d_gear = np.linalg.norm(s - np.array([0, 70, 230]), axis=2)
    if char.get('gear_class'): lab[(d_gear < 90) & (lab == 3)] = 4      # belts and swords: a class of their own, so the coat does not take their colour
    lab[s.max(2) < 70] = 255                                                  # outline pixels take the nearest label
    _, (iy, ix) = ndi.distance_transform_edt(lab == 255, return_indices=True)
    return lab[iy, ix]

def delight(photo, lab, target=36.0, sigma=14.0):
    """The photo with the broad highlight bands on dark neutral cloth brought down to ``target`` luminance; the fine detail,
    which rides on the local mean, is kept."""
    a = photo.copy(); lum = a @ np.array([0.3, 0.59, 0.11], np.float32)
    cloth = (lab == 3).astype(np.float32)
    num = ndi.gaussian_filter(lum * cloth, sigma); den = np.maximum(ndi.gaussian_filter(cloth, sigma), 1e-3); low = num / den
    mx = a.max(2); mn = a.min(2); sat = (mx - mn) / np.maximum(mx, 1)
    dark_neutral = (cloth > 0) & (low > 18) & (low < 110) & (ndi.gaussian_filter(sat * cloth, sigma) / den < 0.22)
    gain = np.where(dark_neutral, np.clip(target / np.maximum(low, 1), 0.35, 1.0), 1.0)
    return a * gain[..., None]

class View:
    def __init__(self, name, photo, lab, region, scale, cx, ground):
        self.name, self.photo, self.lab, self.region = name, photo, lab, region
        self.scale, self.cx, self.ground = scale, cx, ground
        self.dvec = np.array(DIRECTIONS[name], float)
        self.adjust = (1.0, 0.0, 0.0)

    @property
    def camera(self):
        m, dx, dy = self.adjust; return self.scale * m, self.cx + dx, self.ground + dy

    def project(self, P):
        sc, cx, gr = self.camera
        across = {'front': P[:, 0], 'back': -P[:, 0], 'left': -P[:, 2], 'right': P[:, 2]}[self.name]
        return np.stack([cx + sc * across, gr - sc * P[:, 1]], 1)

    def depth(self, P):
        return {'front': P[:, 2], 'back': -P[:, 2], 'left': P[:, 0], 'right': -P[:, 0]}[self.name]

    def mask(self):
        m = np.zeros((H, W), bool); m[:, self.region] = self.lab[:, self.region] > 0; return m

    def silhouette(self, parts, adjust=None):
        keep = self.adjust
        if adjust is not None: self.adjust = adjust
        img = Image.new('L', (W, H), 0); d = ImageDraw.Draw(img)
        for p in parts:
            q = self.project(p.rest_positions.astype(float))
            for t in p.triangles: d.polygon([tuple(q[i]) for i in t], fill=255)
        self.adjust = keep
        s = np.asarray(img) > 0; out = np.zeros_like(s); out[:, self.region] = s[:, self.region]; return out

    def refine(self, parts, verbose=True):
        fg = self.mask()
        def iou(adj):
            s = self.silhouette(parts, adj); return (s & fg).sum() / max((s | fg).sum(), 1)
        best, best_v = (1.0, 0.0, 0.0), iou((1.0, 0.0, 0.0))
        for step_s, step_p in ((0.02, 8), (0.01, 4), (0.005, 2), (0.0025, 1)):
            improved = True
            while improved:
                improved = False
                for ds in (-step_s, 0, step_s):
                    for dx in (-step_p, 0, step_p):
                        for dy in (-step_p, 0, step_p):
                            cand = (best[0] + ds, best[1] + dx, best[2] + dy)
                            if cand == best: continue
                            v = iou(cand)
                            if v > best_v + 1e-5: best, best_v, improved = cand, v, True
        self.adjust = best
        if verbose: print('camera %-5s scale x%.3f dx %+.0f dy %+.0f  silhouette IoU %.3f' % ((self.name,) + best + (best_v,)))

def figure_extent(f):
    top = max(p.rest_positions[:, 1].max() for p in f.parts if p.name == 'body' or p.name.startswith('hair'))
    return top, min(p.rest_positions[:, 1].min() for p in f.parts)

def setup_views(f, names=('front', 'back', 'left', 'right'), refine=True, verbose=True):
    top, floor = figure_extent(f); parts = [p for p in f.parts if p.name != 'low-poly']
    split = char.get('halves_split')
    sheet = np.asarray(Image.open(char.get('sheet')).convert('RGB'), np.float32)
    sheet_lab = np.zeros((H, W), np.uint8)
    sheet_lab[:, :split] = classify(Image.open(char.get('seg_front'))); sheet_lab[:, split:] = classify(Image.open(char.get('seg_back')))
    side = np.asarray(Image.open(char.get('side')).convert('RGB'), np.float32); side_lab = classify(Image.open(char.get('seg_side')))
    rows_cfg = char.get('sheet_rows')
    if rows_cfg: top_px, ground_px = rows_cfg
    else:
        r = np.nonzero((sheet_lab > 0).any(1))[0]; top_px, ground_px = int(r.min()), int(r.max())
    cxs = char.get('cx')
    if not cxs: cxs = [float(np.nonzero((sheet_lab[:, :split] > 0).any(0))[0].mean()), split + float(np.nonzero((sheet_lab[:, split:] > 0).any(0))[0].mean())]
    if char.get('delight'): sheet = delight(sheet, sheet_lab); side = delight(side, side_lab)
    scale = (ground_px - top_px) / (top - floor); ground = ground_px + floor * scale
    views = {}
    if 'front' in names: views['front'] = View('front', sheet, sheet_lab, slice(0, split), scale, cxs[0], ground)
    if 'back' in names: views['back'] = View('back', sheet, sheet_lab, slice(split, W), scale, cxs[1], ground)
    if 'left' in names or 'right' in names:
        rows = np.nonzero((side_lab > 0).any(1))[0]; s_scale = (rows.max() - rows.min()) / (top - floor); s_ground = rows.max() + floor * s_scale
        probe = View('left', side, side_lab, slice(0, W), s_scale, 608.0, s_ground); mask = probe.mask(); sil = probe.silhouette(parts)
        low = slice(int(rows.max() - 0.2 * (rows.max() - rows.min())), rows.max())
        cx = 608.0 + (np.nonzero(mask[low])[1].mean() - np.nonzero(sil[low])[1].mean())
        if 'left' in names: views['left'] = View('left', side, side_lab, slice(0, W), s_scale, cx, s_ground)
        if 'right' in names: views['right'] = View('right', side[:, ::-1].copy(), side_lab[:, ::-1].copy(), slice(0, W), s_scale, W - cx, s_ground)
    if refine:
        for v in views.values(): v.refine(parts, verbose)
    return views
