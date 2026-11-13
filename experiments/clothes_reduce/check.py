"""Compare a candidate mesh with a reference from many directions: silhouette, depth and normal error, and where it is missing."""
import numpy as np
from scipy import ndimage as ndi
from PIL import Image
import glview, shell

class Reference:
    def __init__(self, P, F, views=24, size=768):
        self.viewer = glview.Viewer(size); self.dirs = shell.sphere_directions(views)
        self.centre = (P.min(0) + P.max(0)) / 2; self.extent = np.linalg.norm(P.max(0) - P.min(0)) / 2 * 1.02
        self.viewer.upload(P, F)
        self.images = [self.viewer.render(d, self.centre, self.extent)[:2] for d in self.dirs]
        self.size = size

    def compare(self, P, F, sheet=None):
        """Per-view statistics and a report of the worst regions; ``sheet`` writes a contact sheet of the error images."""
        self.viewer.upload(P, F); rows, tiles = [], []
        for d, (rd, rn) in zip(self.dirs, self.images):
            cd, cn, _ = self.viewer.render(d, self.centre, self.extent)[:3]
            ref, cand = ~np.isnan(rd), ~np.isnan(cd); both = ref & cand
            iou = (ref & cand).sum() / max((ref | cand).sum(), 1)
            missing = ref & ~cand; extra = cand & ~ref
            derr = np.abs(rd - cd)[both] / self.extent; ang = np.degrees(np.arccos(np.clip((rn * cn).sum(2)[both], -1, 1)))
            # a depth error beyond 2% of the model's extent where both are covered is a surface in the wrong place: a hole shows the far side
            wrong = both & (np.abs(np.nan_to_num(rd) - np.nan_to_num(cd)) > 0.02 * self.extent)
            rows.append(dict(direction=d, iou=iou, missing=int(missing.sum()), extra=int(extra.sum()), wrong=int(wrong.sum()),
                             depth_mean=float(derr.mean()) if both.any() else 0.0, depth_p95=float(np.percentile(derr, 95)) if both.any() else 0.0,
                             normal_mean=float(ang.mean()) if both.any() else 0.0))
            if sheet:
                img = np.zeros((self.size, self.size, 3), np.uint8); img[ref & cand] = 40
                img[missing] = (255, 60, 60); img[extra] = (60, 120, 255); img[wrong] = (255, 200, 0)
                tiles.append(img)
        if sheet:
            n = len(tiles); cols = 6; r = (n + cols - 1) // cols; h = self.size // 2
            canvas = Image.new('RGB', (cols * h, r * h))
            for k, t in enumerate(tiles): canvas.paste(Image.fromarray(t).resize((h, h), Image.BILINEAR), ((k % cols) * h, (k // cols) * h))
            canvas.save(sheet)
        return rows

def summary(rows):
    g = lambda k: np.array([r[k] for r in rows])
    return dict(iou_mean=float(g('iou').mean()), iou_min=float(g('iou').min()), missing=int(g('missing').sum()), extra=int(g('extra').sum()),
                wrong=int(g('wrong').sum()), depth_mean=float(g('depth_mean').mean()), depth_p95=float(g('depth_p95').mean()), normal_mean=float(g('normal_mean').mean()))

def crops(meshes, centres, extent, out, direction=(0, 0, 1), size=480):
    """Normal-shaded close-ups: a row per centre, a column per mesh in ``meshes`` ({label: (P, F)})."""
    from PIL import ImageDraw
    v = glview.Viewer(size); rows = []
    for c in centres:
        tiles = []
        for label, (P, F) in meshes.items():
            v.upload(P, F); _, n, ident = v.render(direction, c, extent)
            img = np.where((ident >= 0)[..., None], n * 0.5 + 0.5, 0.15); tiles.append((img * 255).astype(np.uint8))
        rows.append(np.hstack(tiles))
    sheet = Image.fromarray(np.vstack(rows)); d = ImageDraw.Draw(sheet)
    for k, label in enumerate(meshes): d.text((k * size + 6, 4), label, fill=(255, 255, 255))
    sheet.save(out)
