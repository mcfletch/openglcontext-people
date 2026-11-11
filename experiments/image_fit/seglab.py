"""Class labels and pose landmarks for a single-figure image: python seglab.py image.png seg.png out_prefix"""
import sys, json, numpy as np, cv2
from scipy import ndimage as ndi
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions
img, segp, out = sys.argv[1:4]
orig = cv2.imread(img); seg = cv2.imread(segp); H, W = orig.shape[:2]
CLASSES = ['bg', 'skin', 'shirt', 'vest', 'apron', 'trousers', 'shoes']
PAL = {'bg': (255,255,255), 'skin': (255,255,0), 'shirt': (0,0,255), 'vest': (0,200,0), 'apron': (255,100,0),
       'trousers': (0,255,255), 'shoes': (180,0,255)}
lab = cv2.cvtColor(seg, cv2.COLOR_BGR2LAB).astype(np.float32)
pal = np.array([PAL[c] for c in CLASSES], np.uint8).reshape(-1, 1, 3)
pl = cv2.cvtColor(pal, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
idx = ((lab[:, :, None, :] - pl[None, None]) ** 2).sum(-1).argmin(-1)
idx[seg.max(-1) < 90] = -1
_, near = ndi.distance_transform_edt(idx < 0, return_indices=True)
idx = idx[near[0], near[1]]
fg = ndi.binary_fill_holes(ndi.binary_opening(idx != 0, iterations=1)); idx[~fg] = 0
mag, n = ndi.label(idx == 6)
for i in range(1, n + 1):
    ys, xs = np.nonzero(mag == i)
    if len(ys) and ys.mean() < 0.80 * H: idx[mag == i] = 4     # magenta away from the feet is the apron's tail
np.save(out + '_labels.npy', idx.astype(np.uint8))
cm = np.array([[255,255,255],[255,255,0],[0,0,255],[0,200,0],[255,100,0],[0,255,255],[180,0,255]], np.uint8)
cv2.imwrite(out + '_labels.png', cm[idx][:, :, ::-1][:, :, ::-1])
opts = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path='pose_landmarker_heavy.task'), running_mode=vision.RunningMode.IMAGE)
lm = vision.PoseLandmarker.create_from_options(opts)
r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(orig, cv2.COLOR_BGR2RGB))))
pts = [(p.x * W, p.y * H, p.z, p.visibility) for p in r.pose_landmarks[0]]
json.dump(pts, open(out + '_pose.json', 'w'))
dbg = orig.copy()
for i, (x, y, z, v) in enumerate(pts):
    cv2.circle(dbg, (int(x), int(y)), 4, (0, 0, 255), -1); cv2.putText(dbg, str(i), (int(x)+4, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
cv2.imwrite(out + '_pose.png', dbg)
