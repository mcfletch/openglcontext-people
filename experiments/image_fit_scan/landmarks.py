import sys, json, numpy as np, cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions
out = {}
opts = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path='pose_landmarker_heavy.task'), running_mode=vision.RunningMode.IMAGE)
lm = vision.PoseLandmarker.create_from_options(opts)
for name in sys.argv[1:]:
    img = cv2.imread(name); H, W = img.shape[:2]
    r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))))
    out[name] = [(p.x * W, p.y * H, p.z, p.visibility) for p in r.pose_landmarks[0]] if r.pose_landmarks else None
    print(name, 'found' if out[name] else 'NONE')
json.dump(out, open('landmarks.json', 'w'))
