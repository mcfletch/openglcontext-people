import sys, json, numpy as np, cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions
opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path='face_landmarker.task'), running_mode=vision.RunningMode.IMAGE, num_faces=1,
                                    min_face_detection_confidence=0.2, min_face_presence_confidence=0.2)
lm = vision.FaceLandmarker.create_from_options(opts)
out = {}
for name in sys.argv[1:]:
    img = cv2.imread(name); H, W = img.shape[:2]
    r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))))
    out[name] = [(p.x * W, p.y * H, p.z * W) for p in r.face_landmarks[0]] if r.face_landmarks else None
    print(name, img.shape, 'landmarks', len(out[name]) if out[name] else None)
json.dump(out, open('face_landmarks.json', 'w'))
