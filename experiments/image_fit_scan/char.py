"""Per-character settings: files, body defaults and which stages apply. Defaults are the first character's (the woman)."""
import json, os

DEFAULTS = {
    'sheet': 'easy.png', 'seg_front': 's_front_1.png', 'seg_back': 's_back_1.png', 'side': 'side_2.png', 'seg_side': 's_side_1.png',
    'front_half': 'front.png', 'back_half': 'back.png', 'cloth': 'base.glb', 'clothes_sheet': 'base_input.png',
    'landmarks': 'landmarks.json', 'portrait': 'face_1.png', 'rear': 'rear_2.png',
    'gender': 0.0, 'age': 0.5, 'muscle': 0.4, 'height0': 0.5, 'weight0': 0.4, 'weight_bounds': [0.3, 0.5],
    'extra_details': [], 'head_above_collar': 0.13, 'scale0': 1.5, 'scale_bounds': [1.0, 2.2],
    'eyes': 'lightblue', 'hair': 'plait_red', 'boots': 0.44, 'braid': True, 'recolour_iris': True, 'paint_hair': True,
    'sheet_rows': [22, 812], 'halves_split': 608, 'cx': [304, 912],
    'photo_head_crop': [200, 0, 410, 220], 'photo_head_landmarks': 'photo_head_landmarks.json',
    'hand_rows_min': 280, 'sculpt': False, 'hair_soften': 10, 'fabric': '', 'braid_root_row': 270, 'gear_class': False, 'side_min_facing': 0.45, 'side_weight': 0.4, 'face_relief': 0.0, 'delight': False, 'near_reach': 0.06, 'detail_bound': 0.7, 'face_bound': 1.5, 'capture_gain': [1.064, 1.086], 'lowres_passes': 5, 'covered_mask': False, 'level': 'hero',
}
CFG = {**DEFAULTS, **json.load(open(os.environ['CHAR'])) } if os.environ.get('CHAR') else dict(DEFAULTS)

def get(key): return CFG[key]
