"""CPU stand-in for torchmcubes (needs a CMake build), over scikit-image's marching cubes."""
import numpy as np
import torch
from skimage import measure


def marching_cubes(vol, thresh):
    volume = vol.detach().cpu().numpy()
    verts, faces, _, _ = measure.marching_cubes(volume, level=float(thresh))
    return torch.from_numpy(np.ascontiguousarray(verts[:, ::-1])).float(), torch.from_numpy(faces.astype(np.int64))
