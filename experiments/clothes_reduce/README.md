# Garment scan reduction

Reduces a TRELLIS garment scan to a triangle budget with its colour from the original photographs.

    python reduce.py inputs/redhead-clothes.glb 1500 OUT --sheet inputs/clothes-only-sheet.png
    (cd ../image_fit_scan && python ../clothes_reduce/photo_bake.py OUT OUT_photo --sheet ../clothes_reduce/inputs/clothes-only-sheet.png)
    cp OUT_mesh.npz OUT_photo_mesh.npz
    NORMALS=0 python pack.py OUT_photo results/garment.glb

`PYOPENGL_PLATFORM=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1` for the headless GL views.
`photo_bake.py` imports `views` and `bake_photo` from `../image_fit_scan`, so it runs from there.

Stages: `shell.py` keeps the outer layer by per-face openness; `register.py` moves the shell sideways to where the photographs
have its edges (three passes, folds held back, no vertical shift); `mesh.py` closes small holes; `reduce.py` reduces in two stages
with blade, hilt and belt vertices held; `photo_bake.py` projects the front and back views over the scan's own colour.
`check.py` compares a candidate with a reference from 24 views.

`results/` holds the 1500 and 1000 triangle builds (unskinned, no normal map).

`*.glb` is ignored by the repository: `inputs/redhead-clothes.glb` (the TRELLIS scan) and `results/` are kept in the working tree only.
