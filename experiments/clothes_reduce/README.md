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

## Dressing the figure

`dress.py` and `dress_full.py` carry the reduced garment onto the MakeHuman figure that `../image_fit_scan` fitted (`aligned5.npy`: a
pose and slider fit from MediaPipe landmarks on the photographs).

    python dress.py results/redhead-clothes-1500.glb ../image_fit_scan/aligned5.npy OUT.glb [--keep-covered] [--state OUT.npz]
    KEEP_GARMENT_TEXTURE=1 LEVEL=hero BRAID_STEP=12 BRAID_SIDES=8 python dress_full.py results/redhead-clothes-1500.glb ../image_fit_scan/aligned5.npy OUT

`KEEP_GARMENT_TEXTURE=1` keeps the garment's own picture, baked from the clothes-only sheet, with a normal map over the fur only (grey-brown busy
triangles in the top 12 % of the garment's height, `fur_weight` in `bake_photo.py`). Without it `bake_photo.py` re-projects the figure's photos over
the picture (the coat is smaller there and lit differently, so the pattern blurs) and derives a normal map from the result's luminance everywhere,
which embosses patterns that are already in the colour.

`dress.py` is the body and garment with a plain skin. `dress_full.py` is `image_fit_scan/bake_photo.py` (photo textures, face, hair, braid,
boots) with the two changes below, and writes `OUT.glb`. `peek.py` renders close-ups of the body (skin colour) and garment (grey) from a
`--state` file. The face stage calls a MediaPipe virtualenv by the path written in `image_fit_scan/face_pipeline.py`.

The stages of `build.py`: the garment is un-posed through the inverse of the blended bone transform at its nearest body vertices,
its sleeves are carried onto the body's arms, it is pushed out of the body to a clearance and bound to the body through
`tailoring.attachment` with holds.

`fuse.py` replaces two steps:
- winding is judged for each connected piece of the garment (`orient_pieces`), not face by face against the nearest body vertex, which
  breaks the winding of a consistently wound piece wherever it is not parallel to the body;
- the body triangles under the garment are dropped (`covered_by`, the engine's ray test along each skin normal and four directions 40
  degrees from it, reaching 8 cm ahead and 4 cm behind the skin).
`test_fuse.py` holds its tests.

## Sleeves

A reduced garment leaves each sleeve a coarse prism of about a hundred long triangles, and carrying it onto an arm tears it into sheets.
`sleeves.py` rebuilds both sleeves as regular tubes (ten points round, nine stations along) with the width and depth measured from the scan's
sleeve, and adds a strip below the atlas that takes the colour of the sleeve it replaces (the atlas stays square; the old picture keeps its
pixels). It writes `OUT_mesh.npz`, `OUT.png` and `OUT_sleeves.json`.

    python sleeves.py BASE OUT_BASE
    NORMALS=0 python pack.py OUT_BASE results/garment-sleeves.glb        (the .json goes beside the .glb as garment-sleeves_sleeves.json)

`dress.py` and `dress_full.py` find the `_sleeves.json` beside the garment and put each tube along the fitted arm (`sleeves.placer`): rings round the
shoulder-elbow-wrist line, the measured size or the arm's radius plus 1.2 cm if that is larger, as long as the scan's sleeve or the arm, whichever
is shorter. The scan's own sleeve position is not used; it sits about 15 cm from the fitted arm. Without the sidecar the old carrying-over runs, with
the sleeve found as the piece joined to its cuff (`SLEEVE_BY_TOPOLOGY=0` for the old distance weighting).

`test_sleeves.py` holds its tests.

`find_sleeve` grows each sleeve from the garment's far end on its side, slice by slice along the long direction of the surface near the cuff, and stops
where more than a third of a slice lies beyond twice the radius of the slices before: where the torso begins. Slices are a fiftieth of the garment's
width thick, so no coordinates of the garment are used. Placement puts the cuff at the wrist and runs the tube back by the scan sleeve's length, to the
shoulder if that would leave less than a third of the arm uncovered. `remove_leftovers` drops garment triangles inside a tube away from its shoulder end.

## Audit

`audit.py` runs on every `dress.py` build and prints its findings: loose pieces, scraps standing more than 15 cm from the body, triangles wound toward
the body, and for each sleeve its length as a share of the arm and the share of the arm inside it. `plans/FIGURE-LIBRARY.md` says what a batch needs.
