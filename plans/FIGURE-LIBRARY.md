# A library of figures from images

The goal: a reference image or a few, turned into a rigged, textured, game-budget figure with no one in the loop, for thousands of images.
`IMAGE-TO-CHARACTER.md` records the experiment that produced one figure; this records what stands between that and a library.

## What is specific to one character today

Fixed numbers and inputs, by stage:

- Pose. `image_fit_scan/aligned5.npy` is the fit of one scan to one body: limb pose, sliders, scale. `align.py`, `align2.py` and `fit_scan.py` produce it
  with settings in `char.py` and landmark files made by hand-run scripts.
- Segmentation. The flat-colour class maps (skin, hair, clothing) are FLUX edits made with prompts written for this outfit.
- Garment reduction. `clothes_reduce/reduce.py` is parameter-free apart from its budget; `register.py` needs a clothes-only sheet with front and back views.
- Sleeves. Found from the cuff by the garment's own width (no coordinates); rebuilt as tubes; placed on the fitted arm. Written for garments with arms
  spread. A sleeveless garment has none and is left alone; a garment with arms down has not been tried.
- Textures. `bake_photo.py` reads cameras fitted to this figure's silhouettes; the fur is found by colour in the top 12% of the garment's height.
- Face and hair. The face stage calls a MediaPipe virtualenv at a path inside a session's scratch directory.

## What an automatic pipeline needs

1. A stage contract: each stage takes named inputs, writes named outputs and a report, and fails with a reason. No stage reads another's files by name
   or a path outside the repository.
2. No constants in a garment's own units. A garment is found, measured and rebuilt from its own size (as `sleeves.find_sleeve` does) and from the
   fitted skeleton (as `sleeves.placer` does), never from coordinates.
3. The garment divided by the skeleton, not by region tests: each triangle assigned to the bone chain it follows (torso, arms, legs), bound by
   transferring the weights of the nearest body vertices smoothed over the garment's connectivity. Limb-wrapping parts (sleeves, trouser legs) are
   rebuilt as tubes around the fitted limb; the torso part is kept. Loose pieces belong to no chain and are dropped.
4. A gate on every figure (`clothes_reduce/audit.py`): loose pieces, scraps standing out from the body, winding toward the body, sleeve coverage, with
   limits. A batch run sets aside the figures that fail and says which check.
5. A corpus: more than one character, including garments with sleeves hanging down, short sleeves, skirts and no sleeves, each with the audit's
   expected result, run on every change. Today there is one garment.

## State

Done: items 2 (sleeves only) and 4 (first checks); `test_sleeves.py`, `test_audit.py` and `test_fuse.py` run without a window or a figure.

Not done: 1, 3 and 5. The audit flags the current figure on loose pieces (15 pieces, 3% of the triangles) and on winding (15% of the triangles
near the body face it); a jagged piece hangs below the collar at the upper back.
