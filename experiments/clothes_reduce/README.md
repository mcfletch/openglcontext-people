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

    python sleeves.py BASE OUT_BASE [--worn worn.json --scale S]
    NORMALS=0 python pack.py OUT_BASE results/garment-sleeves.glb        (the .json goes beside the .glb as garment-sleeves_sleeves.json)

`dress.py` and `dress_full.py` find the `_sleeves.json` beside the garment and put each tube along the fitted arm (`sleeves.placer`): rings round the
shoulder-elbow-wrist line, the measured size or the arm's radius plus 1.2 cm if that is larger, as long as the scan's sleeve or the arm, whichever
is shorter. The scan's own sleeve position is not used; it sits about 15 cm from the fitted arm. Without the sidecar the old carrying-over runs, with
the sleeve found as the piece joined to its cuff (`SLEEVE_BY_TOPOLOGY=0` for the old distance weighting).

`test_sleeves.py` holds its tests.

The garment sheet and the person's photograph are separate pictures and can disagree: a tank top in the photograph may have long sleeves in the
sheet. `arms.py` reads the photograph. It lays the fitted body's arms over the front view (the camera of `evaluate.py`), takes the hand's colour as
the skin colour and reports, per tenth of each arm from the shoulder, the share of pixels within 14 of it (CIE Lab distance, lightness counting a
third); the arm is covered out to the first two consecutive tenths that are mostly skin. `pipeline.py` runs it as the `worn` stage, writing
`work/worn.json`, and `sleeves.py --worn` cuts a longer sleeve to that length from the shoulder (its colour taken from the shoulder end of the scan's
sleeve, `anchored` in the profile so `placer` starts at the shoulder), and leaves a side off where the photograph shows less than 15% of the scan's
sleeve covered; for a bare arm the cloth against the whole arm, shoulder included, is removed with the scan's sleeve. The fit hangs an arm by the
cloth it was fitted to, and the person may hold theirs differently, so `arms.aligned` first turns (up to 110 degrees, 0.004 of score per degree) and
scales the projected arm about its shoulder to lie best on the person outside the torso column. A side is not read, and keeps the scan's sleeve,
where fewer than 40% of the arm's vertices land on the person, where the hand's colour is not a skin hue, or where the scan's sleeve is itself
within 22 (Lab, lightness a third) of the hand's colour (tan buckskin, a khaki shirt), because the photograph cannot tell that cloth from the arm.

`find_sleeve` needs a cuff that reaches out from the torso, so a short or loose sleeve (a T-shirt's, a rolled sleeve) gives it nothing, and the stub
is then carried onto the posed arm as torn flaps. `sleeves.py --fit DIR` also reads the fit stage's body: `arm_masks` takes the cloth triangles whose
three corners are each nearest a vertex of one arm of the fitted body, more than a tenth of the arm's length from the shoulder, as the sleeve on
that side (the largest connected piece, at least ten triangles). Where `find_sleeve` finds nothing that cloth is the sleeve and the arm's direction
is its axis; where it finds one, cloth against the arm that the growth missed (the lower half of a chain-mail sleeve) is removed with it.

`find_sleeve` grows each sleeve from the garment's far end on its side, slice by slice along the long direction of the surface near the cuff, and stops
where more than a third of a slice lies beyond twice the radius of the slices before: where the torso begins. Slices are a fiftieth of the garment's
width thick, so no coordinates of the garment are used. Placement puts the cuff at the wrist and runs the tube back by the scan sleeve's length, to the
shoulder if that would leave less than a third of the arm uncovered. `remove_leftovers` drops garment triangles inside a tube away from its shoulder end.

## Audit

`audit.py` runs on every `dress.py` build and prints its findings, each with its value and limit:

- loose pieces - the share of triangles in connected pieces of fewer than 12 triangles (a texture seam that has opened shows up here);
- protruding scraps - clusters of fewer than 15 triangles more than 15 cm from the body that reach 25 cm (the hem of a long robe stands 15 to 20 cm off the legs);
- stretched triangles - triangles with an edge over 0.5 m, which a vertex bound to the wrong bone produces;
- far cloth - vertices more than 30 cm from the body, which a whole piece moved by the wrong bone produces (the corpus's farthest is 25 cm);
- winding - the share of triangles in pieces wound toward the body (a piece is wound as one);
- inner lips - the share of near-body triangles facing the body, the underside of a hem, belt or collar; the limit is 35%;
- for each sleeve, its length as a share of the arm and the share of the arm inside it. A side with no sleeve has no sleeve check.

`plans/FIGURE-LIBRARY.md` says what a batch needs.

## Fit, a corpus and the scoreboard

`figurefit.py` fits a MakeHuman body to a garment scan by least squares: scale, placement, eight limb rotations, weight, ten shape details and
height, against terms for body showing through the cloth (poke), body inside the cloth (fill), cloth far from the body (cloth), the head top and feet
from the person's photograph, and a prior on the limbs. It runs for each of gender 0 and 1 and muscle 0.3 and 0.7, each started from the best so far,
and keeps the lowest cost; the cost picked the right gender for 16 of 18 corpus characters, the silhouette overlap for 12 of 18. Each arm starts
along its sleeve (`find_sleeve`), or hanging at 45 degrees where the garment has none, and every arm bone is bounded to 0.6 rad around where it starts;
a fit left free folds the arms onto the chest, where they take cloth with them. `FIT_OVERRIDES` (a JSON object of `Settings` fields; a `gender` or
`muscle` in it is held, not searched) is read by `figurefit.py`; `pipeline.py` fills it from `corpus/NAME/work/overrides.json`.

`corpus.py` builds `corpus/NAME/` (`garment.glb`, `clothes.png`, `person.png`) from a local FLUX service's jobs, and `pipeline.py NAME [reduce fit sleeves
dress evaluate]` runs stages in order for one character, stopping at the first that fails and writing `work/<stage>.json`. `scoreboard.py` tabulates
the stage results for every character. `evaluate.py` scores the fitted body and garment silhouettes against the person's photograph.

`dress.py` binds each garment vertex to the nearest body vertices that do not belong to a hand, because cloth held against a posed hand would take the
hand's transform and be thrown far from the cloth around it, and vertices a texture seam splits at one place move as one (`lib.push_out`,
`smoothed_unpose`). `find_sleeve` returns no sleeve where its growth comes within 5% of the garment's width of the middle: that is growth down a
torso or a leg.

## Cloth against the body

`collide.clear_body` runs in `build.py` after `push_out` (`CLEAR_BODY=0` turns it off). A garment of 1500 triangles has triangles several
centimetres across, and a body vertex can lie outside one of them while every vertex of the garment is clear of the body. For each body vertex it
finds the nearest point of the cloth (the cloth is sampled every 1.2 cm); where that point lies behind the vertex along the vertex's normal, within
15 cm, and the cloth triangle belongs to the same part of the body (`segment_groups`: arm, leg or trunk on each side), the triangle's vertices move
out along the normal until they stand 8 mm above it, 8 cm at most in a round, 12 cm at most in all, with the displacement spread to neighbouring
vertices. Head, hand and foot vertices never push: collars, cuffs and shoes stand off them. An arm beside the torso does not push the torso's cloth
because its group differs.

`showing.py NAME` measures how much skin shows through the cloth: the body triangles `dress.py` leaves are drawn with the garment from the front,
back and both sides, and a pixel counts where the body is nearer than the cloth and the cloth alone would cover the pixel. The figure is judged on
the front and back values; a slit in a skirt over a second layer counts as skin showing.

`contact.py OUT.png [NAME ...]` writes one row per character: the person's photograph and the textured `figure.glb` from the front, back and
side, for a person to look at.

## Attributes and hair

`attributes.py NAME` (the `attributes` stage) shows a vision-language model on an Ollama server (default `qwen3.8:27b` at 192.168.15.65) the front view
of the person's photograph and asks four things, each answered from a fixed list: female or male body, age group (child 0.2, adult 0.5, elderly 0.9 on
the MakeHuman slider), hair style and hair colour. `work/attributes.json` holds `gender`, `age`, `hair` and `hair_colour`. The fit stage takes
`gender` and `age` as fixed (`attributes.fit_settings`). The dress stage writes `hair` into the character it builds: `bob`, `short`, `long`, `ponytail`,
`braid` and `afro` are the engine's MakeHuman hair assets `bob01`, `short02`, `long01`, `ponytail01`, `braid01` and `afro01`; `bald` and `covered` (a
hood, hat or scarf hides the hair) have none. `dress.tinted_hair` recolours the hair's picture to the mean colour of `black` (the asset's own), `brown`,
`blonde`, `red`, `grey` or `white`: the picture's lightness relative to its own mean carries the strands, softened so that a pale colour does not clip.
Eighteen of eighteen corpus characters get the body type and age group the photograph shows; the hair choices match the photographs except where the
asset set has no nearer style (a topknot is a ponytail, tight curls an afro).

## Driver

`driver.py NAME` lets a vision-language model on an Ollama server (default `qwen3.8:27b` at 192.168.15.65) correct one figure. It looks at a render
(`render`), changes held fit settings (`set_fit`: gender, muscle, weight limit, pose prior) and ends (`finish`). Each `set_fit` reruns fit, sleeves,
dress and evaluate; the result is kept if `score` (audit failures, then silhouette overlap) is no worse than the best so far and put back otherwise.
Each exchange is appended to `work/driver.jsonl`. `test_driver.py` runs the loop with a scripted model.
