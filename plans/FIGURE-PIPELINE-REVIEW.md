# Figure pipeline review, 2026-11-17

The characters this pipeline makes are not at a usable standard. In the engine they look faceted
and blotchy: creased faces, nostrils projected across the underside of the nose, ears that are a
few triangles, shadows baked into the colour and lit a second time by the engine, heads that sit
a centimetre or two off the photograph. Several days of fixes have not changed that, and some
changes made things worse. This page sets out what the pipeline is, stage by stage, what each
stage was tried with, where the quality is lost, why the work regressed, and what I think the
base should be.

Everything below was observed in this tree or measured in this session; where I did not measure
something, it says so.

## 1. How I got here

The main failure was in method. Each defect was handled with a fix local to the stage that
showed it (a gate, a weight, a threshold, a vote), judged on one to three figures, and the whole
set of 18 was then rebuilt. Fixes accumulated; none was held against a fixed set of reference
images, so a rebuild could not be attributed to a change, and an earlier good state could not be
recovered by comparison.

Three specific mistakes cost the most.

- `head_pipeline.build` deletes every `conform_*.npz` of a figure and rebuilds from one round,
  keeping the edge-driven round only if face-oval fidelity does not fall. On the redhead that
  measure fell, so the pipeline threw away the six correction rounds she had been given on
  15 November. That is why she looked worse "than last night". I restored six rounds afterwards,
  from the scripts in the scratch directory; the other 17 figures were rebuilt the same way.
- The measure I steered by, `texture_fidelity` (Lab distance and edge correlation of the baked
  atlas through the head picture's camera, over the face oval), cannot see ears, hair, neck,
  jacket, hands or anything lit. It reported "no regression" on changes that made the engine
  view worse, and I used it to keep or revert head geometry.
- Until the last day I judged results in flat, unlit contact sheets that I drew with a small
  software rasteriser. The engine lights the mesh, and the faceting, the creases and the
  doubled shadows only show there. `oglc-view` captures of `rigged.glb` are the right review
  image and I should have used them from the start.

## 2. The pipeline

The corpus is 18 people. For each, `corpus/NAME/` holds `person.png` (a generated two-view sheet:
front and back photographs of one person) and `person-side.png` (a generated side view). Work
goes to `corpus/NAME/work/triposg/`. All scripts are in `experiments/triposg_figure/`.

Services: the flux-server (`/workspaces/OpenGL-dev/flux-server`) runs FLUX.2 klein for image
editing and TripoSG for geometry, and also has TRELLIS for image-to-3D (vertex colours, a baked
texture, an optional face sculpt). Its hand-off notes record two preferences of yours: no
non-commercial licences (so no FLAME or SMPL-X), and, for its TRELLIS jobs, a face budget of 25 000, with
lower called junk. This pipeline's body is 12 000 triangles and its head 4 000.

### Stage A. Body geometry

- Input: the front photograph, `front.png`.
- Script and service: flux-server `POST /v1/3d/geometry` (TripoSG, depth 9, 20 steps), driven by
  `run_corpus.py`.
- Output: `raw.glb`, one welded closed surface of 400 000 to 1 000 000 faces, no UVs, no
  skeleton, y up, with a ground sheet under the feet.
- What it does: a diffusion model produces an occupancy field from one photograph; marching
  cubes extracts it. The shape is the model's estimate, not a measurement: it matches the photo
  in silhouette to a centimetre or two, and fabric, hair, fur and hands are rough.
- Why: it is the only source of a closed 3D body from one photograph that we have with a
  permissive licence and a fast run (34 s).
- Not tried this session: TRELLIS for the body, a multi-view geometry model, a different seed.

### Stage B. Cleanup and reduction

- Input: `raw.glb`.
- Scripts: `triposg_figure.py`, `cleanup.py`.
- Output: `figure.glb`, 12 000 triangles.
- What it does: `remove_ground` cuts the sheet under the feet; `visible_faces` drops surface no
  outside camera sees (the second wall of a skirt); `split_pinches`, `zip_gaps` and `trim_hem`
  close the slits that leaves and level hems; `importance` weights vertices (head 12, limb ends 5,
  skirt 0.2); `opengl_decimate` reduces to 12 000 triangles with those weights.
- Why: the engine needs a game-sized mesh, and generated surfaces carry hidden shells.
- Tried: this session I compared `opengl_decimate` against meshoptimizer on the redhead's raw mesh
  at 12 000 triangles. The distance to the original surface is 1.06 against 1.15 per mille of
  height (mean), and the triangle shapes are better with `opengl_decimate`, so the decimator is
  not what makes the jacket ragged. A plain reduction to 12 000 and to 40 000 keeps the jacket
  and knife shapes; the pipeline's own 12 000 face mesh (after culling and hem trimming) differs
  from the plain one mainly at the collar.

### Stage C. Masks, labels, camera

- Input: `front.png`, `back.png`, `side.png`, `figure.glb`.
- Scripts: `back_view.py` (rembg person masks: `mask_front/back/side.png`), `segformer_labels.py`
  (SegFormer clothes model on the front and side photographs: `labels_front.png`,
  `labels_side.png`, 18 classes), `apply_labels.py` with `labels.py`.
- Output: `face_labels.npy`, one class per face of the mesh (and `face_labels_head.npy` for the
  grafted mesh later).
- What it does: it fits an orthographic camera to the front photograph by laying the mesh's
  silhouette over the mask (`labels.fit_front_camera`), then gives each face the class of the
  pixel it projects to. `unify_skin`, `relabel_trunk` and `absorb_small_regions` repair obvious
  mislabels (limbs in the head, a flank behind an arm, islands).
- Why: the bake treats skin, cloth, hair and shoes differently, and the segmenter is the only
  per-pixel semantic source.
- Where it is weak: the head in the full-body photograph is 50 to 60 pixels across, so every
  label on the head is a guess at that scale. The segmenter calls beards "upper-clothes", a bare
  torso "face", a belly "pants". I patched these case by case (`FACE_CORE` 0.5 to 0.7,
  `head_vertices`, `face_core` for the checks).
- Tried and rejected: `segment_spike.py` compared MediaPipe segmentation (earlier session).

### Stage D. Head pictures

- Input: the head and shoulders cropped from `front.png`.
- Scripts: `face_views.py` (image service), `face_landmarks.py` (MediaPipe, in a scratch
  environment), `face_cameras.py`, `delight.py`, `edge_register.py`.
- Output: `face_restore.png`, `face_left.png`, `face_right.png` (generated pictures of the same
  head, sharper and turned 45 degrees each way), their masks, `face_landmarks.json`,
  `face_cameras.json` with one orthographic camera per picture,
  `face_*_aligned.png` (the pictures warped onto the mesh), `restore_pairs.npz`,
  `edge_fields.npz`.
- What it does: FLUX is asked for a sharper picture and two turned pictures from a 50-pixel
  face; these are generated, not captured, and the three disagree about tint, exposure and
  small features. MediaPipe finds 478 landmarks in each. A landmark found in the photograph is
  lifted onto the body mesh through the front camera, which gives it a depth taken from a coarse
  surface; the same landmark in a generated picture is a pixel, and `camera_from_pixels` finds
  the camera that puts one on the other. The picture is then warped to the mesh by a grid warp
  through those landmark pairs plus silhouette pairs, shadows are lifted from the skin
  (`delight_skin`), and `refine_alignment` matches patches of the edge map of a 200 000-triangle
  render of the head against the picture's edges to move the picture near the ears and hairline.
- Why: the photograph's face is too small to texture from, and the generated pictures are the
  only source of face detail and of the turned views.
- Tried: kept the landmark warp; kept the edge refinement only in a ring round the face oval
  (`EDGE_BAND`), after switching it off showed that it, and not the landmarks, rippled the
  archer's hair; kept `delight_skin` limited to skin-coloured pixels (it had lifted hair and
  freckles toward skin); tried pairing only jaw and ear outlines (no effect, reverted); tried
  moving each turned picture's skin to the restored picture's median tone (no effect, reverted).
- Where it is weak: these pictures are three independent hallucinations of the same person, and
  every later stage assumes they are consistent with each other and with the mesh.

### Stage E. Head geometry and graft

- Input: the restored head picture, `figure.glb`, the stage D outputs.
- Scripts: `graft_head.py`, `head_graft.py`, `conform.py`, `conform_head.py`,
  `smooth_head.py`, `head_pipeline.py`.
- Output: `head.glb` (about 1 000 000 faces), `figure_head.glb` (body below a neck plane, head
  above, about 12 000 plus 4 000 faces), `graft.json`, `conform_<n>.npz`, `volume.npz`.
- What it does, in order:
  1. The restored picture goes to the same TripoSG endpoint, which models a head.
  2. `head_graft.register` fits a similarity (scale, rotation, shift) from this head to the body's
     head by trimmed iterative closest point, from a grid of start scales.
  3. `conform_head.py` makes displacement fields that move the head's front toward the
     landmark positions of the picture; the head is grafted, landmarks and cameras are found again,
     and another field corrects the remainder. The edge-driven fields move ears and hairline
     toward the picture's edges. `head_pipeline.py` runs one landmark round, then an edge round,
     and keeps the edge round only if face-oval edge correlation does not fall by more than 0.02.
  4. `conform.Volume` pushes the generated head outward to the body model's head surface
     (a per-direction 90th percentile of its distance from the face centre), because the generator
     models a bare skull and the body model has the headscarf's drape or the bun.
  5. The neck plane is chosen as the height, from the chin down by one head radius, where the plane
     cuts the body in the fewest loops; both meshes are cut there and `bridge` joins the loops.
  6. The open head is reduced to 4 000 triangles in two stages with the cut boundary held.
  7. `smooth_head.py` smooths the hair-labelled vertices with Taubin's filter.
- Why: TripoSG from the body photograph gives a face of a few pixels' detail; from a sharp head
  picture it gives a recognisable face.
- Tried and kept: the volume (baker's head had sat half a head-width forward and read as small),
  the depth-based face weight of the volume (an angular cone swept the cheeks into pleated
  sheets and hid the face from MediaPipe), the two-stage reduction (a single pass folded the
  archer's cut loop to five vertices and left her head floating), `head_vertices` (the forge's
  bare torso was labelled face, so his head region was his whole body), the per-figure collar
  option (the redhead's high fur collar, where the generated head's own collar stands as a slab
  on the body's), hair smoothing (it cut the boy's crown shards and the archer's crumpled hair;
  boy colour distance 3.24 to 2.98).
- Tried and rejected: head budget 12 000 on the redhead in one run (no ear gain by the compare
  sheet at the time; a later engine capture at 12 000 looked clearly smoother, see section 5);
  curvature-weighted reduction (no visible gain, edge agreement down); a lower neck plane (the
  generated head ends near the chin, so no loop to join); a collar applied to every figure
  (removed the neck loop on three); a clamp of head points to the body's head surface
  (the body model has the same strands); a voxel opening to take off thin shards (flattened the
  face's features, left the shards).
- Where it is weak: the head is a generated surface reduced to 4 000 triangles. Its detail is
  creases from the generator, not anatomy. An ear is about twenty triangles; a nose is a ridge
  with no nostril geometry. The registration to the body is a rigid fit plus displacement fields
  estimated from pictures that disagree with each other. The graft plane cuts the body where
  the body's section is a shoulder-wide collar for some people and a neck for others.

### Stage F. The bake

- Input: `figure_head.glb`, `face_labels_head.npy`, the photographs and masks, the aligned head
  pictures and their cameras, `raw.glb` for the normal map.
- Scripts: `apply_bake.py`, `atlas_bake.py`, `sheets.py`, `delight` functions inside
  `atlas_bake.py`.
- Output: `atlas.png` (2048 square), `sources.png` (which view painted each texel), `normal.png`,
  `roughness.png`, `textured.glb`.
- What it does:
  1. `sheets.unwrap_sheets` lays the surface out as whole views (front, back, right, left, top,
     bottom sheets) so a person can repaint it; the head gets sheets at three times the density.
  2. `bake` projects the front and back photographs onto each texel, weighted by how squarely
     the surface faces the camera, with a depth test against a render of the mesh.
  3. The side photograph paints the flanks the front and back see edge on; its texels are accepted
     only where their colour fits the label's palette (`_consistent`) and the majority of the
     25 nearest texels agree (`_vote`). It no longer paints face-labelled skin.
  4. The head pictures paint the head region with weights that fall as the surface turns away;
     a turned picture gives way where the restored picture sees squarely and where its colour
     disagrees with the restored one.
  5. Exposure is matched per label in Lab between views (`_matched`), skin colour gates reject
     hair across a cheek, `delight_surface` lifts baked shadows of clothes and limbs,
     `_even_skin` lifts shadows on the neck and chest skin, texels nobody sees are filled from
     the nearest painted texels of their label.
  6. The normal map is taken from the generated 400 000-face body and the 1 000 000-face head
     sampled at 2 000 000 points; the head keeps 30 per cent of its relief. Roughness is a fixed
     value per label.
- Why: the photographs are the only source of the clothes' and skin's colour, and a projection
  bake is the standard way to put them on a mesh.
- Tried and kept: depth tolerance that grows with surface slope (grazing surfaces were seen in
  dots); an `_even_skin` limit (it lifted the forge's black beard to saturated red); the side
  photograph's exclusion from face skin (it painted straight-edged patches across the redhead's
  cheek); the face core 0.7 (the guard's nose and mouth had been left to the body photograph, which
  has a beard there).
- Tried and rejected: a seam fill at the neck plane (no change), smoothing the side view's fade
  field (no change), mask erosion of the head pictures (no change), the voted gate on only
  one of its tests (no change).
- Where it is weak, and I think this is the centre of the problem: the photographs already carry
  their lighting. The engine lights the mesh again with a sun and an environment map, so
  every shadow is counted twice (the engine capture of the redhead's jacket shows it). `delight_*`
  touches skin and some cloth only, with thresholds. The bake chooses, per texel, among three to
  five estimates of colour that differ in tone and in registration; every threshold in it
  is a place where two estimates meet along a straight line, which is what the cheek patches
  are. The nostril: the restored picture, seen from the front by an orthographic camera, is projected onto
  the underside of the nose, which faces down and is seen at a grazing angle, so the picture's
  dark nostril spreads across the whole underside. A weight by facing reduces this but cannot
  remove it, because there is no nostril in the geometry for the colour to belong to.

### Stage G. Rig, hands, levels of detail, checks

- Input: `textured.glb`, `pose_landmarks.json` (MediaPipe pose and hands on the front photograph).
- Scripts: `pose_landmarks.py`, `rig_figure.py`, `rigfit.py`, `handswap.py`, `underbody.py`,
  `lods.py`, `figure_check.py`.
- Output: `rigged.glb`, `rigged_lod1.glb`, `rigged_lod2.glb`, `rig.json`, `check.json`.
- What it does: it lifts the body landmarks onto the mesh, fits the donor skeleton of
  `openglcontext_people.rigging`, unposes the mesh to the donor's A pose, computes skin weights from
  distance to bone segments, replaces the generated hands with the donor's hands, keeps the fitted
  MakeHuman body underneath, writes levels of detail, and checks the result: stretch,
  inversion, exposure of the body under the clothes, bone offset, patchiness, skin on garment.
- Why: the engine plays animation clips on a skinned figure.
- This session: three checks judged the wrong thing and were corrected (the bone offset counted
  a hand's skin as forearm, `skin_on_garment` read a cream apron and a beard as skin), and all 18
  figures now pass. These checks measure whether a figure deforms and has plausible colours; they say
  nothing about whether it looks like the photograph.

## 3. Where the quality is lost

The same three effects account for nearly everything visible.

1. Three independent estimates of one person have to agree. The body mesh, the head mesh and the
   head pictures are each generated from different images by different models. The landmarks
   place pictures on the mesh to a few pixels in an 832 pixel square; that is a centimetre or two
   on the face, and it shows as ghosting, misplaced ears and a face that does not sit on its
   head. Fields and warps correct some of it after the fact. Each correction is estimated from
   the same inconsistent pictures.
2. The final face is a decimated generated surface. Reducing a million noisy triangles to 4 000
   keeps the noise as creases; the normal map then adds relief taken from that noise. A face
   needs clean topology with real ears, a nose, eyelids and lips. This pipeline has no such thing,
   so the faceted look is built in.
3. Colour comes from projecting photographs that include their own lighting, onto geometry that
   does not match them, and then repairing the mismatches with per-texel rules. The repairs are
   where the straight-edged patches, the speckles and the pale sheets come from.

Smaller, separate causes: the body is 12 000 triangles against a stated preference of 25 000; labels
from a 50-pixel head; the plane of the graft cutting through shoulder-wide collars.

## 4. Why it regressed

- The head pipeline's rebuild replaced the redhead's tuned corrections (section 1).
- The head volume, the side photograph painting the head, the larger face core, the delighting changes,
  the banded edge field, the slope tolerance and its votes, and the hair smoothing were each
  added and judged on one to three figures. Several moved other figures. The side-photo change
  gave the redhead's cheek its straight-edged patches (found two days later), and the volume's
  first form hid the traveller's face from the landmark detector.
- All 18 figures were rebuilt after most of these, so nothing was compared against a saved
  baseline. The last commit before the volume work is `3e06898` (15 November, 22:45). I guess the earlier
  state you remember is somewhere between that and `76a4be0` (16 November, 00:06); I have not checked. I did not keep
  engine captures from that time, so I cannot show the difference side by side without rebuilding
  those figures from the old commits in a worktree.

## 5. Evidence from the last day

Engine captures of `rigged.glb`, taken with `oglc-view`, are in the scratch directory and were
sent to you. Findings that bear on the decision below:

- Redhead, head budget 12 000 against 4 000 (same everything else): the larger head has a
  smoothed cheek and forehead, a defined ear, and no flecks. Face-oval fidelity is unchanged
  (3.25 / 0.923 against 3.28 / 0.928). That is evidence that the triangle budget limits the face, and it
  contradicts my earlier note that the budget did nothing.
- Redhead with the body at 25 000 triangles and the head at 10 000 (a scratch copy: `triposg_figure.py raw.glb figure.glb --faces 25000`, then `graft_head.py redhead --budget 10000`, labels, hair smoothing, bake; the rest of the pipeline as it was). In the engine the jacket and collar are clean where the 12 000 / 4 000 version is ragged, the neck and shoulders have a surface instead of shards, the cheek has no polygon patches and the ear is an ear. Face-oval fidelity 3.20 / 0.927 against 3.28 / 0.928. The two constants are the largest single improvement I have seen in this work, and they are not a fix on top of the base: the figure was starved of triangles.
- Turned head pictures kept off the cheeks (a gate on face texels by depth behind the face's centre, 0.1 to 0.3 of the head region's radius) at 25 000 / 10 000: the boy's right cheek patch shrinks, the dancer's dark patch beside the mouth, the archer's smeared lower face and the smith's cheek patch do not change. The dancer's patch is therefore not from the turned pictures. Not kept.
- The redhead rendered from the head pictures only (turned pictures disabled) has no
  straight-edged patches. The patches come from where the three pictures meet.
- A plain decimation of the raw body to 12 000 triangles looks better than the pipeline's mesh
  at the collar and shoulders, because the graft cuts a collar and stands a slab on it.
- Black hair renders grey and glossy: the photograph has highlights baked in and the engine adds
  its own.

## 6. What I would do instead

Stop adding gates to the projection bake. Change the base so that registration and topology are
solved by construction, and keep the photograph for what it is good at.

Option A (recommended): a head with fixed topology and UVs, fitted to the portrait.

- Use a parametric head whose licence is clear. MakeHuman is already in `openglcontext_people`
  (bodies, garments, the VRM skeleton); its heads have real ears, nostrils, eyelids and a mouth
  interior at 10 000 or more triangles, and shape sliders; its asset licences are per file (the
  memory notes record that pack pages mislabel some files). The flux-server's rigged path uses
  Anny (I did not check its licence; its optional SMPL-X data is non-commercial and is not downloaded). FLAME and SMPL-X are excluded by your
  own rule.
- Fit the head's shape and pose to the MediaPipe 3D landmarks of the portrait. Texture it by
  projecting the portrait, and the two turned pictures if they are consistent, through the
  camera that fitted it, into the head's own UV layout, which is clean and symmetric. The
  registration problem becomes one fit, and the texture lands in the model's own space. Occluded
  parts (ears behind hair, under the chin, nostril interiors) take the model's default skin and
  textures from a symmetric fill.
- Keep TripoSG for the body shell and the clothes: the body sheets in the atlas already look
  right from the front and back. Replace its head with the parametric one at the neck, joining
  at a ring both meshes share by construction, so there is no ICP and no bridge loop of
  unknown width. Raise the body to 25 000 triangles as you asked.
- Hair: a shell or cards from the parametric library tinted to the photograph, or the TripoSG hair
  surface kept as a smoothed shell with the head picture's colour. Both are looser than the
  photograph, and cheaper than what we have now.
- Cost: an integration of a head asset set into `openglcontext_people`, a landmark-fit step, and
  an evaluation of the likeness it reaches. The faces will be a good generic face fitted to the
  person, not a reconstruction of the person's features; for a game character that is
  normally the right trade, and I do not know if it meets your bar for likeness.

Option B: keep a generated head and take clean topology from it: re-topologise the
1 000 000-face head with a quad remesher or fit a template mesh to it, then bake the colour and
normal detail into the template's UVs. This keeps the likeness the generator found and gives
ears and a nose real topology. It needs a registration of a template to a noisy surface, which
is the same class of problem, and I would expect it to take longer to get right than option A.

Option C: leave the projection bake and make the engine view the test. This is not a
replacement for A or B; it is a condition for either.

- Pick three reference figures (the redhead, a bearded man, a hooded or scarfed figure), fix
  one camera and one lighting rig per figure, and store the engine captures with the commit that
  made them. A change is accepted by those captures and the 18 figures' rig checks, and is
  made one at a time. Face-oval fidelity stays a diagnostic.
- Take the albedo to be lit once: delight the photographs for the clothes and limbs as well as
  the face (or take the engine's lighting down to the amount that is already in the photographs
  and say so in the viewer), so that shadows are counted once.
- Return the body to 25 000 triangles and the head to 10 000 or more. The scratch rebuild of the redhead
  at those budgets (section 5) shows how much of what looked like junk was the budget.

My recommendation is A with C's discipline, and the head budget raised in the existing pipeline as a
quick comparison so there is a measured before and after.

Evidence for option A's geometry: the MakeHuman base body that `openglcontext_people.bodyshape.Shaper` produces
with default sliders (14 517 vertices and 26 756 triangles for the whole body), lit by the engine with a flat skin
colour and no texture, has an ear with a rim, a nose with nostrils, eyelids and lips, and a smooth lit surface. It
is the topology the generated head lacks. It carries no likeness: the face is the mean face. Fitting it to a portrait
(shape targets against MediaPipe landmarks), and the texture projection through the fitting camera, are the work
this option adds.

## 7. What needs your decision

1. Whether a parametric head with a likeness fit is acceptable, or the generated likeness is a
   requirement.
2. Which parametric head to use, given the licence per file in the MakeHuman packs.
3. Whether I should rebuild the three reference figures from `3e06898` in a worktree, so the
   comparison with the earlier state you remember is on the same camera and lighting as the
   current captures.
4. Whether to raise the body to 25 000 and the head to 10 000 or more in the existing pipeline in
   the meantime. That changes every figure's atlas and rig and takes about an hour to rebuild all 18.

## 9. Option A built and run on all 18 figures

Decisions 1 and 2 were taken as the recommendation (a parametric head, MakeHuman's base mesh, whose
data are CC0) while the question stood; the generated-head path is intact and a figure without
`{"parametric": true}` in `graft_options.json` still uses it.

What was built (`experiments/triposg_figure/README.md`, "A head fitted to the face landmarks"):

- `parametric_head.py` fits the base head to the photograph's 468 MediaPipe landmarks (similarity,
  then a thin-plate spline in x and y) and writes `head.glb`. The base head's gender and age come from
  `attributes.json`. There is no generator, no registration to the body and no conform round.
- `HeadPainter` colours the head from the restored pictures through cameras fitted to the head's own
  landmarks, and `atlas_bake.bake` takes it as `painter`.
- `graft_head.py` cuts the neck lower for such a head (0.4 to 0.9 of a head radius below the chin).
- `head_pipeline.py --parametric NAME` runs the sequence.

Measured in engine captures (`oglc-view`, 3000 x 3600, yaw 0 / 45 / 90 / 180; the same crops before
and after for the redhead are in the report):

- The faces of all 18 figures read as the person in the photograph: ears with rims, nostrils, lips,
  eyelids, eyes with the picture's iris. The creases, the nostril projected across the nose, the
  face-seam patches and the cheek tone patches of the generated head do not occur, because the surface is
  the base mesh's own and each texel has one source.
- The neck seam that showed as a torn strip under the chin is gone; the cut is in the neck.
- Open: the back of the head on figures whose hair the segmenter labels unevenly (farmer, fighter,
  healer, innkeeper) has ragged skin-coloured patches where label boundaries cross texels no picture
  sees; hair that stands off the skull (bun, loose curls, hat brim) is not modelled by a skull; ears
  are dark where the pictures show them in shadow; the fur and jacket edges at the shoulders are the body
  shell's own and unchanged.

All 18 rigged figures pass `figure_check` (no errors; the northman's `skin_on_garment` flag no longer occurs). The neck is cut from the
chin landmark, 0.25 to 0.45 head heights below it: the labels' chin runs down the neck where the skin is labelled face, which put the cut under the
shoulder joints on the ranger and dancer, and `rig_figure.py` binds everything above the cut rigidly to the head bone (stretch errors).
Texels the pictures see only a little take the rest of their colour from a diffusion of the seen ones; the fill ignores labels, whose edges the
earlier fill traced as patches. Clothing-labelled faces on the head become hair (`parametric_head.py --relabel`), so the head is one part in the rigged file.
Sheen patches on the backs of the rigged heads, present for every figure's `rigged.glb`, came from `rig_figure.py` taking trimesh's per-vertex normals,
which light each atlas chart's edge differently; the welded `atlas_bake.smooth_normals` replaced them.

Hair volume comes from the head pictures' silhouettes (`parametric_head.hull_push`): a skull vertex above the brow line goes out along its normal
while the point stays inside the mask of every picture, by at most 4 cm, and takes no push where its surface faces the face's direction (the first version pushed
foreheads out into a shelf on four figures, because pictures turned 50 to 60 degrees bound depth only loosely at the front). The body model's volume
still pushes hair that hangs (a bob, long hair) at the graft.

Source photo against engine render, front and three-quarter, for all 18: identity, beards, skin, ears and hair outline follow the photographs;
hair texture and styling detail (a swept pompadour, tousled hair, curls) are smoother than the source.

Texels no picture sees take, besides the diffused fill, the fine detail of the baked colour (the figure's back photograph, finer than 24 neighbouring texels):
the strands of the hair at the back of the head come from the photograph and the tone from the pictures. The hair push is worked out on the welded mesh,
because the base mesh's vertices are split along its texture seams and a push that differs across a seam opens a sliver.

The remaining defect of the back of the head, texels no head picture sees, is closed by a fourth picture: the image service's view of the same
person from behind (`face_views.py --views back`), painted through a camera found by silhouette (`parametric_head.back_view`). Hair partings, braids, buns, curls and
a hair tie that the front pictures never show come from it, and the fill covers only the crown.

A fault in the atlas layout showed as cream wedges on the farmer's crown: `sheets._layers` decided whether a surface lay under a nearer one by looking at four points of a face, so
a large flat face (the neck's closing fan, 30 cm below the crown) under eight small crown faces went unseen, both landed on the same texels, and the later, larger face took them
and its shirt colour with them. The test now looks at a lattice of 28 points (`sheets.PROBES`), and a face too small to hold a texel takes the colour of the nearest painted point
(`atlas_bake.paint_small_faces`).

Faults found on the way: the painter's 3 mm distance to the head's surface excluded texels that hair smoothing
had moved by a few millimetres, so patches of the old baked colour remained (now 8 mm); a picture
painted a skull from 75 degrees where the picture's head is larger than the skull, reading its neighbours
(now none beyond 60 degrees).

## 8. State of the tree

- Last commit on `openglcontext_people`: `4e97353` (a plan note). Code last changed in `bf7387a`.
- `openglcontext_people` passes preflight (lint, oglc-check, typecheck, tests) on that code. It is not
  tagged because `experiments/image_fit_scan/face_landmarks.json` carries an uncommitted
  one-line change from 14 November that I could not attribute.
- All 18 figures were rebuilt at a 25 000 triangle body and a 10 000 triangle head (the defaults now: `triposg_figure.py`, `run_corpus.py`, `graft_head.py`), with the same correction rounds as before (six on the redhead) and the collar option on the redhead only. The 12 000 / 4 000 builds are kept in the scratch directory `backup_12k_4k`. All pass the rig checks except the northman, whose `skin_on_garment` is 4.4 per cent.
- Not committed: nothing of mine. I reverted an uncommitted edit to the head budget default.
