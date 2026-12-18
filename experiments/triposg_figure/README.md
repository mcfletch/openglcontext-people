# Figure meshes from TripoSG geometry

`flux-server` answers `POST /v1/3d/geometry` with one welded surface of a person photograph: several hundred
thousand faces, no UVs, no skeleton, and two parts that are not figure. This folder turns it into a mesh at a
game's triangle budget.

    python triposg_figure.py IN.glb OUT.glb [--faces 25000]        (about 10 s for 900 000 faces)

- `cleanup.remove_ground` - the thin sheet TripoSG puts under the feet. Found within the lowest 2 % of the height as
  the layer where the outline seen from above is at least twice that of the next 3 % of the height and reaches past
  it on at least three sides; boots, whose soles are taller than 2 % and wider only forward and back, are left alone.
  The sheet is cut with a plane and the soles capped (`opengl_extrusions.tessellate`).
- `cleanup.visible_faces` - drops what no camera outside the figure sees: the second wall of a skirt, the legs under
  it. The surface is voxelised; a face stays when the voxel just outside it has a clear line to infinity along one of
  48 directions between 10 degrees below the horizon and straight up. `cleanup.protected` exempts the head, the feet
  and the ends of limbs, whose gaps are narrower than a voxel.
  Hidden pieces are put back when they are under 0.04 m^2 or nowhere deeper than 8 cm from the visible surface along
  the piece (a strip under about 16 cm wide): a strip of cloth behind a braid, or the walls of a deep pleat, is hidden
  from every sampled direction and is still surface. What stays removed is the wide hidden regions, the inside of a
  garment. Depth is measured along the surface because a ragged border is long, and a ratio of area to border length
  put the whole hollow of a skirt back. Hidden faces within 4 cm of the visible surface are kept whatever
  hidden mass they belong to: the mouth of a crevice under a belt or a jacket hem joins the hollow behind it, and
  removing the whole piece opened gaps in the outer surface.
- `cleanup.split_pinches`, `cleanup.zip_gaps` - culling opens slits where a pleat's walls were removed. A vertex where two strands
  touch is split into one copy per fan so every open edge is on a loop that closes. Each loop is then closed as a
  zipper closes: of three consecutive boundary vertices, the one pair with the shortest closing edge under 5 cm is
  cut off as a triangle, and so on, so slits, notches and the gaps between hem strands close and a wide opening does not.
- `cleanup.trim_hem` - the lower edge of a garment (an open boundary over 1 m long with the cloth above it) is made
  level: its height against the angle round the garment is median-filtered and averaged over 8 cm of arc, the cloth
  hanging below that curve at the hem's radius is cut, and the edge is moved onto the curve.
- `cleanup.limb_ends` - arms and legs found as the parts of the surface where bands of equal geodesic distance from
  the middle are small rings rather than large ones; the last 20 cm of each is its end (hand, foot).
- `cleanup.importance` - a weight per vertex for `opengl_decimate`'s `vertex_weight`: 5 at the ends of limbs, 3 for
  the head, 0.2 for a skirt (one piece wider than a quarter of the height at that level) or 0.6 for legs.
- `test_cleanup.py` - the above on shapes with known answers (a column on a sheet, a shell inside a shell, a plus-shaped
  sheet).

Heights are shares of the figure's height, so the figure has to stand with y up. Hands are found by shape, not by
pose, but a skirt is recognised only from its cross-section at a quarter of the height.

## Running the corpus

    python run_corpus.py [NAME ...] [--reuse]      needs the flux-server at http://172.17.0.1:8000 (--url)

`--reuse` keeps an existing `raw.glb` and redoes only the cleanup and the snapshots.

One geometry request at a time (about 33 s each), then the cleanup (about 10 s) and four `oglc-view` snapshots. Each
character gets `corpus/NAME/work/triposg/` with `front.png`, `raw.glb`, `figure.glb`, `result.json` (stage seconds, face
counts, open boundary loops and their length) and `sheet.png`; `corpus/triposg_sheet.png` stacks them. Open edges are
counted with vertices at one position taken as one, since the decimator splits vertices at hard edges.

## Labels for texturing

    python segformer_labels.py [NAME ...]    needs torch, transformers and rembg (a scratch environment; the workspace one has none)
    python apply_labels.py NAME ...          workspace environment; needs the EGL software renderer

`segformer_labels.py` writes `labels_front.png`, the class of each pixel of the front photograph; `apply_labels.py` fits the front camera and
writes `face_labels.npy` and `labels.glb`. `labels.py` holds the camera fit and the transfer; `segment_spike.py` is the MediaPipe comparison.

    python back_view.py                      scratch environment with rembg; writes back.png and the person masks
    python graft_head.py NAME ...            workspace environment, image service; writes head.glb, head_render.png, figure_head.glb
    python conform_head.py NAME ...          workspace environment; writes conform_<n>.npz (see The head moved toward its picture)
    python apply_bake.py NAME ...            workspace environment; writes atlas.png, sources.png and textured.glb (2048 atlas, about 4 s per figure)

`sources.png` has one grey level per texel for the view that painted it (60 front or back, 120 side, 180 filled from its neighbours, 240 a head picture); seen through
`texture_fidelity.through_camera` it shows what the bake could not paint. `atlas_bake.py` holds `rasterise` and `bake`; `sheets.py` holds `unwrap_sheets`, the atlas layout.

### The atlas is a set of sheets

A person has to be able to repaint the atlas, so it is laid out as whole views and not as the charts an unwrapper cuts from a rough mesh. Each face
takes the view nearest its normal (front, back, right, left, top or bottom, the normal averaged with its neighbours' over 15 rounds, runs of fewer than 40
faces absorbed into their surroundings), and each view is laid flat by orthographic projection: the front sheet is the figure seen from the front, the back
sheet the figure from behind, the side sheets the flanks of the arms, legs and head. A face that another face covers from the view direction at 2 cm or more
(a coat's lining) goes to a further sheet of that view, so no two faces of a sheet share texels. The head's faces (`apply_bake.head_faces`) form sheets of
their own at twice the length scale. Sheets are packed whole, largest first, with 4 texels between them (`GUTTER` texels at a sheet's edge repeat its
border colour, the rest of the atlas is flat grey). The figure's body is 25 000 triangles and its head 10 000 (`triposg_figure.py --faces`, `graft_head.py --budget`).
Faces folded over in a projection share texels with the surface they fold onto; the rough fur and hair of a generated mesh does this.

The head's sheets are laid out at `FACE_DENSITY` 3 (about 0.4 mm to a texel against 1.2 mm for the body) and the picture is resampled cubically in the landmark warp, the edge
refinement and the atlas sampling, since bilinear softens every pass; together they doubled the face's fine detail (the variance of its Laplacian through the picture's camera,
1.3 to 2.7, against 8.3 for the aligned picture). A turned picture is generated and a pixel or two off the restored one, so where the restored picture sees a surface within about
53 degrees of square (`SQUARE`) the turned pictures weigh less in proportion, and they fill the cheeks and sides.

The edge fields that `face_cameras.refine_alignment` measures are also written to `edge_fields.npz`, and `conform_head.py --edges NAME` turns them into geometry: one
`conform_<n>.npz` for each view (`Conform.from_field`), moving the mesh in that camera's picture plane by what the picture's edges ask, from the jaw upward (`JAW`) and for the
side of the head the camera sees. That is what gives the ears their size: the generated head's ears are small and the picture's protrude. The sequence for a figure is
`face_cameras.py`, `conform_head.py --edges`, `graft_head.py`, `face_landmarks.py`, `face_cameras.py`, `apply_labels.py`, `apply_bake.py`; a second round of edge fields
began to pull the neck into streaks, and one is enough.

The side photograph shows the arm hanging at the figure's side, which the A-pose mesh does not, and it paints that arm and hand onto the torso. A garment-labelled texel is refused a colour of
the figure's skin hue, as light as the skin or within `SKIN_LIGHTNESS` of it and not grey (`_cloth_not_skin`), judged on the picture's own colour before the exposure match darkens it. The
skin colour is the median of the arm and leg texels the front and back photographs paint.

`segformer_labels.py --view side` labels the side photograph too (`labels_side.png`), and `apply_bake.side_skin` passes what it calls skin (face, arms, legs, grown 4 pixels) to the bake: a
garment texel takes nothing from those pixels, which is what removes the arm hanging at the figure's side from a torso that the mesh holds it away from. That works where colour cannot,
since a cream apron is the colour of skin. `figure_check`'s `skin_on_garment` ignores a garment face that touches a skin face, as a label boundary a face out is not a ghost, and one whose surroundings within three reaches are a third or more skin-coloured, which is a garment of that colour (an apron); `rig_figure.py` first calls the garment-labelled faces within `atlas_bake.FACE_CORE` of the head's centre the face (`labels.face_core`). `bone_offset` judges a limb bone by its bare skin up to the bone's tail: the skin beyond a wrist or an ankle is the hand or foot a swap replaces.

The generated full-body side photograph paints the head of a figure whose head has pictures of its own only where those see little (the side view's weight falls with the head pictures' weight), which is the profile, the back of the head and a headscarf's drape, but never the texels labelled face: its tone is not the head pictures', and where its paint meets theirs the border runs along the mesh's triangles as straight-edged patches of skin tone across the cheek. Through the side camera the head's colour difference from that photograph fell from 28.7 to 24.3 (Lab) on the baker and from 23.8 to 20.8 on the redhead, and its edge correlation rose from 0.05 to 0.16 and from 0.11 to 0.12.

A turned head picture is glossier or flatter than the restored one, and one exposure offset leaves a pale slab with a hard edge where they meet. `atlas_bake._tone_match` brings
its tone to the restored picture's wherever both see the surface, from the nearest such texels in space and in colour (`TONE_SPACE`, `TONE_COLOUR`), so skin follows skin; only skin is
matched (`_like_skin`, by colour against the face's own, since the segmenter labels cheeks hair), because the pictures disagree about the colour of the hair and the body photograph's is the truth.

`head_pipeline.py NAME ...` runs that whole sequence for a figure (set `MEDIAPIPE_PYTHON` to the scratch environment's interpreter): the landmark correction and a bake, then the edge
pass and a second bake, and it keeps the edge pass only if `texture_fidelity`'s edge correlation does not fall by more than 0.02. The edges of a beard or a mass of curls dominate
the edge maps, and a figure like that can come out worse for the pass (the guard's nose tore and his beard sat low when the pass ran unchecked). About six minutes a figure.

The head's normal map keeps `HEAD_RELIEF` (0.3) of its relief: the generated head has creases (a furrowed brow, a frown) that the photograph does not, and at full strength
they shade into a different expression. The edge refinement leaves the face oval alone (`edge_register.outside`): the landmarks have placed the picture there, and the edges of
a shaded render and of a photograph disagree about the eyes and lips; it moves the ears and the hair, where the landmarks say nothing.

Seen through the camera of the restored picture, the atlas reproduces the picture. `texture_fidelity.py NAME ...` samples `atlas.png` at the uv of each pixel's face
(`through_camera`), compares the result with `face_restore_aligned.png` inside the landmarks' face oval and writes `fidelity.json`: `colour`, the mean CIE Lab distance, and
`edges`, the correlation of the two edge maps. On the redhead they are 7.6 and 0.91.
`oglc-view` turns the model by default; its `--yaw 0 --no-rotate` give a front view.

The normal map is written in the frame a renderer reads it in: tangents summed per vertex from the triangles' uv derivatives and interpolated across each triangle
(`atlas_bake.normal_atlas`), the way `OpenGLContext.loaders.gltf.meshes.estimate_tangents` forms them.

## Faces and flanks

The side photograph (`side.png`, generated, facing right) paints the flank of the figure the front and back cameras see edge on, and its mirror
paints the other flank (`side2`); each is matched to the front and back in Lab per label where they overlap, must lie within three standard
deviations of the colours those gave the label, and fades out where the front or back see the surface squarely. A photograph's depth test forgives one and a half pixels of depth change at the slope of the surface (`SLOPE_PIXELS`), so a surface turned nearly edge on is seen whole and not in dots, and the palette test and the skin exclusion are each decided by the majority of the 25 nearest texels (`_vote`) so that a texel near a limit does not leave a confetti. What nothing sees takes the
blend of the nearest painted texels of its label in 3D.

The head has its own pictures. `face_views.py` crops the head and asks the image service for a sharper picture and two 45 degree turns, and
`face_landmarks.py` (scratch environment) finds MediaPipe face landmarks and head masks in them. `face_cameras.py` fits an orthographic camera to each
picture and `apply_bake.py` bakes them over the head labels at six times the weight of the photographs.

### A head modelled from the head's picture

The body model sees a head a few dozen pixels across and makes a lump. The same model given the restored head picture alone
(`graft_head.py`, `/v1/3d/geometry`) makes a head with eyes, nose, lips and ears. `head_graft.py` registers that head to the body's head with a trimmed
similarity ICP (mean distance about 0.2 per cent of the figure's height), cuts both meshes at a plane below the chin, reduces the head to 4 000
triangles and bridges the two boundary loops with a strip of triangles. The plane is the one of twenty heights between the chin and a head's radius
below it (above the head mesh's lowest point) that crosses the body in the fewest loops, so hair that hangs to the shoulders is cut below its ends; loops are
joined to the loop of the other mesh with the nearest centre, and one with no partner is closed by a fan. A figure whose collar reaches the chin asks for it in `work/graft_options.json` (`{"collar": true}`; the redhead's): the plane then cuts the body shoulder wide and the generated head stands on it as a slab, carrying a collar of its own that the generator guessed from the picture. `head_graft.collar_faces` finds the body's garment faces (upper-clothes, skirt, dress, scarf) beyond the neck's radius (`graft_head.NECK_RADIUS` of the head region's radius from its axis), below the chin and reaching `COLLAR_REACH` below the cut, and `graft` keeps them whole; `head_graft.collar_zone` finds the generated head's faces in the same place and they are dropped. No label separates a collar from the neck of a shirt, and on figures without a high collar this removes the neck's own loop, so it is off unless asked for. The head's open part is reduced in two stages (`graft_head.reduce_open_head`): to ten times the budget with its boundary weighted, then to the budget with the boundary held, because a cut of thousands of vertices can fold off its plane when one pass must thin it and the surface together, and a loop that is not flat in the plane is not bridged. `graft.json` records the plane and the loops. The generated head's hair is modelled as sheets and shards that crumple the reduced mesh into a plastic-bag surface with creases and spikes at the crown; `smooth_head.py` (run after `apply_labels.py`, which labels the head's faces, and before `apply_bake.py`) smooths the vertices of the faces labelled hair above the neck plane with `head_graft.smooth_region`, Taubin's filter (eight steps of 0.5 toward the neighbours' mean and -0.53 away), and writes `figure_head.glb` again; it is not idempotent, so `head_pipeline.py` runs it once after each graft. The head region (`labels.head_region`, `labels.head_vertices`) is the face-labelled surface, cut back to the top 12 per cent of the figure's height where that surface is wider than 30 per cent of it: the segmenter labels the bare skin of a torso as the face, and the head of a shirtless figure would otherwise be centred on its belly. The generator models what lies behind a face as a bare skull, so a headscarf's drape, a bun or deep hair is missing from the head: `graft_head.py` writes `volume.npz` (`conform.Volume`), the 90th percentile of the distance of the body's head surface from the head's centre in each direction (a wisp of hair beyond the rest does not set it, and the side photograph's rear outline counts in full), with the back of the head's outline read from the side photograph's mask (`conform.rear_outline`) and the body's surface points outside that mask left out (`conform.within_side_mask`), since the body model's braid or bun can reach past the silhouette as readily as a headscarf's drape falls short of it. Every place that applies the conform fields (`conform.apply_all`) then pushes the head outward to that surface, never inward and by at most half a head radius, with no push for a point ahead of the face's centre or less than a fiftieth of the figure's height behind it (the face and its cheeks), rising to the whole at a seventeenth of the height behind, and none at the neck cut. The result is `figure_head.glb`; `apply_labels.py` labels it into
`face_labels_head.npy`, and `apply_bake.py`, `evaluate_bake.py` and `face_cameras.py` take `figure_head.glb` and its labels where they exist.

Because the head was modelled from the restored picture, the picture is registered to it:

- `graft_head.py` renders the head mesh in grey from the picture's side (`head_render.png`, `head_render.npz`).
- `face_landmarks.py` finds landmarks on that render as it does on the pictures.
- A landmark on the render lies on the mesh surface; its depth is the render's depth image. The restored picture's camera is the one that lays the
  mesh's silhouette over the picture's mask. A turned picture's camera is the restored one turned about the vertical axis by the yaw that fits the
  landmarks, searched within 25 to 70 degrees.
- A thin-plate spline carries each landmark of the mesh to where the picture has it, and carries the points of the mesh's silhouette to the nearest
  points of the picture's mask outline above the chin (ears and hairline). The warped picture is `face_<view>_aligned.png`, and the bake reads it.
- The landmarks and the outline leave out whatever has neither, the ears above all (MediaPipe has no ear points). `face_cameras.refine_alignment` renders the head at 200 000
  triangles through the view's camera, so the ear's helix and the folds of the lips are edges, and `edge_register.register` matches patches of that render's edge map to the
  warped picture's by normalised cross-correlation (patches of 96 pixels searched within 48, then 48 within 14), carries the matches over the picture as a smooth, fold-free
  displacement, and applies it to the picture and its mask within a ring round the face's oval (`EDGE_BAND`, 12 per cent of the picture's side: the ears, the hairline and the jaw), since the strands of hair across the rest of the picture are all edges and match one another anywhere, and a field there ripples the hair. The refinement is kept where it raises `edge_register.agreement`, the correlation of the two edge maps over the head
  above the chin, by more than 0.01; both values are in `face_cameras.json` as `edge_agreement`. On the redhead the turned views went from 0.26 to 0.40.

### A head fitted to the face landmarks

`parametric_head.py NAME` builds the head from MakeHuman's base mesh (`openglcontext_people.bodyshape`) instead of asking the generator for one. The base head, shaped for the figure's
`gender` and `age` in `work/attributes.json` (the triangles are those of the default female above 1.25 m, whatever the shape, with the two eyeballs), has ears with rims, nostrils,
eyelids and lips on a smooth surface. `parametric_head_landmarks.json` places MediaPipe's 468 landmarks on it as a triangle number and barycentric weights each
(`--landmark-table` rebuilds it from a render through `landmarks_of.py` in the MediaPipe environment). `photo_landmarks` lifts the photograph's landmarks into the body's
frame through the front camera, `similarity` puts the base head over them with weights that discount the points the rest disagree with, and a thin-plate spline carries the
head the rest of the way in x and y (the base head's depth stays: MediaPipe's depth is noisy) with 400 vertices far from every landmark held in place. The result is `head.glb`
in the body's frame, with `{"parametric": true}` added to `graft_options.json`; the conform fields of a generated head are removed. `graft_head.py` then joins it without a registration
and cuts the neck lower (`PARAMETRIC_REACH`, 0.25 to 0.45 of a head's height below the chin landmark (the labels' chin runs down the neck where the skin is labelled face), where the neck is a cylinder; the generated head's cut at the chin crossed the jaw
and showed as a torn strip). The cut stays above the shoulders because `rig_figure.py` binds everything above it rigidly to the head bone.

`parametric_head.HeadPainter` colours the head's texels for `atlas_bake.bake` (its `painter` argument): each restored picture (`restore`, `left`, `right`) is warped to the head's landmarks and its mask
eroded by 8 pixels, and seen through the camera `face_cameras.camera_from_pixels` fits to the landmarks. A picture's weight at a texel is the squared rise of the cosine of the angle to
the surface from 0.3 to 0.8 (depth test within 6 mm), and the weights of the three pictures add. A texel with a weight of 0.5 or more is painted from the pictures alone; below that its colour is
the share of the pictures and the rest a fill: a diffusion from the nearest painted texels (12 nearest seeds, then 40 rounds of neighbour means) with the crown and the ears and neck below the brow line filled apart, which has no edge where two seeds are equally near, and does not follow the segmenter's hair and skin
regions, whose edges are ragged. The fill is smooth, so a patch of hair no picture sees is covered with the texture of the hair seen beside it (`donor_detail`: each texel takes the detail, its colour less the mean of its 24 nearest painted texels', of the painted texel 2 cm beyond the centroid of its nearest ones, so neighbouring texels copy neighbouring texture) and with the detail of the figure's back photograph (`fine_detail`). The base skull is smaller than the head in the picture, so a picture that sees a texel obliquely reads what lies beside it; that is why the weight falls to nothing
at 72 degrees. The weight of the painted colour against the baked one is 1 on the head, and falls to nothing in the 4 cm above the neck plane, so the neck blends into the body's colours. A texel of the figure further than 8 mm from the head's surface
is not the head's. Eyes are the eyeballs of the base mesh, coloured from the picture like the rest.

The back of the head is painted from a picture too. `face_views.py NAME --views back` asks the image service for the person from directly behind, from the restored picture
(`face_back.png`; the service keeps the hair, its parting, braids, buns and curls), and `face_landmarks.py` cuts its mask. A back picture has no face landmarks to fit a camera to, so
`parametric_head.back_view` turns the restored picture's camera half a circle about the vertical axis and finds the scale and shift that lay the head's silhouette over the mask
(`labels.fit_front_camera`); `HeadPainter` paints from it like the other three pictures. What the four pictures still do not see (the crown) is filled as above.

`head_pipeline.py --parametric NAME` runs the sequence: `parametric_head`, `graft_head`, `face_landmarks`, `face_cameras`, `apply_labels`, `smooth_head`, `apply_bake`. `parametric_head.hull_push` takes the hair's volume from the pictures' silhouettes: a skull vertex above the brow line goes out along its normal, on the welded mesh, while the point stays inside every picture's mask, by at most 4 cm, and takes no push where its surface faces the face's direction. `rig_figure.py` binds everything above the neck cut rigidly to the head bone, so the cut (`graft_head.PARAMETRIC_REACH`, taken from the chin landmark) stays above the shoulder joints. Hair that stands off the skull by more than the push (a bun, a hat's brim) is not modelled.

### The head moved toward its picture

The generator models a face from one picture and gets its proportions a few per cent wrong; on the redhead the mouth corners were 9 per cent and the jaw angles 10 per cent
farther apart than the picture's, and the lips 20 per cent thinner. `face_cameras.py` records the landmark pairs of the restored view (`restore_pairs.npz`: the pixel the
camera puts each mesh landmark at, and where the picture has it). `conform_head.py NAME` turns them into `conform_<n>.npz`, a smooth displacement across the picture plane
(`conform.Conform`: a thin-plate spline, at most 40 of 1024 picture pixels, depth kept). The move is nothing at the neck cut and grows over half a head radius above it,
and it is nothing behind the middle of the head, so the neck still meets the body and the back of the head stays. `graft_head.py` applies every `conform_<n>.npz` when it
places the head, `face_cameras.py` applies them to the head's outline, and `apply_bake.detail_cloud` to the normal map's detail points. After a field is made the head is grafted
again, the landmarks are found on the new render (`face_landmarks.py`) and the cameras are fitted again. One field is made per figure: landmarks found on a grey render
move by a few pixels from run to run, and a second field made from them overshoots (mouth corners from 1.01 to 1.06 of the picture's).

`delight.py` takes the shadows off the skin of each head picture before the warp: the skin is the landmarks' face outline less the eyes, brows and lips and less the pixels inside it whose chroma lies more than 14 from the skin's median or whose lightness is more than 40 below it (a fringe of hair, a lock across the forehead, and the freckles, which stay as the picture has them), its tone
is the skin's lightness with dark features narrower than 9 per cent of the picture filled in by a grey closing, and a skin pixel below that tone is
lifted by 60 per cent of the shortfall, at most 14 of CIE lightness, feathered at the outline. Under-eye shadow, dimples and the chin's shadow go;
the broad turn of a cheek into shade stays.

In the bake, a head picture replaces the front and back photographs over the head region (everything above the neck plane whatever its label, faded out over
0.04 below it), the turned pictures are matched in exposure to the restored one and weighted down where their colour is far from it (a strand of hair across a
cheek), the side photographs give way to the head pictures, texels of the head that no view sees are filled from the painted texels of the head in two groups, those labelled face and the rest (a face texel takes the skin round it and not the hair beside it), and not from their own label, and the palette and photograph gates that guard a misaligned picture are off. The face's
sheets are laid out as if the face were twice as long in each direction, which gives it four times the texels per unit area, and the exported
mesh carries smooth normals (without them a viewer shades each triangle flat).

A turned picture is trusted when its landmark residual is under 18 px of 832 and its yaw is on the side it was asked for. Where one side is missing, the other
stands in: its picture is seen through its own camera by the head reflected in the head's midline (`mirrors` in `atlas_bake.bake`, `apply_bake.mirrored_views`).

Limits: a shaved or thin-haired head can carry creases and flaps in the generated mesh that show as dark marks (innkeeper, scholar); the ear is placed from the silhouette and the yaw alone, and the turned pictures are generated, so the ear and the area behind it can sit a
few millimetres off. The photograph's lighting, including the shadow under the chin, is baked in.

## Body shading and the region table

`atlas_bake.delight_surface` lifts the baked shadows of clothes and limbs after the fill: a texel's tone is the 75th percentile of the lightness of

`atlas_bake._even_skin` lifts the shadows on the skin of the neck and chest (from `NECK_BAND` head radii below the neck cut to a fifth of a radius above it) toward that skin's median lightness, for texels of a skin label that are skin-coloured and less than `SHADOW_DEPTH` (30 of CIE lightness) below it: a beard or dark hair labelled face is darker than any shadow and is left as it is, since lifting it by a gain turns dark brown into saturated red.
the texels of its label within 8 cm of it in 3D, and a texel below that by more than 2 is lifted by half the shortfall, at most 10 of CIE lightness, and
less where its hue differs from the surroundings' (a stripe or a seam is not a shadow). A dark mark under 4 cm wide goes; a pleat's broad shade stays.
`apply_bake.py` also writes `labels.json` beside the atlas: per region the class, face count, area (model units squared), share of the figure's
area and roughness (`labels.region_table`).

## Normal map

`atlas_bake.normal_atlas` writes `normal.png`, a glTF tangent-space normal map. The detail is the generated high-resolution meshes, which the 12 000
face body and 4 000 face head do not keep: `apply_bake.detail_cloud` samples 2 million points and face normals from `raw.glb` (below the neck plane) and from
`head.glb` carried through its registration (above it). Each texel takes the normal of the detail point nearest its surface point, written in the texel's
frame (x along u, y along v, z along the smooth normal). A detail normal pointing into the mesh is replaced by the smooth one, and one leaning more than 55
degrees is brought to that angle, so a nearest point on another layer of a thin part adds no spike. `textured.glb` carries it as the material's
`normalTexture`. A figure takes about 22 s to bake with it.

## Skeleton and A pose

    python pose_landmarks.py [NAME ...]      scratch environment (mediapipe, rembg); writes pose_landmarks.json
    python rig_figure.py NAME ...            workspace environment; writes rigged.glb and rig.json

`pose_landmarks.py` finds MediaPipe's 33 body landmarks and the 21 landmarks of each hand on the front photograph. `rig_figure.py` lifts the body
landmarks onto the mesh through the fitted front camera (the middle of the chord of the mesh through the pixel's line of sight, `rigfit.chord_point`) and fits the
donor skeleton of `openglcontext_people.rigging` to them: the limbs take the joints; the trunk, clavicles, neck and head take the donor's coordinates in the body frame (origin
at the hips, axes up to the shoulders, across the shoulders, and forward); the knees, ankles and toes take the hips' depth plus the donor's offset, since a
line through a skirt meets the legs it hides at the middle of the cloth. The A-pose skeleton keeps the figure's bone lengths along the donor's bone directions, so
the retargeted clips play on it. Each vertex takes the four nearest bone segments as skin weights, the weights are diffused over the surface (six iterations of moving half way to the neighbours' mean, on the mesh welded by position, `rigfit.smooth_weights`) so a joint blends over a few centimetres, the vertices of a shoe move with the foot and not the toes (`rigfit.merge_bone`: a boot does not bend there), the head is rigid above the neck cut, and the vertices are unposed by
solving the inverse of the linear blend of the bone turns, so skinning the unposed mesh gives the photographed figure back (to 1e-15). `rigged.glb` loads as
a `CharacterModel` with the 43 clips of the Universal Animation Library: `oglc-view rigged.glb --animation Walk_Loop --anim-time 0.3`.

### Automatic checks

No figure is judged by eye. `rig_figure.py` runs `figure_check.check_figure` on every figure and writes `check.json`; `check_corpus.py` triages a batch.
The figure is skinned on the CPU in 13 synthetic poses (arms up, forward and behind, bent over, leaning back, a twist, either leg lifted, a leg out, a squat,
kneeling, head down and up) and 8 frames of the animation library (walk, sprint, crouch, sitting, sword, spell, dance, roll), and measured against its rest pose:

- stretch: the share of edges that grow past two and a half times their length, the mark of a vertex left behind by its bone;
- collapse and inversion: triangles whose area falls under a tenth of its rest area, or whose normal turns against its rest normal;
- spikes: vertices whose distance from the mean of their neighbours changes by more than 5 per cent of the height (rotation-free, so a rigid turn is not a spike);
- exposure: the body under the clothes found outside them, at rest and its growth in each pose.

The rest pose is checked for lean over the feet, sole tilt, bones off the middle of the vertices they move (judged on bare skin for limbs, since a skirt hangs where it likes),
left and right limb lengths, and the head's angle above the neck against the donor's. Each finding is a flag with a severity; limits come from the distribution
over the corpus, so most figures pass and the checks that matter are the errors. `figure_check.outliers` ranks the figures that stand out from the batch in
each measure (median absolute deviations above the median), which is how a hundred figures are sorted without a limit chosen for each, and `check_corpus.py` prints it.
The checks are tested on tube figures built round the donor skeleton, with a vertex left to the wrong bone, a body outside its clothes, a leaning figure and a
misplaced bone each caught.

### Parts

`rigged.glb` has the figure as separate nodes on one skeleton and material: the main node (skin, hair, shoes), `<name>_garments` (the faces labelled upper clothes, skirt, pants,
dress, belt, bag and scarf) and `<name>_underbody` (the body kept under the clothes, `extras = {"role": "underbody"}`). An application can hide the underbody, or take the
garments out to simulate them against the underbody as a collider and bake the result back as an animation; the lower levels of detail are one merged mesh.

### Levels of detail

`rig_figure.py` also writes `rigged_lod1.glb` (3 000 triangles) and `rigged_lod2.glb` (1 500), each with the same skeleton and atlas and no clips, which the base
file carries. `lods.reduce_rigged` reduces the unposed mesh with `opengl_decimate`, the head and limb ends weighted up (`cleanup.importance`), and takes each
reduced vertex's bones and weights from the nearest vertex of the full mesh. Texture seams are not locked: holding every seam exactly stops a 12 000 triangle
figure at about 4 000. At 1 500 triangles the face can show smear from a neighbouring sheet.

### Crowds

The engine poses a crowd of one build in one pass (`OpenGLContext.character.crowd.Crowd`, with each model's `mixer.pose_write = 'exposed'`).
250 copies of `rigged.glb` (77 bones, 43 clips) pose in 3.8 ms a frame on the CPU, against 3.4 ms for the engine's own benchmark figure (57 bones, 23 clips), and
a figure in a crowd poses as it does alone.

### Hands

`handswap.py` replaces the generated hand, whose fingers are fused, with the donor's. The skin faces of the hand (label arm or leg, all three vertices
nearest the hand bone's segment) are removed, the donor body's hand and fingers with their finger-bone weights (about 900 triangles a hand, reduced with
`opengl_decimate`) are scaled by the ratio of the figure's forearm to the donor's, the scale at which the skeleton's finger bones were placed, and moved to the wrist. The
figure is in the donor's A pose, so no turn is needed. A strip of triangles joins the donor hand's open edge to the arm's open edge nearest the wrist; the open
edge is found on the mesh welded by position, since the atlas splits the mesh along its texture seams. The donor hand's vertices all read one 16 texel square of the
atlas where no sheet is, which `rig_figure.py` paints the arm's skin colour, skin roughness and a flat normal. The clips curl the fingers:
`oglc-view rigged.glb --animation Punch_Jab --anim-time 0.25` closes the fists. A hand with no skin faces (a glove) is left as generated.

## Measuring and materials

`evaluate_bake.py NAME ...` textures the mesh with its atlas, sees it through the front and back cameras and compares it with the photographs in Lab
(mean about 1, under 3 per cent of pixels over 15 on five corpus figures). `atlas_bake.roughness_atlas` writes a metallic-roughness picture from
the labels (skin 0.5 to 0.55, hair 0.55, cloth 0.85, leather and shoes 0.6) beside `atlas.png`. View weights use smooth vertex normals, not each
triangle's, so a view's share does not jump at a triangle edge. The head gets twelve times the decimator's weight of a body triangle.

Tried and dropped: rejecting colours that are outliers of their label's palette. Eyes, brows and lips are outliers of a face label, and went.
