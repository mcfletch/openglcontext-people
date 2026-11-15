# Figure meshes from TripoSG geometry

`flux-server` answers `POST /v1/3d/geometry` with one welded surface of a person photograph: several hundred
thousand faces, no UVs, no skeleton, and two parts that are not figure. This folder turns it into a mesh at a
game's triangle budget.

    python triposg_figure.py IN.glb OUT.glb [--faces 12000]        (about 10 s for 900 000 faces)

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
    python apply_bake.py NAME ...            workspace environment; writes atlas.png and textured.glb (2048 atlas, about 4 s per figure)

`atlas_bake.py` holds `unwrap` (charts split at label boundaries), `rasterise` and `bake`.

## Faces and flanks

The side photograph (`side.png`, generated, facing right) paints the flank of the figure the front and back cameras see edge on, and its mirror
paints the other flank (`side2`); each is matched to the front and back in Lab per label where they overlap, must lie within three standard
deviations of the colours those gave the label, and fades out where the front or back see the surface squarely. What nothing sees takes the
blend of the nearest painted texels of its label in 3D.

The head has its own pictures. `face_views.py` crops the head and asks the image service for a sharper picture and two 45 degree turns; `face_landmarks.py`
(scratch environment) finds MediaPipe face landmarks and head masks in them; `face_cameras.py` lifts the original crop's landmarks onto the
mesh (MediaPipe's own face shape for depth, put on the surface) and fits an orthographic camera to each generated picture (residual 1 to 5 px
of 832 on the sample). `apply_bake.py` then bakes them over the head labels at six times the weight of the photographs.

## Measuring and materials

`evaluate_bake.py NAME ...` textures the mesh with its atlas, sees it through the front and back cameras and compares it with the photographs in Lab
(mean about 1, under 3 per cent of pixels over 15 on five corpus figures). `atlas_bake.roughness_atlas` writes a metallic-roughness picture from
the labels (skin 0.5 to 0.55, hair 0.55, cloth 0.85, leather and shoes 0.6) beside `atlas.png`. View weights use smooth vertex normals, not each
triangle's, so a view's share does not jump at a triangle edge. The head gets twelve times the decimator's weight of a body triangle.

Tried and dropped: rejecting colours that are outliers of their label's palette. Eyes, brows and lips are outliers of a face label, and went.
