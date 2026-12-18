# Texturing figures from TripoSG geometry (plan, 2026-11-15)

The input is the cleaned, decimated TripoSG mesh (`experiments/triposg_figure`): 12 000 faces, one welded surface, no UVs, no colour, no skeleton. The reference is the character's photograph plus the back and side views the image service generates (`photo_figure/more_views.py`). The output is a glTF whose faces carry a material label and whose one atlas holds the photograph's texture for face and skin and baked fabric for the clothes.

The mesh already matches the photograph's silhouette (overlap 0.88 to 0.91 on dancer and baker), so the photograph can be projected onto it with the cameras fitted to those silhouettes.

## What exists

| Piece | Where | Gives |
|---|---|---|
| Cut-out | `flux2_server/triposg_engine.py` (`matte_with`, rembg `u2net_human_seg`, Apache-2.0) and `reproject.cut_out` (`u2net`) | Person mask per view. The older colour-difference mask `clothes_reduce/photo.foreground` is not used: it counts any pixel that is the backdrop scaled evenly as shadow, which removed the fighter's grey mail sleeves and the innkeeper's white sleeve and kept wall behind the northman's cloak |
| Camera fit | `reproject.fit_view`, `ViewFitter` | Pose per view by silhouette overlap |
| Projection | `reproject.project_views` | Z-buffered colour per surface point, optical-flow correction, blending by facing |
| Multiclass segmenter | `flux2_server/body.py` `_segmenter` (MediaPipe `selfie_multiclass_256x256`) | background, hair, body skin, face skin, clothes, other, at 256 pixels per tile |
| Face landmarks | `flux2_server/face.py`, `experiments/image_fit_scan/facelm.py` (MediaPipe, 468 points) | Eye, brow, lip and face-oval polygons, head pose |
| Pose landmarks | `body.py`, `experiments/image_fit/seglab.py` | Joints for hands, feet and limbs |
| UV atlas | `xatlas` (a flux-server dependency) | Charts for a mesh |
| Tiling cloth | `openglcontext-people/materials.py` (`FABRICS`: linen, wool, cotton, canvas, knit, silk, leather, fleece, steel, iron, bronze; `DYES`; `cloth_texture`) | Weave texture per fabric and dye, with roughness, sheen and metallic |
| Hair | `openglcontext-people/hair.py` | Strand-card atlas, braid rope pattern |
| Attribute reader | `clothes_reduce/attributes.py` (vision-language model on the Ollama host) | Gender, age, hair style and colour, build |

New work is the segmentation by garment type, the transfer of labels to the mesh, the atlas baked from labelled charts, and the face and hair texture.

## Stages

### 1. Cameras

Fit one camera to each view with `reproject.fit_view` against the decimated mesh. Front and back views come from the sheet in `person.png`, and the side view from `person-side.png`. A view whose fit overlap is under 0.8 is dropped and reported.

### 2. Segment the photograph

Output is a label image per view, with these classes:

- skin: face, hands, feet, bare arms and legs
- hair, and within it a style tag per region (loose, pulled back, braid, bun, cap)
- eyes, brows, lips, teeth (from face landmark polygons, exact)
- garments by type: dress, bodice, sleeve, skirt, apron, trousers, coat, scarf, hat
- trim: belt, strap, bracer, shoes, jewellery
- other

Three sources, each with a job:

- MediaPipe multiclass gives skin, hair and clothes at 256 pixels. It is already in the server and seeds the rest.
- The vision-language model reads the photograph once and returns a list of `{item, material, colour, pattern}` ("sleeveless wool tunic, madder red, plain"; "leather belt, brown, tooled"). The list names what to look for, and `material` is a key of `materials.FABRICS`.
- An open-vocabulary detector turns each listed item into a box (Grounding DINO or OWLv2), and SAM 2 turns the box into a mask. The masks are ordered by layer (apron over dress over skin) and cleaned so they tile the figure without overlap.

Run it as a flux-server endpoint, `POST /v1/images/segments`, so the GPU does the work and the models load once. Licences to confirm before adoption: SAM 2 and Grounding DINO are Apache-2.0 and OWLv2 is Apache-2.0 on their model cards. RMBG-1.4 stays out (non-commercial).

An alternative with one model is SegFormer trained for clothes (18 fixed classes including dress, skirt, belt, scarf, shoes). It is simpler and cannot name fur or armour. Its training set (ATR) needs a licence check.

### Segmentation spike (2026-11-15)

MediaPipe's multiclass segmenter (`segment_spike.py`, 256 pixels) on the model-cut fronts of the fighter, dancer, baker and redhead:

- Face skin, bare arms and hands, and the whole of the clothes come out well on the dancer.
- The baker's beige apron is labelled background over most of its length, the apron being close to the wall in colour.
- Patches of the fighter's chain mail on the chest are labelled skin.
- The redhead's boots and the fighter's pouches are "others"; hair is under 1 per cent of the fighter's pixels.
- No class separates a vest from a shirt, a dress from an apron, or leather from cloth.

It seeds the skin and hair regions and cannot name garments.

SegFormer trained for clothes (`mattmdjaga/segformer_b2_clothes`, `segformer_labels.py`, 18 classes, about 3 s per figure on the
CPU) on the same figures gives hat, hair, face, upper-clothes, skirt, pants, dress, belt, shoes, legs, arms, bag and scarf, with no
background error on the baker's apron. It merges layers that sit on top of each other (the fighter's vest and mail shirt, the baker's
apron and dress) and calls boots shoes. SAM 2 with a detector can split those layers later; the licence of the model's training data (ATR)
is unchecked.

### Labels on the mesh (2026-11-15)

`labels.py` fits an orthographic front camera to the labelled person by the overlap of the two silhouettes (0.86 to 0.95 on the 18 corpus
figures), renders the mesh's face ids through `glview`, gives each visible face the commonest non-background label among its pixels,
spreads labels over hidden faces through the mesh's adjacency, and gives a piece joined to no labelled face the label of the nearest
labelled face. `apply_labels.py` writes `face_labels.npy` and a class-coloured `labels.glb`. 25 to 45 per cent of faces are visible from
the front; the rest take their label by spreading, and the fighter, dancer, baker and redhead read correctly from the back.

### 3. Labels onto the mesh

For each face, project its centre into every view with the fitted camera. A view votes for the label at that pixel, weighted by how squarely the face looks at the camera and zero where the z-buffer hides it. The label with the most weight wins and its share is the confidence. Faces no view sees take the label of their neighbours by iterating over the face adjacency graph, and a graph-cut pass over that graph removes single-face islands and straightens boundaries.

Check: project the labels back to each photograph and report the overlap per class. A class under 0.7 overlap is flagged for review.

### 4. One atlas with every material baked into it

xatlas runs on the labelled mesh with a chart break at every label boundary, so a chart never mixes two materials. All charts pack into one atlas, and the figure is one primitive with one material and one draw call. A figure has about 3 m² of surface (dancer 2.9, baker 3.4), so a 2048 atlas at 70 per cent packing gives about 1 mm per texel and a 4096 atlas about 0.5 mm. The photograph is about 1.7 mm per pixel, so unique texels lose nothing.

The material parameters are texels in the standard glTF maps, which every viewer reads:

| Map | Holds |
|---|---|
| `baseColorTexture` | photo colour for skin, hair and prints; dye colour with the weave baked in for cloth |
| `metallicRoughnessTexture` | roughness and metallic per texel from `FABRICS` (leather 0.65, silk 0.55, steel 0.36 and metallic 1) |
| `normalTexture` | the weave, grain or brush pattern, baked at the atlas density |
| `occlusionTexture` | optional fold darkening |
| `KHR_materials_sheen` textures | sheen for silk, fleece and hair |

Each chart is filled by sampling the region's tiling texture at a fixed density in metres, so a weave is the same size on every garment. Nothing tiles inside the atlas, because a repeat would wrap into the neighbouring chart, and mip levels bleed across chart edges without a gutter. Charts get a gutter of 4 texels and the baker dilates colour into it.

A weave finer than 1 mm cannot show at this density. Linen and cotton read as fine grain, and canvas, knit and leather show their pattern. Camera distances in a game are usually over 0.5 m, where the finer weave is under a pixel.

Memory is the cost. Three maps at 2048 are about 50 MB uncompressed with mips and about 6 MB as KTX 2 with Basis Universal (`opengl_basisu` reads these). Instances of one character share the atlas, so a crowd of 100 copies of 5 characters holds 30 MB compressed. One primitive per material, each with a shared tiling texture, would cost 4 to 8 draw calls per character and break instanced batching, so it is not used.

Decided: the single atlas. Crowds are mostly N instances of one character, which share one atlas, so the per-material option has no use and is dropped.

### 5. Cloth and leather

For each tiled region, take the median colour of its visible photo pixels in Lab space after discarding the darkest and brightest 10 per cent (shadow and highlight). The nearest entry in `DYES` is the dye, or the exact colour tints the weave when no dye is within a set distance. A region whose pixel variance is high (stripes, prints, embroidery) is marked printed and takes the photo projection in the atlas as well, with the weave as a detail layer.

The fabric comes from the detector's name for the item through a fixed table (wool, linen, silk, leather, fur, steel). An item with no table entry falls back to cotton and is reported.

### 6. Face

The face in the front photograph is a few hundred pixels across, too small for a close view. Steps:

1. Crop the face and restore it at 1024 pixels with an image-service edit ("same person, close-up portrait, even light").
2. Generate head turns of 45 degrees left and right the same way, giving three views at -45, 0 and +45 degrees.
3. Detect the 468 landmarks in each. Solve the camera of each view from the landmarks against MediaPipe's canonical face model (`solvePnP`), then refine it against the mesh head with the optical-flow step in `reproject`.
4. Project each view onto the head faces labelled skin, eyes, brows or lips, weight by facing, and blend the overlaps with a multi-band blend. The result is a near-cylindrical map over 90 degrees either side of the nose.
5. Place the map in the atlas by the head's cylindrical coordinates (angle round the head, height), with a feathered edge at the hairline and ears.

Generated views invent detail (a belt on a dancer in an earlier test), so a generated view counts only where the front is more than 50 degrees oblique to the surface. A fallback exists: mirror the front texture across the face midline, which holds up to about 60 degrees of yaw. The generated views are accepted when their landmark layout agrees with the front view's within a set tolerance, and rejected otherwise.

The mesh's eyes are shallow dents. The texture carries the iris and pupil, and the mesh keeps the dent for light.

### 7. Hair

Hair faces come from the labels. For each hair region:

- Sample the visible photo pixels: mean colour in Lab space, spread, and the streak contrast (the variance along a direction).
- Find the strand direction as the flow on the mesh from the scalp outward, computed as geodesic distance from the hairline faces, so the texture runs along it.
- Build the texture from `hair.py`'s strand atlas tinted to the sampled colour and spread, mapped with its streaks along the strand direction. Roughness 0.6, with a soft sheen as `materials.finish_of` does for hair.
- A braid region takes the plaited pattern, mapped along the braid's length.

The style tag decides the treatment. Pulled-back hair is a smooth sheet with strands running to the knot. Loose hair gets longer streaks and more variation. The dancer's braid is its own region with the rope pattern.

### 8. Output

- glTF, one primitive per material, plus `labels.json` listing every region (`class`, `material`, `dye`, `area`, `confidence`).
- The labels are available downstream: cloth regions can drive secondary motion, hair regions can take the hair simulation, and skin regions weight to the body skeleton.

## Head volume (2026-11-16)

The baker's grafted head sat a half head-width forward of her torso in the side view and read as small: the generator, given the face alone, models a skull with no headscarf drape, so the head's depth was 0.255 against the body model's 0.318. `conform.Volume` carries the body model's head surface over the generated head as a radial profile about the head's centre (36 elevations by 72 azimuths of the farthest body distance), and `conform.rear_outline` adds the side photograph's silhouette behind the head, since the body model itself falls 10 to 17 px of 832 short of it where the scarf is deep. Applied by `conform.apply_all`, outward only, at most 0.5 head radii, nothing below the neck cut.  The face weight is by depth behind the face's centre, 0.02 to 0.06 of the figure's height, and not by angle: the centre is on the face's surface, so an angular cone covered only the middle strip of the face, and the cheeks were swept outward into pleated sheets that hid the face from the landmark detector on the traveller (no render landmarks, so no alignment, edge fidelity 0.93 to 0.55). Body surface points outside the side mask are left out first (`conform.within_side_mask`): without that the redhead's braid, a lump in the body model, pushed her head 20 to 40 px past her silhouette. After it the baker's and the redhead's head silhouettes lie within 5 to 20 px of the photograph's.

FACE_CORE, the share of the head region's radius within which every label counts as the head, is 0.7 (it was 0.5). The guard's beard is labelled upper-clothes by the segmenter, and with the mouth and nose beyond 0.5 radii of the face-labelled centroid the head picture left them to the body photograph, which has the beard there: fidelity over the face oval was 11.8 / 0.62 (Lab distance / edge agreement) and is 4.1 / 0.88 at 0.7; the fighter went from 8.1 / 0.80 to 5.5 / 0.89. Across all 17 figures with a grafted head the face-oval fidelity after the volume and this change is 2.4 to 7.2 colour and 0.87 to 0.99 edges; forge's generated head does not register against its body (0.0447 of height) and keeps the body model's head.

Rig checks after the rebuild (2026-11-16): all 18 figures pass `check.json`. Three checks were judging the wrong thing and were corrected: `bone_offset` took the hand's skin beyond a wrist as the forearm's (northman), `skin_on_garment` read a cream apron as skin on a garment (baker) and a beard labelled upper-clothes as one (farmer, guard). The bake and the check now share the face-core rule (`labels.face_core`).

The redhead's jacket carries a one-pixel horizontal line at the neck plane. The bridge strip there is 3.6 mm of surface high at the median and 10 per cent of its faces have no texel area in the atlas. Filling the strip's texels from the reliable ones on either side (a seam fill, weight below 0.15 counted unreliable) left the line as it was, so it was not kept; the line is the strip's own sampling and the next step is in the sheet layout (a minimum chart size for strip faces).

The redhead's ear, measured in the turned views (2026-11-16): the aligned head picture's ear and the mesh's ear coincide to a pixel or two in both cameras, and the generated head's ear is a cup of about twenty triangles. Raising the head budget from 4000 to 12000 triangles left the ear as it was and lowered the face-oval fidelity (2.73 / 0.954 to 2.84 / 0.925), so the budget stays at 4000. The mean Lab distance of the model against the aligned picture over the covered, masked pixels of the turned views is 23 to 27 against 2.7 over the face oval of the restored view; the error is in the hair, ear and neck, where the picture shows surfaces (a bare neck, the hair behind the ear) the grafted mesh holds differently. The ear's texture is a patchwork of the restored picture, the turned pictures and the side photograph (sources.png), which the next step should blend across their borders.

The archer's head floated above her body: with the volume applied the single-pass reduction of the open head folded its 3736-vertex cut into a loop of five vertices nine centimetres tall, so no head loop lay in the plane (`graft.json` head_loops 0) and nothing was bridged. The two-stage `reduce_open_head` keeps the loops (2 head loops, none left unmatched on the body). The other sixteen figures bridged.

The volume profile takes the 90th percentile of the distances in each direction rather than the maximum, with the rear outline counted in full: stray hair in the body model no longer sets a direction's reach. The boy's crown still carries pale sheets of hair geometry beyond his real silhouette, which come from the generated head and are not changed by it. After rebuilding all 17 heads, re-baking and re-rigging, face-oval fidelity is 2.7 to 7.1 colour and 0.86 to 0.99 edges and every `check.json` passes.

Forge now has a grafted head. Its torso is bare skin that the segmenter labels as the face, so the head region was the whole body (radius 1.27 against a figure 1.9 tall), the registration failed (0.0447 of height) and the neck plane was placed at the belly. `labels.head_vertices` restricts the face label to the top of the figure where it spans more than 0.3 of the height; no other figure's head region changes. Forge's face-oval fidelity is 8.45 / 0.916. Its `skin_on_garment` is 4.7 per cent against under 3 per cent for the others: the pants carry speckle along the side seams where the side photograph and the front blend, which the check counts as skin-coloured; `skin_on_garment` ignores scattered single faces (`LOCAL_SHARE`).

A neighbourhood vote on the palette gate alone (nine nearest texels) left the forge's flank speckle as it was.

The dotted green and blue texels in the side sheets of the forge's trousers (the source map alternating side photograph and fill at texel scale) had two causes: a depth test with a fixed tolerance that fails on and off where a surface turned nearly edge on changes depth by more than the tolerance within a pixel, and per-texel palette and skin-exclusion tests at their limits. The tolerance now grows with the slope of the surface (`SLOPE_PIXELS` = 1.5 pixels) and both tests are decided by the majority of the 25 nearest texels. `skin_on_garment` fell on every figure that had it (boy 0.026 to 0.015, baker 0.014 to 0.006, farmer 0.024 to 0.013); the forge's is 4.5 per cent, from dusty light patches of tan trousers whose colour lies within 15 of pale skin, a limit of the colour test and not skin baked onto the trousers. Face-oval fidelity is unchanged on all 18 figures.

The boy's crown flaps are in the generated head and not in the volume: the head grafted without the volume carries the same crumpled shards over the crown (thin wisps of hair that the 4000-triangle reduction turns into sheets), and a clamp that pulled head points more than 0.15 radii beyond the body's head surface back to it, at the rear and over the crown, left them as they were because the body model's own profile holds the same strands. Not kept. The remaining lever is a clean-up of thin protrusions in the high-resolution head before it is reduced.

A voxel opening of the high-resolution head (4 mm voxels, two iterations, vertices more than two voxels outside the opened solid snapped to it) moved 40 thousand vertices of the boy's head, flattened his face's features into large facets and left the crown's shards in place, since they are thicker than the opening removes. Not kept. A clean-up of the crown needs to leave the face alone and to separate a shard from the hair beneath it, which a volume does not.

The crumpled hair of the archer and the boy's crown shards (2026-11-16): the generated head models strands as sheets, and the reduction to 4000 triangles keeps them as creases and spikes, which the engine lights as crinkled plastic (the archer's hair read as a grey hood). Removing the head's relief from the normal map smoothed the shading but not the shape. Taubin smoothing of the hair-labelled vertices above the neck plane (`smooth_head.py`) takes the shards down and gives the hair the look of strands; the boy's colour difference fell from 3.24 to 2.98 and the archer's edge agreement rose from 0.945 to 0.968.

Spending the open head's 4000 triangles by curvature (2026-11-16): weighting the second reduction stage by each vertex's distance from the mean of its neighbours (one plus four times that distance over its 90th percentile, up to three) left the redhead's ear and cheek as they were in the engine and lowered her face-oval edge agreement from 0.928 to 0.902. Not kept.

The red and black streaks under the forge's beard (2026-11-16) were `_even_skin` lifting the dark beard, which the segmenter labels face and which lies in the neck band, as if it were a shadow on skin: the lift is a gain on the colour, and a gain of three on dark brown is saturated red. The lift now applies only to texels less than 30 of CIE lightness below the neck's skin. His face-oval fidelity went from 8.49 / 0.930 to 8.02 / 0.941.

The straight-edged patches of skin tone across the redhead's cheek in the engine (2026-11-16) came from the side photograph painting face-labelled texels of an aligned head, the change that let it paint the profile and drape (716705b). They appear with the normal map removed, so they are in the baked colour, and a bake with the head pictures only has none. The side photograph now leaves the texels labelled face to the head pictures; the hooded-head profile it was for is not labelled face and keeps it. The boy's cheek keeps pink and greenish patches beside the ear where the turned pictures see the ear and the hair's shadow; moving each turned picture's skin to the restored picture's median tone in Lab (limited to 12 lightness and 14 chroma) left them as they were, so the patches are content and not tint, and the change was not kept.

The neck-plane shelf on the redhead's jacket (2026-11-16) is the generated head's own collar and shoulders: the head model carries what its picture shows there, guessed in depth, and above the plane it stands as a flat slab on the body's collar, which the plane cuts flat. When a figure asks for it (`graft_options.json` `collar`, set for the redhead) the graft keeps the body's collar whole (faces of upper-clothes, skirt, dress or scarf beyond 0.32 of the head region's radius from the head's axis, below the chin, reaching 4 cm below the cut) and drops the generated head's faces in the same place. A lower plane finds no head loop to join, since the generated head ends near the chin; a collar kept only from the cut left a gap along it. Applied to every figure it removed the body's neck loop on the farmer, fighter and boy (no body loop left to bridge, heads capped by fans, face-oval fidelity down to 4.35 / 0.822 on the boy) and no measure separates a high collar from a shirt's neck (the cut's width relative to the head's is 0.99 on the redhead and 1.62 on the farmer), so it is an option. Plain reduction of the raw mesh (12 000 or 40 000 triangles) keeps the jacket and knife shapes, and opengl_decimate is as accurate as meshoptimizer on it (mean 1.06 against 1.15 per mille of height), so the decimator is not what makes the jacket ragged.

The scholar's dome (2026-11-16): his head masks are clean (the picture's mask follows the hair and bun exactly), so the lavender, pink and pale patches over the crown are not background bleeding. The picture's white hair is strands with dark lines between them; the baked dome is a smooth pale gradient carrying pastel tints, painted at a grazing angle by the restored picture and from the turned pictures, whose tone is matched only on skin. The archer's aligned picture carries a translucent rectangular ghost over the forehead and a jaw outline pulled outward by the silhouette pairs, which the baked fringe reproduces as a dark smear. Both are in the alignment and the head pictures; neither is changed yet.

Delighting took hair and freckles for shadows: every pixel inside the landmarks' face outline was lifted toward the skin tone when it was darker, so a fringe across the forehead was washed out toward skin and the boy's freckles were lifted away. The skin is now only the pixels inside the outline whose colour is skin's (`SKIN_CHROMA`, `SKIN_DARK`). Re-aligned and re-baked on all 18 figures: face-oval fidelity moved by under 0.5 colour difference everywhere (the scholar 5.41 to 5.87, the guard 3.98 to 4.22) and edge agreement rose on the fighter (0.874 to 0.897), the forge (0.918 to 0.927) and the smith (0.906 to 0.924); the boy's freckles stay.

The ripples in the archer's aligned head pictures (wavy bangs, a jaw outline pulled outward) came from the edge field: aligned with the field switched off, the picture is the original with the landmark warp only and carries none. The field is now applied only within `EDGE_BAND` (12 per cent of the picture's side) of the face's oval, and its edge agreement is judged there. Pairing only the jaw and ears of the silhouette (not the hair's outline) was tried first and changed nothing. After re-aligning and re-baking all 18: the archer's right-view picture is free of ripples, face-oval fidelity moved by under 0.3 colour difference except the guard (4.22 / 0.929 to 4.50 / 0.891) and the boy (3.09 to 3.27), and the runner improved (6.97 to 6.68). The bangs of the archer's front and left pictures still ripple, inside the ring.

What it does not change: the generated face is shallow front to back, so the cheek between the nose and the ear is narrower than the photograph's and the scarf's edge sits close to the face in profile.

## First bake (2026-11-15)

`atlas_bake.py` and `apply_bake.py` run the chain on the 12 000 face meshes: xatlas charts that cannot span a label (the vertex is split per label),
a 2048 atlas, and the front and back photographs projected through their fitted cameras (silhouette overlap 0.78 to 0.95; 4 seconds per figure). A
view paints only surfaces within about 78 degrees of face-on, only from pixels 4 pixels inside its mask, and only where a depth test says it sees
the point. All 18 characters come out recognisable from the front and the back, in the correct colours.

Defects seen: the flanks (surfaces side-on to both cameras, about a fifth of the surface) are filled from the nearest painted texel in the atlas, which
can belong to another part (a dancer's skirt side, the sides of faces); the baked picture carries the photograph's lighting; the textured
mesh is unlit-looking where the photograph's shadows are baked in. Next: the side photograph (`person-side.png`, present for all 18) as a third camera,
the fill restricted to the same chart or label, then the fabric replacement for the cloth regions.

## Head modelled from its own picture (2026-11-15)

The face views on the body's 12 000 face mesh came out blotchy because the body model's face is a lump: eyes and lips of a picture have no
place on it. The generator given only the restored head picture models a face. `graft_head.py` requests that head, `head_graft.py` registers it to
the body (similarity ICP, 0.2 per cent of the figure's height), cuts both at the neck, reduces the head to 4 000 triangles and bridges the loops.

Findings:

- The generator's frame relates to its input picture by the silhouette: the camera that lays the mesh's silhouette over the picture's mask is the
  picture's camera to within about 12 px of 832, and a plain projection through it puts eyes and lips on the mesh.
- That leaves 1 to 2 per cent of the picture between landmark positions, so a thin-plate warp driven by landmarks found on a grey render of the
  mesh and on the picture (the same detector on both) aligns the picture to the mesh, and silhouette pairs (mesh outline to mask outline above the
  chin) place the ears and hairline.
- A turned picture's pitch and roll fitted from face landmarks are loose, and the error moves the ears by it times their depth; a yaw-only camera
  about the restored picture's, searched in a plausible range, replaces it.
- What had hidden the alignment: the palette and photograph gates in the bake (they refuse eyes, brows and lips), the side photographs added over
  the head pictures, the front and back photographs averaged with a sharper picture a few pixels off, nearest-pixel sampling, and a textured mesh
  exported without normals so a viewer shaded it flat. With those fixed the dancer's head reads as the photograph.

Later in the day: the neck plane is the quietest of twenty heights (fewest loops), the head region is everything above it, turned pictures lose weight
where they disagree with the restored one, unseen head texels fill across labels, and a camera is the silhouette's or the landmark fit's, whichever agrees
better with the landmarks (curly hair). All 17 grafted heads read as the photograph on face close-ups.

Open: creases and flaps in the generated mesh of shaved heads show as dark marks; ears are placed from the silhouette and yaw alone; the photograph's lighting, including the shadow under the chin, is baked in (de-lighting is
still to do); the neck seam is a flat plane cut across the shoulders of an off-shoulder dress; characters whose restore view is unusable keep the body
model's head.

## Rig, instancing and levels of detail

The engine draws N copies of one skinned character as a single instanced draw with a joint palette per instance (`passes/instancing.py`, `_skinning_inc.glsl`). The measured cost is 124 fps for 250 figures of 57 bones and about 4 000 vertices. The output therefore has to load as a `CharacterModel` and batch.

- One skinned primitive and one material per level, so all instances of a character share one draw, one atlas and one skeleton. Variation between instances is the instance tint through `aInstanceMaterial` (`pbr.vert`, location 10), not more textures. A tint should reach cloth and leave skin alone, so each vertex carries a tint weight in `COLOR_0` taken from its label (cloth 1, skin and eyes 0, hair a set value). Whether the shader multiplies the instance tint by `COLOR_0` is read from `pbr.vert` in the first milestone; if it does not, the engine gets that change.
- The skeleton is the VRM skeleton `openglcontext_people.rigging` already writes, up to 4 influences per vertex (`JOINTS_0`, `WEIGHTS_0`), so the existing clips retarget.
- Skin weights are solved on the final mesh. The rig is fitted to the cleaned mesh first and heat-diffusion weights are computed on the decimated mesh, which has 12 000 faces (the solve time is unmeasured). Weights are not carried through decimation: carried joint indices cannot be blended, and a merged vertex would keep one end's weights.
- Decimation protects the joints. `importance` gains a weight for vertices within 6 cm of an elbow, knee, shoulder, hip or wrist, so those regions keep the loops that bend. The weights are `opengl_decimate`'s `vertex_weight`, as for hands.
- Levels of detail come from one recorded collapse sequence (`collapse_sequence`), cut at 12 000, 3 000 and 1 000 faces. UVs travel with the surviving corners, with `lock_seams` on so no chart borrows from its neighbour, so every level reads the same atlas. Each level is its own file beside the first (`NAME.glb`, `NAME_lod1.glb`) with the same skeleton, which is how the engine's `LOD` node and `twig-bb` already load figures.
- Budget: the engine's measured figure is about 4 000 vertices. A 12 000 face figure has about 7 800 vertices, twice that, so crowds of over 200 close figures use the 3 000 face level, and the 12 000 face level is for individuals.

## A pose, skeleton and hands

Decided: every figure is posed back to the standard A pose and normalised there, and the hands are rebuilt with finger topology so they can grip. The generated mesh keeps the photographed pose and fused fingers, so both need work between the cleanup and the texturing. The MakeHuman body that `openglcontext_people` already rigs (`rigging.Rig`: the game-engine skeleton under VRM bone names, finger bones, skin weights, `Pose.skin`) is the donor for the skeleton, the pose and the hands.

### Fit the skeleton in the photographed pose

1. MediaPipe pose landmarks (33) and hand landmarks (21 per hand) on the front photograph give 2D joints. The pose model file is in the scratch directories and the hand model downloads from the MediaPipe model store.
2. Each landmark is lifted into 3D with the fitted front camera. A ray through the pixel enters and leaves the mesh. The joint sits at the midpoint of the chord for the shoulders, elbows, wrists, hips, knees and ankles, since a limb standing across the view has its axis halfway through.
3. A MakeHuman body scaled to the mesh's height is posed to those joints by inverse kinematics down each chain, then refined so the body's surface stays inside the mesh and near the limb centre lines. The photo_figure `bodyfit.py` does the equivalent against silhouettes; here the target is the mesh, which is easier.

### Weights and unposing

4. Skin weights for the mesh come from the posed body: each mesh vertex takes the weights of the nearest body surface point (`tailoring.bind_points`), smoothed and cut to 4 influences. Cloth far from the body (a skirt, a coat) takes weights from the hips and thighs by distance, falling off down the garment.
5. Inverse linear blend skinning takes the mesh to the A pose: each vertex is multiplied by the inverse of its blended bone matrix. Shoulders and armpits collapse a little under this, so a Laplacian pass smooths the vertices of the joint regions after unposing, and the result is checked in `oglc-view` with the arms raised and lowered by the engine's clips.
6. Normalise: scale to the character's height (from its attributes, 1.7 m where unknown), feet on y = 0, the body's centre on the origin, facing +z. The skeleton is the body's A-pose rest skeleton, the same for every figure, so clips and crowds treat all figures alike.

### Hands

7. The wrist cut is where the skin begins: the cuff edge from the segmentation labels, or the narrowest ring of the forearm just before the hand widens (the limb-end detection already finds the hand region). The generated hand beyond the cut is removed.
8. The MakeHuman hand and wrist, with its finger bones and weights, is scaled to the width of the cut ring and oriented along the forearm axis with its palm facing the way the generated palm did. A band of triangles lofts from the wrist ring of the donor hand to the cut ring, so the surface is one watertight mesh.
9. The donor hand takes its colour from the figure's skin (face and neck labels), or from the glove label when gloves are worn. Its UV charts pack into the same atlas.
10. Check: a fist clip and a two-handed sword grip from `clips` render in `oglc-view` without fingers passing through the palm or the sleeve.

### Body under the clothes

The generator models clothing as shells and does not model the body under them. The fighter's vest has an armhole with nothing behind it: the shoulder, the join to the upper arm and the torso are missing, and four seeds (42, 1, 2, 3) all give the same cavity. Any gap in a shell shows the same void. The legs under a skirt or a long coat are likewise only what the shell happens to hide.

The fitted MakeHuman body therefore stays in the figure, under the shell, in the same A pose with the same skeleton and skin weights. A gap in the clothing shows skin or shirt colour in place of the void, the shoulder under the vest exists, and the legs under a skirt and a coat are real legs. Faces of the generated mesh that lie on the body (bare arms, neck, the legs the cull used to remove) are dropped where the body already supplies them, with the hands swapped as above. The body adds about 4 000 faces at the 12 000 level, and its texture charts share the atlas.

Feet use the same swap if the generated feet need it. They are left alone until the hands work.

## Where the code goes

The engine rule applies, so reusable parts live in the libraries and the experiment calls them.

| Part | Home |
|---|---|
| Segmentation endpoint, face view generation | `flux-server/flux2_server/segments.py`, `faces.py` |
| Label transfer, graph cut, atlas split, material assignment | `openglcontext-people/experiments/triposg_figure/` first, then `openglcontext-people/src/openglcontext_people/` |
| Fabric table, dye matching | `openglcontext-people/materials.py` |
| Atlas baking, packed parameter maps | `openglcontext-people/export.py` |

Each stage gets a test on a synthetic case first (a labelled sphere with two cameras for the transfer, a two-colour sheet for the dye match, a known cylinder for the face map).

## Cost per character

Geometry is about 57 s on the GPU now (the sweep targets about 25 s). Back and side views are 2 edits of about 20 s each. The face restore and two head turns add 3 edits, about 60 s. Segmentation models add a few seconds. That is about 3 minutes of GPU time per character, so 1 000 characters take about 50 GPU hours. The face views are the largest part after geometry, and the mirror fallback removes 40 s.

## Order of work

Status at 2026-11-15, end of day. The texturing chain (items 1 to 3, 5 and 6) runs on all 18 corpus characters; the rig work in item 0 is the next phase.

0. Skeleton, A pose and hands: done for the 18 corpus figures (`pose_landmarks.py`, `rigfit.py`, `handswap.py`, `rig_figure.py`; `rigged.glb` plays the 43 library clips). The atlas is made on the posed mesh and the unposing keeps the UVs. Weights are nearest-segment weights diffused over the surface; shoes are rigid on the foot. LODs at 3 000 and 1 500 triangles are written beside the base file. Open: the body kept under the clothes, forearm twist bones, instanced-draw measurement of the levels.
1. Segmentation: SegFormer labels for the 18 corpus characters (done, `segformer_labels.py`); a server endpoint and SAM 2 layer splitting remain.
2. Label transfer: done for the front view and for the grafted head mesh (`labels.py`, `apply_labels.py`); the skin classes inside the head are unified.
3. Atlas: front, back, side and mirrored-side photographs and the head pictures, exposure matching, label-aware fill, smooth normals, roughness map, body de-lighting (`atlas_bake.delight_surface`, shadows of clothes and limbs lifted where a texel is darker than the same-hue surface round it within 8 cm, at most 10 of CIE lightness), `labels.json` listing each region's class, area, share and roughness, and a tangent-space normal map baked from the generated high-resolution meshes (`normal.png`).
4. Dye matching and printed-region handling: not started. Printed cloth (the boy's stripes, the baker's scarf) is baked as photographed.
5. Hair regions: baked as photographed with the label's roughness; no hair cards or strand shading.
6. Face: done as the grafted head (section "Head modelled from its own picture"): generated head geometry, landmark-warped head pictures, skin de-lighting, mirrored fallback.
7. Cloth fabric replacement (a procedural weave in place of the photographed cloth) and the fabric table: not started; the baked photograph stands.

## Decisions needed

- Segmentation stack: SAM 2 with a detector and the vision-language names (general, three models), or SegFormer clothes (one model, fixed classes).
- Face: generate head turns (identity may drift) or mirror the front view (cheaper, symmetric).
- Cloth colour: flat dye tint on the weave (consistent, no baked shading) or photo colour (keeps prints and shading).

## Atlas as sheets (2026-11-15)

The first atlas used xatlas with a chart break at every label boundary. The generated mesh is rough at the scale of its triangles (over two in five faces meet a neighbour at
more than 60 degrees) and SegFormer's labels change from face to face, so the atlas came out as 1 200 charts, 700 of them three faces or fewer: nothing a person could repaint,
and the face a mosaic of charts whose filled margins and normals read as blotches. xatlas gave the same count with its chart options relaxed, with labels ignored, on a smoothed
copy of the mesh and with crease faces left out, so the layout is now computed in `sheets.py`: faces grouped by facing direction, laid flat by orthographic projection, depth layers
split off, sheets packed whole. Faces seen edge on from their sheet keep it and own few or no texels; they show the colours of the texels beside them (moving them to a sheet of their own left them unpainted, as black arcs at the eyelids and nostrils). The normal map is baked in the tangent frame the engine's loader estimates per vertex and not the
face's own, which differed by several degrees on curved surfaces made of large triangles.
