# Texturing figures from TripoSG geometry (plan, 2026-11-15)

The input is the cleaned, decimated TripoSG mesh (`experiments/triposg_figure`): 12 000 faces, one welded surface, no UVs, no colour, no skeleton. The reference is the character's photograph plus the back and side views the image service generates (`photo_figure/more_views.py`). The output is a glTF whose faces carry a material label, whose regions use a small set of tiling textures, and whose face and skin carry a texture made from the photograph.

The mesh already matches the photograph's silhouette (overlap 0.88 to 0.91 on dancer and baker), so the photograph can be projected onto it with the cameras fitted to those silhouettes.

## What exists

| Piece | Where | Gives |
|---|---|---|
| Cut-out | `flux2_server/reproject.py` (`cut_out`, rembg `u2net`, Apache-2.0) | Person mask per view |
| Camera fit | `reproject.fit_view`, `ViewFitter` | Pose per view by silhouette overlap |
| Projection | `reproject.project_views` | Z-buffered colour per surface point, optical-flow correction, blending by facing |
| Multiclass segmenter | `flux2_server/body.py` `_segmenter` (MediaPipe `selfie_multiclass_256x256`) | background, hair, body skin, face skin, clothes, other, at 256 pixels per tile |
| Face landmarks | `flux2_server/face.py`, `experiments/image_fit_scan/facelm.py` (MediaPipe, 468 points) | Eye, brow, lip and face-oval polygons, head pose |
| Pose landmarks | `body.py`, `experiments/image_fit/seglab.py` | Joints for hands, feet and limbs |
| UV atlas | `xatlas` (a flux-server dependency) | Charts for a mesh |
| Tiling cloth | `opengl_people/materials.py` (`FABRICS`: linen, wool, cotton, canvas, knit, silk, leather, fleece, steel, iron, bronze; `DYES`; `cloth_texture`) | Weave texture per fabric and dye, with roughness, sheen and metallic |
| Hair | `opengl_people/hair.py` | Strand-card atlas, braid rope pattern |
| Attribute reader | `clothes_reduce/attributes.py` (vision-language model on the Ollama host) | Gender, age, hair style and colour, build |

New work is the segmentation by garment type, the transfer of labels to the mesh, the atlas split by material, and the face and hair texture.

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

### 3. Labels onto the mesh

For each face, project its centre into every view with the fitted camera. A view votes for the label at that pixel, weighted by how squarely the face looks at the camera and zero where the z-buffer hides it. The label with the most weight wins and its share is the confidence. Faces no view sees take the label of their neighbours by iterating over the face adjacency graph, and a graph-cut pass over that graph removes single-face islands and straightens boundaries.

Check: project the labels back to each photograph and report the overlap per class. A class under 0.7 overlap is flagged for review.

### 4. Atlas split by material

xatlas runs on the labelled mesh with a chart break at every label boundary, so a region never shares a chart with another material. Two kinds of region:

- Photo regions (face, hands, feet, bare skin, hair): charts packed into one 2048 atlas, texels filled from the photograph.
- Tiled regions (cloth, leather, fur, metal): charts get UVs at a fixed density in metres, so a weave is the same size on every garment of every figure.

glTF carries this as one primitive per material. Each tiled primitive has its own material (`baseColorTexture` from `cloth_texture(fabric, dye)`, roughness, sheen and metallic from `FABRICS`) and a `KHR_texture_transform` scale. The photo primitive has the atlas. A figure draws in 4 to 8 calls.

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

## Where the code goes

The engine rule applies, so reusable parts live in the libraries and the experiment calls them.

| Part | Home |
|---|---|
| Segmentation endpoint, face view generation | `flux-server/flux2_server/segments.py`, `faces.py` |
| Label transfer, graph cut, atlas split, material assignment | `opengl_people/experiments/triposg_figure/` first, then `opengl_people/src/opengl_people/` |
| Fabric table, dye matching | `opengl_people/materials.py` |
| Per-region primitives with `KHR_texture_transform` | `opengl_people/export.py` |

Each stage gets a test on a synthetic case first (a labelled sphere with two cameras for the transfer, a two-colour sheet for the dye match, a known cylinder for the face map).

## Cost per character

Geometry is about 57 s on the GPU now (the sweep targets about 25 s). Back and side views are 2 edits of about 20 s each. The face restore and two head turns add 3 edits, about 60 s. Segmentation models add a few seconds. That is about 3 minutes of GPU time per character, so 1 000 characters take about 50 GPU hours. The face views are the largest part after geometry, and the mirror fallback removes 40 s.

## Order of work

1. Segmentation endpoint with MediaPipe plus the vision-language list, SAM 2 masks. Output: label images for the 18 corpus characters, checked by eye on contact sheets.
2. Label transfer and the re-projection check on dancer and baker.
3. Atlas split and per-material export, tiled cloth only. Judge in `oglc-view`.
4. Dye matching and printed-region handling.
5. Hair regions.
6. Face: mirror fallback first, then generated head turns.

## Decisions needed

- Segmentation stack: SAM 2 with a detector and the vision-language names (general, three models), or SegFormer clothes (one model, fixed classes).
- Face: generate head turns (identity may drift) or mirror the front view (cheaper, symmetric).
- Cloth colour: flat dye tint on the weave (consistent, no baked shading) or photo colour (keeps prints and shading).
- Output: one primitive per material (tiled textures at fixed density) or a single atlas (one draw call, blurrier cloth).
