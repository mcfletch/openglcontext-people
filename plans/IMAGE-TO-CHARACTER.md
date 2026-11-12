# Image to character

A skinned, game-budget character from text-to-image output: a MakeHuman body for the skeleton and the face, the
garments from an image-to-3D scan, every texture projected from the images. The experiment that established it is
`experiments/image_fit_scan/`; this records the stages, what each needs and where the limits are.

## Inputs

- A front and back sheet of the character (FLUX), and a clothes-only sheet of the same garments (FLUX edit) for the scan.
- A scan of the clothes-only sheet: garments with no body, one mesh, one atlas (TRELLIS `base.glb`).
- A side profile, a front portrait and a rear portrait of the character (FLUX edits of the sheet).
- A flat-colour segmentation of each view (FLUX edit): skin, hair, clothing, background.

## Stages

1. Body. MakeHuman macros and detail sliders through `Figure.reshape`; the editor keys passed to `build_figure` are not
   the slider names. Height is fixed by the head-above-collar share of the figure; limb lengths and widths by the scan.
2. Scan into the body's frame. Un-pose the scan with the inverse of the limb pose at each vertex's nearest body
   vertices; carry each sleeve onto the body's arm by its fitted axis; push the shell out of the body to a clearance.
3. Clean. Keep the outer shell (the scan is a thick shell; half its vertices face the body); weld the vertices along
   UV seams; close loops under 0.7 m; drop fragments and boundary slivers (under 24 degrees); smooth the boundary.
4. Retopologise. Decimate on geometry alone (`opengl_decimate`), unwrap the result with `xatlas`. Decimating with the
   scan's own atlas kept leaves hundreds of small charts and the bake cannot fill them.
4a. Winding. After the decimation, hole fill and unwrap, about 40% of the scan's triangles face into the body; each is
    turned to face away from it before binding, or the engine's normals light the coat from behind.
5. Bind. Each vertex follows its nearest body surface, an arm's axis, a leg's axis, or (cloth hanging below the hips)
   both legs, through `tailoring.attachment` with holds. Binding is against `figure.positions` of the fitted shape;
   `figure.neutral()` is a fixed reference body.
6. Kit parts where the kit has one. Boots from the pack, stretched to the photographed height, replace the scan's.
7. Cameras. Front, back, left and the mirrored profile as right: orthographic, each refined against the photo's
   silhouette. Visibility is a per-pixel depth test with a tolerance of 2 cm.
8. Bake. Photo colours onto the new atlas with facing-squared weights, gated by the segmentation labels; texels no view
   sees take colour diffused over the welded surface, never across atlas islands. The normal map is the band-passed
   luminance of the baked texture (`Garment.normal`).
9. Body texture. Under the clothes it takes the photo's cloth within 3 cm of the scan and a diffused colour elsewhere;
   hands and neck from the photos with a tone gain; face from the portrait through a thin-plate warp between face
   landmarks on the portrait and on a render of the head; hair painted from the rear and front portraits.
10. Face geometry. The face sliders fitted so landmarks attached to the head mesh match the portrait's after a
    similarity alignment; head width and height solved so the face measures what the photo's does in the engine's own
    capture.
11. Eyes. The pack's eye picture with its irises recoloured from the portrait's iris landmarks, keeping the fibre detail.
12. Braid. A tube along the rear-most surface of cloth and body at the spine, textured with the portrait's braid
    straightened into a strip, with a relief from the strip.

## Measured

- Figure: 14,000 triangles (body 8.1k, scan 3.2k, braid 1.0k, boots 1.5k, eyes 0.2k) on `register_level('hero', 14000)`.
- Face in the engine capture: 61.7 x 72.2 px against the photo's 61.5 x 72.0.
- Side profile: face front edge within 2 px of the photo's.

## Limits

- A faint olive-grey band remains on the coat's right flank from the belt down. Measured: its baked texels are darker than
  the centre of the back (luminance 42 against 76) and 92% photo-seen, so it is not texture; it is the engine's specular
  reflection at a grazing angle on a near-black albedo (default finish: roughness 0.6, specular 1.0). Setting
  `fabric` to `leather` (specular 0.5) darkens it slightly; the band stays faintly visible.
- The photo's lighting is in the colour and the relief. `delight` (a setting, off by default) brings the broad highlight
  bands on dark neutral cloth down to a leather albedo before projection; the effect on the woman is small.
- A normal map from the portrait's shading on the face (`face_relief`, off) turns the nose and eye sockets into dark
  smudges: the portrait's shading is not height.
- A depth sculpt of the face from the portrait's landmark relief (`sculpt`, off; `facefit.py sculpt` writes
  `face_disp.npz`, added to the shaped mesh) moves the landmarks by 5 mm rms, 1.3 cm at most: the nose and cheeks gain
  definition and the mouth gap widens. No clear gain.
- The face geometry is MakeHuman's; the likeness is in the features, not the bone structure.
- The scan's edges at hems and sides are as the scan has them after cleaning; large missing areas are not rebuilt.
- One character; the segmentation prompts and classes are written for this outfit.
- Not an engine module: scripts, with the garment normal picture the only change to the engine.

## Second character

The heavy male character (shirt, waistcoat, apron, trousers, shoes; bald) from his own clothes-only scan, with
`experiments/image_fit_scan/keeper/char.json` and the per-character settings of `char.py`. The woman's results are
reproduced by the same scripts with the defaults.

What carried over:
- The stages run to a skinned, textured, 14,000-triangle figure with no code written for him beyond settings.
- The waistcoat, apron and trousers take the photo's colour and weave; the back of the waistcoat and the apron strings
  are legible.

What each needed, and the limit it left:
- Body fit. Counting only body vertices within 6 cm of the scan gives a heavy body no gradient. The body under the
  clothes is now every vertex not on the head, neck, hands or feet, within 25 cm. The slider bounds are a setting.
  Limit: the slider table has no arm or thigh girth, so limb bulk is the weight macro alone; at its maximum the legs
  and arms are still thinner than his.
- Sliders. Names the shaper does not have are ignored without a message (`measure-upperarm-circ`,
  `measure-thigh-circ`, `l-upperleg-fat`); a variable with no effect makes `x_scale='jac'` stop the fit at once, so
  scales are fixed.
- Feet. Without kit boots the scan's feet are not where the body's are after un-posing; the scan is stretched below the
  knee to the floor. Limit: the shoes are stretched and the toes of the body show.
- Sleeves. Selection is relative to the fitted shoulder and wrist.

Not carried over:
- The scan of the shirt sleeves is torn fragments in this case; they are not rebuilt.
- Face. The face fit is a setting per character: the low-resolution measure the first character needed misreads his face (54 px for a 77 px face) and drove the sliders to any bound, so his settings skip it and its capture gain. With that, his head is within 3% of the photo's in width and height. Head scale beyond the sliders' range is not available; extrapolating to +4 distorts the face.
- Hair, braid and kit-boot stages are switched off by his settings; the stages that depend on them are untested for him.
