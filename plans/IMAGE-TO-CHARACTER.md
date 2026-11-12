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
   UV seams; close loops under 0.3 m; drop fragments and boundary slivers; smooth the boundary.
4. Retopologise. Decimate on geometry alone (`opengl_decimate`), unwrap the result with `xatlas`. Decimating with the
   scan's own atlas kept leaves hundreds of small charts and the bake cannot fill them.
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

- The photo's lighting is in the colour and the relief.
- The face geometry is MakeHuman's; the likeness is in the features, not the bone structure.
- The scan's edges at hems and sides are as the scan has them after cleaning; large missing areas are not rebuilt.
- One character; the segmentation prompts and classes are written for this outfit.
- Not an engine module: scripts, with the garment normal picture the only change to the engine.
