# Figure from a photograph

A figure made from a person's photograph alone: a MakeHuman body fitted to the silhouettes, painted from the photographs. Nothing is carried over from a
garment scan, so what the figure wears is what the photograph shows, on any build.

    python photo_figure.py NAME [--size 2048] [--build heavy]        corpus/NAME/work/photo_figure.glb

It reads the character's `person.png` (front view, and back view where the sheet has two; `person-side.png` beside it adds a side view) and `work/attributes.json` (gender, age and build from
`clothes_reduce/attributes.py`, which asks a vision-language model).

- `more_views.py` - for a character photographed from the front only, asks the image service for the rear view (`python more_views.py NAME --back`) and
  joins the two as the two-view sheet `person.png`; the single view is kept as `person-front-only.png`. `--side` writes `person-side.png`, the figure in
  profile facing the right, which `photo_figure` reads as a third view: its silhouette gives the body its depth (belly, chest, seat) and its pixels paint
  the sides. The service is `http://172.17.0.1:8000` or `$FLUX_URL` (`--url`).
- `silhouette.py` - a `Camera` (pixels per metre, the column of the figure's middle, the row of its feet) that stands a body in the person's mask, and the
  GL rasteriser that draws the body in that camera's pixels.
- `bodyfit.py` - searches weight, muscle, seven proportion details and a rotation vector for each limb bone for the lowest `Views.loss`: one minus the
  silhouette overlap plus the mean distance of the mismatched pixels to the other silhouette's edge (a thin arm that misses the person's arm overlaps
  nothing whichever way it moves; the distance says which way to go). Each limb chain is first tried at a grid of angles, then a coordinate search refines.
  `BUILDS` limits weight and muscle by the reported build, because loose clothes widen a silhouette without a wider body.
- `project.py` - paints the atlas. Each texel is a point on the posed body; a view that sees it (it is the nearest surface along the line of sight and
  faces the camera) gives the photograph's pixel there, weighted by how squarely it faces; texels no view sees take the nearest seen texel.
- `test_*.py` - the camera, the search and the projection, on synthetic bodies.

The figure is exported in the body's rest pose with its own rig and weights; the fitted pose is used only to look up colours.
