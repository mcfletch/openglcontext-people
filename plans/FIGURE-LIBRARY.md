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

Corpus: 17 characters from the local FLUX service plus the redhead (`experiments/clothes_reduce/corpus/`, built by `corpus.py`, gitignored), including
muscular, heavy, child, dress, robe, apron and sleeveless garments. `pipeline.py NAME [attributes reduce fit worn sleeves dress evaluate]` runs the stages for one;
`scoreboard.py` tabulates them. `driver.py` is the vision-language correction loop (see the README); it has run against the live model for one figure
with the stages stubbed, and a full session with reruns is not yet made.

Measured on the corpus (2026-11-14):

- Reduction: every character reduces to 1500 triangles with overlap 0.91 to 0.96 against the scan and the 95th-percentile depth error under 0.1.
- Gender: the fit's cost chose the character's gender for 12 of 18 and the silhouette overlap for 10 of 18; a vision-language model shown the front view
  chose it for 18 of 18 and gives the age group (`attributes.py`), which the fit stage takes as fixed.
- Audit (before the changes below): 16 of 18 dressed figures passed every check (`audit.py`).
- Silhouette overlap with the person photograph: 0.73 to 0.91 front, 0.75 to 0.91 back, from 0.5 to 0.8 before the foreground masks were fitted.
- The defects the audit found and the changes that closed them: texture seams opened by per-vertex push-out and unposing (loose pieces in 14 of 18);
  garment vertices bound to a hand or to an arm folded across the chest (stretched triangles in 11 of 18); a sleeve finder growing down a torso on
  garments with short or no sleeves; an old sleeve-snapping step moving cloth in the arm's region on garments with no sleeves.
- The foreground masks of the person photographs missed pale garments and included floor and wall shadows; `photo.foreground` fits the backdrop and
  drops pixels that are the backdrop scaled by one factor.

A contact sheet (`contact.py`: the photograph and the textured `figure.glb` from the front, back and side, one row per character) shows what the audit
does not. The audit passed 16 of 18 figures while skin showed through the cloth over up to 22% of its area and sleeves were black tubes the photograph did
not show. Changes made from the sheets (2026-11-14):

- `collide.clear_body` pushes cloth out of the body where a body vertex lies between the cloth's vertices; `showing.py` measures skin showing through cloth
  (front and back, now 2% to 6% where it was up to 22%) and `evaluate`, the scoreboard and the driver's ranking carry it.
- `audit.far_cloth` flags vertices more than 30 cm from the body; a sleeve vertex set found by regrowing a sleeve on the rebuilt garment bound leg cloth
  to the arm and threw boots and trouser legs across the figure, which no earlier check saw.
- Sleeves: `arm_masks` finds short and loose sleeves from the fitted arm; `arms.py` reads the person photograph along each fitted arm, laid onto the photograph
  with an image-space alignment, and cuts a scan sleeve to the length the photograph shows covered or leaves it off a bare arm. A side is not read where
  the hand is not a skin colour, too little of the arm lands on the person, or the scan's sleeve is itself skin-coloured (tan buckskin, a khaki shirt).

Still wrong on the sheets: sleeves on arms that cannot be read (boy, northman, scholar, healer keep the scan's sleeves), black shoulder patches on runner, the
back texture of figures whose sheet has no clear back view (fighter), shoes detached from the feet (baker), hip cutouts on a heavy body under a narrow scan
(baker), slit skirts (dancer), and every figure has the same bald head.

Not done: 1 (stage contract, partly: stages are subprocesses with JSON results), 3 (garment divided by skeleton rather than by nearest-vertex binding
with repair), and the face, hair and head texture. The audit does not measure how a figure looks; silhouette overlap is the remaining measure of fit quality.
