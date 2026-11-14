# Hand-off: figures from photographs (2026-11-14)

Where the figure library stands after the session of 2026-11-14, and what to do next. The design background is `FIGURE-LIBRARY.md`; the older scan
pipeline is `experiments/clothes_reduce/README.md`.

## What changed direction

The scan pipeline (`experiments/clothes_reduce`: garment scan from the FLUX/TRELLIS service, carried onto a fitted body) was judged a dead end and is
left as it is. Its garment scan is made from a clothes-only edit of the person's image, so it can contain a shirt or sleeves the person is not wearing
(a shirtless man got a shirt), and per-vertex carrying onto a heavy or muscular body tears it. Nothing in it is deleted; its audit, `collide.py`,
`showing.py` and `contact.py` are still used.

The replacement is `experiments/photo_figure/` (README there): a MakeHuman body fitted to the person photograph's silhouettes, the photographs
projected onto the body's UV atlas, and a lofted shell for skirts and robes. Nothing is carried over from a scan. It is committed (a614209, 0dc494f)
and produces recognisable figures for all 18 corpus characters, including the heavy and muscular ones.

## State of the code

    python experiments/photo_figure/photo_figure.py NAME [--size 2048] [--build heavy]     (about 30 s at 1024)
        reads  experiments/clothes_reduce/corpus/NAME/person.png and work/attributes.json
        writes experiments/clothes_reduce/corpus/NAME/work/photo_figure.glb
    python experiments/clothes_reduce/contact.py OUT.png [NAMES] --glb photo_figure.glb     one row per character: photograph, front, back, side

Run all 18 in parallel with `ls corpus | xargs -P 9 -I{} sh -c 'python photo_figure.py {} --size 1024'` (EGL, software GL, no GPU needed).
`attributes.json` comes from `python pipeline.py NAME attributes` (the vision-language model on the Ollama host 192.168.15.65 gives gender, age, hair
style and colour, and build). Use `/workspaces/OpenGL-dev/.venv/bin/python`; tests are `PYTHONPATH=../clothes_reduce python -m pytest -q` in
`photo_figure` (22 pass) and in `clothes_reduce` (about 100 pass).

## What is good

Bodies fit the photographs (silhouette overlap 0.73 to 0.87); bare chests stay bare; faces, hair, belts, buckles and trouser seams come from the
photograph; no jagged pieces; no sleeves where none exist. Heavy (innkeeper, baker, farmer), muscular (fighter, guard, smith) and a child (boy) are right.

## What is wrong, in the order to fix it

1. Skirt and robe shells (`loft.py`) are boxy (smoothing and the opening ramp were tried; starting the shell higher, at the waist, makes wide robe sleeves that
   merge with the torso in the silhouette add wings, which a cap on the half-width would stop). They have to cover the rest-pose legs, which are apart, so they bulge below the hips and have a hard
   top edge; the texture is correct (mapped by position across the cloth) but the silhouette is not. Make the top rings hug the body for longer, narrow
   the rings toward the photograph's width as far as the rest legs allow, and round the cross-section. Long coats (northman) and an apron over trousers
   (innkeeper) also get a shell; whether that is right needs a decision.
2. Legs on muscular builds (forge, guard) are still heavy-calved. Weight and muscle are now fitted from the rows above the hips only (`fit(upper=...)`), which
   fixed ranger and merchant; forge and guard keep muscle 0.88 because their torsos ask for it. The calf bulge is the MakeHuman muscle slider; limit it
   per region or cap the muscle slider for the legs.
3. A character photographed from the front only gets its back from the image service: `python experiments/photo_figure/more_views.py NAME --back` (see below). Done for
   fighter (the only single-view character in the corpus); the back is now textured from a generated rear view.
4. Side views (`more_views.py NAME --side`, done for all 18) give the body its depth and paint the sides and face profiles; the shell takes its depth and
   middle from the side silhouette (`loft.profile(side=...)`). The generated side picture invents detail the front does not have (a belt on the dancer,
   boots on a barefoot figure), so it is a fallback view in `project.bake`: it counts only where the front and back see a texel obliquely or not at all.
   Open: the side silhouette includes the arms, which the generator poses differently from the front; the stride in a walking side pose is not fitted.
5. Face detail is low (the photograph's face is a few hundred pixels): projecting at 2048 and from a closer crop of the head would help; eyes show dark
   marks on some faces.
6. Hands, fingers and shoes are flat; the soles and any part no view sees take the nearest texel's colour.
7. No LOD, no animation test: the figure is the MakeHuman body at its default level in rest pose with its own rig; the skirt is bound with
   `lib.scan_holds` (both legs below the hips) and has not been animated.
8. Documentation: `experiments/photo_figure/README.md` exists; `FIGURE-LIBRARY.md` still describes the scan pipeline as the plan and should say
   this replaced it once the above are settled.

## The FLUX service (asking it for a missing image)

`flux-server/` runs on the host, port 8000 (`./run.sh`; the user starts it). From the container it answers at `http://172.17.0.1:8000` (or
192.168.15.65:8000), not at `localhost`; check with `curl -s http://172.17.0.1:8000/health`. Image edit: `POST /v1/images/edits` multipart with
`image[]=@file.png`, `prompt`, `size=1024x1024`, `seed`; the response is JSON with `data[0].b64_json`; an edit takes about 20 s.

`experiments/photo_figure/more_views.py NAME --back` sends `corpus/NAME/person.png` with the rear-view prompt, writes `person-back.png`, keeps the original as
`person-front-only.png` and replaces `person.png` with the 1216 by 832 two-view sheet (front left, back right) that `photo_figure.sheet_views` reads. `--side`
writes `person-side.png` (profile facing right, arms relaxed), which `photo_figure` adds as a third view (`silhouette.py` has the `side` camera at -x). One
request at a time: an earlier host crash (see the memory note on GPU experiments) was a GPU load. 
## Memory notes worth reading

`figure-review-needs-textured-contact-sheets` (judge on the sheets, not on numbers), `gpu-experiments-can-take-down-the-desktop`,
`figure-pipeline-generalisation-2026-11-14`.
