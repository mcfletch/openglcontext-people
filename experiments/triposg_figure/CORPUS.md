# Corpus results, 2026-11-15

The 18 corpus characters through `run_corpus.py` at depth 9, 20 steps, chunk 100000, reduced to 12 000 faces. Outputs are in
`clothes_reduce/corpus/NAME/work/triposg/` (gitignored): `front.png`, `raw.glb`, `figure.glb`, `result.json`, `sheet.png`.

Open edges are counted with vertices at one position taken as one. Most of what remains is the hem of a skirt or coat.

| Character | Raw faces | Faces | Open loops | Open length (model units) |
|---|---:|---:|---:|---:|
| archer | 647,118 | 12,000 | 9 | 2.9 |
| baker | 1,064,468 | 11,999 | 12 | 13.3 |
| boy | 621,996 | 12,000 | 7 | 3.9 |
| dancer | 955,422 | 12,000 | 21 | 15.6 |
| farmer | 675,728 | 12,000 | 0 | 0.0 |
| fighter | 651,786 | 11,999 | 1 | 0.2 |
| forge | 660,794 | 12,000 | 0 | 0.0 |
| guard | 584,212 | 12,000 | 0 | 0.0 |
| healer | 910,680 | 12,000 | 5 | 5.0 |
| innkeeper | 759,832 | 11,999 | 1 | 1.8 |
| merchant | 806,122 | 11,999 | 7 | 6.1 |
| northman | 922,088 | 11,999 | 9 | 4.0 |
| ranger | 686,820 | 11,999 | 17 | 2.6 |
| redhead | 783,082 | 12,000 | 15 | 5.5 |
| runner | 439,916 | 12,000 | 0 | 0.0 |
| scholar | 692,090 | 11,999 | 1 | 2.1 |
| smith | 598,034 | 12,000 | 0 | 0.0 |
| traveller | 605,408 | 12,000 | 0 | 0.0 |

## The fighter's missing mail shirt

The generator was given a picture with no mail sleeves. The mask `photo.foreground` (colour difference from the backdrop)
counts a pixel that is the backdrop colour scaled evenly in every channel as shadow, and the fighter's grey chain mail on a grey wall is
that. The result had a hollow shoulder under the vest and 44 open loops (13.7 m of open edge); four seeds gave the same
cavity. With the figure cut out by a rembg model (`u2net_human_seg`) the shoulder, chest and arm are continuous, and
the open edge is 1 loop of 0.2 m.

The old mask was also wrong on 12 of the 18 characters: the innkeeper's white sleeve, wall left inside the northman's cloak,
feet, collars and the edges of the redhead's skirt. All 18 above were regenerated from model-cut pictures.

The flux-server cuts a photograph out itself (`matte` option, commit 50a8836 of flux-server). A daemon started before that
commit refuses a picture without alpha; until it is restarted, cut the photograph out with
`rembg.remove(photo, session=rembg.new_session('u2net_human_seg'))` and send the RGBA result.

## Sample

`samples/fighter_12k.glb` is the corrected fighter at 12 000 faces, kept in the repository because `corpus/` is gitignored.
It is the output of `run_corpus.py fighter`; open it with `oglc-view samples/fighter_12k.glb`.

## Textured figures with grafted heads

`graft_head.py` models each head from its restored picture and joins it to the body at the neck (README, "A head modelled from the head's picture").
17 of 18 characters take a grafted head; the forge's helmeted head does not register to the body (mean distance 0.045 of the figure's height against
a limit of 0.01) and keeps the body model's head. Front and back photographs against the textured figures (`evaluate_bake.py`): mean CIE Lab
difference 1.5 to 4.0, under 8 per cent of pixels over 15.

Visible on the face close-ups: creases and flaps in the generated mesh of a shaved head (innkeeper, scholar) that show as dark marks, hair on the cheek
where the generated mesh has hair surface the picture does not (ranger, traveller), and the redhead's cut, which crosses her hair and a collar in four
loops (two closed by fans).

## Known defects

- Hems of skirts and coats keep small ragged bits (dancer, baker, redhead).
- The generator fuses fingers, and a hand has no finger topology; the plan replaces the hands.
- A gap in a garment shell shows the empty inside; the plan keeps a fitted body under the clothes.
