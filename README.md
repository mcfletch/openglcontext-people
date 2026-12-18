# openglcontext-people

Human figures for games. A body is MakeHuman's base mesh shaped by sliders (age, gender, muscle,
weight, height, ancestry and 32 detail targets), dressed with MakeHuman garments fitted to that
body, skinned to a VRM-named skeleton and written as a skinned glTF that OpenGLContext loads as a
`CharacterModel` with its animation clips.

The data is MakeHuman's, released CC0 1.0. MPFB's Python is GPL-3.0 and is neither read nor run.
The design, with the population sampler, the clothing rules and the milestones, is
[openglcontext/plans/PEOPLE-GENERATION.md](../openglcontext/plans/PEOPLE-GENERATION.md).

## Install and run

```bash
pip install openglcontext-people[engine]
oglc-people-fetch                    # once: about 75 MB of CC0 MakeHuman data into the cache directory
oglc-people-editor                   # sliders on the left, the dressed, animated figure on the right
oglc-people-editor --set gender=1,age=0.8,outfit=male_elegantsuit01,clip=Walk_Loop
oglc-people person.glb --set gender=0,outfit=female_casualsuit02
oglc-view person.glb --animation Walk_Loop
```

Shaping, dressing, skinning and export need NumPy and Pillow. The `engine` extra adds
OpenGLContext, which retargets the animation clips and runs the editor.

Two archives are read besides the fetched data:

- `makehuman_system_assets_cc0.zip`: skins, hair, clothes, shoes and hats. It is read from the user
  cache directory (`~/.cache/openglcontext-people/` on Linux), else from the workspace's
  `blender-asset-packs/`. `--pack` names another.
- Further CC0 asset packs named in `clothing.EXTRA_PACKS` (`shoes01_cc0.zip`), found in the same two places.
  A garment's licence is the one in its own `.mhclo` header; `Garment.load` raises `LicenceError` for a
  file that is not CC0, whatever the pack's download page says.
- The Quaternius Universal Animation Library clips, `grass-clumps/ual/male_character_ual.glb` in the
  workspace, retargeted by `grass-clumps/retarget.py`.

## The editor

Left drag turns the figure; the wheel zooms; the camera re-frames when the height changes. The
tabs are Basics (macro sliders and ancestry), Head, Face, Chest (breast size and firmness, and the
shape of the breasts and nipples), Hips (gluteus size, projection and depth, hip and waist height,
hip spread), Body, Outfit (a preset, then hair, top, bottom, one-piece outfit, over-garment, shoes, hat, eye colour and the level of detail) and Animation (clip,
playing, speed). Turntable spins the figure; Reset returns
every slider to its default; Export .glb writes `person.glb` in the working directory.

`--set name=value,...` starts from values; the names are the slider keys in
`editor/controls.py` (`nose_hump_decr_incr=0.8`, `hair=long01`, `clip=Sprint_Loop`). `--page`,
`--zoom`, `--focus` and `--turn` choose the tab and the camera.

## Modules

| Module | Job |
|---|---|
| `bodyshape` | Reads the `hm08` base mesh and MakeHuman targets and applies them in NumPy. The macro scheme comes from `macro.json`, the detail scheme from `target.json`. No GL |
| `clothing` | Reads `.mhclo` garments and hair: each vertex bound to three base-mesh vertices with weights and an offset, scaled by the body's own dimensions. `fit(positions)` is a gather and a sum. Also the body vertices a garment hides |
| `rigging` | MakeHuman's `game_engine` rig as VRM-named bones with identity rest rotations; joints are the centres of helper vertex groups, so they follow the shape. Skin weights from the rig's weights file, garments' weights blended from the vertices they are bound to. CPU skinning |
| `clips` | Keyed rotations and translations per bone, sampled for any body; the hips' travel is scaled by the ratio of hip heights |
| `motion` | The 43 Quaternius clips retargeted onto the rig once, and cached as `.npz`. Needs the engine |
| `figure` | A shaped, dressed, posed figure as arrays: parts with rest positions, normals, influences and triangles. No GL |
| `tailoring` | Changes a garment to order: `cut_at` trims it at a height (vertices above the plane are moved onto it, so the rim is clean), `bind_points` and `attachment` bind geometry made on the neutral body to the base mesh through a garment's own anchors, `tube` and `lace_up` make cords and laces |
| `wardrobe` | Recipes: `Boots` takes a base boot from the packs, cuts it to a named height, tints its leather and laces it. `catalogue` lists the pack's garments and the recipes whose base boot is installed |
| `lod` | Levels of detail: a triangle budget for a whole figure (`high` 10,000, `medium` 1,000), shared between its parts by surface area and importance, each part reduced with `opengl_decimate` and bound back to the base mesh through the surface it replaces |
| `layering` | What a garment worn over another hides of it: boots over trousers, a hat over hair, cloth over skin. A garment is trimmed where the one over it lies against it, and the cut edge is stitched to the open edge of the covering garment (a boot's rim, a lapel) or to the skin, so no gap shows. Skin is hidden where cloth encloses it and drawn where nothing does |
| `rays` | Rays against triangles on a grid: which rays leave a surface through cloth, and every crossing along them |
| `wardrobe` (fabrics) | `Dyed` recipes put a garment of the pack in plain woven cloth (`materials.FABRICS`: linen, wool, cotton, canvas, knit, silk; `DYES`: undyed, bleached, madder, woad, weld, walnut, lichen and others) in place of its own print. `OUTFITS` are named sets of garments by slot |
| `materials` | How a garment is shaded: matte hair with a soft sheen, glossy eyes, cloth by its file's shininess |
| `skins` | Skin pictures by age band, dominant ancestry and gender; shorts and a chest band painted into the skin of an unclothed figure |
| `export` | A figure as a skinned `.glb` with its textures and clips |
| `generate` | `oglc-people`: the same figure as a file, with no window |
| `data` | `oglc-people-fetch`: sparse checkout of MPFB's data directories (targets, base mesh, rigs) |
| `editor` | `oglc-people-editor`: a non-modal side panel built from a node's fields, and a `PBRMesh` per part rewritten with `set_vertices` |

## Measured

AMD integrated GPU, hidden GLFW window.

| Step | Time |
|---|---|
| Shape the body, targets cached | 4.5 ms |
| Skin body, eyes, hair, outfit and shoes | 5 ms (about 20 ms while the preload thread runs) |
| Retarget all 43 clips | 0.4 s, cached |
| Read one target not yet cached | about 40 ms |
| Read all 348 macro targets | 1.9 s, 200 MB |
| Read one skin (4 MB PNG, resize to 1,024) | about 150 ms |
| Load one garment with its texture | about 100 ms |
| Export a dressed figure with 43 clips | 0.5 s, 8 MB |

## Limits

- Muscle runs from 0 to 1 on the slider, and past MakeHuman's maximum at the top: the slider's upper half
  maps to 0.5 to 1.5 of the macro, because the macro's own maximum is a lean, defined look and not a bulky one.
  Beyond 1.5 the surface tears. The macro changes the chest and belly most, so the slider also applies the arm, shoulder, leg and back
  muscle targets, at 1.3 times the macro's distance from its middle (`bodyshape.MUSCLE_DETAIL_GAIN`).
- Breast size and firmness apply to a body in proportion to how female it is; a male body ignores them. The
  breast, nipple, gluteus and hip sliders apply to every body.
- The three ancestry sliders add up to one: moving one moves the others in proportion. The shape blends the
  three ancestries' targets, and the skin picture blends their skins in steps of 5%. The skin switches from
  female to male at gender 0.5.
- Height 0 to 1 spans 1.37 m to 2.44 m for an adult man; the slider is unitless.
- The three ancestry sliders are independent and normalised behind the scenes.
- A garment hides body triangles that have a deleted vertex, which leaves thin skin lines at some hems
  and at the neck.
- Peasant garb: `--set preset=peasant_man` (or `farmhand`, `shepherd`, `peasant_woman`, `village_woman`, `townswoman`,
  `monk`, `barmaid`, `pirate`, `thief`, `smith`, `baker`, `shepherdess`, `man_at_arms`, `sentry`). A slot named after the preset overrides it. Each garment of a preset is a `Dyed` recipe or a
  pack garment (CC0, or CC-BY with its credit in the exported file).
- Armour tubes follow the limb they are made on; a skirt worn with greaves is trimmed where the greave stands through it, and armour does not
  articulate with the pose beyond what the bones give it.
- Generated hair is made at `high` only; at `medium` it is not drawn and the skin under it takes its colour, so its length is lost.
  A hat trims the cards under it but not the cap, which stands 10 mm off the skull.
- Under a vest the shirt is trimmed along the vest's edges, which leaves a toothed hem where the shirt shows below it. Trimming works on whole
  triangles, so the edge is as fine as the garment's own triangles.
- Aprons hang from the hips and below that move with the legs, as a skirt does; a leg swung far forward can still come through the cloth, since
  the cloth follows both legs equally across the middle.
- Hair is MakeHuman's hair meshes: bob01 has 8,474 triangles and braid01 5,518, and they fall apart under reduction, so at `high` hair
  is reduced only to 4 mm of deviation. At `medium` it is not drawn: the skin under it is painted in its colour, and its length
  is lost.
- The retargeted clips hold the trunk bones to the library's own turn from rest. `Idle_Loop` still turns the pelvis 14 degrees
  and leans the trunk 12 degrees against the library's 7.
- The unclothed figure's swimwear is painted into the skin only when no outfit is worn.
- Laces are bound to the nearest boot vertex, so on a body very unlike the one a recipe is built on (a
  child, say) they drift from the leather by a centimetre or two.
- Foot contact on bodies with other leg lengths is not measured; `oglc-gait` measures it.
- Sliders at the extremes of the detail range distort the mesh.
- Painted swimwear: a figure with nothing worn has trunks (male skin) or trunks and a top (female skin) painted
  into its skin picture, with a jagged edge.
- The editor has no undo, save, presets or randomise.
