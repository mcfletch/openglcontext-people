# Changelog

## Unreleased

- Body shaping from MakeHuman macro and detail targets; garments, hair, shoes and hats fitted from `.mhclo` bindings.
- The `game_engine` rig as VRM bones, with joints that follow the shape; CPU skinning.
- 43 Quaternius clips retargeted once and played on any shape.
- Skinned glTF export that loads as a `CharacterModel`.
- Licence read from each garment's header: CC0 and CC-BY accepted, anything else refused; CC-BY credits in the glTF `asset.copyright`.
- `tailoring` and `wardrobe`: boots cut to a height, tinted and laced (`boots_calf_laced`).
- Levels of detail `high` (10,000 triangles) and `medium` (1,000) for a whole figure; a Detail control in the editor and `detail=` in the generator.
- Layering: trousers are trimmed under boots and hair under a hat; a garment is trimmed along the open edges of the one over it, wherever those
  run (rims, lapels, straps, necklines), and the cut edge is stitched to that open edge, or to the skin, so the surface stays solid.
- Breast size and firmness, breast, nipple, gluteus and hip sliders; a longer muscle range; linked ancestry sliders and blended skins.
- Swimwear paint: the top only on female skins.
- Eyes: the pack's eyeballs with an iris picture in nine colours (`eyes=`), in place of the base mesh's helper eyes.
- Hair: matte with a sheen, lifted 3 mm off the scalp, reduced only to a deviation limit at `high`, painted on the scalp at `medium`.
- Retargeting holds the trunk bones to the library's turn from rest.
- Swimwear is painted only when no outfit is worn.
- Peasant garb: top, bottom and over slots; plain woven fabrics and period dyes (`Dyed` recipes); eight outfit presets; a Preset control and `preset=`.
- Leather ankle boots, tunics, skirts, shifts, blouse, apron, coat, cap, beanie and trousers in dyed cloth from the CC0 and CC-BY packs.
- Underwear is painted into the skin only where nothing is worn over it, top and shorts apart.
- Aprons made from the body (`apron_bib_*`, `apron_smith_*`, `apron_waist_*`): a grid of 14 by 9 vertices at `high`, 6 by 5 at
  `medium`, with neck and waist straps; cloth that hangs moves with the hips where it starts and with the legs below, changing from the left leg
  to the right across the middle.
- Lace-up blouses (`laceup_*`), balloon pantaloons (`pantaloons_*`) and sleeveless vests in fleece, leather and wool (`vest_*`).
- Skin is hidden only where cloth encloses it within 8 cm (`layering.covered_skin`, by rays out from the skin in a cone of directions), and also where
  a garment lists it and cloth is in front of it; skin with no cloth over it, a neck under a hood or a chest in a vest's opening, is drawn.
- A top is worn over a bottom, so a sweater covers the waist of the trousers.
- The muscle slider also drives the arm, shoulder, leg and back muscle targets.
- Fisherman's sweaters in neutral wool (`sweater_wool_*`); the flat cap and the `bodice_*` and `camisole` tops are not offered.
- Presets `barmaid`, `pirate`, `thief`, `smith`, `baker` and `shepherdess`; `shepherd` wears a fleece vest.
- `tailoring.cut_below` cuts a garment off at a height with a level hem.
- Plate armour (`openglcontext_people.armour`): bracers, pauldrons, greaves, gorget and cuirass, alone or as `fragments` and `plate` kits, in steel, iron
  and bronze (`over=armour_<kit>_<metal>`); presets `man_at_arms` and `sentry`. Metals are drawn metallic in the editor and the exported glTF.
- Generated hair (`openglcontext_people.hair`): `flowing`, `flowing_long`, `pigtails`, `pigtails_low`, `coiled_braids`, `crown_braid` and
  `plait`, each in black, brown, blonde, red and grey, as `hair=<style>_<colour>`. A scalp cap, alpha-cut ribbon cards and braided
  ropes on one strand picture, measured from the head they are made for and bound to the scalp where each lock grows.
- Cloth past the hem of a garment worn over it is not hidden under it.
- The body takes the triangles the other parts leave of a level's budget.
- `oglc-people`, `oglc-people-fetch` and `oglc-people-editor`.
- Panels of cloth (aprons) are drawn from both sides: `Garment.double_sided`, written to the glTF material and honoured by the editor.
- A garment can carry a tangent-space normal picture: `Garment.normal`, written to the glTF material as `normalTexture`.
