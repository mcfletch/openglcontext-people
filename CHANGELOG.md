# Changelog

## Unreleased

- Body shaping from MakeHuman macro and detail targets; garments, hair, shoes and hats fitted from `.mhclo` bindings.
- The `game_engine` rig as VRM bones, with joints that follow the shape; CPU skinning.
- 43 Quaternius clips retargeted once and played on any shape.
- Skinned glTF export that loads as a `CharacterModel`.
- Licence read from each garment's header: CC0 and CC-BY accepted, anything else refused; CC-BY credits in the glTF `asset.copyright`.
- `tailoring` and `wardrobe`: boots cut to a height, tinted and laced (`boots_calf_laced`).
- Levels of detail `high` (10,000 triangles) and `medium` (1,000) for a whole figure; a Detail control in the editor and `detail=` in the generator.
- Layering: trousers are trimmed under boots and hair under a hat.
- Breast size and firmness, breast, nipple, gluteus and hip sliders; a longer muscle range; linked ancestry sliders and blended skins.
- Swimwear paint: the top only on female skins.
- Eyes: the pack's eyeballs with an iris picture in nine colours (`eyes=`), in place of the base mesh's helper eyes.
- Hair: matte with a sheen, lifted 3 mm off the scalp, reduced only to a deviation limit at `high`, painted on the scalp at `medium`.
- Trousers tucked into boots are bridged to the skin below the boot's rim.
- Retargeting holds the trunk bones to the library's turn from rest.
- Swimwear is painted only when no outfit is worn.
- `opengl-people`, `opengl-people-fetch` and `oglc-people-editor`.
