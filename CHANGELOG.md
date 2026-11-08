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
- `opengl-people`, `opengl-people-fetch` and `oglc-people-editor`.
