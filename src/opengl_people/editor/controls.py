"""The sliders of the people editor, as the fields of one node.

A node's fields are what ``OpenGLContext.ui.generate.page_for`` builds a page
from, and the ``UI_HINTS`` beside them say how each is presented. The engine's
character customiser would declare its fields the same way, so this module
holds no widget code: a page is whatever ``page_for`` makes of a subset of the
fields.
"""

from __future__ import annotations

from vrml import field, node

from ..bodyshape import DETAILS, Macros, rebalance_ancestry
from ..clothing import EYE_COLOURS, SLOTS
from ..lod import LEVELS
from ..wardrobe import OUTFITS, catalogue

__all__ = ['PersonControls', 'PAGES']

#: Page name -> the fields it shows, in order.
PAGES: dict[str, list[str]] = {
    'Basics': ['gender', 'age', 'height', 'weight', 'muscle', 'proportions', 'african', 'asian', 'caucasian'],
    **{name: [detail.key for detail in details] for name, details in DETAILS.items()},
    'Outfit': ['preset', *SLOTS, 'eyes', 'detail'],
    'Animation': ['clip', 'playing', 'speed'],
}

PAGES['Chest'] = ['cupsize', 'firmness', *PAGES['Chest']]

#: The slots a preset fills; hair and eyes are the person's own.
OUTFIT_SLOTS = ('top', 'bottom', 'outfit', 'over', 'shoes', 'hat')

#: What the figure can wear: slot -> options.
OUTFIT = catalogue()

_MACRO_HINTS = {
    'gender': ('Gender', 0.0, 1.0),
    'age': ('Age', 0.0, 1.0),
    'height': ('Height', 0.0, 1.0),
    'weight': ('Weight', 0.0, 1.0),
    'muscle': ('Muscle', 0.0, 1.0),
    'proportions': ('Proportions', 0.0, 1.0),
    'african': ('Ancestry: African', 0.0, 1.0),
    'asian': ('Ancestry: Asian', 0.0, 1.0),
    'caucasian': ('Ancestry: Caucasian', 0.0, 1.0),
    'cupsize': ('Breast size', 0.0, 1.0),
    'firmness': ('Breast firmness', 0.0, 1.0),
}


def _declare() -> dict:
    """The class body of PersonControls: a field and a hint for each slider."""
    body: dict = {'PROTO': 'PersonControls'}
    hints: dict = {}
    defaults = Macros()
    for name in Macros.names():
        body[name] = field.newField(name, 'SFFloat', 1, float(getattr(defaults, name)))
        label, low, high = _MACRO_HINTS[name]
        hints[name] = {'label': label, 'minimum': low, 'maximum': high, 'step': 0.01}
    for details in DETAILS.values():
        for detail in details:
            body[detail.key] = field.newField(detail.key, 'SFFloat', 1, 0.0)
            hints[detail.key] = {'label': detail.label, 'minimum': -1.0, 'maximum': 1.0, 'step': 0.02}
    body['turntable'] = field.newField('turntable', 'SFBool', 1, False)
    hints['turntable'] = {'label': 'Turntable'}
    for slot, options in OUTFIT.items():
        body[slot] = field.newField(slot, 'SFString', 1, 'none')
        hints[slot] = {
            'label': slot.capitalize(),
            'options': options,
            'optionLabels': [name.replace('_', ' ') for name in options],
        }
    body['preset'] = field.newField('preset', 'SFString', 1, 'none')
    hints['preset'] = {
        'label': 'Outfit preset',
        'options': ['none', *OUTFITS],
        'optionLabels': ['none', *[name.replace('_', ' ') for name in OUTFITS]],
    }
    body['eyes'] = field.newField('eyes', 'SFString', 1, 'brown')
    hints['eyes'] = {'label': 'Eyes', 'options': list(EYE_COLOURS), 'optionLabels': list(EYE_COLOURS)}
    body['detail'] = field.newField('detail', 'SFString', 1, 'high')
    hints['detail'] = {
        'label': 'Detail',
        'options': [*LEVELS, 'full'],
        'optionLabels': ['%s (%s triangles)' % (name, format(size, ',')) for name, size in LEVELS.items()]
        + ['full'],
    }
    body['clip'] = field.newField('clip', 'SFString', 1, 'Idle_Loop')
    hints['clip'] = {'label': 'Clip', 'options': ['Idle_Loop']}
    body['playing'] = field.newField('playing', 'SFBool', 1, True)
    hints['playing'] = {'label': 'Playing'}
    body['speed'] = field.newField('speed', 'SFFloat', 1, 1.0)
    hints['speed'] = {'label': 'Speed', 'minimum': 0.0, 'maximum': 2.0, 'step': 0.05}
    body['UI_HINTS'] = hints
    return body


class _Base(node.Node):
    """Reads the sliders back as the shaper's arguments."""

    #: A key of ``lod.LEVELS`` or ``full``; declared as a field below.
    detail: str
    eyes: str
    preset: str

    def macros(self) -> Macros:
        return Macros.from_sliders({name: float(getattr(self, name)) for name in Macros.names()})

    def details(self) -> dict[str, float]:
        return {
            detail.category: float(getattr(self, detail.key))
            for details in DETAILS.values()
            for detail in details
        }

    def signature(self) -> tuple:
        """Everything the shape depends on, to tell whether it changed."""
        return (
            tuple(getattr(self, name) for name in Macros.names()),
            tuple(getattr(self, detail.key) for details in DETAILS.values() for detail in details),
        )

    def looks(self) -> dict[str, str]:
        """What is worn, by slot."""
        return {**{slot: str(getattr(self, slot)) for slot in SLOTS}, 'eyes': str(self.eyes)}

    def settle_ancestry(self) -> None:
        """Keep the three ancestry sliders adding up to one: the others give way to the one just moved."""
        names = ('african', 'asian', 'caucasian')
        current = {name: float(getattr(self, name)) for name in names}
        previous = self.__dict__.get('_ancestry') or Macros().ancestry()
        settled = rebalance_ancestry(previous, current)
        for name in names:
            if abs(current[name] - settled[name]) > 1e-9:
                setattr(self, name, settled[name])
        self.__dict__['_ancestry'] = settled

    def settle_preset(self) -> None:
        """When the preset has been changed, put its garments in the slots, the rest bare."""
        chosen = str(self.preset)
        if chosen == self.__dict__.get('_preset', 'none'):
            return
        self.__dict__['_preset'] = chosen
        if chosen in OUTFITS:
            for slot in OUTFIT_SLOTS:
                setattr(self, slot, OUTFITS[chosen].get(slot, 'none'))

    def level(self) -> str | None:
        """The level of detail to dress the figure at, or ``None`` for every part at full resolution."""
        return None if str(self.detail) == 'full' else str(self.detail)

    def reset(self) -> None:
        defaults = Macros()
        for name in Macros.names():
            setattr(self, name, float(getattr(defaults, name)))
        for details in DETAILS.values():
            for detail in details:
                setattr(self, detail.key, 0.0)
        self.__dict__['_ancestry'] = defaults.ancestry()


PersonControls = type('PersonControls', (_Base,), _declare())
