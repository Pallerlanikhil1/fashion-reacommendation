from dataclasses import dataclass
from itertools import product


COLORS = ("Black", "White", "Gray", "Navy", "Beige", "Blue", "Red",
          "Burgundy", "Green", "Brown", "Orange", "Yellow", "Purple", "Pink")
FORMALITIES = ("Casual", "Smart casual", "Dressy")
NEUTRALS = {"Black", "White", "Gray", "Navy", "Beige", "Brown"}
HUES = {
    "Red": 0, "Burgundy": 0, "Pink": 0, "Orange": 30, "Yellow": 60,
    "Green": 120, "Blue": 240, "Purple": 285,
}


@dataclass(frozen=True)
class Garment:
    key: str
    name: str
    color: str
    formality: str


@dataclass(frozen=True)
class Outfit:
    shirt: Garment
    pants: Garment
    color_points: int
    style_points: int
    color_reason: str
    style_reason: str

    @property
    def rating(self):
        return (self.color_points + self.style_points) / 10


def color_match(shirt, pants):
    if shirt == pants:
        return 55, "A tonal pairing. Texture or shade contrast can add definition."
    if shirt in NEUTRALS and pants in NEUTRALS:
        return 66, "Two neutral colors form a versatile base."
    if shirt in NEUTRALS or pants in NEUTRALS:
        return 70, "A neutral balances the more colorful piece."
    gap = abs(HUES[shirt] - HUES[pants])
    distance = min(gap, 360 - gap)
    if distance <= 45:
        return 61, "Related hues give the outfit a coordinated palette."
    if distance >= 150:
        return 63, "Opposing hues create a deliberate color contrast."
    return 44, "Two distinct colors create a bolder pairing."


def rate(shirt, pants):
    color_points, color_reason = color_match(shirt.color, pants.color)
    gap = abs(FORMALITIES.index(shirt.formality) - FORMALITIES.index(pants.formality))
    style_points, style_reason = (
        (30, f"Both pieces are {shirt.formality.lower()}."),
        (20, "The pieces are one step apart in formality."),
        (8, "Casual and dressy pieces give the outfit a mixed level of formality."),
    )[gap]
    return Outfit(shirt, pants, color_points, style_points, color_reason, style_reason)


def rank_outfits(shirts, pants):
    pairs = (rate(shirt, pant) for shirt, pant in product(shirts, pants))
    return sorted(pairs, key=lambda pair: (-pair.rating, pair.shirt.key, pair.pants.key))
