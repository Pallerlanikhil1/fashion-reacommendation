from dataclasses import dataclass
from itertools import product


COLORS = ("Black", "White", "Gray", "Navy", "Beige", "Blue", "Red",
          "Burgundy", "Green", "Brown", "Orange", "Yellow", "Purple", "Pink")
FORMALITIES = ("Casual", "Smart casual", "Dressy")
WEIGHTS = ("Lightweight", "Midweight", "Heavyweight")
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
    weight: str = "Midweight"
    quick_dry: bool = False


@dataclass(frozen=True)
class Outfit:
    shirt: Garment
    pants: Garment
    color_points: int
    style_points: int
    color_reason: str
    style_reason: str
    weather_points: int | None = None
    weather_reason: str = ""

    @property
    def rating(self):
        style = self.color_points + self.style_points
        if self.weather_points is None:
            return style / 10
        return round((style * 0.6 + self.weather_points) / 10, 1)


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


def weather_match(shirt, pants, weather):
    if weather.feels_like_c >= 26:
        target, description = "Lightweight", "warm conditions"
    elif weather.feels_like_c <= 12:
        target, description = "Heavyweight", "cold conditions"
    else:
        target, description = "Midweight", "mild conditions"
    preferred = WEIGHTS.index(target)
    garment_weights = [WEIGHTS.index(garment.weight) for garment in (shirt, pants)]
    if not weather.wet:
        points = sum((20, 12, 4)[abs(weight - preferred)] for weight in garment_weights)
        return points, f"{target} pieces are preferred in {description}."
    points = sum((15, 9, 3)[abs(weight - preferred)] for weight in garment_weights)
    quick_dry_count = sum(garment.quick_dry for garment in (shirt, pants))
    return points + quick_dry_count * 5, (
        f"{target} pieces are preferred in {description}. "
        f"{quick_dry_count} of 2 pieces are tagged quick-dry for wet conditions."
    )


def rate(shirt, pants, weather=None):
    color_points, color_reason = color_match(shirt.color, pants.color)
    gap = abs(FORMALITIES.index(shirt.formality) - FORMALITIES.index(pants.formality))
    style_points, style_reason = (
        (30, f"Both pieces are {shirt.formality.lower()}."),
        (20, "The pieces are one step apart in formality."),
        (8, "Casual and dressy pieces give the outfit a mixed level of formality."),
    )[gap]
    weather_points, weather_reason = (
        weather_match(shirt, pants, weather) if weather is not None else (None, "")
    )
    return Outfit(shirt, pants, color_points, style_points, color_reason, style_reason,
                  weather_points, weather_reason)


def rank_outfits(shirts, pants, weather=None):
    pairs = (rate(shirt, pant, weather) for shirt, pant in product(shirts, pants))
    return sorted(pairs, key=lambda pair: (-pair.rating, pair.shirt.key, pair.pants.key))
