# TODO: review these with a farmer or agriculture expert.

from ..schemas import State, Veggie

FACTS: dict[tuple[Veggie, State], str] = {
    ("tomato", "ripe"): "Fruit is fully colored red and ready to pick.",
    ("tomato", "unripe"): "Fruit is still green or only partly red. Wait a few more days.",
    ("tomato", "damaged"): "Fruit looks damaged or rotten. Set it aside and do not sell it with the good ones.",
    ("chili", "ripe"): "Fruit has turned red and is ready to pick.",
    ("chili", "unripe"): "Fruit is still green or only partly colored. Wait, unless you sell green chili.",
    ("chili", "damaged"): "Fruit looks damaged or rotten. Set it aside and do not sell it with the good ones.",
    ("pepper", "ripe"): "Bell pepper is fully colored (red, yellow or orange) and ready to pick.",
    ("pepper", "unripe"): "Bell pepper is still green. Wait for color, or pick now if your buyer wants green.",
    ("pepper", "damaged"): "Bell pepper looks damaged or rotten. Set it aside and do not sell it with the good ones.",
}
