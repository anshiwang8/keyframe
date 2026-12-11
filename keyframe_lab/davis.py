"""DAVIS 2017 (Pont-Tuset et al., 2017): sequences, hand-labeled masks, person selection.

DAVIS labels objects per sequence (ids 1..K in a palette PNG) without class names. A person
mask is the union of the object ids that are people. Which ids are people is decided from the
data, not by hand: an object is a person if the heavy model's person mask covers more than
`min_cover` of its pixels, pooled over the sequence. Riders and their horses/bikes are
separate DAVIS objects, so this keeps the rider and drops the horse.

Assumption worth knowing: this ties the GT's *class assignment* to the heavy model. The GT
*pixels* are still DAVIS's hand-drawn ones, which is what the "real accuracy" numbers need.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


def jpeg_dir(root, seq) -> Path:
    return Path(root) / "JPEGImages" / "480p" / seq


def sequences(root) -> list[str]:
    return sorted(d.name for d in (Path(root) / "JPEGImages" / "480p").iterdir() if d.is_dir())


def split(root, name: str) -> list[str]:
    return (Path(root) / "ImageSets" / "2017" / f"{name}.txt").read_text().split()


def load_ids(root, seq) -> np.ndarray:
    """(T, H, W) uint8 object ids, 0 = background, 255 = void (treated as background)."""
    files = sorted((Path(root) / "Annotations" / "480p" / seq).glob("*.png"))
    ids = np.stack([np.array(Image.open(f)) for f in files])
    ids[ids == 255] = 0
    return ids


@dataclass
class PersonGT:
    mask: np.ndarray  # (T, H, W) bool, union of person objects
    person_ids: list[int]
    other_ids: list[int]
    cover: dict[int, float]  # heavy coverage per object id
    unlabeled_person_frac: float  # heavy person pixels outside every labeled person


def person_gt(ids: np.ndarray, heavy: np.ndarray, min_cover: float = 0.5) -> PersonGT:
    if ids.shape != heavy.shape:
        raise ValueError(f"GT {ids.shape} vs heavy {heavy.shape}")
    cover = {}
    for o in np.unique(ids):
        if o == 0:
            continue
        obj = ids == o
        cover[int(o)] = float((obj & heavy).sum() / obj.sum())
    persons = [o for o, c in cover.items() if c > min_cover]
    mask = np.isin(ids, persons)
    outside = (heavy & ~mask).sum() / max(heavy.sum(), 1)
    return PersonGT(mask, persons, [o for o in cover if o not in persons], cover, float(outside))
