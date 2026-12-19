

import cv2
import numpy as np
from pathlib import Path

from letter_reader import (
    preprocess_cell,
    extract_character,
    normalize_character,
    generate_templates,
    rank_candidates
)

folder = Path("test/letter_samples")
templates = generate_templates()
debug_folder = Path("debug_results")
debug_folder.mkdir(exist_ok=True)
for path in sorted(folder.iterdir()):

    if not path.is_file():
        continue

    image = cv2.imread(str(path))

    if image is None:
        print(f"{path.name}: Image loading failed")
        continue

    if len(image.shape) != 3:
        print(f"{path.name}: Expected a BGR image")
        continue

    binary = preprocess_cell(image)

    character = extract_character(binary)

    if character is None:
        print(f"{path.name}: No character detected")
        continue

    normalized = normalize_character(character)
    cv2.imwrite(
    str(debug_folder / f"{path.stem}_binary.png"),
    binary
)

    cv2.imwrite(
    str(debug_folder / f"{path.stem}_character.png"),
    character
)

    cv2.imwrite(
    str(debug_folder / f"{path.stem}_normalized.png"),
    normalized
)

    candidates = rank_candidates(
        normalized,
        templates
    )

    print(f"\nImage: {path.name}")
    print("Candidates:", candidates)
