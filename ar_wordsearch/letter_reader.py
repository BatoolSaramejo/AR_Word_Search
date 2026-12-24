from functools import lru_cache

import cv2
import numpy as np

from .contracts import CELL_SIZE, CellReading


def preprocess_cell(cell):
    gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)

    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (17, 17)
    )

    background = cv2.morphologyEx(
        gray,
        cv2.MORPH_CLOSE,
        kernel
    )

    background = cv2.GaussianBlur(background, (0, 0), 5)

    gray = cv2.divide(gray, background, scale=255)

    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    return binary


def analyze_components(binary):
    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )

    components = []

    for label in range(1, num_labels):
        x = stats[label, cv2.CC_STAT_LEFT]
        y = stats[label, cv2.CC_STAT_TOP]
        width = stats[label, cv2.CC_STAT_WIDTH]
        height = stats[label, cv2.CC_STAT_HEIGHT]
        area = stats[label, cv2.CC_STAT_AREA]

        components.append({
            "label": label,
            "x": x,
            "y": y,
            "width": width,
            "height": height,
            "area": area
        })

    return components


def normalize_character(character):
    target_size = 40
    canvas_size = 48

    height, width = character.shape

    if width == 0 or height == 0:
        raise ValueError("Character image is empty")

    scale = min(
        target_size / width,
        target_size / height
    )

    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    if scale < 1:
        interpolation = cv2.INTER_AREA
    else:
        interpolation = cv2.INTER_LINEAR

    resized = cv2.resize(
        character,
        (new_width, new_height),
        interpolation=interpolation
    )

    canvas = np.zeros(
        (canvas_size, canvas_size),
        dtype=np.uint8
    )

    x_offset = (canvas_size - new_width) // 2
    y_offset = (canvas_size - new_height) // 2

    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    return canvas



def _from_canvas(canvas):
    """Binarize a drawn glyph, crop it and normalize it like a real letter."""
    _, canvas = cv2.threshold(canvas, 100, 255, cv2.THRESH_BINARY)
    x, y, width, height = cv2.boundingRect(cv2.findNonZero(canvas))
    return normalize_character(canvas[y:y + height, x:x + width])


def drawn_templates():
    """Extra shapes for sans-serif sheets: the Hershey J and C differ a lot from them."""
    extra = {"J": [], "C": []}
    for thickness in (9, 12, 15):
        for hook in (14, 20, 28):                    # J: stem + small hook below
            canvas = np.zeros((160, 160), dtype=np.uint8)
            cv2.line(canvas, (90, 25), (90, 130 - hook), 255, thickness)
            cv2.ellipse(canvas, (90 - hook, 130 - hook), (hook, hook), 0, 0, 100,
                        255, thickness)
            extra["J"].append(_from_canvas(canvas))
        for gap in (65, 75):                     # C: open round arc
            canvas = np.zeros((160, 160), dtype=np.uint8)
            cv2.ellipse(canvas, (80, 80), (48, 55), 0, gap, 360 - gap, 255, thickness)
            extra["C"].append(_from_canvas(canvas))
    return extra


@lru_cache(maxsize=1)
def generate_templates():
    fonts = [
        cv2.FONT_HERSHEY_SIMPLEX,
        cv2.FONT_HERSHEY_PLAIN,
        cv2.FONT_HERSHEY_DUPLEX,
        cv2.FONT_HERSHEY_COMPLEX,
        cv2.FONT_HERSHEY_TRIPLEX,
    ]

    thicknesses = [3, 5, 8]

    templates = {}

    for char_code in range(ord("A"), ord("Z") + 1):
        char = chr(char_code)

        templates[char] = []

        for font in fonts:
            for thickness in thicknesses:
                canvas = np.zeros((160, 160), dtype=np.uint8)

                font_scale = 3.0

                (text_width, text_height), baseline = cv2.getTextSize(
                    char,
                    font,
                    font_scale,
                    thickness
                )

                x = (160 - text_width) // 2
                y = (160 + text_height) // 2

                cv2.putText(
                    canvas,
                    char,
                    (x, y),
                    font,
                    font_scale,
                    255,
                    thickness,
                    cv2.LINE_AA
                )

                _, canvas = cv2.threshold(
                    canvas,
                    100,
                    255,
                    cv2.THRESH_BINARY
                )

                points = cv2.findNonZero(canvas)

                if points is None:
                    continue

                x, y, width, height = cv2.boundingRect(points)

                character = canvas[
                    y:y + height,
                    x:x + width
                ]

                normalized = normalize_character(character)

                templates[char].append(normalized)

    for char, shapes in drawn_templates().items():
        templates[char].extend(shapes)

    return templates


def count_holes(character):
    binary = (character > 127).astype(np.uint8)

    contours, hierarchy = cv2.findContours(
        binary,
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if hierarchy is None:
        return 0

    holes = 0

    for contour, info in zip(contours, hierarchy[0]):
        is_inner = info[3] != -1

        if is_inner and cv2.contourArea(contour) >= 12:
            holes += 1

    return holes


def tail_evidence(character):

    points = cv2.findNonZero(character)

    if points is None:
        return None

    x, y, width, height = cv2.boundingRect(points)

    binary = (character > 127).astype(np.uint8)

    contours, hierarchy = cv2.findContours(
        binary,
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if hierarchy is None:
        return None

    best_area = 0
    best_contour = None

    for contour, info in zip(contours, hierarchy[0]):
        area = cv2.contourArea(contour)

        if info[3] != -1 and area >= 12 and area > best_area:
            best_area = area
            best_contour = contour

    if best_contour is None:
        return None

    moments = cv2.moments(best_contour)

    hole_center_y = moments["m01"] / moments["m00"]

    offset = (hole_center_y - (y + height / 2)) / height

    return float(np.clip((-offset - 0.035) / 0.02, -1.0, 1.0))


EXPECTED_HOLES = {"A": 1, "B": 2, "D": 1, "O": 1, "P": 1, "Q": 1, "R": 1}


def rank_candidates(character, templates):
    input_holes = count_holes(character)

    tail = tail_evidence(character)

    scores = []

    for char, char_templates in templates.items():
        font_scores = []

        for template in char_templates:
            result = cv2.matchTemplate(
                character,
                template,
                cv2.TM_CCOEFF_NORMED
            )

            raw_score = float(result[0, 0])

            if np.isfinite(raw_score):
                score = (raw_score + 1.0) / 2.0
                font_scores.append(score)

        if font_scores:
            best_score = max(font_scores)

            hole_difference = abs(
                EXPECTED_HOLES.get(char, 0) - input_holes
            )

            best_score -= 0.05 * min(2, hole_difference)

            scores.append((char, max(0.0, best_score)))

    scores.sort(key=lambda item: item[1], reverse=True)

    if tail is not None and scores and scores[0][0] in ("O", "D", "Q"):
        adjusted = []

        for char, score in scores:
            if char == "Q":
                score += 0.10 * tail
            elif char in ("O", "D"):
                score -= 0.10 * max(0.0, tail)

            adjusted.append((char, min(1.0, max(0.0, score))))

        scores = sorted(adjusted, key=lambda item: item[1], reverse=True)

    return scores[:3]


def extract_character(binary):
    height, width = binary.shape

    ink_ratio = np.count_nonzero(binary) / (height * width)

    if ink_ratio < 0.006 or ink_ratio > 0.55:
        return None

    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )

    candidates = []

    for label in range(1, num_labels):
        x = stats[label, cv2.CC_STAT_LEFT]
        y = stats[label, cv2.CC_STAT_TOP]
        w = stats[label, cv2.CC_STAT_WIDTH]
        h = stats[label, cv2.CC_STAT_HEIGHT]
        area = stats[label, cv2.CC_STAT_AREA]

        touches_border = (
            x <= 0 or y <= 0 or
            x + w >= width or y + h >= height
        )

        if touches_border or area < 0.004 * height * width:
            continue

        candidates.append(label)

    if not candidates:
        for label in range(1, num_labels):
            w = stats[label, cv2.CC_STAT_WIDTH]
            h = stats[label, cv2.CC_STAT_HEIGHT]
            area = stats[label, cv2.CC_STAT_AREA]

            # a frame line runs along the whole cell; a thin I or J is shorter
            is_strip = min(w, h) / max(w, h) <= 0.25 and max(w, h) >= 0.85 * height

            if area >= 0.02 * height * width and not is_strip:
                candidates.append(label)

    if not candidates:
        return None

    largest_area = max(
        stats[label, cv2.CC_STAT_AREA]
        for label in candidates
    )

    kept = []

    for label in candidates:
        cx, cy = centroids[label]
        area = stats[label, cv2.CC_STAT_AREA]

        is_central = (
            0.1 * width < cx < 0.9 * width and
            0.1 * height < cy < 0.9 * height
        )

        if area >= 0.08 * largest_area and is_central:
            kept.append(label)

    if not kept:
        kept = [max(
            candidates,
            key=lambda label: stats[label, cv2.CC_STAT_AREA]
        )]

    mask = np.isin(labels, kept).astype(np.uint8) * 255

    ys, xs = np.where(mask > 0)

    character = mask[
        ys.min():ys.max() + 1,
        xs.min():xs.max() + 1
    ]

    return character


def build_confusion_matrix(y_true, y_pred):
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    letter_to_index = {
        letter: index
        for index, letter in enumerate(letters)
    }

    if len(y_true) != len(y_pred):
        raise ValueError(
            "True and predicted labels must have equal length"
        )

    matrix = np.zeros((26, 26), dtype=np.int32)

    for true_char, predicted_char in zip(y_true, y_pred):
        if true_char not in letter_to_index:
            raise ValueError(f"Invalid true label: {true_char}")

        if predicted_char not in letter_to_index:
            raise ValueError(f"Invalid predicted label: {predicted_char}")

        true_index = letter_to_index[true_char]
        predicted_index = letter_to_index[predicted_char]

        matrix[true_index, predicted_index] += 1

    return matrix


def calculate_accuracy(confusion_matrix):
    total = np.sum(confusion_matrix)

    if total == 0:
        return 0.0

    correct = np.trace(confusion_matrix)

    return correct / total


def get_misclassifications(confusion_matrix):
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    errors = []

    for true_index in range(26):
        for predicted_index in range(26):
            if true_index == predicted_index:
                continue

            count = confusion_matrix[
                true_index,
                predicted_index
            ]

            if count > 0:
                errors.append((
                    letters[true_index],
                    letters[predicted_index],
                    int(count)
                ))

    errors.sort(key=lambda item: item[2], reverse=True)

    return errors


def read_letter_image(image, templates=None):
 
    if templates is None:
        templates = generate_templates()

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    height, width = image.shape[:2]

    scale = 40 / max(height, width)

    resized = cv2.resize(
        image,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA
    )

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    paper = max(int(np.percentile(gray, 99)), 200)

    pad_y = (56 - resized.shape[0]) // 2
    pad_x = (56 - resized.shape[1]) // 2

    padded = cv2.copyMakeBorder(
        resized,
        pad_y, 56 - resized.shape[0] - pad_y,
        pad_x, 56 - resized.shape[1] - pad_x,
        cv2.BORDER_CONSTANT,
        value=(paper, paper, paper)
    )

    binary = preprocess_cell(padded)

    character = extract_character(binary)

    if character is None:
        return CellReading([])

    normalized = normalize_character(character)

    return CellReading(rank_candidates(normalized, templates))


def read_board(warp, rows, cols):
    expected_height = rows * CELL_SIZE
    expected_width = cols * CELL_SIZE

    if warp.shape[:2] != (expected_height, expected_width):
        raise ValueError(
            "Warp dimensions do not match rows and cols"
        )

    templates = generate_templates()

    board = []

    for row in range(rows):
        row_readings = []

        for col in range(cols):
            y1 = row * CELL_SIZE
            y2 = (row + 1) * CELL_SIZE

            x1 = col * CELL_SIZE
            x2 = (col + 1) * CELL_SIZE

            cell = warp[y1:y2, x1:x2]

            margin = 4

            inner_cell = cell[
                margin:-margin,
                margin:-margin
            ]

            gray = cv2.cvtColor(inner_cell, cv2.COLOR_BGR2GRAY)

            if int(gray.max()) - int(gray.min()) < 40:
                row_readings.append(CellReading([]))
                continue

            binary = preprocess_cell(inner_cell)

            character = extract_character(binary)

            if character is None:
                row_readings.append(CellReading([]))
                continue

            normalized = normalize_character(character)

            candidates = rank_candidates(
                normalized,
                templates
            )

            row_readings.append(
                CellReading(candidates)
            )

        board.append(row_readings)

    return board
