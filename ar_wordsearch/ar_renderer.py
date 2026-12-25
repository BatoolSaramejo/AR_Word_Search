import base64

import cv2
import numpy as np

try:
    from .contracts import CELL_SIZE, Status
except ImportError:
    from contracts import CELL_SIZE, Status

LINE_THICKNESS = CELL_SIZE * 3 // 8

LINE_ALPHA = 0.5

COLORS = [
    (0, 0, 255),      # Red
    (0, 255, 0),      # Green
    (255, 128, 0),    # Azure
    (0, 255, 255),    # Yellow
    (255, 0, 255),    # Magenta
    (255, 255, 0),    # Cyan
    (0, 140, 255),    # Orange
    (255, 0, 128),    # Violet
    (0, 255, 128),    # Chartreuse
    (203, 192, 255),  # Pink
]

NOT_FOUND_COLOR = (190, 190, 190)


def get_warp_corners(grid_shape):
   
    height, width = grid_shape[:2]

    return np.float32([
        [0, 0],
        [width, 0],
        [width, height],
        [0, height]
    ])


def draw_word_overlay(grid, matches):

    overlay = np.zeros_like(grid.warp)

    radius = LINE_THICKNESS // 2

    for index, match in enumerate(matches):

        if match.status == Status.NOT_FOUND:
            continue

        color = COLORS[index % len(COLORS)]

        occurrences = [match.cells] + match.other_cells

        for cells in occurrences:

            if len(cells) < 2:
                continue

           
            steps = {
                (r2 - r1, c2 - c1)
                for (r1, c1), (r2, c2) in zip(cells, cells[1:])
            }

            if len(steps) == 1:
                cells = [cells[0], cells[-1]]

            points = []

            for row, col in cells:
                x, y = grid.cell_center(row, col)
                points.append((int(round(x)), int(round(y))))

            cv2.polylines(
                overlay,
                [np.array(points, dtype=np.int32)],
                False,
                color,
                LINE_THICKNESS,
                lineType=cv2.LINE_AA
            )

            
            cv2.circle(
                overlay,
                points[0],
                radius,
                color,
                -1,
                lineType=cv2.LINE_AA
            )

            cv2.circle(
                overlay,
                points[-1],
                radius,
                color,
                -1,
                lineType=cv2.LINE_AA
            )

    return overlay


def blend_overlay(original, overlay, alpha=LINE_ALPHA):
    
    gray = cv2.cvtColor(overlay, cv2.COLOR_BGR2GRAY)

    x, y, w, h = cv2.boundingRect(gray)

    result = original.copy()

    if w == 0 or h == 0:
        return result

    box = overlay[y:y + h, x:x + w]

    blue, green, red = cv2.split(box)

    coverage = cv2.max(cv2.max(blue, green), red)

    opacity = cv2.convertScaleAbs(coverage, alpha=alpha)

    keep = cv2.merge([255 - opacity] * 3)

    base = cv2.multiply(original[y:y + h, x:x + w], keep, scale=1 / 255)

    paint = cv2.convertScaleAbs(box, alpha=alpha)

    result[y:y + h, x:x + w] = cv2.add(base, paint)

    return result


def project_overlay(overlay, H_inv, frame_shape):
    frame_height, frame_width = frame_shape[:2]

    
    if H_inv is None:
        return np.zeros((frame_height, frame_width, 3), dtype=np.uint8)

    project = cv2.warpPerspective(
        overlay,
        H_inv,
        (frame_width, frame_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    return project


def apply_occlusion(overlay, grid, occluded):
    result = overlay.copy()

    
    for row, col in zip(*np.nonzero(occluded)):

        x, y, w, h = grid.cell_box(int(row), int(col))

        result[y:y + h, x:x + w] = 0

    return result


# OpenCV cannot write Arabic text, so the label "(وجدت مع شك)" (found with doubt)
# is stored as a small grayscale PNG and painted in the color of its word.
UNCERTAIN_PNG = (
    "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"
    "PMAoAAAAAElFTkSuQmCC"
)
UNCERTAIN_MASK = cv2.imdecode(
    np.frombuffer(base64.b64decode(UNCERTAIN_PNG), np.uint8), cv2.IMREAD_GRAYSCALE)

NO_GRID_TEXT = "No grid detected"
NO_GRID_COLOR = (0, 165, 255)


def paint_mask(image, mask, x, y, color):
    """Paint color through a grayscale mask whose top-left corner is (x, y)."""
    region = image[max(0, y):y + mask.shape[0], max(0, x):x + mask.shape[1]]
    alpha = mask[:region.shape[0], :region.shape[1], None].astype(np.float32) / 255
    region[:] = (region * (1 - alpha) + np.float32(color) * alpha).astype(np.uint8)


def draw_status_bar(frame, matches, state, fps):
    output = frame.copy()

    height, width = output.shape[:2]

    font = cv2.FONT_HERSHEY_SIMPLEX
    # bigger text on big images, which the window shrinks to fit the screen
    ui = max(1.2, width / 1000, height / 800)

    def px(value):
        return int(round(value * ui))

    font_scale = 0.55 * ui
    thickness = max(1, px(1))

    
    state_text = getattr(state, "value", str(state)).upper()

    fps_text = f"{fps:.1f}" if isinstance(fps, (int, float)) else "--"

    header = f"STATE: {state_text}   |   FPS: {fps_text}"

    
    label_h = max(1, px(18))
    label_w = max(1, round(UNCERTAIN_MASK.shape[1] * label_h / UNCERTAIN_MASK.shape[0]))
    mark = cv2.resize(UNCERTAIN_MASK, (label_w, label_h), interpolation=cv2.INTER_AREA)

    word_items = []

    if state_text in ("SEARCH", "LOST"):     # there is no grid in this frame
        (text_width, _), _ = cv2.getTextSize(NO_GRID_TEXT, font, font_scale, thickness)
        word_items.append((NO_GRID_TEXT, NO_GRID_COLOR, False, text_width, False))
        matches = []

    for index, match in enumerate(matches):

        missing = match.status == Status.NOT_FOUND

        if missing:
            color = NOT_FOUND_COLOR
            label = match.word

        else:
            color = COLORS[index % len(COLORS)]
            label = match.word

        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            font,
            font_scale,
            thickness
        )

        doubt = match.status == Status.UNCERTAIN
        if doubt:
            text_width += px(8) + label_w

        word_items.append((label, color, missing, text_width, doubt))

   
    rows = []
    current_row = []
    x = px(12)

    for item in word_items:

        text_width = item[3]

        
        if current_row and x + text_width > width - px(12):
            rows.append(current_row)
            current_row = []
            x = px(12)

        current_row.append(item)
        x += text_width + px(22)

    if current_row:
        rows.append(current_row)

    
    panel_height = px(42) + len(rows) * px(27) + px(8)

    panel_height = min(panel_height, height)

 
    top = output[:panel_height]

    dark = np.full_like(top, (25, 25, 25))

    output[:panel_height] = cv2.addWeighted(
        dark,
        0.78,
        top,
        0.22,
        0
    )

    cv2.putText(
        output,
        header,
        (px(12), px(25)),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA
    )

    y = px(55)

    for row in rows:

        x = px(12)

        for label, color, missing, text_width, doubt in row:

            cv2.putText(
                output,
                label,
                (x, y),
                font,
                font_scale,
                color,
                thickness,
                cv2.LINE_AA
            )

 
            if doubt:
                paint_mask(output, mark, x + text_width - label_w, y - label_h + px(3), color)

            if missing:
                cv2.line(
                    output,
                    (x, y - px(5)),
                    (x + text_width, y - px(5)),
                    color,
                    thickness,
                    cv2.LINE_AA
                )

            x += text_width + px(22)

        y += px(27)

    return output


class PoseSmoother:

    def __init__(self, alpha=0.15, fast_motion=6.0):
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")

        if fast_motion <= 0:
            raise ValueError("fast_motion must be positive")

        self.alpha = alpha
        self.fast_motion = fast_motion
        self.previous_corners = None

    def reset(self):
        self.previous_corners = None

    def smooth(self, corners):

        current = np.asarray(
            corners,
            dtype=np.float32
        ).reshape(4, 2)

        if not np.isfinite(current).all():
            raise ValueError("Invalid corner coordinates")

        if self.previous_corners is None:
            self.previous_corners = current.copy()
            return current.copy()

        motion = np.mean(
            np.linalg.norm(current - self.previous_corners, axis=1)
        )

        speed = min(1.0, motion / self.fast_motion)

        alpha = self.alpha + (1 - self.alpha) * speed

        smoothed = (
            alpha * current
            + (1 - alpha) * self.previous_corners
        )

        self.previous_corners = smoothed.copy()

        return smoothed


def smooth_pose(H_inv, grid_shape, pose_smoother):

    warp_corners = get_warp_corners(grid_shape)

    frame_corners = cv2.perspectiveTransform(
        warp_corners.reshape(1, 4, 2),
        H_inv
    ).reshape(4, 2)

    smoothed = pose_smoother.smooth(frame_corners)

    return cv2.getPerspectiveTransform(
        warp_corners,
        smoothed.astype(np.float32)
    )


def calculate_reprojection_error(H_inv, grid_shape, frame_corners):

    warp_corners = get_warp_corners(grid_shape)

    projected = cv2.perspectiveTransform(
        warp_corners.reshape(1, 4, 2),
        H_inv
    ).reshape(4, 2)

    actual = np.asarray(
        frame_corners,
        dtype=np.float32
    ).reshape(4, 2)

    distances = np.linalg.norm(
        actual - projected,
        axis=1
    )

    return float(np.mean(distances))


def draw_debug_info(frame, track, enabled=True):

    output = frame.copy()

    if not enabled:
        return output

    font = cv2.FONT_HERSHEY_SIMPLEX

    if track.H_inv is None:
        error_text = "N/A"
    elif np.isfinite(track.reprojection_error):
        error_text = f"{track.reprojection_error:.2f} px"
    else:
        error_text = "INF"

    state_text = getattr(track.state, "value", str(track.state))

    info = [
        f"STATE: {state_text}",
        f"REPROJECTION ERROR: {error_text}",
        f"FULL DETECT: {track.full_detect_used}",
        f"OCCLUDED CELLS: {int(np.count_nonzero(track.occluded))}"
    ]

    height = output.shape[0]

    box_height = len(info) * 25 + 10

    top = max(0, height - box_height)

    region = output[top:height, 0:360]

    dark = np.full_like(region, (25, 25, 25))

    output[top:height, 0:360] = cv2.addWeighted(
        dark,
        0.78,
        region,
        0.22,
        0
    )

    y = top + 22

    for line in info:

        cv2.putText(
            output,
            line,
            (12, y),
            font,
            0.55,
            (0, 255, 255),
            1,
            cv2.LINE_AA
        )

        y += 25

    return output


def mirror_frame(frame, mirror=False):
 
    if mirror:
        return cv2.flip(frame, 1)

    return frame

pose_smoother = PoseSmoother()

overlay_cache = {"key": None, "overlay": None}


def reset_renderer(smoother=None):

    if smoother is None:
        smoother = pose_smoother

    smoother.reset()

    overlay_cache["key"] = None
    overlay_cache["overlay"] = None


def make_overlay_key(grid, matches):

    words = []

    for match in matches:
        words.append((
            match.word,
            match.status,
            tuple(match.cells),
            tuple(tuple(cells) for cells in match.other_cells)
        ))

    return (grid.rows, grid.cols, tuple(words))


def get_overlay(grid, matches):
  
    key = make_overlay_key(grid, matches)

    if key != overlay_cache["key"]:
        overlay_cache["overlay"] = draw_word_overlay(grid, matches)
        overlay_cache["key"] = key

    return overlay_cache["overlay"]


def render(image, grid, track, matches, fps, debug=False):
 
    output = image

    if matches is None:
        matches = []

    can_draw = (
        grid is not None
        and track.H_inv is not None
        and np.isfinite(track.H_inv).all()
        and len(matches) > 0
    )

    if can_draw:

        overlay = get_overlay(grid, matches)

        if track.occluded is not None and track.occluded.any():
            overlay = apply_occlusion(overlay, grid, track.occluded)

        try:
            H_inv = smooth_pose(track.H_inv, overlay.shape, pose_smoother)

        except (ValueError, cv2.error):
           
            pose_smoother.reset()
            H_inv = None

        projected = project_overlay(overlay, H_inv, image.shape)

        output = blend_overlay(image, projected)

    else:
        
        pose_smoother.reset()

    output = draw_status_bar(output, matches, track.state, fps)

    if debug:
        output = draw_debug_info(output, track)

    return output
