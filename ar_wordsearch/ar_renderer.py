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

    
    word_items = []

    for index, match in enumerate(matches):

        missing = match.status == Status.NOT_FOUND

        if missing:
            color = NOT_FOUND_COLOR
            label = match.word

        elif match.status == Status.UNCERTAIN:
            color = COLORS[index % len(COLORS)]
            label = "? " + match.word

        else:
            color = COLORS[index % len(COLORS)]
            label = match.word

        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            font,
            font_scale,
            thickness
        )

        word_items.append((label, color, missing, text_width))

   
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

        for label, color, missing, text_width in row:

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
