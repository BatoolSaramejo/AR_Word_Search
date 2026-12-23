import unittest

import cv2
import numpy as np

from ar_wordsearch.contracts import State
from ar_wordsearch.mocks import mock_frame, mock_grid, mock_matches, mock_track
from ar_wordsearch.ar_renderer import (
    COLORS,
    draw_word_overlay,
    blend_overlay,
    project_overlay,
    apply_occlusion,
    draw_status_bar,
    calculate_reprojection_error,
    PoseSmoother,
    draw_debug_info,
    mirror_frame,
    reset_renderer,
    render
)


class RendererTests(unittest.TestCase):
    def test_overlay_projection_smoothing_and_render(self):
        grid = mock_grid()
        matches = mock_matches()
        frame = mock_frame()

        overlay = draw_word_overlay(grid, matches)

        assert tuple(overlay[32, 32]) == COLORS[0]

        assert len({COLORS[i % len(COLORS)] for i in range(len(matches))}) == len(matches)

        occluded = np.zeros(
            (grid.rows, grid.cols),
            dtype=bool
        )

        occluded[0, 1] = True

        masked_overlay = apply_occlusion(
            overlay,
            grid,
            occluded
        )

        assert not masked_overlay[0:64, 64:128].any()      
        assert masked_overlay[0:64, 0:64].any()            
        assert overlay[0:64, 64:128].any()                

        projected = project_overlay(
            masked_overlay,
            grid.H_inv,
            frame.shape
        )

        centre = np.float32([[grid.cell_center(3, 1)]])

        x, y = cv2.perspectiveTransform(centre, grid.H_inv)[0, 0]

        assert projected[int(round(y)), int(round(x))].any()

        assert not project_overlay(overlay, None, frame.shape).any()

        result = blend_overlay(
            frame,
            projected
        )

        outside = projected.max(axis=2) == 0

        assert np.array_equal(result[outside], frame[outside])

        final_result = draw_status_bar(
            result,
            matches,
            "TRACK",
            24.7
        )

        assert not np.array_equal(final_result[:70], result[:70])
        assert np.array_equal(final_result[120:], result[120:])

        error = calculate_reprojection_error(
            grid.H_inv,
            grid.warp.shape,
            grid.corners
        )

        assert error < 1e-3

        moved = grid.corners + np.float32([5, 0])

        assert abs(calculate_reprojection_error(
            grid.H_inv,
            grid.warp.shape,
            moved
        ) - 5.0) < 1e-2

        rng = np.random.default_rng(0)

        still = PoseSmoother()

        raw_error = []
        smooth_error = []

        for i in range(200):
            noisy = grid.corners + rng.normal(0, 0.7, (4, 2)).astype(np.float32)
            smoothed = still.smooth(noisy)

            if i > 20:
                raw_error.append(np.linalg.norm(noisy - grid.corners, axis=1).mean())
                smooth_error.append(np.linalg.norm(smoothed - grid.corners, axis=1).mean())

        assert np.mean(smooth_error) < 0.6 * np.mean(raw_error)

        moving = PoseSmoother()

        lag = 0

        for i in range(80):
            target = grid.corners + np.float32([6 * i, 0])
            lag = np.linalg.norm(moving.smooth(target) - target, axis=1).mean()

        assert lag < 3.0

        reset_renderer()

        frame_before = frame.copy()

        track = mock_track(State.TRACK, occluded_cells=[(0, 1)])

        tracked = render(frame, grid, track, matches, 24.7, debug=True)

        assert tracked.shape == frame.shape
        assert np.array_equal(frame, frame_before)         
        assert not np.array_equal(tracked, frame)

        for state in (State.SEARCH, State.LOST):

            lost = render(frame, None, mock_track(state), matches, 9.0)

            assert np.array_equal(lost[150:], frame[150:])

        assert np.array_equal(mirror_frame(mirror_frame(frame, True), True), frame)
        assert mirror_frame(frame, False) is frame


if __name__ == "__main__":
    unittest.main()
