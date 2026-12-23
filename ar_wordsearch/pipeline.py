"""Owner: member 4. The state machine that connects detector, reader, search and tracker.

SEARCH --grid found--> LOCK --sheet is still and sharp--> READ --first full read--> TRACK
   ^                                                                                  |
   +------------------------ LOST <----- sheet lost / replaced ----------------------+

* SEARCH / LOST : full grid detection on every frame (the only frames that cost a detection).
* LOCK          : the tracker follows the sheet; we wait until it is still and sharp.
* READ          : the letters are read on a worker thread, so the video keeps running.
                  The sheet may be turned by 90/180/270 degrees: the rotation that finds more
          words wins, ties go to the higher mean confidence. A cheap 4x4 sample only
          decides which rotation is read first; we stop early once a rotation finds
          more than half of the words, otherwise all four are read and compared.
* TRACK         : only the tracker runs. While the sheet is still, more read passes are
                  voted into the letter board (never from covered cells). Words are
                  searched again ONLY when the letters of the voted board change.

process(frame) returns (grid, track, matches):
  grid    GridResult in READING orientation (rows/cols already swapped if needed), or None
  track   TrackResult whose H_inv belongs to that grid and whose occluded mask matches it
  matches list of WordMatch; empty until the first read is finished
"""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .contracts import CELL_SIZE, CellReading, GridResult, State, Status, TrackResult
from .grid_detector import detect_grid
from .tracker import Tracker
from .word_search import board_letters, search

# ---- tunable numbers ----
STABLE_FRAMES = 4         # still + sharp frames needed before reading
LOST_FRAMES = 3           # frames the state stays LOST before it becomes SEARCH
SAMPLE_CELLS = 4          # a SAMPLE x SAMPLE block decides which rotation is read first
MAX_PASSES = 3            # read passes voted together
PASS_GAP_FRAMES = 10      # frames between two read passes
PASS_MAX_OCCLUDED = 0.10  # no new read pass while more cells than this are covered
REPLACE_OCCLUDED = 0.70   # more covered than this for REPLACE_FRAMES -> the paper was replaced
REPLACE_FRAMES = 10
MIN_READ_CELL_PX = 20     # smaller cells (full frame px) are tracked but never read (16x16: >=94 % at 20 px)
VERIFY_OCCLUDED = 0.35    # this much covered, or the mean NCC below VERIFY_NCC, for VERIFY_FRAMES:
VERIFY_NCC = 0.65         # a hand or a different paper? read once and compare with the votes
REANCHOR_EVERY = 30       # frames between two full detections that correct the tracked pose
REANCHOR_PX = 1.5         # mean corner distance that makes the detection replace the tracked pose
VERIFY_FRAMES = 8
VERIFY_GAP = 60
REPLACE_AGREEMENT = 0.5   # a new pass agreeing less than this with the votes -> new paper
KEEP_AGREEMENT = 0.8      # after a re-lock: agreeing at least this keeps the old votes


class Votes:
    """Adds up the candidate scores of every cell over several read passes."""

    def __init__(self, rows, cols):
        self.rows, self.cols = rows, cols
        self.sums = [[{} for _ in range(cols)] for _ in range(rows)]
        self.counts = np.zeros((rows, cols), int)
        self.passes = 0

    def add(self, board, skip=None):
        for r in range(self.rows):
            for c in range(self.cols):
                if (skip is not None and skip[r, c]) or not board[r][c].candidates:
                    continue
                cell = self.sums[r][c]
                for letter, score in board[r][c].candidates:
                    cell[letter] = cell.get(letter, 0.0) + score
                self.counts[r, c] += 1
        self.passes += 1

    def board(self):
        board = []
        for r in range(self.rows):
            row = []
            for c in range(self.cols):
                n = self.counts[r, c]
                ranked = sorted(((s / n, l) for l, s in self.sums[r][c].items()), reverse=True)[:3]
                row.append(CellReading([(l, float(s)) for s, l in ranked] if n else []))
            board.append(row)
        return board

    def agreement(self, board, skip=None):
        """Share of the cells (read in both) whose best letter is the same."""
        mine = self.board()
        same = total = 0
        for r in range(self.rows):
            for c in range(self.cols):
                if (skip is not None and skip[r, c]) or not board[r][c].candidates \
                        or not mine[r][c].candidates:
                    continue
                total += 1
                same += mine[r][c].letter == board[r][c].letter
        return same / total if total else 1.0


def _default_reader(warp, rows, cols):
    from .letter_reader import read_board       # imported late: it is slow to load
    return read_board(warp, rows, cols)


def _mean_confidence(board):
    values = [cell.confidence for row in board for cell in row if cell.candidates]
    return float(np.mean(values)) if values else 0.0


class Pipeline:
    """State machine: connects detector, reader, search and tracker."""

    def __init__(self, words=None, detector=detect_grid, reader=None, tracker=None,
                 async_read=True):
        self.words = [w.upper() for w in (words or [])]
        self.detector = detector
        self.reader = reader or _default_reader
        self.tracker = tracker or Tracker()
        self.async_read = async_read
        self._executor = None
        self._gen = 0
        self.stats = {}
        self.reset()

    # -------------------------------------------------------------- public API
    def reset(self):
        """Back to SEARCH with nothing remembered (the Reset key)."""
        self._gen += 1                       # a read still running is thrown away
        self.tracker.reset()
        self.state = State.SEARCH
        self.grid = None
        self.rot = None
        self.T = None
        self.votes = None
        self.kept_votes = None
        self.matches = []
        self._letters = None
        self._job = None
        self._stable = 0
        self._lost = 0
        self._replace = 0
        self._suspect = 0
        self._last_anchor = 0
        self._was_blurry = False
        self._verify_pose = False
        self._last_verify = -10 ** 9
        self._last_pass_frame = -10 ** 9
        self.stats = {"frames": 0, "full_detects": 0, "searches": 0, "reads": 0, "relocks": 0}

    def close(self):
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    @property
    def full_detect_ratio(self):
        return self.stats["full_detects"] / max(1, self.stats["frames"])

    def process(self, frame):
        """Return (grid, track, matches)."""
        self.stats["frames"] += 1
        self._frame_no = frame.index
        self._anchor_detect = False
        detected = False

        if self.state in (State.SEARCH, State.LOST):
            detected = self._try_detect(frame)
        else:
            raw = self.tracker.update(frame)
            if raw.state is not State.TRACK:
                self._lose()
                detected = self._try_detect(frame)      # try to get it back right away
            else:
                self._step_tracked(frame)

        if self.state in (State.SEARCH, State.LOST):
            if self.state is State.LOST:
                self._lost += 1
                if self._lost >= LOST_FRAMES:
                    self.state = State.SEARCH
            return None, self._empty_track(detected), []
        return self.grid, self._oriented_track(detected or self._anchor_detect), list(self.matches)

    # ------------------------------------------------------------- state steps
    def _try_detect(self, frame):
        self.stats["full_detects"] += 1
        grid = self.detector(frame)
        if grid is None:
            return True
        self.tracker.start(frame, grid)
        self.state = State.LOCK
        self.grid = None
        self.rot = None
        self._stable = 0
        self._replace = 0
        self._verify_pose = False
        self._job = None
        self._gen += 1
        if self.kept_votes is not None:
            self.stats["relocks"] += 1
        return True

    def _lose(self):
        self._gen += 1                           # forget the read in progress
        self._job = None
        self.kept_votes = self.votes             # to recognize the same paper after a re-lock
        self.votes = None
        self.matches = []
        self._letters = None
        self.grid = None
        self.rot = None
        self.tracker.reset()
        self.state = State.LOST
        self._lost = 0

    def _step_tracked(self, frame):
        info = self.tracker.info
        if info.get("coasting"):
            self._maybe_reanchor(frame, info)         # a sharp frame brings the sheet back at once
            info = self.tracker.info
        if self.state is State.LOCK:
            self._stable = self._stable + 1 if self.tracker.stable else 0
            if self._stable >= STABLE_FRAMES and self._cell_px() >= MIN_READ_CELL_PX:
                self.tracker.refresh_reference(frame)
                self.state = State.READ
                self._submit_read(frame)
        elif self.state is State.READ:
            self._collect(frame)
        elif self.state is State.TRACK:
            self._replace = self._replace + 1 if info["occluded_fraction"] > REPLACE_OCCLUDED else 0
            if self._replace >= REPLACE_FRAMES:
                self._lose()                     # a whole new sheet (or the camera is covered)
                return
            suspicious = info["occluded_fraction"] > VERIFY_OCCLUDED or info["ncc_mean"] < VERIFY_NCC
            self._suspect = self._suspect + 1 if suspicious and not info["blurry"] else 0
            self._collect(frame)
            self._maybe_reanchor(frame, info)
            if (self._job is None and self._suspect >= VERIFY_FRAMES
                    and self._cell_px() >= MIN_READ_CELL_PX
                    and self._frame_no - self._last_verify >= VERIFY_GAP):
                self._last_verify = self._frame_no      # read once and compare with the votes
                self._submit_read(frame)
            elif (self._job is None and self.votes is not None and self.votes.passes < MAX_PASSES
                    and self.tracker.stable and self._cell_px() >= MIN_READ_CELL_PX
                    and info["occluded_fraction"] <= PASS_MAX_OCCLUDED
                    and self._frame_no - self._last_pass_frame >= PASS_GAP_FRAMES):
                self._submit_read(frame)

    def _cell_px(self):
        """Side of one cell in the full frame (the smaller of the two directions)."""
        c = self.tracker.corners()
        return float(min(np.linalg.norm(c[1] - c[0]) / self.tracker.cols,
                         np.linalg.norm(c[3] - c[0]) / self.tracker.rows,
                         np.linalg.norm(c[2] - c[3]) / self.tracker.cols,
                         np.linalg.norm(c[2] - c[1]) / self.tracker.rows))

    def _maybe_reanchor(self, frame, info):
        """Optical flow drifts a little, and a fast blurry move can push it off.
        Every REANCHOR_EVERY sharp frames (and right after a blurry stretch) one full
        detection checks the pose; if it is off by more than REANCHOR_PX the tracker is
        restarted from the detection. Letters, votes and orientation stay as they are."""
        coasting = info["coasting"]       # flow failed on a blurry frame: pose is only a guess
        if coasting:
            self._verify_pose = True      # and the pose that comes after it is not trusted either
        blurry = info["blurry"] or coasting
        due = self._frame_no - self._last_anchor >= REANCHOR_EVERY or (self._was_blurry and not blurry)
        self._was_blurry = blurry
        force = self._verify_pose
        if not force and (blurry or not due or info["occluded_fraction"] > 0.5
                          or self.state is not State.TRACK):
            return
        self._last_anchor = self._frame_no
        self.stats["full_detects"] += 1
        self._anchor_detect = True
        grid = self.detector(frame)
        if grid is None:
            return
        tracked = self.tracker.corners()
        distances = [np.linalg.norm(np.roll(grid.corners, -k, axis=0) - tracked, axis=1).mean()
                     for k in range(4)]
        k = int(np.argmin(distances))
        rows, cols = self.tracker.rows, self.tracker.cols
        same_size = (grid.rows, grid.cols) == ((rows, cols) if k % 2 == 0 else (cols, rows))
        side = float(np.linalg.norm(tracked[1] - tracked[0]))
        if not same_size or distances[k] > 0.6 * side:        # a different or misread grid: ignore
            return
        self._verify_pose = False
        if distances[k] < REANCHOR_PX:
            return
        corners = np.roll(grid.corners, -k, axis=0).astype(np.float32)
        w, h = cols * CELL_SIZE, rows * CELL_SIZE
        H = cv2.getPerspectiveTransform(corners, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
        aligned = GridResult(corners, H, np.linalg.inv(H),
                             cv2.warpPerspective(frame.full, H, (w, h)), rows, cols)
        self.tracker.start(frame, aligned)
        self.stats["reanchors"] = self.stats.get("reanchors", 0) + 1

    # ---------------------------------------------------------------- reading
    def _raw_warp(self, frame):
        """The sheet seen straight, from THIS frame, in the detector's orientation."""
        h, w = self.tracker.rows * CELL_SIZE, self.tracker.cols * CELL_SIZE
        H = np.linalg.inv(self.tracker.H_inv)
        return cv2.warpPerspective(frame.full, H, (w, h), flags=cv2.INTER_LINEAR)

    def _submit_read(self, frame):
        warp = self._raw_warp(frame)
        skip = self.tracker.occluded.copy()
        self._last_pass_frame = self._frame_no
        gen, rot = self._gen, self.rot
        self.stats["reads"] += 1
        if self.async_read:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=1)
            future = self._executor.submit(self._read_job, warp, rot)
        else:
            future = _Done(self._read_job, warp, rot)
        self._job = (future, gen, skip)

    def _collect(self, frame):
        if self._job is None:
            return
        future, gen, skip = self._job
        if not future.done():
            return
        self._job = None
        if gen != self._gen:
            return
        rot, board = future.result()
        if self.rot is None:
            self._orient(frame, rot)
            skip = np.rot90(skip, rot)
            votes = Votes(*board_shape(board))
            if self.kept_votes is not None and \
                    (self.kept_votes.rows, self.kept_votes.cols) == (votes.rows, votes.cols) \
                    and self.kept_votes.agreement(board) >= KEEP_AGREEMENT:
                votes = self.kept_votes            # the same paper came back: keep what we know
            self.kept_votes = None
            self.votes = votes
        else:
            skip = np.rot90(skip, self.rot)
            if self.votes.passes and self.votes.agreement(board, skip) < REPLACE_AGREEMENT:
                self.votes = Votes(self.votes.rows, self.votes.cols)    # different paper
                self._letters = None
                self.matches = []
                self.tracker.reset_reference(frame)
                self.stats["replaced"] = self.stats.get("replaced", 0) + 1
        self.votes.add(board, skip)
        self._update_matches()
        if self.state is State.READ:
            self.state = State.TRACK

    def _read_job(self, warp, rot):
        """Runs on the worker thread. Returns (rotation, board)."""
        if rot is not None:
            return rot, self._read_rotated(warp, rot)
        best_rot, best_board, best_score = 0, None, None
        for k in self._rotation_order(warp):
            board = self._read_rotated(warp, k)
            score = self._orientation_score(board)
            if best_score is None or score > best_score:
                best_rot, best_board, best_score = k, board, score
            if 2 * score[0] > len(self.words):          # clear majority: stop reading
                break
        return best_rot, best_board

    def _rotation_order(self, warp):
        """Rotations sorted by the confidence of a small central sample (speed only)."""
        scores = []
        for k in range(4):
            rotated = np.ascontiguousarray(np.rot90(warp, k))
            rows, cols = rotated.shape[0] // CELL_SIZE, rotated.shape[1] // CELL_SIZE
            n = min(SAMPLE_CELLS, rows, cols)
            r0, c0 = rows // 2 - n // 2, cols // 2 - n // 2
            block = rotated[r0 * CELL_SIZE:(r0 + n) * CELL_SIZE,
                            c0 * CELL_SIZE:(c0 + n) * CELL_SIZE]
            scores.append(_mean_confidence(self.reader(np.ascontiguousarray(block), n, n)))
        return sorted(range(4), key=lambda k: -scores[k])

    def _orientation_score(self, board):
        """Compared in order: exact words, uncertain words, mean confidence."""
        found = [m.status for m in search(board, self.words)]
        return (found.count(Status.FOUND), found.count(Status.UNCERTAIN),
                _mean_confidence(board))

    def _read_rotated(self, warp, rot):
        rotated = np.ascontiguousarray(np.rot90(warp, rot))
        return self.reader(rotated, rotated.shape[0] // CELL_SIZE, rotated.shape[1] // CELL_SIZE)

    def _update_matches(self):
        board = self.votes.board()
        letters = board_letters(board)
        if letters != self._letters:                       # search again only on a real change
            self._letters = letters
            self.matches = search(board, self.words)
            self.stats["searches"] += 1

    # ------------------------------------------------------------ orientation
    def _orient(self, frame, rot):
        """Fix the reading orientation: corners rolled so that TL is the top-left of the text."""
        self.rot = rot
        raw_rows, raw_cols = self.tracker.rows, self.tracker.cols
        rows, cols = (raw_cols, raw_rows) if rot % 2 else (raw_rows, raw_cols)
        corners = np.roll(self.tracker.corners(), -rot, axis=0).astype(np.float32)
        w, h = cols * CELL_SIZE, rows * CELL_SIZE
        flat = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        H = cv2.getPerspectiveTransform(corners, flat)
        H_inv = np.linalg.inv(H)
        warp = cv2.warpPerspective(frame.full, H, (w, h))
        # oriented warp -> raw warp, constant for as long as this sheet stays locked
        self.T = np.linalg.inv(self.tracker.H_inv) @ H_inv
        self.grid = GridResult(corners, H, H_inv, warp, rows, cols)

    def _oriented_track(self, detected):
        if self.rot is None or self.T is None:        # LOCK, or READ before the orientation is known
            raw_rows, raw_cols = self.tracker.rows, self.tracker.cols
            return TrackResult(self.state, self.tracker.H_inv, self.tracker.info.get(
                "reprojection_error", float("inf")), self.tracker.occluded.copy(), detected)
        H_inv = self.tracker.H_inv @ self.T
        return TrackResult(self.state, H_inv, self.tracker.info.get("reprojection_error", float("inf")),
                           np.rot90(self.tracker.occluded, self.rot).copy(), detected)

    def _empty_track(self, detected):
        return TrackResult(self.state, None, float("inf"), np.zeros((1, 1), bool), detected)


def board_shape(board):
    return len(board), len(board[0])


class _Done:
    """A finished 'future' for the non-threaded mode (used by the tests)."""

    def __init__(self, fn, *args):
        self._value = fn(*args)

    def done(self):
        return True

    def result(self):
        return self._value
