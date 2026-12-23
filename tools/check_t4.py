"""T4 check: runs the whole pipeline on fake camera videos and measures it.

    python -m tools.check_t4                       # every scenario on the 8x8 sheet
    python -m tools.check_t4 --sheet grid_16x16_a  # another sheet
    python -m tools.check_t4 --scenario occlusion --video results/t4_occlusion.mp4
    python -m tools.check_t4 --realtime            # frames paced at 30 FPS, reading on its thread

Writes results/t4_<sheet>.csv (one row per frame) and results/t4_<sheet>_summary.json.
Truth comes from tools.synth_scene, which knows the exact grid corners of every frame.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.contracts import CELL_SIZE, State
from ar_wordsearch.pipeline import Pipeline
from ar_wordsearch.word_search import board_letters, load_words, search
from tools.synth_scene import Scene, blend_pose, pose, to_frame

ROOT = Path(__file__).resolve().parents[1]
SHEETS = ROOT / "data" / "examples" / "sheets"
EXAMPLES = ROOT / "data" / "examples"
RESULTS = ROOT / "results"

A = pose(cx=520, cy=340, size=0.72)
B = pose(cx=760, cy=390, size=0.9, angle=70, tilt_x=0.5, tilt_y=-0.3)


def hold(p, n, **kw):
    return [dict(pose=p, **kw) for _ in range(n)]


def ramp(a, b, n, **kw):
    out = []
    for i in range(n):
        t = (i + 1) / n
        t = t * t * (3 - 2 * t)                      # smoothstep: starts and ends gently
        out.append(dict(pose=blend_pose(a, b, t), **kw))
    return out


def scenarios(rows, cols, other_sheet):
    cover = (rows, cols, rows // 4, rows // 4 + rows // 2, cols // 2, cols)   # 25 % of the cells
    gone = pose(cx=-6000)                                                     # sheet out of view
    return {
        "static": hold(A, 60, noise=2),
        "rot90": hold(pose(angle=90, size=0.72), 50, noise=2),
        "rot180": hold(pose(angle=180, size=0.72), 50, noise=2),
        "rot270": hold(pose(angle=270, size=0.72), 50, noise=2),
        "pan_zoom_rotate": hold(A, 20) + ramp(A, B, 120) + hold(B, 30),
        "occlusion": hold(A, 25) + hold(A, 40, cover=cover) + hold(A, 20),
        "blur_burst": hold(A, 25) + ramp(A, pose(cx=600, cy=360, size=0.72, angle=8), 6, blur=29)
                      + hold(pose(cx=600, cy=360, size=0.72, angle=8), 25),
        "lighting": hold(A, 20) + [dict(pose=A, light=1 - 0.5 * i / 40, gradient=0.8 * i / 40)
                                   for i in range(40)] + hold(A, 10, light=0.5, gradient=0.8),
        "leave_and_return": hold(A, 30) + hold(gone, 12) + hold(B, 50),
        "swap_paper": hold(A, 30) + hold(gone, 8) + hold(A, 50, sheet=other_sheet),
        "swap_in_place": hold(A, 30) + hold(A, 70, sheet=other_sheet),
        "zoom_out": hold(pose(size=0.95), 20) + ramp(pose(size=0.95), pose(size=0.25), 120)
                    + hold(pose(size=0.25), 10),
        "tilt": hold(A, 20) + ramp(A, pose(cx=520, cy=340, size=0.72, tilt_x=3.6), 120),
    }


def apparent_tilt(corners):
    """Rough tilt of the sheet in degrees from how much a square looks squeezed."""
    c = np.asarray(corners)
    w = (np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3])) / 2
    h = (np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[2] - c[1])) / 2
    aspect = min(w, h) / max(w, h)
    return float(np.degrees(np.arccos(np.clip(aspect, 0, 1))))


def truth_board(name):
    from ar_wordsearch.contracts import CellReading
    rows = [l.strip() for l in open(EXAMPLES / f"{name}_grid.txt") if l.strip()]
    return [[CellReading([(ch, 1.0)]) for ch in row] for row in rows]


def run(name, scene_by_sheet, specs, words_by_sheet, realtime=False, video=None, show=False):
    first = specs[0].get("sheet", scene_by_sheet["main"])
    pipe = Pipeline(words_by_sheet[scene_by_sheet["main"]], async_read=realtime)
    records, writer = [], None
    for i, spec in enumerate(specs):
        sheet = spec.get("sheet", scene_by_sheet["main"])
        scene = scene_by_sheet[sheet]
        kw = {k: v for k, v in spec.items() if k not in ("pose", "sheet")}
        image, _ = scene.render(spec["pose"], rng=np.random.default_rng(i), **kw)
        frame = to_frame(image, i)
        t0 = time.perf_counter()
        reads_before = pipe.stats["reads"]
        grid, track, matches = pipe.process(frame)
        ms = (time.perf_counter() - t0) * 1000
        rec = dict(scenario=name, frame=i, sheet=sheet, state=track.state.name, ms=round(ms, 2),
                   full_detect=int(track.full_detect_used), read_started=int(pipe.stats["reads"] > reads_before),
                   corner_err=None, tilt=None, cell_px=None, occ_gt=0, occ_tp=0, occ_fp=0)
        visible = spec["pose"]["cx"] > -1000
        if grid is not None and track.H_inv is not None and visible:
            w, h = grid.cols * CELL_SIZE, grid.rows * CELL_SIZE
            c = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(1, 4, 2),
                                         track.H_inv).reshape(4, 2)
            truth = scene.corners(spec["pose"])
            rec["corner_err"] = round(float(np.mean(np.linalg.norm(c - truth, axis=1))), 2)
            rec["tilt"] = round(apparent_tilt(truth), 1)
            rec["cell_px"] = round(float(np.linalg.norm(truth[1] - truth[0]) / grid.cols), 1)
            if "cover" in spec:
                _, _, r0, r1, c0, c1 = spec["cover"]
                gt = np.zeros((grid.rows, grid.cols), bool)
                gt[r0:r1, c0:c1] = True
                rec["occ_gt"] = int(gt.sum())
                rec["occ_tp"] = int((gt & track.occluded).sum())
                rec["occ_fp"] = int((~gt & track.occluded).sum())
            else:
                rec["occ_fp"] = int(track.occluded.sum())
        records.append(rec)
        if video or show:
            from ar_wordsearch.ar_renderer import render
            shown = render(image.copy(), grid, track, matches, 1000 / max(ms, 1), debug=True)
            cv2.putText(shown, f"{name} #{i}", (10, shown.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            if video:
                if writer is None:
                    Path(video).parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30,
                                             (shown.shape[1], shown.shape[0]))
                writer.write(shown)
            if show:
                cv2.imshow("check_t4", shown)
                if cv2.waitKey(1) == 27:
                    break
        if realtime:
            time.sleep(max(0, 1 / 30 - (time.perf_counter() - t0)))
    if writer:
        writer.release()
    return pipe, records


def summarize(name, pipe, records, specs, scene_by_sheet, words_by_sheet):
    final_sheet = specs[-1].get("sheet", scene_by_sheet["main"])
    states = [r["state"] for r in records]
    errs = [r["corner_err"] for r in records if r["corner_err"] is not None and r["state"] == "TRACK"]
    ms = np.array([r["ms"] for r in records])
    plain = np.array([r["ms"] for r in records if not r["read_started"]])
    out = dict(scenario=name, frames=len(records), final_state=states[-1],
               frames_in={s: states.count(s) for s in sorted(set(states))},
               full_detect_ratio=round(pipe.full_detect_ratio, 3), stats=pipe.stats,
               median_ms=round(float(np.median(ms)), 1), p95_ms=round(float(np.percentile(ms, 95)), 1),
               median_ms_without_read_frames=round(float(np.median(plain)), 1),
               median_fps=round(1000 / float(np.median(ms)), 1),
               corner_err_mean=round(float(np.mean(errs)), 2) if errs else None,
               corner_err_max=round(float(np.max(errs)), 2) if errs else None)
    if pipe.votes is not None and final_sheet in words_by_sheet:
        truth = board_letters(truth_board(final_sheet))
        got = board_letters(pipe.votes.board())
        same = sum(a == b for t, g in zip(truth, got) for a, b in zip(t, g))
        out["letters_correct"] = f"{same}/{len(truth) * len(truth[0])}"
        expected = {m.word: m.status.name
                    for m in search(truth_board(final_sheet), words_by_sheet[scene_by_sheet["main"]])}
        have = {m.word: m.status.name for m in pipe.matches}
        out["words_match_truth"] = f"{sum(expected[w] == have.get(w) for w in expected)}/{len(expected)}"
    occ = [r for r in records if r["occ_gt"]]
    if occ:
        settled = occ[10:] or occ
        out["occlusion_recall"] = round(sum(r["occ_tp"] for r in settled) / sum(r["occ_gt"] for r in settled), 3)
        out["occlusion_false_cells_per_frame"] = round(float(np.mean([r["occ_fp"] for r in settled])), 2)
    if name == "zoom_out":
        ok = [r for r in records if r["state"] == "TRACK" and r["corner_err"] is not None and r["corner_err"] < 3]
        out["smallest_cell_px_tracked"] = min(r["cell_px"] for r in ok) if ok else None
    if name == "tilt":
        ok = [r for r in records if r["state"] == "TRACK" and r["corner_err"] is not None and r["corner_err"] < 3]
        out["largest_tilt_deg_tracked"] = max(r["tilt"] for r in ok) if ok else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", default="grid_8x8_a")
    ap.add_argument("--other", default=None, help="second sheet for the swap scenarios")
    ap.add_argument("--scenario", default=None)
    ap.add_argument("--realtime", action="store_true", help="pace at 30 FPS, read on a worker thread")
    ap.add_argument("--video", default=None, help="write the annotated result to this .mp4")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    other = args.other or ("grid_8x8_b" if "8x8" in args.sheet else "grid_16x16_b")
    scene_by_sheet = {"main": args.sheet, args.sheet: Scene(SHEETS / f"{args.sheet}.png"),
                      other: Scene(SHEETS / f"{other}.png", seed=3)}
    words_by_sheet = {s: load_words(EXAMPLES / f"{s}_words.txt") for s in (args.sheet, other)}
    rows = cols = int(args.sheet.split("_")[1].split("x")[0])
    plan = scenarios(rows, cols, other)
    names = [args.scenario] if args.scenario else list(plan)

    RESULTS.mkdir(exist_ok=True)
    all_records, summaries = [], []
    print(f"{'scenario':18} {'final':6} {'det%':>5} {'ms':>6} {'fps':>5} {'err px':>7}  letters  words  extra")
    for name in names:
        pipe, records = run(name, scene_by_sheet, plan[name], words_by_sheet,
                            realtime=args.realtime, video=args.video, show=args.show)
        s = summarize(name, pipe, records, plan[name], scene_by_sheet, words_by_sheet)
        pipe.close()
        all_records += records
        summaries.append(s)
        extra = {k: s[k] for k in ("occlusion_recall", "occlusion_false_cells_per_frame",
                                   "smallest_cell_px_tracked", "largest_tilt_deg_tracked") if k in s}
        print(f"{name:18} {s['final_state']:6} {100 * s['full_detect_ratio']:5.1f} {s['median_ms']:6.1f} "
              f"{s['median_fps']:5.1f} {str(s['corner_err_mean']):>7}  {s.get('letters_correct', '-'):>7}  "
              f"{s.get('words_match_truth', '-'):>5}  {extra if extra else ''}")
    import csv
    csv_path = RESULTS / f"t4_{args.sheet}.csv"
    json_path = RESULTS / f"t4_{args.sheet}_summary.json"
    if args.scenario and csv_path.exists() and json_path.exists():     # keep the other scenarios
        with open(csv_path, newline="") as f:
            old_rows = [r for r in csv.DictReader(f) if r["scenario"] != args.scenario]
        with open(json_path) as f:
            old_summaries = [r for r in json.load(f) if r["scenario"] != args.scenario]
        all_records = old_rows + all_records
        summaries = old_summaries + summaries
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_records[0].keys()))
        w.writeheader()
        w.writerows(all_records)
    with open(json_path, "w") as f:
        json.dump(summaries, f, indent=2, default=str)
    print(f"saved results/t4_{args.sheet}.csv and results/t4_{args.sheet}_summary.json")


if __name__ == "__main__":
    main()
