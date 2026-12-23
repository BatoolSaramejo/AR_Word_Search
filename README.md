# Real-Time AR Word Search Solver

Classical computer vision only (Python, OpenCV, NumPy): the camera sees a printed
word search, the letters are read by template matching, the words are searched in
8 directions and drawn on the sheet in the live video.

## Run

```
pip install -r requirements.txt
python -m ar_wordsearch --source 0 --words data/words.txt [--mirror] [--debug]
```

`--source` can be a camera index, a video file, a stream URL
(phone camera: `http://IP:8080/video`) or an image folder.
The sample sheets in `data/examples/sheets` use `data/examples/words.txt` or their
own `data/examples/*_words.txt`.

Keys: `q`/`Esc` quit, `space` pause, `r` reset, `d` debug, `s` save snapshot.

## Structure

| File | Task |
|---|---|
| `video_io.py`, `preprocessing.py`, `perf.py` | T1 video and preprocessing |
| `grid_detector.py` | T2 grid detection and perspective |
| `letter_reader.py`, `word_search.py` | T3 reading and search |
| `tracker.py`, `pipeline.py` | T4 tracking and state machine |
| `ar_renderer.py`, `app.py` | T5 overlay and application |

## Tests and experiments

```
python -m unittest
python -m tools.compare_filters
python -m tools.compare_thresholds
python -m tools.compare_reading
python -m tools.confusion_matrix
python -m tools.check_t4
python -m tools.snapshot_accuracy data/examples/grid_8x8_a_grid.txt
```

Measurements are written to `results/`.

## Known limits

- Very strong tilt (about 30 degrees and more) can lose words.
- The extra J and C templates were tuned on the sample sheets; other fonts may read worse.
- The first full read of a large grid takes a few seconds.
- A slow webcam limits the frame rate; a phone stream or a video file is faster.
