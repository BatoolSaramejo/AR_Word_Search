from .contracts import Status, WordMatch

MAX_SUBSTITUTIONS = 2     
CANDIDATE_GAP = 0.02      

DIRECTIONS = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)]
DIRECTION_NAMES = {(0, 1): "right", (0, -1): "left", (1, 0): "down", (-1, 0): "up",
                   (1, 1): "down-right", (-1, -1): "up-left",
                   (1, -1): "down-left", (-1, 1): "up-right"}


def load_words(path):
    with open(path, encoding="utf-8") as f:
        return [line.strip().upper() for line in f if line.strip()]


def board_letters(board):
    return ["".join(cell.letter for cell in row) for row in board]


def find_exact(letters, word):
    rows, cols = len(letters), len(letters[0])
    found, seen = [], set()
    for r in range(rows):
        for c in range(cols):
            if letters[r][c] != word[0]:
                continue
            for dr, dc in DIRECTIONS:
                end_r, end_c = r + dr * (len(word) - 1), c + dc * (len(word) - 1)
                if not (0 <= end_r < rows and 0 <= end_c < cols):
                    continue
                cells = [(r + i * dr, c + i * dc) for i in range(len(word))]
                if all(letters[cr][cc] == ch for (cr, cc), ch in zip(cells, word)):
                    key = frozenset(cells)      # a palindrome is found from both ends
                    if key not in seen:
                        seen.add(key)
                        found.append((cells, (dr, dc)))
    return found


def find_tolerant(board, word, max_subs):
    rows, cols = len(board), len(board[0])
    found, seen = [], set()
    for r in range(rows):
        for c in range(cols):
            for dr, dc in DIRECTIONS:
                end_r, end_c = r + dr * (len(word) - 1), c + dc * (len(word) - 1)
                if not (0 <= end_r < rows and 0 <= end_c < cols):
                    continue
                cells = [(r + i * dr, c + i * dc) for i in range(len(word))]
                subs, total = 0, 0.0
                for (cr, cc), ch in zip(cells, word):
                    cell = board[cr][cc]
                    scores = dict(cell.candidates)
                    if cell.letter == ch:
                        total += cell.confidence
                    elif ch in scores and cell.confidence - scores[ch] <= CANDIDATE_GAP + 1e-9:
                        subs += 1
                        total += scores[ch]
                    else:
                        subs = max_subs + 1
                    if subs > max_subs:
                        break
                else:
                    key = frozenset(cells)
                    if key not in seen:
                        seen.add(key)
                        found.append((cells, (dr, dc), subs, total / len(word)))
    found.sort(key=lambda o: (o[2], -o[3]))     
    return found


def search(board, words, tolerance=MAX_SUBSTITUTIONS):
    letters = board_letters(board)
    results = []
    for word in words:
        occurrences = find_exact(letters, word) if len(word) > 1 else []
        if occurrences:
            cells, direction = occurrences[0]
            results.append(WordMatch(word, Status.FOUND, cells, direction,
                                     [c for c, _ in occurrences[1:]]))
            continue
        allowed = min(tolerance, (len(word) - 1) // 2)
        tolerant = find_tolerant(board, word, allowed) if allowed > 0 else []
        if tolerant:
            cells, direction = tolerant[0][0], tolerant[0][1]
            results.append(WordMatch(word, Status.UNCERTAIN, cells, direction,
                                     [o[0] for o in tolerant[1:]]))
        else:
            results.append(WordMatch(word, Status.NOT_FOUND, []))
    return results
