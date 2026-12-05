"""Connect Four engine: Player vs AI with Minimax + Alpha-Beta pruning.

Board layout: board[row][col], row 0 is the BOTTOM row (pieces fall toward row 0).
Pieces: 0 = empty, 1 = HUMAN, 2 = AI.

Module A (alpha-beta pruning)  -> minimax()
Module B (depth-limited heuristic) -> _score_window(), heuristic()
"""
import time

ROWS, COLS = 6, 7
EMPTY, HUMAN, AI = 0, 1, 2
WIN_SCORE = 1_000_000
INF = float("inf")

# Search centre columns first: better pruning, and ties resolve toward the centre.
MOVE_ORDER = [3, 2, 4, 1, 5, 0, 6]

# Heuristic weights (see Module B)
CENTER_WEIGHTS = [0, 1, 2, 5, 2, 1, 0]   # value of owning a cell in each column
W_THREE = 100          # 3 own + 1 empty
W_TWO = 10             # 2 own + 2 empty
W_BLOCK_THREE = 120    # opponent 3 + 1 empty (heavier than our own three: blocking first)
W_BLOCK_TWO = 8
W_THREAT_NOW = 50      # empty cell that wins immediately if playable
W_THREAT_GOOD = 40     # future threat on a row with favourable parity
W_THREAT_BAD = 10      # future threat on the wrong parity
W_TRAP = 800           # two stacked threats in one column = forced win


# --------------------------------------------------------------------------
# Board helpers
# --------------------------------------------------------------------------
def new_board():
    return [[EMPTY] * COLS for _ in range(ROWS)]


def opponent(piece):
    return HUMAN if piece == AI else AI


def next_row(board, col):
    """Lowest empty row in `col`, or None when the column is full."""
    for r in range(ROWS):
        if board[r][col] == EMPTY:
            return r
    return None


def valid_moves(board):
    return [c for c in MOVE_ORDER if board[ROWS - 1][c] == EMPTY]


def drop_piece(board, col, piece):
    """Drop a piece in place, return the row it landed in."""
    r = next_row(board, col)
    board[r][col] = piece
    return r


def check_four_at(board, r, c, piece):
    """True if `piece` at (r, c) makes four in a row (cell may still be empty)."""
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        count = 1
        for sign in (1, -1):
            rr, cc = r + dr * sign, c + dc * sign
            while 0 <= rr < ROWS and 0 <= cc < COLS and board[rr][cc] == piece:
                count += 1
                rr += dr * sign
                cc += dc * sign
        if count >= 4:
            return True
    return False


def is_full(board):
    return all(board[ROWS - 1][c] != EMPTY for c in range(COLS))


def format_board(board):
    sym = {EMPTY: ".", HUMAN: "X", AI: "O"}
    lines = [" ".join(sym[board[r][c]] for c in range(COLS)) for r in range(ROWS - 1, -1, -1)]
    lines.append(" ".join(str(c + 1) for c in range(COLS)))
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Module B: heuristic evaluation
# --------------------------------------------------------------------------
def _build_windows():
    """All 69 length-4 windows as tuples of (row, col)."""
    wins = []
    for r in range(ROWS):
        for c in range(COLS):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                er, ec = r + 3 * dr, c + 3 * dc
                if 0 <= er < ROWS and 0 <= ec < COLS:
                    wins.append(tuple((r + i * dr, c + i * dc) for i in range(4)))
    return wins


WINDOWS = _build_windows()


def _score_window(window, piece):
    """Score one 4-cell window from `piece`'s point of view.

    Positive = good for `piece`, negative = good for the opponent.
    The opponent's open three is weighted MORE than our own open three, so the
    search prefers to block it before building its own line (Blocking).
    A window containing both colours can never become a four and scores 0.
    """
    opp = opponent(piece)
    mine, theirs, empty = window.count(piece), window.count(opp), window.count(EMPTY)

    if mine == 4:
        return 100_000
    if theirs == 4:
        return -100_000
    if mine == 3 and empty == 1:
        return W_THREE
    if mine == 2 and empty == 2:
        return W_TWO
    if theirs == 3 and empty == 1:
        return -W_BLOCK_THREE
    if theirs == 2 and empty == 2:
        return -W_BLOCK_TWO
    return 0


def heuristic(board, piece, first_player=HUMAN):
    """Static evaluation of a non-terminal position from `piece`'s point of view.

    Components
      1. Centre control : pieces are weighted by column (middle column is best).
      2. Window scoring : open twos / threes for both sides via _score_window
                          (opponent threes weigh more -> Blocking).
      3. Threat / trap analysis: an empty cell that would complete four is a
         threat. Threats on the right row parity (first player: odd rows,
         second player: even rows) are worth more because gravity eventually
         forces the opponent to play beneath them. Two threats stacked on top
         of each other in one column cannot be defended -> a Trap (forced win).
    """
    opp = opponent(piece)
    score = 0

    # 1. centre control
    for r in range(ROWS):
        for c in range(COLS):
            v = board[r][c]
            if v == piece:
                score += CENTER_WEIGHTS[c]
            elif v == opp:
                score -= CENTER_WEIGHTS[c]

    # 2. windows (+ collect threat cells in the same pass)
    my_threats, opp_threats = set(), set()
    for w in WINDOWS:
        window = [board[r][c] for r, c in w]
        score += _score_window(window, piece)
        if window.count(EMPTY) == 1:
            cnt_p = window.count(piece)
            cnt_o = window.count(opp)
            if cnt_p == 3 or cnt_o == 3:
                cell = w[window.index(EMPTY)]
                (my_threats if cnt_p == 3 else opp_threats).add(cell)

    # 3. threats & traps
    score += _threat_score(board, my_threats, piece == first_player)
    score -= _threat_score(board, opp_threats, opp == first_player)
    return score


def _threat_score(board, threats, is_first_player):
    total = 0
    for r, c in threats:
        playable = r == 0 or board[r - 1][c] != EMPTY
        if playable:
            total += W_THREAT_NOW
        else:
            # first player wants odd rows (1-indexed) = even 0-indexed r
            good_parity = (r % 2 == 0) == is_first_player
            total += W_THREAT_GOOD if good_parity else W_THREAT_BAD
        if (r + 1, c) in threats:      # stacked threats: unstoppable trap
            total += W_TRAP
    return total


# --------------------------------------------------------------------------
# Module A: minimax with alpha-beta pruning
# --------------------------------------------------------------------------
def minimax(board, depth, alpha, beta, maximizing, ai_piece=AI,
            use_pruning=True, stats=None, last_move=None, first_player=HUMAN):
    """Return (best_column, score) from the AI's point of view.

    alpha = best score the MAXIMIZER can already guarantee (a floor)
    beta  = best score the MINIMIZER can already guarantee (a ceiling)
    As soon as alpha >= beta the minimizer would never allow this branch (or the
    maximizer would never need it), so the remaining siblings are irrelevant
    and we `break`. The returned move is identical to plain minimax because
    moves are visited in the same order and only strictly better scores replace
    the current best.
    """
    if stats is None:
        stats = {"nodes": 0, "prunes": 0}
    stats["nodes"] += 1

    # terminal checks (prefer faster wins / slower losses via the depth bonus)
    if last_move is not None:
        lr, lc, lp = last_move
        if check_four_at(board, lr, lc, lp):
            bonus = WIN_SCORE + depth
            return None, (bonus if lp == ai_piece else -bonus)
    moves = valid_moves(board)
    if not moves:
        return None, 0                      # draw
    if depth == 0:
        return None, heuristic(board, ai_piece, first_player)

    opp = opponent(ai_piece)
    if maximizing:
        best_score, best_col = -INF, moves[0]
        for col in moves:
            r = drop_piece(board, col, ai_piece)
            _, score = minimax(board, depth - 1, alpha, beta, False, ai_piece,
                               use_pruning, stats, (r, col, ai_piece), first_player)
            board[r][col] = EMPTY
            if score > best_score:
                best_score, best_col = score, col
            if use_pruning:
                alpha = max(alpha, best_score)      # raise the floor
                if alpha >= beta:                   # minimizer already has better
                    stats["prunes"] += 1
                    break
        return best_col, best_score
    else:
        best_score, best_col = INF, moves[0]
        for col in moves:
            r = drop_piece(board, col, opp)
            _, score = minimax(board, depth - 1, alpha, beta, True, ai_piece,
                               use_pruning, stats, (r, col, opp), first_player)
            board[r][col] = EMPTY
            if score < best_score:
                best_score, best_col = score, col
            if use_pruning:
                beta = min(beta, best_score)        # lower the ceiling
                if alpha >= beta:                   # maximizer already has better
                    stats["prunes"] += 1
                    break
        return best_col, best_score


def best_move(board, ai_piece=AI, depth=5, use_pruning=True, first_player=HUMAN):
    """Run the search and return (column, info) where info has nodes/time/score."""
    stats = {"nodes": 0, "prunes": 0}
    work = [row[:] for row in board]        # never touch the caller's board
    t0 = time.perf_counter()
    col, score = minimax(work, depth, -INF, INF, True, ai_piece,
                         use_pruning, stats, None, first_player)
    elapsed = time.perf_counter() - t0
    return col, {"nodes": stats["nodes"], "prunes": stats["prunes"],
                 "time": elapsed, "score": score, "depth": depth,
                 "pruning": use_pruning}


# --------------------------------------------------------------------------
# Player vs AI (terminal version; the notebook has a clickable widget version)
# --------------------------------------------------------------------------
def play_cli(depth=5, human_first=True):
    board = new_board()
    first = HUMAN if human_first else AI
    turn = first
    while True:
        print("\n" + format_board(board))
        if turn == HUMAN:
            try:
                col = int(input("Your move (1-7): ")) - 1
            except ValueError:
                print("Enter a number 1-7.")
                continue
            if not 0 <= col < COLS or next_row(board, col) is None:
                print("Illegal move.")
                continue
        else:
            col, info = best_move(board, AI, depth, True, first)
            print(f"AI plays {col + 1}  (nodes={info['nodes']}, {info['time']:.2f}s)")
        r = drop_piece(board, col, turn)
        if check_four_at(board, r, col, turn):
            print("\n" + format_board(board))
            print("You win!" if turn == HUMAN else "AI wins!")
            return
        if is_full(board):
            print("\n" + format_board(board))
            print("Draw.")
            return
        turn = opponent(turn)


if __name__ == "__main__":
    import sys
    play_cli(depth=int(sys.argv[1]) if len(sys.argv) > 1 else 5)
