# Connect Four: Player vs AI (Minimax + Alpha-Beta Pruning)

Week 4 homework: adversarial search optimization in decision making.
You play against an AI that uses depth-limited Minimax with alpha-beta pruning and a
hand-written heuristic (centre control, blocking, trap/threat detection).

## Files

| File | Purpose |
|---|---|
| `connect4.py` | Game engine and AI: `minimax` (Module A), `_score_window` and `heuristic` (Module B), terminal Player vs AI |
| `connect4_alpha_beta.ipynb` | Code walkthrough, Q1/Q2 benchmarks and analysis (outputs saved), interactive Player vs AI board |
| `requirements.txt` | Python dependencies |

## Installation

Requires Python 3.9+.

```bash
# 1. get the code
git clone https://github.com/Sidhartha443/connect-four-ai.git
cd connect-four-ai

# 2. (recommended) create a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. install dependencies
pip install -r requirements.txt
```

## Run

**Notebook (benchmarks + clickable board):**

```bash
jupyter lab connect4_alpha_beta.ipynb
```

Then use `Kernel > Restart Kernel and Run All Cells`. The run takes about a minute (most of it is the
depth-8 timing run in Q2). The last cell shows the interactive board: click a column to drop a piece
(you are red, the AI is yellow); use the slider to change the AI depth.

**Terminal:**

```bash
python connect4.py 5      # AI search depth 5 (default); enter columns 1-7
```

## How it works

* **Module A, alpha-beta:** `minimax(..., use_pruning=True)` tightens `alpha` (maximizer's floor) and
  `beta` (minimizer's ceiling) and `break`s when `alpha >= beta`. With `use_pruning=False` the same code is
  plain Minimax. Moves are searched centre-first and only strictly better scores replace the best, so the
  chosen move is identical with and without pruning (verified in the notebook on random positions).
* **Module B, heuristic:** column-weighted centre control; open twos/threes via `_score_window` (opponent
  threes weigh more, so blocking is preferred); threat cells with row-parity weighting and a large bonus for
  two stacked threats (a forced win).

## Results (Q1/Q2)

Measured by the notebook (numbers vary slightly with hardware):

* **Q1, depth 5:** alpha-beta explored about 90% fewer nodes than plain Minimax (about 57.7k vs 5.6k nodes
  summed over three positions) and returned the same move and score in every case.
* **Q2:** depths 4-6 are near-instant; a slight pause appears at depth 7 and depth 8 takes over half a second.
  For limited hardware, depth 5 (up to 6) is the recommended limit. Full analysis is in the notebook.
