# DotsAndBoxes

[简体中文](README.md) · [Training](training/README.md) · [MIT license](LICENSE)

A CPU-only C++17 engine for **5×5 boxes on a 6×6 dot grid**. Play in a terminal, request moves over JSON Lines, or solve smaller boards and late positions exactly. The engine is based on competition build v36c. Both the neural weights and the time policy are embedded in the binary.

## Quick start

Use an x86-64 CPU with POPCNT, GCC 12 or later, GNU Make and Python 3.10+. The compact Transformer needs AVX2 and FMA. The engine falls back to its smaller evaluator when these instructions are unavailable. The engine has no Python or PyTorch runtime dependency.

On Linux, run these commands from the repository root.

```sh
make
python3 -m game.play --ms 150
build/dots --solve --proof-extension mixed < examples/solve.jsonl
make test
```

For Windows PowerShell, put the MSYS2 UCRT64 compiler, GNU Make and Python on PATH.

```powershell
mingw32-make
python -m game.play --ms 150
Get-Content examples/solve.jsonl | .\build\dots.exe --solve --proof-extension mixed
mingw32-make test
```

Enter a free edge number or `q` to quit. Use `--second` to play second or `--self-play` to watch two engine players. Capturing a box retains the turn. The first side to 13 boxes wins.

To build just the engine, run `g++ -std=gnu++17 -O2 -mpopcnt -pthread src/main.cpp -o dots`.

## Engine interface

Send one JSON object per line. Supply the occupied-edge bitmask as a decimal **string**. The least significant bit represents edge 0. Number the 30 horizontal edges first, then the 30 vertical edges, both in row-major order. Scores are relative to the player to move.

```json
{"mask":"255","own":0,"other":0,"ms":150}
```

| Mode | Result |
| --- | --- |
| `--analyze` | Search for a legal move within an approximate budget in milliseconds |
| `--analyze-visits` | Search with a positive `visits` limit |
| `--infer` | Return a signed evaluation and policy logits |
| `--solve` | Compute future margin and optimal edges on boards from 1×1 to 5×5 |
| `--solve-binary` | Check for a strict win and try to return a winning edge |
| No arguments | Persistent competition protocol |

A timed-out solve can be inconclusive. Check `exact` before using a margin. On boards with an even number of boxes, binary `loss` includes ties. Use `--solve` to distinguish them.

## Inside the engine

The search combines [PUCT](src/search/mcts.hpp), [chain reductions](src/search/mixed_chain.hpp), a [margin-based alpha-beta solver](src/search/exact.hpp) and a [hybrid evaluator](src/model/transformer/hybrid.hpp). A 177,106-parameter Transformer uses one global token, 60 edges and 25 boxes from 8 through 25 occupied edges. A two-core tournament configuration can share proof bounds between workers. The [time planner](tools/fit_time_policy.py) generates a lookup table for the cumulative match clock.

The [training tools](training/README.md) support custom data and a self-contained demonstration. The historical game corpus is excluded. The sample training run demonstrates the interface and does not reproduce the competition weights.

The original code and embedded model parameters are released under the [MIT license](LICENSE). [nlohmann/json 3.12.0](third_party/nlohmann/LICENSE.MIT) retains its own notices. OpenAI Codex assisted with development.
