# Contributing

Build from the repository root and run `make test` on Linux or `mingw32-make test` on Windows. Only the optional training path needs NumPy and PyTorch.

- For a rule or solver change, add a small position to [tests/test_engine.py](tests/test_engine.py). Check both the future margin and the action set when possible.
- For a search change, record the initial positions, the clock or visit limit, CPU, compiler, memory and thread count. Alternate sides when comparing agents.
- Format handwritten C++ with the checked-in [clang-format configuration](.clang-format). Keep generated weights, the generated time table and vendored sources out of formatting changes.
- For model changes, describe the label source, split method and evaluation results. Do not include private game records or platform credentials.

Contributions are accepted under the [MIT license](LICENSE).
