# Utils

Helpers in `phoskintime/common/utils/`.

### `display.py`
- `format_duration(seconds)`: human-readable durations for the log formatter (`phoskintime/config/logconf.py`).

### `tables.py`
- **Purpose**: Generates hierarchical tables for alpha and beta values of a KinOpt result workbook and saves them in
  LaTeX and CSV formats (`pixi run python -m phoskintime.common.utils.tables <kinopt_results.xlsx> [--outdir <dir>]`; default
  output: the `[paths]` results directory).
- **Key Features**:
  - Processes alpha and beta values from Excel files.
  - Creates hierarchical tables with multi-index columns for easy comparison.
  - Saves tables as LaTeX and CSV files for further analysis.
  - Generates a master LaTeX file to include all individual tables.

The protwise report and LaTeX helpers (`display.py` report functions, `latexit.py`) were removed with protwise in
v0.7.0.
