# Installation

## Requirements

- Windows PowerShell instructions below (the package also works in a standard
  Python virtual environment on other platforms).
- Python 3.12.
- Git LFS to retrieve the validated SISO inference bundle after cloning.
- A Python environment with `pip`; `uv` is optional.
- Network access for first-time dependency installation, including Sionna and
  its PyTorch dependencies.

## Windows setup

From the repository root:

```powershell
git lfs install
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
git lfs pull
```

The editable install registers the `sona` command. `requirements.txt` is the
runtime and research dependency list; Sionna is pinned to `2.2.1`. The
`pyproject.toml` file defines the package, Python requirement, and CLI entry
point without duplicating the dependency list.

If using pip in an environment where pip is installed:

```powershell
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Verify the environment

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\sona.exe --help
.\.venv\Scripts\python.exe -m pytest -q
```

The SISO and OFDM modes require the validated Experiment 25 and Experiment 35
bundles under `outputs/`. The Experiment 25 bundle uses Git LFS. A missing or
invalid bundle produces a clear error for that mode; it does not prevent the
dashboard from showing independent reports or launching a mode that does not
use that artifact. Public aggregate summaries and selected figures are in
`outputs/sona/public_release/`; full generated reports are local research
outputs and are not all part of the public snapshot.

## Hardware and GPU

The SISO Random Forest path runs on CPU. The MIMO module uses Sionna's
PyTorch-based equalizers, but this implementation constructs CPU tensors and
does not require or select a GPU. No CUDA runtime is required by SONA's
simulation orchestration.
