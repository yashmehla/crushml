<div align="center">

# crushml

**One-command ML model compressor, quantizer & edge/browser bundler.**  
Sweep `FP32` / `FP16` / `INT8`, measure real accuracy & latency trade-offs, inspect flipped predictions, and emit copy-paste Python & WebGPU code.

[![CI](https://github.com/yashmehla/crushml/actions/workflows/ci.yml/badge.svg)](https://github.com/yashmehla/crushml/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/crushml.svg)](https://pypi.org/project/crushml/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Good First Issues](https://img.shields.io/github/issues/yashmehla/crushml/good%20first%20issue?label=good%20first%20issues&color=7057ff)](https://github.com/yashmehla/crushml/labels/good%20first%20issue)
[![Help Wanted](https://img.shields.io/github/issues/yashmehla/crushml/help%20wanted?label=help%20wanted&color=008672)](https://github.com/yashmehla/crushml/labels/help%20wanted)

</div>

<p align="center">
  <img src="https://raw.githubusercontent.com/yashmehla/crushml/main/docs/studio.jpg" alt="crushml Quantization & Edge Deployment Studio" width="100%" />
</p>

---

## Why `crushml`?

Exporting a trained model to **ONNX**, quantizing weights (`FP16` / `INT8`), benchmarking CPU/edge latency, verifying that accuracy didn't silently collapse, and wiring up `onnxruntime-web` for browser or Next.js deployment usually takes days of brittle glue scripts.

`crushml` turns that whole pipeline into **one command**:

```bash
# Try it immediately with zero setup:
uvx crushml run --demo --ui
```

---

## Features

- **Precision Sweep (`FP32` → `FP16` → `INT8`):** Automatically benchmarks file size reduction, `p50`/`p95` CPU latency, cosine output similarity, accuracy delta, and exact per-sample prediction flips.
- **Multi-Format Support:**
  - Zero-bloat NumPy & `scikit-learn` `.pkl` checkpoints (including `best_model.pkl` exported by [`siftml`](https://github.com/yashmehla/siftml)).
  - `.onnx` models via `onnxruntime` (`[onnx]` extra).
  - `.pt` / `.pth` TorchScript checkpoints via automatic ONNX export (`[torch]` extra).
- **Pareto Studio (Local Web UI):** Interactive SVG Size-vs.-Accuracy Pareto chart, variant comparison table, and sample-flip inspector.
- **Ready-to-Deploy Snippets:** Generates working `infer.py` (CPU/Edge) and `infer.ts` (`onnxruntime-web` WebGPU/WASM for Next.js & browsers) in every run.

---

## Installation

```bash
# Run without installing globally (recommended)
uvx crushml run --demo --ui

# Or install with pip / pipx
pip install crushml

# Optional ONNX Runtime or PyTorch support
pip install "crushml[onnx]"
pip install "crushml[torch]"
```

---

## Usage

### Compress a Model (`siftml` `.pkl`, `.onnx`, or `.pt`)

```bash
crushml run best_model.pkl --ui
crushml run model.onnx --ui
crushml run model.pt --input-shape 1,3,224,224 --max-drop 0.02 --ui
```

### Script a run

```bash
crushml run --demo --json > result.json
```

`--json` writes the same result object as the saved `results.json`, without
the spinner, table or summary. Diagnostics go to stderr. Use `--ui` separately.

Add `--fail-on-drop --max-drop 0.02` to exit with status 1 after printing the
report if the recommended variant loses more than two percentage points of
accuracy. The check applies only when the backend measures accuracy.

### Re-open a Saved Compression Studio

```bash
crushml ui .crushml/20261229-224500/results.json
```

---

## Ecosystem Workflow (`siftml` + `crushml`)

```mermaid
flowchart LR
    A[Dataset] -->|uvx siftml run| B[Pick Best Model & Debug Failures]
    B -->|exports best_model.pkl| C[uvx crushml run best_model.pkl]
    C --> D[FP32 / FP16 / INT8 Pareto Sweep]
    D --> E[Compressed Artifact + infer.py + infer.ts]
```

---

## Development

```bash
git clone https://github.com/yashmehla/crushml.git
cd crushml
pip install -e ".[dev]"
pytest
ruff check src tests
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on submitting issues and pull requests.

## Contributing & Roadmap (`v0.2.0`)

Pull requests are very welcome! Check out our open contributor-friendly issues:

- [`good first issue`](https://github.com/yashmehla/crushml/labels/good%20first%20issue) — newcomer-friendly tasks (e.g., `--json` CI output, table-to-Pareto hover sync)
- [`help wanted`](https://github.com/yashmehla/crushml/labels/help%20wanted) — `v0.2.0` features (real `--val` ONNX evaluation, `FP16` + Static `INT8` calibration, `.pkl` → `.onnx` export)
- [GitHub Discussions](https://github.com/yashmehla/crushml/discussions) — ideas, feedback, and Q&A

---

## License

MIT © [Yash Mehla](https://github.com/yashmehla)
