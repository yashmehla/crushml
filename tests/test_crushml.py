"""Tests for crushml quantization primitives, CLI, and FastAPI UI."""

from __future__ import annotations

import asyncio
import json
import pickle
from pathlib import Path

import httpx
import numpy as np
from sklearn.datasets import make_classification
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from typer.testing import CliRunner

from crushml.cli import app
from crushml.engine import CrushConfig, run_crush
from crushml.quantize import dequantize_int8, quantize_int8_symmetric
from crushml.server import create_app


def test_symmetric_int8_roundtrip() -> None:
    rng = np.random.default_rng(7)
    w = rng.normal(0, 0.5, size=(32, 16)).astype(np.float32)
    q, sc = quantize_int8_symmetric(w, per_channel=True)
    assert q.dtype == np.int8
    recon = dequantize_int8(q, sc)
    err = float(np.max(np.abs(w - recon)))
    assert err < 0.03


def test_demo_sweep_and_artifacts(tmp_path: Path) -> None:
    cfg = CrushConfig(demo=True, output_dir=str(tmp_path))
    res = run_crush(cfg)

    assert res.compression_ratio >= 1.0
    assert len(res.variants) == 4
    assert Path(res.best_artifact_path).exists()
    assert Path(res.python_snippet_path).exists()
    assert Path(res.ts_snippet_path).exists()
    assert Path(res.report_path).exists()
    assert "onnxruntime-web" in Path(res.ts_snippet_path).read_text(encoding="utf-8")


def test_pickled_sklearn_handoff(tmp_path: Path) -> None:
    X, y = make_classification(n_samples=160, n_features=10, n_classes=2, random_state=42)
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(32, 16), max_iter=400, early_stopping=True, random_state=42
                ),
            ),
        ]
    )
    pipe.fit(X, y)
    pkl_path = tmp_path / "best_model.pkl"
    with pkl_path.open("wb") as f:
        pickle.dump(pipe, f)

    cfg = CrushConfig(model_path=str(pkl_path), output_dir=str(tmp_path / "out"))
    res = run_crush(cfg)
    assert res.best_size_kb <= res.baseline_size_kb
    assert Path(res.results_path).exists()


def test_cli_demo_and_ui_api(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["run", "--demo", "--output", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "crushml Summary" in result.output

    results_files = list(tmp_path.glob("*/results.json"))
    assert len(results_files) == 1

    fastapi_app = create_app(results_files[0])

    async def check_endpoints() -> None:
        transport = httpx.ASGITransport(app=fastapi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            html = await client.get("/")
            assert html.status_code == 200
            assert "crushml" in html.text

            payload = json.loads((await client.get("/api/results")).text)
            assert payload["recommended_variant"]
            assert "ts_snippet" in payload
            assert "python_snippet" in payload

    asyncio.run(check_endpoints())


def test_cli_json_matches_saved_results(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["run", "--demo", "--json", "--output", str(tmp_path)])
    assert result.exit_code == 0, result.output
    saved = next(tmp_path.glob("*/results.json"))
    payload = json.loads(result.stdout)
    assert payload == json.loads(saved.read_text(encoding="utf-8"))
    assert payload["recommended_variant"]


def test_cli_json_invalid_input_keeps_stdout_empty(tmp_path: Path) -> None:
    runner = CliRunner()
    for args, reason in (
        ([], "model path"),
        (["--demo", "--ui"], "--ui"),
        (["--demo", "--input-shape", "1,x"], "input shape"),
        (["--demo", "--max-drop", "nan"], "--max-drop"),
    ):
        result = runner.invoke(app, ["run", "--json", "--output", str(tmp_path), *args])
        assert result.exit_code == 2
        assert result.stdout == ""
        assert reason in result.stderr


def test_cli_drop_gate_preserves_json() -> None:
    from unittest.mock import patch

    with patch("crushml.cli.run_crush") as run:
        run.return_value.recommended_variant = "picked"
        run.return_value.variants = [
            {"variant": "other", "accuracy_delta": -0.5},
            {"variant": "picked", "accuracy_delta": -0.02},
        ]
        run.return_value.to_dict.return_value = {"recommended_variant": "picked"}
        for limit, code in (("0.02", 0), ("0.01", 1)):
            args = ["run", "--demo", "--json", "--max-drop", limit, "--fail-on-drop"]
            result = CliRunner().invoke(app, args)
            assert result.exit_code == code
            assert json.loads(result.stdout)["recommended_variant"] == "picked"
