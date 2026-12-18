from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from analysis import run_experiment, validate_results
from analysis.hardware import collect_hardware
from analysis.tracking import parse_loopcd_ouro_rows, validate_config

ROOT = Path(__file__).resolve().parents[2]
REV = "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"


def make_config(command, *, requires_approval=False, experiment_id="unit_smoke"):
    return {
        "schema_version": 1,
        "experiment": {
            "id": experiment_id,
            "method": "baseline",
            "phase": 5,
            "description": "unit test",
            "tags": ["test"],
        },
        "seed": 0,
        "model": {
            "checkpoint": "ByteDance/Ouro-1.4B",
            "revision": REV,
            "dtype": "bfloat16",
            "trust_remote_code": True,
        },
        "data": None,
        "recurrence": {
            "total_ut_steps": 4,
            "native_early_exit_threshold": 1.0,
            "native_early_exit_enabled": False,
            "external_early_exit": None,
        },
        "loopcd": {"enabled": False},
        "loopvq": {"enabled": False},
        "early_exit": {"enabled": False},
        "generation": {"do_sample": False, "max_new_tokens": 4},
        "execution": {
            "requires_approval": requires_approval,
            "command": command,
            "expected_output": "predictions.json",
            "output_format": "loopcd_ouro_rows",
            "timeout_s": 30,
        },
    }


class TrackingTests(unittest.TestCase):
    def test_valid_config(self):
        self.assertEqual(validate_config(make_config(["python", "-c", "pass"])), [])

    def test_invalid_revision(self):
        config = make_config(["python", "-c", "pass"])
        config["model"]["revision"] = "main"
        errors = validate_config(config)
        self.assertTrue(any("model.revision" in error for error in errors))

    def test_parse_loopcd_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.json"
            payload = {
                "summary": {"n_done": 3, "n_flex": 2, "n_strict": 1},
                "rows": [
                    {"doc_id": 0, "flex_ok": True, "strict_ok": False, "n_gen": 10, "dt_s": 2.0},
                    {"doc_id": 1, "flex_ok": False, "strict_ok": False, "n_gen": 20, "dt_s": 3.0},
                    {"doc_id": 2, "flex_ok": True, "strict_ok": True, "n_gen": 30, "dt_s": 5.0},
                ],
            }
            path.write_text(json.dumps(payload), encoding="utf-8")
            metrics = parse_loopcd_ouro_rows(path)
            self.assertAlmostEqual(metrics["accuracy"], 2 / 3)
            self.assertAlmostEqual(metrics["accuracy_strict"], 1 / 3)
            self.assertAlmostEqual(metrics["end_to_end_latency_s"], 10 / 3)
            self.assertAlmostEqual(metrics["throughput_tok_s"], 6.0)
            self.assertIsNone(metrics["flops_per_generated_token"])
            self.assertEqual(metrics["metric_status"]["accuracy"], "measured")

    def test_run_experiment_writes_raw_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            script = (
                "import json, pathlib\n"
                "rows = [\n"
                "  {'doc_id': 0, 'flex_ok': True, 'strict_ok': False, 'n_gen': 10, 'dt_s': 2.0},\n"
                "  {'doc_id': 1, 'flex_ok': False, 'strict_ok': False, 'n_gen': 20, 'dt_s': 3.0},\n"
                "]\n"
                "payload = {'summary': {'n_done': 2, 'n_flex': 1, 'n_strict': 0}, 'rows': rows}\n"
                "pathlib.Path(r'{run_dir}').joinpath('predictions.json').write_text(json.dumps(payload))\n"
            )
            config_path = tmp_path / "config.json"
            config = make_config([sys.executable, "-c", script], experiment_id="unit_run")
            config_path.write_text(json.dumps(config), encoding="utf-8")
            results_dir = tmp_path / "results"
            code = run_experiment.main(
                [
                    "--config",
                    str(config_path),
                    "--results-dir",
                    str(results_dir),
                    "--run-id",
                    "unit_run__fixed",
                ]
            )
            self.assertEqual(code, 0)
            run_dir = results_dir / "unit_run__fixed"
            for name in ("config.json", "metadata.json", "metrics.json", "run.log", "command.txt", "predictions.json"):
                self.assertTrue((run_dir / name).is_file(), name)
            metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
            metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["status"], "completed")
            self.assertEqual(metadata["exit_code"], 0)
            self.assertEqual(metadata["model"]["revision"], REV)
            self.assertEqual(metadata["seed"], 0)
            self.assertEqual(metadata["recurrence"]["total_ut_steps"], 4)
            self.assertIn("git", metadata)
            self.assertIn("environment", metadata)
            self.assertAlmostEqual(metrics["accuracy"], 0.5)
            self.assertEqual(metrics["status"], "completed")
            self.assertTrue(any(item["path"] == "predictions.json" for item in metadata["raw_outputs"]))
            errors = validate_results.validate_run(run_dir)
            # The test intentionally runs on a host without a tracked NVIDIA GPU.
            hardware = collect_hardware(ROOT)
            if not hardware["nvidia"]["available"]:
                self.assertTrue(any("no NVIDIA GPU" in error for error in errors))
            else:
                self.assertEqual(errors, [])

    def test_approval_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            config_path = tmp_path / "config.json"
            config = make_config([sys.executable, "-c", "pass"], requires_approval=True)
            config_path.write_text(json.dumps(config), encoding="utf-8")
            results_dir = tmp_path / "results"
            code = run_experiment.main(
                ["--config", str(config_path), "--results-dir", str(results_dir)]
            )
            self.assertEqual(code, 2)
            self.assertFalse(results_dir.exists())

    def test_hardware_snapshot_has_required_sections(self):
        snapshot = collect_hardware(ROOT)
        for key in ("platform", "cpu", "memory", "disk", "nvidia", "torch_runtime", "toolchain", "packages"):
            self.assertIn(key, snapshot)


if __name__ == "__main__":
    unittest.main()
