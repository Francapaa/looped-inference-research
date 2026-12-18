"""Static consistency checks for configs/scripts that do not need a GPU."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class RepoContractTests(unittest.TestCase):
    def test_required_directories_exist(self):
        for rel in (
            "implementations",
            "experiments/baseline",
            "experiments/loopcd",
            "experiments/loopvq",
            "experiments/early_exit",
            "experiments/combined",
            "benchmarks/gsm8k",
            "benchmarks/math500",
            "benchmarks/humaneval",
            "configs",
            "results/raw",
            "results/processed",
            "results/figures",
            "scripts",
            "analysis",
            "papers",
            "docs",
        ):
            self.assertTrue((ROOT / rel).is_dir(), rel)

    def test_experiment_configs_are_valid(self):
        from analysis.tracking import validate_config

        for path in sorted((ROOT / "configs" / "experiments").glob("*.json")):
            config = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(validate_config(config), [], str(path))

    def test_upstream_manifest(self):
        upstreams = json.loads((ROOT / "configs" / "upstreams.json").read_text(encoding="utf-8"))
        self.assertEqual(
            upstreams["repositories"]["LoopCD"]["commit"],
            "49a18d992785208ab171ad442bd5e29f04a71354",
        )
        self.assertEqual(
            upstreams["repositories"]["LoopVQ"]["commit"],
            "d5d58c83fe5bc9a4ce470ae96c69b55f085e2977",
        )
        self.assertEqual(
            upstreams["model"]["revision"],
            "574fa66cb8bf5abdc979642d01cf2b79b16bfab1",
        )


if __name__ == "__main__":
    unittest.main()
