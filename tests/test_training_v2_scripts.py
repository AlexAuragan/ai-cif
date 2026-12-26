"""Cheap checks for the standalone training workflow (no battles/training)."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / "scripts" / "training_v2"
SCRIPT_NAMES = (
    "00_benchmark.py",
    "00_benchmark_interpolate.py",
    "00_profile.py",
    "01_generate_data.py",
    "02_train_behavior_cloning.py",
    "03_warm_oracle_critic.py",
    "04_train_population.py",
    "05_evaluate_population.py",
    "06_log_evaluation_to_wandb.py",
)


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(
        "training_v2_test_script", SCRIPT_DIR / name
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TrainingV2ScriptTests(unittest.TestCase):
    def test_scripts_compile(self) -> None:
        for name in SCRIPT_NAMES:
            with self.subTest(script=name):
                path = SCRIPT_DIR / name
                compile(path.read_text(encoding="utf-8"), str(path), "exec")

    def test_help_is_standalone_and_cheap(self) -> None:
        for name in SCRIPT_NAMES:
            with self.subTest(script=name):
                result = subprocess.run(
                    [sys.executable, str(SCRIPT_DIR / name), "--help"],
                    cwd=ROOT.parent,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout)

    def test_bc_configuration_reaches_manifest_with_smoke_layout(self) -> None:
        script = load_script("02_train_behavior_cloning.py")
        from ai_cif.rl import config, manifest, training

        names = (
            "DATA_DIR",
            "OUTPUT_DIR",
            "EPOCHS",
            "BATCH_SIZE",
            "TRAIN_BATTLES_PER_SHARE",
            "VALIDATION_BATTLES_PER_SHARE",
            "TRAIN_BATTLES",
            "VALIDATION_BATTLES",
            "SHARD_BATTLES",
            "LEARNING_RATE",
            "PATIENCE",
            "TARGET_AGREEMENT",
            "SEED",
            "STARTING_WEIGHTS",
            "DEVICE",
        )
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory).resolve()
            args = SimpleNamespace(
                data_dir=data_dir,
                output_dir=data_dir / "output",
                epochs=1,
                batch_size=2,
                train_battles_per_share=1,
                validation_battles_per_share=1,
                shard_battles=1,
                learning_rate=3e-4,
                patience=1,
                target_agreement=0.9,
                seed=123,
                starting_weights=None,
                device="cpu",
            )
            previous = {
                (module, name): getattr(module, name)
                for module in (config, manifest, training)
                for name in names
                if hasattr(module, name)
            }
            try:
                script.configure(args)
                self.assertEqual(manifest.DATA_DIR, data_dir)
                self.assertEqual(manifest.SEED, 123)
                self.assertEqual(training.DATA_DIR, data_dir)

                payload = manifest.build_manifest()
                for split, target in (
                    ("train", args.train_battles_per_share),
                    ("validation", args.validation_battles_per_share),
                ):
                    shard_names = sorted(manifest._expected_shard_names(split))
                    for name in shard_names:
                        (data_dir / name).touch()
                    payload[split] = shard_names
                    payload[f"{split}_battles"] = target * len(
                        config.SEMI_RANDOM_SHARES
                    )
                payload["train_battles_per_share"] = 1
                payload["validation_battles_per_share"] = 1
                (data_dir / "manifest.json").write_text(
                    json.dumps(payload), encoding="utf-8"
                )
                self.assertTrue(manifest.manifest_is_complete(payload))
                self.assertEqual(manifest.load_cached_manifest(), payload)
            finally:
                for (module, name), value in previous.items():
                    setattr(module, name, value)

    def test_evaluation_selection_preserves_same_named_checkpoints(
        self,
    ) -> None:
        script = load_script("05_evaluate_population.py")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoints = []
            for member in ("member-1", "member-2"):
                path = root / member / "iteration_01001.pt"
                path.parent.mkdir()
                path.touch()
                checkpoints.append(path)
            args = SimpleNamespace(
                checkpoint=checkpoints,
                models_dir=None,
                scores=root / "scores.csv",
                url=None,
                backend="local",
                fmt="gen4randombattle",
                battles=1,
                workers=1,
                battle_lanes=1,
                worker_torch_threads=1,
                gpu_batch_size=2,
                gpu_batch_wait_ms=0.5,
                team_seed=42,
            )
            observed = {}

            def inspect_command(command, **_kwargs):
                self.assertEqual(
                    command[:3], [sys.executable, "-m", "scripts.eval_gpu"]
                )
                models_dir = Path(command[command.index("--models-dir") + 1])
                observed["names"] = sorted(
                    path.relative_to(models_dir).as_posix()
                    for path in models_dir.rglob("*.pt")
                )
                return SimpleNamespace(returncode=0)

            with (
                patch.dict(script.os.environ),
                patch.object(script, "parse_args", return_value=args),
                patch.object(script.os, "chdir"),
                patch.object(
                    script.subprocess, "run", side_effect=inspect_command
                ),
                self.assertRaises(SystemExit) as exit_context,
            ):
                script.main()
            self.assertEqual(exit_context.exception.code, 0)
            self.assertEqual(
                observed["names"],
                ["001/iteration_01001.pt", "002/iteration_01001.pt"],
            )

    def test_profile_records_events_and_summary(self) -> None:
        script = load_script("00_profile.py")
        profiler = script.Profile(script.UsageMonitor(sample_interval_ms=0))
        profiler.push({"phase": "train", "member_index": 1})
        profiler.record("stage", 0.5, {"phase_id": 7})
        profiler.pop()
        self.assertEqual(profiler.events[0]["event"], "stage")
        self.assertEqual(profiler.events[0]["member_index"], 1)
        self.assertEqual(profiler.events[0]["phase_id"], 7)
        lines = script._summary_lines(profiler)
        self.assertTrue(any("stage" in line for line in lines))

    def test_population_schedule_parser(self) -> None:
        script = load_script("04_train_population.py")
        self.assertEqual(
            script.population_schedule("1000:1,3000:4"), [(1000, 1), (3000, 4)]
        )
        with self.assertRaises(script.argparse.ArgumentTypeError):
            script.population_schedule("1000")

    def test_population_wrapper_accepts_member_rewards_and_fork(self) -> None:
        script = load_script("04_train_population.py")
        with tempfile.TemporaryDirectory() as directory:
            weights = Path(directory) / "critic.pt"
            weights.write_bytes(b"x")
            argv = [
                "04_train_population.py",
                "--population-prefix",
                "run-1000",
                "--initial-weights",
                str(weights),
                "--wandb-run-prefix",
                "run-2000",
                "--member-reward",
                "1:outcome_weight=0,own_hp_weight=0.5,enemy_hp_weight=0.5",
                "--member-reward",
                "4:outcome_weight=1,own_hp_weight=0,enemy_hp_weight=0",
            ]
            with patch.object(sys, "argv", argv):
                args = script.parse_args()
        self.assertEqual(args.wandb_name, "run-1000")
        self.assertEqual(args.wandb_run_prefix, "run-2000")
        self.assertEqual(
            args.member_reward,
            [
                "1:outcome_weight=0,own_hp_weight=0.5,enemy_hp_weight=0.5",
                "4:outcome_weight=1,own_hp_weight=0,enemy_hp_weight=0",
            ],
        )

    def test_benchmark_rollout_covers_sampled_concurrency(self) -> None:
        script = load_script("00_benchmark.py")
        args = SimpleNamespace(
            trials=40,
            seed=3,
            refine_from=None,
            configs_file=None,
            refine_top=1,
            refine_jitter=0.3,
            objective="battles_per_second",
        )
        configs = script._generate_configs(
            args,
            script.DEFAULT_SEARCH_SPACE,
            {},
            list(script.DEFAULT_SEARCH_SPACE),
        )
        self.assertEqual(len(configs), 40)
        max_rollout = script.DEFAULT_SEARCH_SPACE["training.rollout_battles"][
            "max"
        ]
        for config in configs:
            self.assertGreaterEqual(
                config["training.rollout_battles"],
                min(
                    max_rollout,
                    config["running.workers"] * config["running.battle_lanes"],
                ),
            )

    def test_benchmark_loads_explicit_configs_and_repeats(self) -> None:
        script = load_script("00_benchmark.py")
        config = {
            "running.workers": 12,
            "running.threads": 2,
            "running.battle_lanes": 4,
            "running.gpu_batch_size": 128,
            "running.gpu_batch_wait_ms": 1.5,
            "training.rollout_battles": 64,
            "ppo.epochs": 1,
            "ppo.minibatch_size": 128,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "configs.json"
            path.write_text(json.dumps([config]), encoding="utf-8")
            args = SimpleNamespace(configs_file=path, repeats=3)
            configs = script._generate_configs(
                args,
                script.DEFAULT_SEARCH_SPACE,
                {},
                list(script.DEFAULT_SEARCH_SPACE),
            )
        self.assertEqual(len(configs), 3)
        for item in configs:
            self.assertEqual(item, config)

    def test_benchmark_interpolate_generates_sensible_candidates(self) -> None:
        script = load_script("00_benchmark_interpolate.py")
        candidates = script._candidate_configs()
        self.assertEqual(len(candidates), 7)
        labels = [label for label, _ in candidates]
        self.assertEqual(labels[:2], ["A", "B"])
        by_label = dict(candidates)
        self.assertEqual(by_label["A"], script.CONFIG_A)
        self.assertEqual(by_label["B"], script.CONFIG_B)
        self.assertEqual(by_label["mid-25"]["running.workers"], 15)
        self.assertEqual(by_label["mid-50"]["running.battle_lanes"], 5)
        self.assertEqual(by_label["mid-75"]["running.gpu_batch_size"], 232)
        self.assertEqual(by_label["hybrid-A-runtime"]["running.workers"], 16)
        self.assertEqual(
            by_label["hybrid-A-runtime"]["running.battle_lanes"], 7
        )
        self.assertEqual(by_label["hybrid-B-runtime"]["running.workers"], 11)
        self.assertEqual(
            by_label["hybrid-B-runtime"]["running.battle_lanes"], 3
        )
        for _, config in candidates:
            self.assertEqual(set(config), set(script.PARAM_KEYS))

    def test_benchmark_builds_bounded_stage4_command(self) -> None:
        script = load_script("00_benchmark.py")
        config = {
            "running.workers": 6,
            "running.threads": 2,
            "running.battle_lanes": 3,
            "running.gpu_batch_size": 64,
            "running.gpu_batch_wait_ms": 0.5,
            "training.rollout_battles": 64,
            "ppo.epochs": 2,
            "ppo.minibatch_size": 128,
        }
        command = script._build_stage4_command(
            config,
            prefix="bench-0001",
            checkpoint_dir=Path("/tmp/checkpoints"),
            initial_weights=Path("/tmp/initial.pt"),
            iterations=3,
            backend="local",
            url=None,
        )
        self.assertTrue(command[1].endswith("04_train_population.py"))
        self.assertEqual(command[command.index("--population-size") + 1], "2")
        self.assertEqual(command[command.index("--steps-per-round") + 1], "3")
        self.assertEqual(command[command.index("--last-step") + 1], "1003")
        self.assertIn("--no-wandb", command)
        self.assertIn("rollout_battles=64", command)
        self.assertIn("epochs=2", command)
        self.assertIn("workers=6", command)
        self.assertIn("checkpoint_dir=/tmp/checkpoints", command)

    def test_benchmark_parses_iteration_timings(self) -> None:
        script = load_script("00_benchmark.py")
        text = (
            "model=01 population_step=1001 ppo_updates=1 "
            "round_opponents=1000 time=5.0s (rollout=4.5s, ppo=0.4s, "
            "overhead=0.1s)\n"
            "model=01 population_step=1002 ppo_updates=2 "
            "round_opponents=1000 time=2.0s (rollout=1.5s, ppo=0.4s, "
            "overhead=0.1s)\n"
            "model=02 population_step=1001 ppo_updates=1 "
            "round_opponents=1000 time=4.0s (rollout=3.5s, ppo=0.4s, "
            "overhead=0.1s)\n"
            "model=02 population_step=1002 ppo_updates=2 "
            "round_opponents=1000 time=2.2s (rollout=1.7s, ppo=0.4s, "
            "overhead=0.1s)\n"
        )
        iterations = script._parse_iterations(text)
        self.assertEqual(len(iterations), 4)
        steady = script._steady_iterations(iterations)
        self.assertEqual([int(item["step"]) for item in steady], [1002, 1002])
        metrics = script._metrics(iterations, steady, 64)
        self.assertEqual(metrics["iteration_count"], 4)
        self.assertEqual(metrics["steady_iteration_count"], 2)
        self.assertAlmostEqual(metrics["median_step_seconds"], 2.1)
        self.assertAlmostEqual(
            metrics["battles_per_second"], 64 / 2.1, places=3
        )

    def test_benchmark_refine_samples_near_best(self) -> None:
        script = load_script("00_benchmark.py")
        space = {
            "running.workers": {"type": "int", "min": 2, "max": 20},
            "running.threads": {"type": "int", "min": 1, "max": 4},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trials.csv"
            path.write_text(
                "trial,status,battles_per_second,median_step_seconds,"
                "running.workers,running.threads\n"
                "1,success,30.0,2.1,8,2\n"
                "2,failed,,,4,1\n",
                encoding="utf-8",
            )
            args = SimpleNamespace(
                trials=10,
                seed=7,
                refine_from=path,
                objective="battles_per_second",
                refine_top=1,
                refine_jitter=0.3,
            )
            configs = script._generate_configs(
                args, space, {}, ["running.workers", "running.threads"]
            )
        self.assertEqual(len(configs), 10)
        self.assertEqual(len({str(item) for item in configs}), 10)
        for config in configs:
            self.assertTrue(6 <= config["running.workers"] <= 10)
            self.assertTrue(1 <= config["running.threads"] <= 4)

    def test_evaluation_logger_summarizes_score_csv(self) -> None:
        script = load_script("06_log_evaluation_to_wandb.py")
        with tempfile.TemporaryDirectory() as directory:
            scores = Path(directory) / "scores.csv"
            m1_1500 = "/checkpoints/run-1000-1/iteration_01500@aaaa1111"
            m1_2000 = "/checkpoints/run-1000-1/iteration_02000@aaaa2222"
            m2_1500 = "/checkpoints/run-1000-2/iteration_01500@bbbb3333"
            lines = [",".join(script.CSV_COLUMNS)]

            def add(model_1, model_2, wins, losses, ties):
                lines.append(
                    "gen4randombattle,"
                    f"{model_1},{model_2},0.5,0.001,"
                    f"{wins + losses + ties},{wins},{losses},{ties}"
                )

            for heuristic in script.BUILTIN_OPPONENTS:
                # model_1 is the heuristic, so model_2's tally flips the result.
                add(heuristic, m1_1500, 35, 60, 5)
                add(heuristic, m2_1500, 40, 55, 5)
            add(m1_1500, m1_2000, 50, 45, 5)
            add(m1_1500, m2_1500, 45, 50, 5)
            scores.write_text("\n".join(lines) + "\n", encoding="utf-8")

            rows = script.load_score_rows(scores)
            summary = script.summarize(rows)
            self.assertEqual(len(summary.models()), 3)

            # 4 built-ins x 100 battles each; the model won 60 and tied 5
            # per 100, so its score rate is (60 + 0.5 * 5) / 100 = 0.625.
            heuristics = summary.tally(m1_1500, script.VS_HEURISTICS)
            self.assertIsNotNone(heuristics)
            self.assertEqual(heuristics.battles, 400)
            self.assertAlmostEqual(heuristics.winrate, 0.625)

            # m1@2000 beat m1@1500 45-50-5, so m1@2000 scores
            # (45 + 0.5 * 5) / 100 = 0.475 against that checkpoint.
            checkpoints_m1_2000 = summary.tally(m1_2000, script.VS_CHECKPOINTS)
            self.assertEqual(checkpoints_m1_2000.battles, 100)
            self.assertAlmostEqual(checkpoints_m1_2000.winrate, 0.475)

            history = dict(summary.history_rows())
            self.assertEqual(sorted(history), [1500, 2000])
            self.assertIn(
                "eval/run-1000-1/win_rate_vs_SimpleHeuristics", history[1500]
            )
            self.assertAlmostEqual(
                history[1500]["eval/run-1000-1/win_rate_vs_SimpleHeuristics"],
                0.625,
            )
            self.assertAlmostEqual(
                history[1500]["eval/run-1000-1/win_rate_vs_heuristics"], 0.625
            )
            self.assertAlmostEqual(
                history[1500]["eval/run-1000-2/win_rate_vs_heuristics"], 0.575
            )
            # The roll-up series must carry a standard error too, so charts
            # can draw error bars for it like the per-opponent series.
            self.assertAlmostEqual(
                history[1500][
                    "eval/run-1000-1/std_error_win_rate_vs_heuristics"
                ],
                heuristics.standard_error,
            )
            self.assertIn(
                "eval/run-1000-1/std_error_win_rate_vs_checkpoints",
                history[1500],
            )

            # Agent vs its own history: m1@1500 vs m1@2000 only, 0.525 for
            # m1@1500 and 0.475 for m1@2000.
            own_1500 = summary.tally(m1_1500, script.VS_OWN_HISTORY)
            self.assertEqual(own_1500.battles, 100)
            self.assertAlmostEqual(own_1500.winrate, 0.525)
            self.assertIsNone(summary.tally(m1_1500, script.VS_OWN_OLDER))
            older_2000 = summary.tally(m1_2000, script.VS_OWN_OLDER)
            self.assertEqual(older_2000.battles, 100)
            self.assertAlmostEqual(older_2000.winrate, 0.475)
            newer_1500 = summary.tally(m1_1500, script.VS_OWN_NEWER)
            self.assertEqual(newer_1500.battles, 100)
            self.assertAlmostEqual(newer_1500.winrate, 0.525)

            # Agent vs other members: m1@1500 beat m2@1500 45-50-5, so
            # m1@1500 scores (45 + 0.5 * 5) / 100 = 0.475.
            other_1500 = summary.tally(m1_1500, script.VS_OTHER_MEMBERS)
            self.assertEqual(other_1500.battles, 100)
            self.assertAlmostEqual(other_1500.winrate, 0.475)

            self.assertIn(
                "eval/run-1000-1/win_rate_vs_own_history", history[1500]
            )
            self.assertAlmostEqual(
                history[1500]["eval/run-1000-1/win_rate_vs_other_members"],
                0.475,
            )
            self.assertAlmostEqual(
                history[1500]["eval/run-1000-1/win_rate_vs_checkpoints"], 0.5
            )

            # The detail table exposes the individual checkpoint matchups too.
            checkpoint_rows = [
                row for row in summary.detail_rows() if row[4] == "checkpoint"
            ]
            self.assertEqual(len(checkpoint_rows), 4)
            self.assertTrue(
                any(
                    row[0] == "run-1000-1"
                    and row[2] == 1500
                    and row[5] == "run-1000-1@2000"
                    and row[6] == 100
                    and abs(row[7] - 0.525) < 1e-9
                    and row[10] == "run-1000-1"
                    and row[11] == 2000
                    for row in checkpoint_rows
                )
            )

    def test_evaluation_logger_rejects_inconsistent_csv(self) -> None:
        script = load_script("06_log_evaluation_to_wandb.py")
        with tempfile.TemporaryDirectory() as directory:
            scores = Path(directory) / "scores.csv"
            scores.write_text(
                ",".join(script.CSV_COLUMNS)
                + "\ngen4randombattle,random,model@x,0.5,0.0,10,9,0,0\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                script.load_score_rows(scores)

    def test_setuptools_discovers_nested_packages(self) -> None:
        from setuptools import find_namespace_packages

        pyproject = tomllib.loads(
            (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        )
        discovery = pyproject["tool"]["setuptools"]["packages"]["find"]
        packages = set(
            find_namespace_packages(
                where=str(ROOT), include=discovery["include"]
            )
        )
        expected = {
            "ai_cif",
            "ai_cif.dtpo",
            "ai_cif.inference",
            "ai_cif.model",
            "ai_cif.rl",
            "ai_cif.training",
            "ai_cif.vectorization",
        }
        self.assertTrue(expected <= packages, sorted(expected - packages))


if __name__ == "__main__":
    unittest.main()
