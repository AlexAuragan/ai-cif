import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

import scripts.train_population as population
from scripts.utils.model import load_model_checkpoint, tensorizer_metadata


def make_tiny_model(tensorizer):
    return population.TransformerBattleModel(
        config=population.ModelConfig(
            species_count=tensorizer.species_vocab_size,
            form_count=tensorizer.form_vocab_size,
            move_count=tensorizer.move_vocab_size,
            item_count=tensorizer.item_vocab_size,
            ability_count=tensorizer.ability_vocab_size,
            status_count=population.STATUS_VOCAB_SIZE,
            weather_count=population.WEATHER_VOCAB_SIZE,
            tactical_event_type_count=population.HISTORY_KIND_VOCAB_SIZE,
            history_ref_count=population.HISTORY_REF_VOCAB_SIZE,
            history_reason_count=population.CANT_REASON_VOCAB_SIZE,
            species_embedding_dim=2,
            form_embedding_dim=2,
            move_embedding_dim=2,
            item_embedding_dim=2,
            ability_embedding_dim=2,
            status_embedding_dim=2,
            weather_embedding_dim=2,
            event_type_embedding_dim=2,
            history_ref_embedding_dim=2,
            history_reason_embedding_dim=2,
            pokemon_hidden_dim=4,
            pokemon_output_dim=4,
            field_hidden_dim=4,
            field_output_dim=4,
            tactical_entry_hidden_dim=4,
            tactical_entry_output_dim=4,
            history_hidden_dim=4,
            transformer_dim=4,
            transformer_heads=1,
            transformer_layers=1,
            transformer_ff_dim=8,
            trunk_hidden_dim=4,
            trunk_output_dim=4,
            transformer_version=2,
            bounded_value_output=False,
        ),
        pokemon_numeric_feature_count=tensorizer.pokemon_numeric_dim,
        field_numeric_feature_count=tensorizer.field_numeric_dim,
        tactical_numeric_feature_count=tensorizer.history_numeric_dim,
    )


class PopulationHistoryTests(unittest.TestCase):
    def test_snapshots_follow_the_real_round_timeline(self) -> None:
        self.assertEqual(population.historical_snapshot_iterations(1000), [])
        self.assertEqual(population.historical_snapshot_iterations(1005), [])
        self.assertEqual(
            population.historical_snapshot_iterations(1010), [1010]
        )
        self.assertEqual(
            population.historical_snapshot_iterations(1020), [1010, 1020]
        )
        self.assertEqual(
            population.historical_snapshot_iterations(1050),
            [1010, 1020, 1030, 1040, 1050],
        )

        refs = population.make_historical_pool(
            current_iteration=1000, team_seed=42, active_member_index=1
        )
        self.assertEqual(refs, [(1, 1000)])
        self.assertTrue(
            set(range(20, 1000, 20)).isdisjoint(
                iteration for _, iteration in refs
            )
        )

    def test_training_history_is_bounded_and_contains_own_snapshot(
        self,
    ) -> None:
        at_first_snapshot = population.make_historical_pool(
            current_iteration=1010, team_seed=42, active_member_index=2
        )
        self.assertIn((2, 1010), at_first_snapshot)
        self.assertLessEqual(
            len(at_first_snapshot), population.HISTORICAL_POOL_SIZE
        )

        later = population.make_historical_pool(
            current_iteration=10000, team_seed=42, active_member_index=3
        )
        self.assertEqual(len(later), population.HISTORICAL_POOL_SIZE)
        self.assertEqual(len(later), len(set(later)))
        self.assertIn((3, 10000), later)
        self.assertTrue(
            all(
                iteration == 1000 or iteration >= 1010 for _, iteration in later
            )
        )

    def test_snapshot_paths_reject_legacy_or_off_timeline_iterations(
        self,
    ) -> None:
        running = population.RUNNING_CONFIG
        with (
            tempfile.TemporaryDirectory() as directory,
            self.assertRaises(ValueError),
        ):
            population.member_weights_at_iteration(
                running_config=running,
                population_prefix=directory,
                member_index=1,
                iteration=980,
            )

    def test_evaluation_models_and_battles_are_bounded(self) -> None:
        battles_per_opponent = 3
        history_limit = 4
        choices, refs = population.make_evaluation_opponent_schedule(
            active_member_index=2,
            population_step=10000,
            phase_id=17,
            team_seed=42,
            battles_per_opponent=battles_per_opponent,
            history_snapshot_limit=history_limit,
            competitors_per_snapshot=1,
        )

        self.assertEqual(len(refs), 1 + 2 * history_limit)
        self.assertEqual(len(refs), len(set(refs)))
        self.assertEqual(
            len(choices), battles_per_opponent * (2 + 2 * history_limit)
        )
        historical_iterations = {
            iteration for _, iteration in refs if iteration != 1000
        }
        self.assertEqual(historical_iterations, {9970, 9980, 9990, 10000})
        self.assertFalse(
            any(choice.group == population.CURRENT_GROUP for choice in choices)
        )

    def test_start_evaluation_loads_only_the_shared_baseline(self) -> None:
        choices, refs = population.make_evaluation_opponent_schedule(
            active_member_index=1,
            population_step=1000,
            phase_id=1,
            team_seed=42,
            battles_per_opponent=2,
        )
        self.assertEqual(refs, [(1, 1000)])
        self.assertEqual(len(choices), 4)
        self.assertEqual(
            {choice.model_name for choice in choices},
            {population.BASELINE_GROUP, population.SIMPLE_HEURISTICS_GROUP},
        )

    def test_fixed_benchmark_positions_are_shared_across_members(self) -> None:
        fixed_groups = {
            population.BASELINE_GROUP,
            population.SIMPLE_HEURISTICS_GROUP,
        }

        def fixed_positions(member_index: int) -> list[tuple[int, str]]:
            choices, _ = population.make_evaluation_opponent_schedule(
                active_member_index=member_index,
                population_step=1050,
                phase_id=23,
                team_seed=42,
                battles_per_opponent=2,
                history_snapshot_limit=2,
            )
            return [
                (index, choice.group)
                for index, choice in enumerate(choices)
                if choice.group in fixed_groups
            ]

        self.assertEqual(fixed_positions(1), fixed_positions(4))

    def test_evaluation_splits_fixed_and_random_battles(self) -> None:
        choices_a, _ = population.make_evaluation_opponent_schedule(
            active_member_index=1,
            population_step=1000,
            phase_id=1,
            team_seed=42,
            battles_per_opponent=4,
            history_snapshot_limit=0,
        )
        fixed_a = [choice for choice in choices_a if choice.battle_seed]
        random_a = [choice for choice in choices_a if not choice.battle_seed]
        self.assertEqual(len(fixed_a), 4)
        self.assertEqual(len(random_a), 4)
        self.assertTrue(
            all(choice.battle_index is not None for choice in fixed_a)
        )

        choices_b, _ = population.make_evaluation_opponent_schedule(
            active_member_index=2,
            population_step=1050,
            phase_id=2,
            team_seed=42,
            battles_per_opponent=4,
            history_snapshot_limit=0,
        )
        fixed_b = {
            (
                choice.group,
                choice.model_name,
                choice.battle_seed,
                choice.battle_index,
            )
            for choice in choices_b
            if choice.battle_seed
        }
        self.assertEqual(
            {
                (
                    choice.group,
                    choice.model_name,
                    choice.battle_seed,
                    choice.battle_index,
                )
                for choice in fixed_a
            },
            fixed_b,
        )

        choices_c, _ = population.make_evaluation_opponent_schedule(
            active_member_index=1,
            population_step=1000,
            phase_id=1,
            team_seed=42,
            battles_per_opponent=4,
            history_snapshot_limit=0,
            fixed_fraction=0.0,
        )
        self.assertTrue(all(choice.battle_seed is None for choice in choices_c))

    def test_evaluation_to_dict_exposes_fixed_and_random_scores(self) -> None:
        result = population.evaluation_to_dict(
            wins=6,
            losses=2,
            ties=0,
            by_group={population.BASELINE_GROUP: (6, 2, 0)},
            by_model={population.BASELINE_GROUP: (6, 2, 0)},
            by_mode={"fixed": (3, 1, 0), "random": (3, 1, 0)},
            evaluation_seconds=1.0,
        )
        self.assertEqual(result["by_mode"]["fixed"]["win_rate"], 0.75)
        self.assertEqual(result["by_mode"]["random"]["battles"], 4)
        self.assertEqual(result["by_mode"]["random"]["wins"], 3)

    def test_state_inference_uses_initial_step_as_round_anchor(self) -> None:
        progress = population.MemberProgress(
            iteration=1000, ppo_updates_total=0, recovery_updates_total=0
        )
        with (
            patch.object(population, "POPULATION_SIZE", 2),
            patch.object(population, "STEPS_PER_ROUND", 3),
            patch.object(population, "LAST_STEP", 1003),
            patch.object(
                population, "member_progress_on_disk", return_value=progress
            ),
        ):
            state = population.infer_population_state(
                running_config=population.RUNNING_CONFIG,
                population_prefix="unused",
                eval_interval=100,
            )
        self.assertEqual(state.round_start, 1000)
        self.assertEqual(state.current_member, 1)
        self.assertEqual(state.phase, "train")


class PopulationGrowthTests(unittest.TestCase):
    def test_single_member_scheduler_uses_self_and_history(self) -> None:
        with patch.object(population, "POPULATION_SIZE", 1):
            refs = population.make_historical_pool(
                current_iteration=1020, team_seed=42, active_member_index=1
            )
            self.assertNotIn((1, 1020), refs)
            self.assertIn((1, 1010), refs)
            self.assertEqual(
                population.make_historical_pool(
                    current_iteration=1000, team_seed=42, active_member_index=1
                ),
                [(1, 1000)],
            )
            self.assertEqual(
                population.make_historical_pool(
                    current_iteration=1010, team_seed=42, active_member_index=1
                ),
                [(1, 1000)],
            )
            later = population.make_historical_pool(
                current_iteration=1050, team_seed=42, active_member_index=1
            )
            self.assertNotIn((1, 1050), later)
            self.assertIn((1, 1040), later)
            self.assertEqual(len(later), 3)
            choices = population.make_opponent_schedule(
                battles=40,
                active_member_index=1,
                phase_id=1,
                team_seed=42,
                historical_pool=[(1, 1000), (1, 1010)],
            )
        current = [
            choice
            for choice in choices
            if choice.group == population.CURRENT_GROUP
        ]
        self.assertTrue(current)
        self.assertEqual(
            {choice.model_name for choice in current}, {"model_01"}
        )

    def test_growth_schedule_maps_member_join_steps(self) -> None:
        schedule = [(1000, 1), (1010, 4)]
        with (
            patch.object(population, "POPULATION_GROWTH_SCHEDULE", schedule),
            patch.object(population, "POPULATION_SIZE", 4),
        ):
            self.assertEqual(population.population_size_at_step(1000), 1)
            self.assertEqual(population.population_size_at_step(1005), 1)
            self.assertEqual(population.population_size_at_step(1010), 4)
            self.assertEqual(
                population.member_join_iterations(),
                {1: 1000, 2: 1010, 3: 1010, 4: 1010},
            )
            refs = population.make_historical_pool(
                current_iteration=1010, team_seed=42, active_member_index=2
            )
            self.assertIn((2, 1010), refs)

    def test_growth_clones_parent_snapshot_for_new_members(self) -> None:
        schedule = [(1000, 1), (1010, 4)]
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(population, "POPULATION_GROWTH_SCHEDULE", schedule),
            patch.object(population, "POPULATION_SIZE", 4),
        ):
            running = replace(
                population.RUNNING_CONFIG, checkpoint_dir=Path(directory)
            )
            parent_dir = population.member_checkpoint_dir(
                running_config=running, population_prefix="run", member_index=1
            )
            parent_dir.mkdir(parents=True)
            (parent_dir / "iteration_01010.pt").write_bytes(b"checkpoint-1")
            (parent_dir / "latest.pt").write_bytes(b"checkpoint-1")
            population.ensure_population_growth(
                round_start=1010,
                running_config=running,
                population_prefix="run",
                population_size=4,
                initial_weights=Path(directory) / "unused.pt",
            )
            for member_index in (2, 3, 4):
                member_dir = population.member_checkpoint_dir(
                    running_config=running,
                    population_prefix="run",
                    member_index=member_index,
                )
                self.assertEqual(
                    (member_dir / "iteration_01010.pt").read_bytes(),
                    b"checkpoint-1",
                )
                self.assertEqual(
                    (member_dir / "latest.pt").read_bytes(), b"checkpoint-1"
                )


class PopulationCheckpointSchemaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tensorizer = population.BattleTensorizer(
            max_history=4, vocab_gen=4, schema_version=3
        )

    def test_population_checkpoint_has_external_metadata_and_rng(self) -> None:
        model = make_tiny_model(self.tensorizer)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        progress = population.MemberProgress(
            iteration=1010, ppo_updates_total=10, recovery_updates_total=0
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "iteration_01010.pt"
            population.save_member_checkpoint(
                path=path,
                model=model,
                optimizer=optimizer,
                progress=progress,
                tensorizer=self.tensorizer,
            )
            payload = torch.load(path, map_location="cpu", weights_only=False)

            self.assertEqual(payload["architecture"], "transformer_v2")
            self.assertEqual(
                payload["tensorizer"], tensorizer_metadata(self.tensorizer)
            )
            self.assertEqual(
                payload["population_schema"],
                population.POPULATION_CHECKPOINT_SCHEMA,
            )
            self.assertIn("rng_state", payload)
            self.assertEqual(payload["ppo_updates_total"], 10)
            population._validate_population_checkpoint_schema(
                path, payload, self.tensorizer
            )
            loaded, loaded_tensorizer, _ = load_model_checkpoint(path)
            self.assertEqual(loaded.architecture, "transformer_v2")
            self.assertEqual(
                tensorizer_metadata(loaded_tensorizer), payload["tensorizer"]
            )

            incompatible = dict(payload)
            incompatible["architecture"] = "transformer_v1"
            with self.assertRaisesRegex(
                RuntimeError, "architecture/tensorizer"
            ):
                population._validate_population_checkpoint_schema(
                    path, incompatible, self.tensorizer
                )

    def test_initial_checkpoint_schema_is_validated(self) -> None:
        model = make_tiny_model(self.tensorizer)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        progress = population.MemberProgress(
            iteration=1000, ppo_updates_total=0, recovery_updates_total=0
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "initial.pt"
            population.save_member_checkpoint(
                path=path,
                model=model,
                optimizer=optimizer,
                progress=progress,
                tensorizer=self.tensorizer,
            )
            config = population.PopulationConfig(initial_weights=path)
            population.validate_population_config(config, self.tensorizer)

            payload = torch.load(path, map_location="cpu", weights_only=False)
            payload["tensorizer"]["schema_version"] = 2
            torch.save(payload, path)
            with self.assertRaisesRegex(
                RuntimeError, "architecture/tensorizer"
            ):
                population.validate_population_config(config, self.tensorizer)


class RewardProfileTests(unittest.TestCase):
    def test_member_reward_overrides_apply_per_member(self) -> None:
        base = population.REWARD_CONFIG
        overrides = population.parse_member_reward_overrides(
            [
                "1:outcome_weight=0,own_hp_weight=0.5,enemy_hp_weight=0.5",
                "4:outcome_weight=1,own_hp_weight=0,enemy_hp_weight=0",
            ]
        )
        self.assertEqual(overrides[1]["outcome_weight"], 0.0)
        self.assertEqual(overrides[4]["outcome_weight"], 1.0)

        member_one = population.member_reward_config(
            member_index=1,
            reward_config=base,
            member_reward_overrides=overrides,
        )
        self.assertEqual(member_one.outcome_weight, 0.0)
        self.assertEqual(member_one.own_hp_weight, 0.5)
        self.assertEqual(member_one.enemy_hp_weight, 0.5)

        member_two = population.member_reward_config(
            member_index=2,
            reward_config=base,
            member_reward_overrides=overrides,
        )
        self.assertEqual(member_two, base)

    def test_member_reward_overrides_validate(self) -> None:
        with self.assertRaisesRegex(ValueError, "outside 1"):
            population.parse_member_reward_overrides(["0:outcome_weight=0.5"])
        with self.assertRaisesRegex(ValueError, "Unknown reward field"):
            population.parse_member_reward_overrides(["1:bogus_weight=0.5"])
        with self.assertRaisesRegex(ValueError, "Duplicated"):
            population.parse_member_reward_overrides(
                ["1:outcome_weight=0.5", "1:own_hp_weight=0.5"]
            )

        overrides = population.parse_member_reward_overrides(
            ["1:outcome_weight=1,own_hp_weight=1"]
        )
        with self.assertRaisesRegex(ValueError, "sum to <= 1"):
            population.member_reward_config(
                member_index=1,
                reward_config=population.REWARD_CONFIG,
                member_reward_overrides=overrides,
            )

    def test_reward_config_with_overrides_handles_frozen_config(self) -> None:
        updated = population.reward_config_with_overrides(
            reward_config=population.REWARD_CONFIG,
            overrides=["outcome_weight=0.1", "own_hp_weight=0.45"],
        )
        self.assertAlmostEqual(updated.outcome_weight, 0.1)
        self.assertAlmostEqual(updated.own_hp_weight, 0.45)
        self.assertAlmostEqual(population.REWARD_CONFIG.outcome_weight, 0.4)

    def test_wandb_run_id_filename_separates_forked_runs(self) -> None:
        self.assertEqual(
            population.wandb_run_id_filename(run_prefix="run-2000"),
            "wandb_run_id_run-2000.txt",
        )
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            population.wandb_run_id_filename(run_prefix="")


class FixedBenchmarkComparisonTests(unittest.TestCase):
    def test_recovery_comparison_excludes_rolling_history(self) -> None:
        current = {
            "by_model": {
                population.BASELINE_GROUP: [30, 20, 0],
                population.SIMPLE_HEURISTICS_GROUP: [40, 10, 0],
                "own/model_01/iteration_01010": [0, 100, 0],
            }
        }
        previous = {
            "by_model": {
                population.BASELINE_GROUP: [40, 10, 0],
                population.SIMPLE_HEURISTICS_GROUP: [30, 20, 0],
                "own/model_01/iteration_01000": [100, 0, 0],
            }
        }

        comparison = population.benchmark_comparison(current, previous)
        self.assertTrue(comparison["has_previous"])
        self.assertEqual(comparison["common_opponents"], 2)
        self.assertEqual(comparison["current_common_win_rate"], 0.7)
        self.assertEqual(comparison["previous_common_win_rate"], 0.7)
        self.assertEqual(comparison["drop"], 0.0)


if __name__ == "__main__":
    unittest.main()
