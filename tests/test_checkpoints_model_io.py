import asyncio
import json
import tempfile
import unittest
from dataclasses import asdict, fields, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

import torch
from showdown_sdk.classes.client import Client as _SdkClient  # noqa: F401
from showdown_sdk.classes.combat_handler import RandomMoveCombatHandler

from ai_cif.model.config import ModelConfig
from ai_cif.model.model import BattleModel, TransformerBattleModel
from ai_cif.rl.config import DATASET_SCHEMA as SHARD_DATASET_SCHEMA
from ai_cif.rl.manifest import build_manifest, manifest_matches_configuration
from ai_cif.vectorization.tensorizer import (
    BASE_STATS_DIM,
    HISTORY_NUMERIC_DIM,
    MOVE_CATEGORY_COUNT,
    MOVES_PER_POKEMON,
    POKEMON_SLOTS,
    TYPE_COUNT,
    BattleTensors,
)
from scripts.compare_models import DATASET_SCHEMA as STATE_BANK_SCHEMA
from scripts.compare_models import (
    _infer_model,
    _load_state_bank,
    _tensors_from_json,
    _tensors_to_json,
)
from scripts.eval import load_neural_handler
from scripts.generate_battles import RecordingRandomHandler, generate
from scripts.utils.model import (
    CHECKPOINT_FORMAT_VERSION,
    AnyBattleModel,
    BattleTensorizer,
    create_model,
    load_checkpoint,
    load_model_checkpoint,
    save_checkpoint,
    tensorizer_metadata,
)


def small_config(tensorizer: BattleTensorizer, **overrides: Any) -> ModelConfig:
    values: dict[str, Any] = {
        "species_count": tensorizer.species_vocab_size,
        "form_count": tensorizer.form_vocab_size,
        "move_count": tensorizer.move_vocab_size,
        "item_count": tensorizer.item_vocab_size,
        "ability_count": tensorizer.ability_vocab_size,
        "status_count": 9,
        "weather_count": 11,
        "tactical_event_type_count": 4,
        "history_ref_count": 15,
        "history_reason_count": tensorizer.history_reason_vocab_size,
        "species_embedding_dim": 4,
        "form_embedding_dim": 2,
        "move_embedding_dim": 4,
        "item_embedding_dim": 2,
        "ability_embedding_dim": 2,
        "status_embedding_dim": 2,
        "weather_embedding_dim": 2,
        "event_type_embedding_dim": 2,
        "history_ref_embedding_dim": 2,
        "history_reason_embedding_dim": 2,
        "pokemon_hidden_dim": 16,
        "pokemon_output_dim": 8,
        "field_hidden_dim": 8,
        "field_output_dim": 4,
        "tactical_entry_hidden_dim": 8,
        "tactical_entry_output_dim": 4,
        "history_hidden_dim": 8,
        "transformer_dim": 16,
        "transformer_heads": 4,
        "transformer_layers": 1,
        "transformer_ff_dim": 32,
        "transformer_dropout": 0.0,
        "trunk_hidden_dim": 16,
        "trunk_output_dim": 8,
        "action_count": 10,
        "seed": 42,
        "transformer_version": 2,
        "bounded_value_output": False,
    }
    values.update(overrides)
    return ModelConfig(**values)


def make_model(
    tensorizer: BattleTensorizer, architecture: str, **config_overrides: Any
) -> AnyBattleModel:
    version = 1 if architecture == "transformer_v1" else 2
    config = small_config(
        tensorizer,
        transformer_version=version,
        bounded_value_output=(
            architecture == "transformer_v1"
            or (architecture == "mlp" and tensorizer.schema_version == 2)
        ),
        **config_overrides,
    )
    model_class = (
        BattleModel if architecture == "mlp" else TransformerBattleModel
    )
    return model_class(
        config=config,
        pokemon_numeric_feature_count=tensorizer.pokemon_numeric_dim,
        field_numeric_feature_count=tensorizer.field_numeric_dim,
        tactical_numeric_feature_count=tensorizer.history_numeric_dim,
        move_numeric_feature_count=tensorizer.move_numeric_dim,
    )


def sample_observation(schema_version: int) -> BattleTensors:
    tensorizer = BattleTensorizer(schema_version=schema_version, max_history=3)
    torch.manual_seed(7)
    pokemon_shape = (POKEMON_SLOTS,)
    move_shape = (POKEMON_SLOTS, MOVES_PER_POKEMON)
    numeric = torch.rand(POKEMON_SLOTS, tensorizer.pokemon_numeric_dim)
    numeric[:, 0] = 1.0
    values: dict[str, Any] = {
        "base_species_ids": torch.zeros(pokemon_shape, dtype=torch.long),
        "species_ids": torch.zeros(pokemon_shape, dtype=torch.long),
        "form_ids": torch.zeros(pokemon_shape, dtype=torch.long),
        "pokemon_types": torch.rand(POKEMON_SLOTS, TYPE_COUNT),
        "pokemon_base_stats": torch.rand(POKEMON_SLOTS, BASE_STATS_DIM),
        "move_ids": torch.zeros(move_shape, dtype=torch.long),
        "move_types": torch.rand(*move_shape, TYPE_COUNT),
        "move_categories": torch.rand(*move_shape, MOVE_CATEGORY_COUNT),
        "move_numeric": torch.rand(*move_shape, tensorizer.move_numeric_dim),
        "item_ids": torch.zeros(pokemon_shape, dtype=torch.long),
        "ability_ids": torch.zeros(pokemon_shape, dtype=torch.long),
        "status_ids": torch.zeros(pokemon_shape, dtype=torch.long),
        "pokemon_numeric": numeric,
        "pokemon_mask": torch.ones(pokemon_shape, dtype=torch.bool),
        "weather_id": torch.tensor(0),
        "field_numeric": torch.rand(tensorizer.field_numeric_dim),
        "history_kind": torch.zeros(3, dtype=torch.long),
        "history_move": torch.zeros(3, dtype=torch.long),
        "history_species": torch.zeros(3, dtype=torch.long),
        "history_form": torch.zeros(3, dtype=torch.long),
        "history_actor": torch.zeros(3, dtype=torch.long),
        "history_target": torch.zeros(3, dtype=torch.long),
        "history_reason": torch.zeros(3, dtype=torch.long),
        "history_numeric": torch.zeros(3, HISTORY_NUMERIC_DIM),
        "history_mask": torch.zeros(3, dtype=torch.bool),
        "history_length": torch.tensor(0),
        "action_mask": torch.tensor([True] + [False] * 9),
    }
    if "base_form_ids" in BattleTensors.__dataclass_fields__:
        values["base_form_ids"] = torch.zeros(pokemon_shape, dtype=torch.long)
    return BattleTensors(**values)


def assert_models_equal(
    testcase: unittest.TestCase,
    expected: AnyBattleModel,
    actual: AnyBattleModel,
) -> None:
    testcase.assertEqual(
        expected.state_dict().keys(), actual.state_dict().keys()
    )
    for name, expected_tensor in expected.state_dict().items():
        torch.testing.assert_close(actual.state_dict()[name], expected_tensor)


class CheckpointRoundTripTests(unittest.TestCase):
    def test_new_architectures_and_tensorizer_metadata_round_trip(self):
        for architecture in ("mlp", "transformer_v1", "transformer_v2"):
            with (
                self.subTest(architecture=architecture),
                tempfile.TemporaryDirectory() as directory,
            ):
                tensorizer = BattleTensorizer(
                    schema_version=3, max_history=5, vocab_gen=4
                )
                model = make_model(tensorizer, architecture)
                optimizer = torch.optim.Adam(model.parameters())
                path = Path(directory) / "model.pt"
                save_checkpoint(
                    path=path,
                    model=model,
                    optimizer=optimizer,
                    iteration=12,
                    tensorizer=tensorizer,
                )

                loaded, restored_tensorizer, payload = load_model_checkpoint(
                    path
                )
                self.assertEqual(loaded.architecture, architecture)
                self.assertEqual(loaded.config, model.config)
                self.assertFalse(loaded.training)
                self.assertEqual(payload["iteration"], 12)
                self.assertEqual(
                    payload["checkpoint_version"], CHECKPOINT_FORMAT_VERSION
                )
                self.assertIn("architecture", payload)
                self.assertIn("model_config", payload)
                self.assertIn("schema_version", payload["tensorizer"])
                self.assertEqual(
                    tensorizer_metadata(restored_tensorizer),
                    tensorizer_metadata(tensorizer),
                )
                assert_models_equal(self, model, loaded)
                batch = sample_observation(schema_version=3).batched()
                with torch.inference_mode():
                    expected_outputs = model.eval()(batch)
                    actual_outputs = loaded(batch)
                for expected, actual in zip(
                    expected_outputs, actual_outputs, strict=True
                ):
                    torch.testing.assert_close(actual, expected)
                self.assertEqual(list(Path(directory).glob("*.tmp")), [])

    def test_legacy_mlp_and_transformer_v1_preserve_real_outputs(self):
        for architecture in ("mlp", "transformer_v1"):
            with (
                self.subTest(architecture=architecture),
                tempfile.TemporaryDirectory() as directory,
            ):
                legacy_tensorizer = BattleTensorizer(
                    schema_version=2, max_history=3, vocab_gen=4
                )
                # Bare Transformer state does not encode its attention-head
                # count. Historical checkpoints use the factory default of 8.
                original = make_model(
                    legacy_tensorizer, architecture, transformer_heads=8
                ).eval()
                path = Path(directory) / "legacy.pt"
                torch.save(original.state_dict(), path)

                loaded, tensorizer, payload = load_model_checkpoint(path)
                self.assertEqual(loaded.architecture, architecture)
                self.assertEqual(
                    payload["checkpoint_metadata_source"], "inferred_legacy"
                )
                self.assertEqual(payload["architecture"], architecture)
                self.assertIn("model_config", payload)
                self.assertEqual(tensorizer.schema_version, 2)
                self.assertTrue(loaded.config.bounded_value_output)
                assert_models_equal(self, original, loaded)

                # This catches silent feature-column shifts caused by merely
                # making Linear shapes fit after schema 3 widened move features.
                batch = sample_observation(schema_version=2).batched()
                with torch.inference_mode():
                    original_outputs = original(batch)
                    loaded_outputs = loaded(batch)
                for expected, actual in zip(
                    original_outputs, loaded_outputs, strict=True
                ):
                    torch.testing.assert_close(actual, expected)

    def test_legacy_mlp_model_config_defaults_to_bounded_values(self):
        tensorizer = BattleTensorizer(schema_version=2, max_history=3)
        model = make_model(tensorizer, "mlp")
        legacy_config = asdict(model.config)
        legacy_config.pop("bounded_value_output")
        legacy_config.pop("transformer_version")
        for include_architecture in (False, True):
            with (
                self.subTest(include_architecture=include_architecture),
                tempfile.TemporaryDirectory() as directory,
            ):
                payload = {
                    "model": model.state_dict(),
                    "model_config": legacy_config,
                    "iteration": 0,
                }
                if include_architecture:
                    payload["architecture"] = "mlp"
                path = Path(directory) / "legacy_bc.pt"
                torch.save(payload, path)
                loaded, restored_tensorizer, _ = load_model_checkpoint(path)
                self.assertTrue(loaded.config.bounded_value_output)
                self.assertEqual(restored_tensorizer.schema_version, 2)
                assert_models_equal(self, model, loaded)

    def test_bc_best_checkpoint_has_complete_inference_metadata(self):
        from ai_cif.rl.training import save_best_checkpoint

        tensorizer = BattleTensorizer(schema_version=3, max_history=3)
        model = make_model(tensorizer, "transformer_v2")
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("ai_cif.rl.training.OUTPUT_DIR", Path(directory)),
        ):
            save_best_checkpoint(
                model,
                tensorizer=tensorizer,
                epoch=1,
                validation={"choice_agreement": 0.5},
            )
            loaded, restored_tensorizer, payload = load_model_checkpoint(
                Path(directory) / "best.pt"
            )
            self.assertEqual(loaded.architecture, "transformer_v2")
            self.assertEqual(
                payload["checkpoint_version"], CHECKPOINT_FORMAT_VERSION
            )
            self.assertEqual(payload["architecture"], "transformer_v2")
            self.assertEqual(
                tensorizer_metadata(restored_tensorizer),
                tensorizer_metadata(tensorizer),
            )
            assert_models_equal(self, model, loaded)

    def test_legacy_actor_only_weights_restore_the_privileged_critic(self):
        with tempfile.TemporaryDirectory() as directory:
            tensorizer = BattleTensorizer(schema_version=2, max_history=3)
            original = make_model(tensorizer, "mlp")
            actor_weights = {
                name: tensor
                for name, tensor in original.state_dict().items()
                if not name.startswith("critic_")
            }
            path = Path(directory) / "actor.pt"
            torch.save(actor_weights, path)

            model, _, _ = load_model_checkpoint(path)
            self.assertTrue(
                all(
                    torch.equal(model.state_dict()[name], tensor)
                    for name, tensor in actor_weights.items()
                )
            )

    def test_supplied_tensorizer_must_match_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            tensorizer = BattleTensorizer(schema_version=3, max_history=5)
            model = make_model(tensorizer, "mlp")
            path = Path(directory) / "model.pt"
            save_checkpoint(
                path=path,
                model=model,
                optimizer=torch.optim.Adam(model.parameters()),
                iteration=0,
                tensorizer=tensorizer,
            )
            with self.assertRaisesRegex(ValueError, "incompatible"):
                load_model_checkpoint(
                    path,
                    tensorizer=BattleTensorizer(
                        schema_version=3, max_history=6
                    ),
                )

    def test_v2_rejects_v1_policy_weights_instead_of_shape_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mismatch.pt"
            tensorizer = BattleTensorizer(schema_version=2, max_history=3)
            model = make_model(tensorizer, "transformer_v1")
            save_checkpoint(
                path=path,
                model=model,
                optimizer=torch.optim.Adam(model.parameters()),
                iteration=0,
                tensorizer=tensorizer,
            )
            payload = torch.load(path, weights_only=False)
            payload["architecture"] = "transformer_v2"
            payload["model_config"]["transformer_version"] = 2
            torch.save(payload, path)

            with self.assertRaisesRegex(ValueError, "V1 policy_head"):
                load_model_checkpoint(path)

    def test_bare_v2_transformer_is_not_misclassified_as_legacy_v1(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bare-v2.pt"
            tensorizer = BattleTensorizer(schema_version=3, max_history=3)
            model = make_model(tensorizer, "transformer_v2")
            torch.save(model.state_dict(), path)

            with self.assertRaisesRegex(ValueError, "metadata-less V2"):
                load_model_checkpoint(path)

    def test_current_checkpoint_requires_tensorizer_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing-schema.pt"
            tensorizer = BattleTensorizer(schema_version=3, max_history=3)
            model = make_model(tensorizer, "transformer_v2")
            save_checkpoint(
                path=path,
                model=model,
                optimizer=torch.optim.Adam(model.parameters()),
                iteration=0,
                tensorizer=tensorizer,
            )
            payload = torch.load(path, weights_only=False)
            del payload["tensorizer"]
            torch.save(payload, path)

            with self.assertRaisesRegex(ValueError, "missing tensorizer"):
                load_model_checkpoint(path)

    def test_conflicting_config_version_and_tensor_widths_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalidated.pt"
            tensorizer = BattleTensorizer(schema_version=3, max_history=3)
            model = make_model(tensorizer, "transformer_v2")
            save_checkpoint(
                path=path,
                model=model,
                optimizer=torch.optim.Adam(model.parameters()),
                iteration=0,
                tensorizer=tensorizer,
            )

            original = torch.load(path, weights_only=False)
            conflict = dict(original)
            conflict["model_config"] = asdict(
                replace(model.config, transformer_version=1)
            )
            torch.save(conflict, path)
            with self.assertRaisesRegex(ValueError, "conflicts"):
                load_model_checkpoint(path)

            wrong_schema = dict(original)
            wrong_schema["tensorizer"] = {
                **original["tensorizer"],
                "schema_version": 2,
            }
            torch.save(wrong_schema, path)
            with self.assertRaisesRegex(ValueError, "numeric widths"):
                load_model_checkpoint(path)

    def test_history_reason_vocabulary_is_checked_before_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad-reason-vocab.pt"
            tensorizer = BattleTensorizer(schema_version=3, max_history=3)
            model = make_model(tensorizer, "mlp")
            save_checkpoint(
                path=path,
                model=model,
                optimizer=torch.optim.Adam(model.parameters()),
                iteration=0,
                tensorizer=tensorizer,
            )
            payload = torch.load(path, weights_only=False)
            payload["model_config"]["history_reason_count"] = 2
            torch.save(payload, path)

            with self.assertRaisesRegex(ValueError, "history_reason_count"):
                load_model_checkpoint(path)

    def test_default_save_schema_covers_current_and_legacy_models(self):
        cases = (
            ("mlp", 3),
            ("mlp", 2),
            ("transformer_v1", 2),
            ("transformer_v2", 3),
        )
        for architecture, schema_version in cases:
            with (
                self.subTest(architecture=architecture, schema=schema_version),
                tempfile.TemporaryDirectory() as directory,
            ):
                tensorizer = BattleTensorizer(
                    schema_version=schema_version, max_history=3
                )
                model = make_model(tensorizer, architecture)
                path = Path(directory) / "default.pt"
                save_checkpoint(
                    path=path,
                    model=model,
                    optimizer=torch.optim.Adam(model.parameters()),
                    iteration=0,
                )
                _, restored, payload = load_model_checkpoint(path)
                self.assertEqual(restored.schema_version, schema_version)
                self.assertEqual(payload["architecture"], architecture)

    def test_checkpoint_save_does_not_advance_training_rng(self):
        with tempfile.TemporaryDirectory() as directory:
            tensorizer = BattleTensorizer(schema_version=3, max_history=3)
            model = make_model(tensorizer, "mlp")
            before = torch.random.get_rng_state()
            save_checkpoint(
                path=Path(directory) / "rng.pt",
                model=model,
                optimizer=torch.optim.Adam(model.parameters()),
                iteration=0,
                tensorizer=tensorizer,
            )
            torch.testing.assert_close(torch.random.get_rng_state(), before)

    def test_atomic_save_failure_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            path.write_bytes(b"known-good-checkpoint")
            tensorizer = BattleTensorizer(schema_version=3, max_history=3)
            model = make_model(tensorizer, "mlp")

            with (
                patch(
                    "ai_cif.rl.storage.torch.save",
                    side_effect=RuntimeError("injected serialization failure"),
                ),
                self.assertRaisesRegex(RuntimeError, "injected"),
            ):
                save_checkpoint(
                    path=path,
                    model=model,
                    optimizer=torch.optim.Adam(model.parameters()),
                    iteration=0,
                    tensorizer=tensorizer,
                )

            self.assertEqual(path.read_bytes(), b"known-good-checkpoint")
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])

    def test_training_resume_and_positional_create_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "resume.pt"
            tensorizer = BattleTensorizer(schema_version=3, max_history=3)
            original = make_model(tensorizer, "mlp")
            optimizer = torch.optim.Adam(original.parameters())
            save_checkpoint(
                path=path,
                model=original,
                optimizer=optimizer,
                iteration=9,
                tensorizer=tensorizer,
            )

            resumed = make_model(tensorizer, "mlp")
            iteration = load_checkpoint(
                path=path,
                model=resumed,
                optimizer=torch.optim.Adam(resumed.parameters()),
                device=torch.device("cpu"),
            )
            self.assertEqual(iteration, 9)
            assert_models_equal(self, original, resumed)

            # The supervised scripts pass device, config, type, then weights
            # positionally. Keep that call contract executable, not just typed.
            recreated = create_model(
                torch.device("cpu"), original.config, "mlp", path
            )
            assert_models_equal(self, original, recreated)


class ComparisonAndRecordingContractTests(unittest.TestCase):
    def test_compare_json_round_trip_preserves_every_tensor_field(self):
        observation = sample_observation(schema_version=3)
        encoded = _tensors_to_json(observation)
        expected_fields = {field.name for field in fields(observation)}
        self.assertEqual(set(encoded), expected_fields)

        decoded = _tensors_from_json(json.loads(json.dumps(encoded)))
        for name in expected_fields:
            with self.subTest(field=name):
                expected = getattr(observation, name)
                actual = getattr(decoded, name)
                self.assertEqual(actual.dtype, expected.dtype)
                self.assertEqual(actual.shape, expected.shape)
                torch.testing.assert_close(actual, expected)

    def test_current_state_bank_cannot_default_or_disguise_schema_2(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bank.json"
            metadata = tensorizer_metadata(
                BattleTensorizer(schema_version=3, max_history=3)
            )
            payload = {
                "schema": STATE_BANK_SCHEMA,
                "tensorizer": {
                    key: value
                    for key, value in metadata.items()
                    if key != "schema_version"
                },
                "states": [],
            }
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "schema_version"):
                _load_state_bank(path)

            payload["tensorizer"] = metadata
            payload["states"] = [
                {"observation": _tensors_to_json(sample_observation(2))}
            ]
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "schema 3 width"):
                _load_state_bank(path)

        self.assertEqual(SHARD_DATASET_SCHEMA, 3)
        self.assertTrue(manifest_matches_configuration(build_manifest()))
        legacy_manifest = build_manifest()
        legacy_manifest["schema"] = 2
        self.assertFalse(manifest_matches_configuration(legacy_manifest))

    def _feature_patches(self, features):
        return (
            patch(
                "scripts.generate_battles.battle_to_features",
                return_value=features,
            ),
            patch(
                "scripts.generate_battles.vectorize_battle_features",
                return_value=[1, 0.5],
            ),
            patch(
                "scripts.generate_battles.build_simplified_history",
                return_value=(),
            ),
            patch(
                "scripts.generate_battles.tail_simplified_history",
                return_value=(),
            ),
        )

    def test_cpu_evaluation_rejects_replaced_checkpoint_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            path.write_bytes(b"replacement bytes")
            with self.assertRaisesRegex(
                RuntimeError, "changed after result IDs"
            ):
                load_neural_handler(path, expected_fingerprint="stale")

    def test_recording_delegates_to_exactly_one_policy(self):
        features = SimpleNamespace(
            field=SimpleNamespace(turn=2), history=(), force_switch=False
        )
        ranking = Mock()
        ranking.select_top_actions.return_value = [("move", 2)]
        handler = RecordingRandomHandler(
            player="checkpoint",
            history_length=4,
            tactical_history_length=3,
            switch_chance=0.0,
            ranking_handler=ranking,
        )
        convert, vectorize, build, tail = self._feature_patches(features)
        with (
            convert,
            vectorize,
            build,
            tail,
            patch.object(
                RandomMoveCombatHandler, "select_top_actions"
            ) as random_policy,
        ):
            selected = handler.select_top_actions(cast(Any, object()))

        self.assertEqual(selected, [("move", 2)])
        ranking.select_top_actions.assert_called_once()
        random_policy.assert_not_called()
        self.assertEqual(len(handler.records), 1)
        self.assertEqual(handler.records[0].ranked_actions, selected)
        self.assertEqual(handler.records[0].turn, 2)

    def test_generate_writes_records_without_a_live_battle(self):
        clients = []

        class FakeClient:
            def __init__(self, _url, *, combat_handler):
                self.combat_handler = combat_handler
                self.username = None
                clients.append(self)

            async def connect(self):
                return None

            async def login(self, username):
                self.username = username

            async def close(self):
                return None

        async def fake_run_battle(client_1, client_2, **_kwargs):
            client_1.combat_handler.select_top_actions(object())

        features = SimpleNamespace(
            field=SimpleNamespace(turn=1), history=(), force_switch=False
        )
        convert, vectorize, build, tail = self._feature_patches(features)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "records.jsonl"
            with (
                patch("scripts.generate_battles.Client", FakeClient),
                patch("scripts.generate_battles.run_battle", fake_run_battle),
                convert,
                vectorize,
                build,
                tail,
                patch.object(
                    RandomMoveCombatHandler,
                    "select_top_actions",
                    return_value=[("move", 1)],
                ),
            ):
                asyncio.run(
                    generate(
                        websocket_url="ws://unused",
                        fmt="gen1randombattle",
                        battles=1,
                        history_length=4,
                        tactical_history_length=3,
                        output=output,
                        switch_chance=0.0,
                        team_seed=42,
                    )
                )

            rows = [
                json.loads(line)
                for line in output.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["battle"], 1)
            self.assertEqual(rows[0]["player"], "random")
            self.assertEqual(rows[0]["ranked_actions"], [["move", 1]])
            self.assertEqual(rows[0]["vector"], [1, 0.5])
            self.assertEqual(len(clients), 2)

    def test_comparison_uses_one_model_call_per_batch(self):
        class CountingModel:
            def __init__(self):
                self.calls = 0

            def __call__(self, batch):
                self.calls += 1
                size = batch.batch_size
                return torch.zeros(size, 10), torch.zeros(size)

        model = CountingModel()
        observations = [sample_observation(3), sample_observation(3)]
        probabilities, values, entropy, confidence = _infer_model(
            model,  # type: ignore[arg-type]
            observations,
            device=torch.device("cpu"),
            batch_size=1,
        )
        self.assertEqual(model.calls, 2)
        self.assertEqual(probabilities.shape, (2, 10))
        self.assertEqual(values.shape, (2,))
        self.assertEqual(entropy.shape, (2,))
        self.assertEqual(confidence.shape, (2,))


if __name__ == "__main__":
    unittest.main()
