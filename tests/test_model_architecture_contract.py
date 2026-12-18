import unittest
from dataclasses import asdict, replace
from functools import partial
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch

from ai_cif.model.config import ModelConfig
from ai_cif.model.model import (
    BattleModel,
    BattleModelType,
    TransformerBattleModel,
    create_battle_model,
)
from ai_cif.vectorization.tensorizer import (
    BASE_STATS_DIM,
    FIELD_NUMERIC_DIM,
    HISTORY_NUMERIC_DIM,
    MOVE_CATEGORY_COUNT,
    MOVE_NUMERIC_DIM,
    MOVES_PER_POKEMON,
    POKEMON_NUMERIC_DIM,
    POKEMON_SLOTS,
    TEAM_SIZE,
    TYPE_COUNT,
    BattleBatch,
)


def small_config(**overrides) -> ModelConfig:
    values: dict[str, Any] = {
        "species_count": 24,
        "form_count": 16,
        "move_count": 40,
        "item_count": 20,
        "ability_count": 20,
        "status_count": 10,
        "weather_count": 12,
        "tactical_event_type_count": 4,
        "history_ref_count": 15,
        "history_reason_count": 16,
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
    }
    values.update(overrides)
    return ModelConfig(**values)


def _record_encoder_call(*_, calls: dict[str, int], key: str) -> None:
    calls[key] += 1


def make_mlp(**overrides) -> BattleModel:
    return BattleModel(
        config=small_config(**overrides),
        pokemon_numeric_feature_count=POKEMON_NUMERIC_DIM,
        field_numeric_feature_count=FIELD_NUMERIC_DIM,
        tactical_numeric_feature_count=HISTORY_NUMERIC_DIM,
    )


def make_transformer(**overrides) -> TransformerBattleModel:
    return TransformerBattleModel(
        config=small_config(**overrides),
        pokemon_numeric_feature_count=POKEMON_NUMERIC_DIM,
        field_numeric_feature_count=FIELD_NUMERIC_DIM,
        tactical_numeric_feature_count=HISTORY_NUMERIC_DIM,
    )


def ids(shape, vocabulary_size: int) -> torch.Tensor:
    count = torch.Size(shape).numel()
    return torch.arange(count).reshape(shape) % vocabulary_size


def make_batch(batch_size: int = 2, history_size: int = 3) -> BattleBatch:
    pokemon_shape = (batch_size, POKEMON_SLOTS)
    history_shape = (batch_size, history_size)
    lengths = torch.arange(batch_size) % (history_size + 1)
    history_positions = torch.arange(history_size).unsqueeze(0)

    numeric = torch.zeros(*pokemon_shape, POKEMON_NUMERIC_DIM)
    numeric[..., 0] = 1.0
    numeric[..., 3] = 0.75
    numeric[:, 0, 1] = 1.0
    numeric[:, TEAM_SIZE, 1] = 1.0

    return BattleBatch(
        base_species_ids=ids(pokemon_shape, 24),
        species_ids=ids(pokemon_shape, 24),
        form_ids=ids(pokemon_shape, 16),
        pokemon_types=torch.rand(*pokemon_shape, TYPE_COUNT),
        pokemon_base_stats=torch.rand(*pokemon_shape, BASE_STATS_DIM),
        move_ids=ids((*pokemon_shape, MOVES_PER_POKEMON), 40),
        move_types=torch.rand(*pokemon_shape, MOVES_PER_POKEMON, TYPE_COUNT),
        move_categories=torch.rand(
            *pokemon_shape, MOVES_PER_POKEMON, MOVE_CATEGORY_COUNT
        ),
        move_numeric=torch.rand(
            *pokemon_shape, MOVES_PER_POKEMON, MOVE_NUMERIC_DIM
        ),
        item_ids=ids(pokemon_shape, 20),
        ability_ids=ids(pokemon_shape, 20),
        status_ids=ids(pokemon_shape, 10),
        pokemon_numeric=numeric,
        pokemon_mask=torch.ones(pokemon_shape, dtype=torch.bool),
        weather_id=ids((batch_size,), 12),
        field_numeric=torch.rand(batch_size, FIELD_NUMERIC_DIM),
        history_kind=ids(history_shape, 4),
        history_move=ids(history_shape, 40),
        history_species=ids(history_shape, 24),
        history_form=ids(history_shape, 16),
        history_actor=ids(history_shape, 15),
        history_target=ids(history_shape, 15),
        history_reason=ids(history_shape, 16),
        history_numeric=torch.rand(*history_shape, HISTORY_NUMERIC_DIM),
        history_mask=history_positions < lengths.unsqueeze(1),
        history_length=lengths,
        action_mask=torch.ones(batch_size, 10, dtype=torch.bool),
    )


def swap_own_pokemon(batch: BattleBatch, left: int, right: int) -> BattleBatch:
    field_names = (
        "base_species_ids",
        "species_ids",
        "form_ids",
        "pokemon_types",
        "pokemon_base_stats",
        "move_ids",
        "move_types",
        "move_categories",
        "move_numeric",
        "item_ids",
        "ability_ids",
        "status_ids",
        "pokemon_numeric",
        "pokemon_mask",
    )
    replacements = {}
    for name in field_names:
        value = getattr(batch, name).clone()
        value[:, [left, right]] = value[:, [right, left]]
        replacements[name] = value
    return replace(batch, **replacements)


class TransformerArchitectureTests(unittest.TestCase):
    def test_swapping_benched_pokemon_swaps_their_switch_policy(self):
        torch.manual_seed(7)
        model = make_transformer().eval()
        batch = make_batch(batch_size=1)
        swapped = swap_own_pokemon(batch, 1, 2)

        with torch.inference_mode():
            original_logits = model(batch)[0]
            swapped_logits = model(swapped)[0]

        original_policy = original_logits.softmax(dim=-1)
        swapped_policy = swapped_logits.softmax(dim=-1)
        slot_permutation = torch.tensor([0, 1, 2, 3, 4, 6, 5, 7, 8, 9])
        expected_policy = original_policy[:, slot_permutation]

        self.assertFalse(torch.allclose(original_policy, swapped_policy))
        torch.testing.assert_close(
            swapped_policy, expected_policy, rtol=1e-5, atol=1e-6
        )
        torch.testing.assert_close(
            swapped_logits[:, :4], original_logits[:, :4]
        )

    def test_padding_uses_numeric_flag_and_ignores_absent_entity(self):
        torch.manual_seed(11)
        model = make_transformer().eval()
        batch = make_batch(batch_size=1)
        numeric = batch.pokemon_numeric.clone()
        numeric[:, 3, 0] = 0.0
        padded = replace(batch, pokemon_numeric=numeric)

        # Deliberately leave pokemon_mask=True: V2 must use numeric column zero,
        # not require another mask field or trust a redundant tensor.
        changed_numeric = numeric.clone()
        changed_numeric[:, 3, 1:] = torch.randn(POKEMON_NUMERIC_DIM - 1)
        changed_padding = replace(padded, pokemon_numeric=changed_numeric)

        with torch.inference_mode():
            padded_outputs = model.forward_with_values(padded)
            changed_outputs = model.forward_with_values(changed_padding)

        for padded_output, changed_output in zip(
            padded_outputs, changed_outputs, strict=True
        ):
            torch.testing.assert_close(padded_output, changed_output)

    def test_all_pokemon_absent_is_finite_for_public_and_oracle_paths(self):
        model = make_transformer().eval()
        batch = make_batch(batch_size=2)
        numeric = batch.pokemon_numeric.clone()
        numeric[..., 0] = 0.0
        batch = replace(batch, pokemon_numeric=numeric)

        with torch.inference_mode():
            outputs = model.forward_with_values(batch, oracle_batch=batch)

        for output in outputs:
            self.assertTrue(torch.isfinite(output).all())

    def test_v1_retains_legacy_slot_invariance(self):
        torch.manual_seed(19)
        model = make_transformer(
            transformer_version=1, bounded_value_output=False
        ).eval()
        batch = make_batch(batch_size=1)
        swapped = swap_own_pokemon(batch, 1, 2)

        with torch.inference_mode():
            original = model(batch)[0]
            permuted = model(swapped)[0]

        torch.testing.assert_close(original, permuted)


class ValueAndMetadataTests(unittest.TestCase):
    def test_new_models_have_linear_values_and_explicit_architecture(self):
        mlp = make_mlp()
        transformer = make_transformer()

        self.assertEqual(mlp.architecture, "mlp")
        self.assertEqual(transformer.architecture, "transformer_v2")
        for model in (mlp, transformer):
            with self.subTest(model=model.architecture):
                self.assertFalse(model.config.bounded_value_output)
                for head in (model.value_head, model.critic_value_head):
                    self.assertFalse(
                        any(
                            isinstance(module, torch.nn.Tanh)
                            for module in head.modules()
                        )
                    )

    def test_legacy_models_have_original_heads_and_state_layout(self):
        legacy_mlp = make_mlp(bounded_value_output=True)
        legacy_transformer = make_transformer(
            transformer_version=1, bounded_value_output=False
        )
        new_transformer = make_transformer()

        self.assertIsInstance(legacy_mlp.value_head[-1], torch.nn.Tanh)
        self.assertEqual(legacy_transformer.architecture, "transformer_v1")
        self.assertTrue(legacy_transformer.config.bounded_value_output)
        self.assertIsInstance(legacy_transformer.value_head[-1], torch.nn.Tanh)

        legacy_keys = set(legacy_transformer.state_dict())
        self.assertIn("policy_head.weight", legacy_keys)
        self.assertIn("value_head.0.weight", legacy_keys)
        for unexpected_prefix in ("move_policy_head.", "switch_policy_head."):
            self.assertFalse(
                any(key.startswith(unexpected_prefix) for key in legacy_keys)
            )

        new_keys = set(new_transformer.state_dict())
        self.assertNotIn("party_slot_embedding.weight", new_keys)
        self.assertNotIn("critic_party_slot_embedding.weight", new_keys)
        self.assertIn("move_policy_head.weight", new_keys)
        self.assertIn("switch_policy_head.weight", new_keys)
        self.assertNotIn("policy_head.weight", new_keys)

    def test_serialized_config_reconstructs_legacy_models_exactly(self):
        for original in (
            make_mlp(bounded_value_output=True),
            make_transformer(transformer_version=1, bounded_value_output=True),
        ):
            with self.subTest(model=original.architecture):
                restored_config = ModelConfig(**asdict(original.config))
                if isinstance(original, TransformerBattleModel):
                    restored = make_transformer(**asdict(restored_config))
                else:
                    restored = make_mlp(**asdict(restored_config))
                self.assertEqual(
                    set(original.state_dict()), set(restored.state_dict())
                )
                restored.load_state_dict(original.state_dict(), strict=True)


class ForwardWithValuesTests(unittest.TestCase):
    def test_single_public_pass_and_selected_value_contract(self):
        for model in (make_mlp(), make_transformer()):
            with self.subTest(model=model.architecture):
                model.eval()
                with torch.no_grad():
                    for parameter in model.value_head.parameters():
                        parameter.zero_()
                    model.value_head.bias.fill_(0.25)
                    for parameter in model.critic_value_head.parameters():
                        parameter.zero_()

                calls = {"public": 0, "private": 0}
                public_counter = partial(
                    _record_encoder_call, calls=calls, key="public"
                )
                private_counter = partial(
                    _record_encoder_call, calls=calls, key="private"
                )
                public_hook = model.pokemon_encoder.register_forward_hook(
                    public_counter
                )
                private_hook = (
                    model.critic_pokemon_encoder.register_forward_hook(
                        private_counter
                    )
                )
                try:
                    batch = make_batch(batch_size=2)
                    with torch.inference_mode():
                        logits, public, selected = model.forward_with_values(
                            batch, oracle_batch=batch
                        )
                        forward_logits, forward_selected = model(
                            batch, oracle_batch=batch
                        )
                        _, no_oracle_public, no_oracle_selected = (
                            model.forward_with_values(batch)
                        )
                finally:
                    public_hook.remove()
                    private_hook.remove()

                self.assertEqual(calls, {"public": 3, "private": 2})
                self.assertEqual(logits.shape, (2, 10))
                self.assertEqual(public.shape, (2,))
                self.assertEqual(selected.shape, (2,))
                torch.testing.assert_close(public, torch.full((2,), 0.25))
                torch.testing.assert_close(selected, torch.zeros(2))
                torch.testing.assert_close(forward_logits, logits)
                torch.testing.assert_close(forward_selected, selected)
                torch.testing.assert_close(no_oracle_public, no_oracle_selected)


class FactoryTests(unittest.TestCase):
    def construct(self, model_type: BattleModelType):
        tensorizer = SimpleNamespace(
            species_vocab_size=24,
            form_vocab_size=16,
            move_vocab_size=40,
            item_vocab_size=20,
            ability_vocab_size=20,
            pokemon_numeric_dim=POKEMON_NUMERIC_DIM,
            field_numeric_dim=FIELD_NUMERIC_DIM,
            history_numeric_dim=HISTORY_NUMERIC_DIM,
            move_numeric_dim=MOVE_NUMERIC_DIM,
            history_reason_vocab_size=16,
        )
        with (
            patch(
                "ai_cif.model.model.BattleTensorizer", return_value=tensorizer
            ) as tensorizer_class,
            patch("ai_cif.model.model.BattleModel") as mlp_class,
            patch(
                "ai_cif.model.model.TransformerBattleModel"
            ) as transformer_class,
        ):
            mlp_class.return_value.parameters.return_value = []
            transformer_class.return_value.parameters.return_value = []
            _, returned_tensorizer = create_battle_model(model_type=model_type)
            self.assertIs(returned_tensorizer, tensorizer)
            tensorizer_class.assert_called_once_with(
                max_history=32,
                vocab_gen=4,
                schema_version=(
                    2
                    if model_type in ("normal_legacy", "transformer_v1")
                    else 3
                ),
            )
            constructor = (
                transformer_class
                if model_type.startswith("transformer")
                else mlp_class
            )
            other_constructor = (
                mlp_class
                if constructor is transformer_class
                else transformer_class
            )
            other_constructor.assert_not_called()
            return constructor.call_args.kwargs["config"]

    def test_current_and_legacy_aliases(self):
        for model_type in ("normal", "mlp"):
            with self.subTest(model_type=model_type):
                config = self.construct(model_type)
                self.assertFalse(config.bounded_value_output)
                self.assertEqual(config.transformer_version, 2)

        config = self.construct("normal_legacy")
        self.assertEqual(config.transformer_version, 2)
        self.assertTrue(config.bounded_value_output)

        for model_type in ("transformer", "transformer_v2"):
            with self.subTest(model_type=model_type):
                config = self.construct(model_type)
                self.assertEqual(config.transformer_version, 2)
                self.assertFalse(config.bounded_value_output)

        config = self.construct("transformer_v1")
        self.assertEqual(config.transformer_version, 1)
        self.assertTrue(config.bounded_value_output)


if __name__ == "__main__":
    unittest.main()
