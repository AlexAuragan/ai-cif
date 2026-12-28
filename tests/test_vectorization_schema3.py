import os
import subprocess
import sys
import unittest
from dataclasses import fields
from pathlib import Path
from typing import cast
from unittest.mock import patch

import numpy as np

# See the import-order explanation in ai_cif.vectorization.tensorizer.
import showdown_sdk.classes as _showdown_sdk_classes  # noqa: F401
import torch
from showdown_sdk.exceptions import DexDataError, VectorizationError
from showdown_sdk.features import (
    ActionFeatures,
    BattleFeatures,
    BattleFormatFeatures,
    EnemyPokemonFeatures,
    EventFeatures,
    FieldFeatures,
    Knowledge,
    MoveActionFeatures,
    MoveMechanicsFeatures,
    OwnMoveFeatures,
    OwnPokemonFeatures,
    PokemonRefFeatures,
    SideConditionFeatures,
    StatusFeatures,
)

from ai_cif.dtpo.features import tree_feature_dim, tree_features_batch
from ai_cif.vectorization import tensorizer as t
from ai_cif.vectorization.simplified_history import (
    CantTacticalEntry,
    MoveTacticalEntry,
    build_simplified_history,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_features(
    *,
    own: tuple[OwnPokemonFeatures, ...] = (),
    enemy: tuple[EnemyPokemonFeatures, ...] = (),
    available_actions: tuple[ActionFeatures, ...] = (),
    history: tuple[EventFeatures, ...] = (),
    field_conditions: tuple[SideConditionFeatures, ...] = (),
    force_switch: bool = False,
) -> BattleFeatures:
    own_by_slot = {pokemon.slot: pokemon for pokemon in own}
    enemy_by_slot = {pokemon.slot: pokemon for pokemon in enemy}
    return BattleFeatures(
        format=BattleFormatFeatures(gen=4),
        field=FieldFeatures(turn=8, field_conditions=field_conditions),
        own_team=tuple(
            own_by_slot.get(slot, OwnPokemonFeatures(present=False, slot=slot))
            for slot in range(t.TEAM_SIZE)
        ),
        enemy_team=tuple(
            enemy_by_slot.get(
                slot, EnemyPokemonFeatures(revealed=False, slot=slot)
            )
            for slot in range(t.TEAM_SIZE)
        ),
        force_switch=force_switch,
        available_actions=available_actions,
        history=history,
    )


def own_pokemon(
    slot: int = 0,
    *,
    species: str = "bulbasaur",
    active: bool = True,
    moves: tuple[OwnMoveFeatures, ...] = (),
    status: StatusFeatures | None = None,
) -> OwnPokemonFeatures:
    return OwnPokemonFeatures(
        present=True,
        slot=slot,
        species=species,
        current_species=species,
        pokemon_id=f"p1{slot}: {species}",
        active=active,
        moves=moves,
        status=status or StatusFeatures(),
    )


def move_action(
    request_index: int,
    *,
    current_pp: int | None = None,
    max_pp: int | None = None,
) -> ActionFeatures:
    return ActionFeatures(
        kind="move",
        move=MoveActionFeatures(
            request_index=request_index,
            name="tackle",
            mechanics=MoveMechanicsFeatures(
                move_type="normal", category="physical", base_power=40
            ),
            current_pp=current_pp,
            max_pp=max_pp,
        ),
    )


class ImportAndSchemaTests(unittest.TestCase):
    def test_direct_imports_work_in_a_fresh_interpreter(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import ai_cif.vectorization.tensorizer; "
                    "import ai_cif.vectorization.simplified_history; "
                    "import ai_cif.dtpo.features"
                ),
            ],
            cwd=PROJECT_ROOT,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_versioned_dimensions_and_checkpoint_defaults(self):
        self.assertEqual(t.DEFAULT_TENSOR_SCHEMA_VERSION, 3)
        self.assertEqual(t.tensor_numeric_dims(3), (31, 10, 33, 18))
        self.assertEqual(t.tensor_numeric_dims(4), (33, 15, 33, 18))
        self.assertEqual(t.tensor_numeric_dims(2), (25, 4, 32, 18))
        self.assertEqual(t.history_reason_vocab_size(3), 18)
        self.assertEqual(t.history_reason_vocab_size(2), 13)

        self.assertEqual(t.checkpoint_tensor_schema_version(None), 2)
        self.assertEqual(t.checkpoint_tensor_schema_version({}), 2)
        self.assertEqual(
            t.checkpoint_tensor_schema_version({"schema_version": 3}), 3
        )
        self.assertEqual(
            t.BattleTensorizer(schema_version=2).checkpoint_metadata,
            {"schema_version": 2, "vocab_gen": 4, "max_history": 32},
        )

        for value in (1, 5, True, "3"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                t.BattleTensorizer(schema_version=cast(int, value))


class FormAndFailureTests(unittest.TestCase):
    def test_base_and_alternate_forms_have_versioned_distinct_ids(self):
        current = t.BattleTensorizer(schema_version=3)
        legacy = t.BattleTensorizer(schema_version=2)

        base_raw, base_form = t.pokemon_id("bulbasaur", 4)
        alt_raw, alt_form = t.pokemon_id("giratinaorigin", 4)
        self.assertEqual((base_form, alt_form), (0, 1))

        self.assertEqual(
            current._species_token("bulbasaur"),
            (base_raw + t.REAL_ID_OFFSET, t.FORM_BASE_ID),
        )
        self.assertEqual(
            current._species_token("giratinaorigin"),
            (alt_raw + t.REAL_ID_OFFSET, alt_form + t.FORM_ID_OFFSET),
        )
        self.assertNotEqual(t.FORM_BASE_ID, t.UNKNOWN_ID)
        self.assertEqual(
            legacy._species_token("giratinaorigin"),
            (alt_raw + t.REAL_ID_OFFSET, alt_form + t.REAL_ID_OFFSET),
        )
        self.assertEqual(legacy._species_token("bulbasaur")[1], t.UNKNOWN_ID)

        maximum_form = current._species_token("giratinaorigin")[1]
        self.assertLess(maximum_form, current.form_vocab_size)
        self.assertEqual(current.form_vocab_size, t.id_limits(4).form + 3)
        self.assertEqual(legacy.form_vocab_size, t.id_limits(4).form + 2)

    def test_dex_and_vectorization_errors_always_abort(self):
        tensorizer = t.BattleTensorizer(schema_version=3)
        operations = (
            ("pokemon_id", lambda: tensorizer._species_token("bulbasaur")),
            ("move_id", lambda: tensorizer._move_token("tackle")),
            (
                "item_id",
                lambda: tensorizer._item_token_known("leftovers", gen=4),
            ),
            (
                "ability_id",
                lambda: tensorizer._ability_token_known("overgrow", gen=4),
            ),
        )

        for error_type in (DexDataError, VectorizationError):
            for function_name, operation in operations:
                error = error_type(f"fatal {function_name}")
                with (
                    self.subTest(
                        error_type=error_type.__name__, function=function_name
                    ),
                    patch.object(t, function_name, side_effect=error),
                    self.assertRaises(error_type) as caught,
                ):
                    operation()
                self.assertIs(caught.exception, error)

    def test_observability_unknown_is_still_explicit(self):
        tensorizer = t.BattleTensorizer()
        self.assertEqual(
            tensorizer._knowledge_move_token(Knowledge(known=False)),
            t.UNKNOWN_ID,
        )
        self.assertEqual(
            tensorizer._species_token(None), (t.NONE_ID, t.NONE_ID)
        )


class CurrentStateFeatureTests(unittest.TestCase):
    def test_pp_and_disabled_state_use_own_move_and_action_fields(self):
        moves = (
            OwnMoveFeatures(
                present=True, name="tackle", current_pp=30, max_pp=35
            ),
            OwnMoveFeatures(
                present=True, name="tackle", current_pp=20, max_pp=25
            ),
            OwnMoveFeatures(present=True, name="tackle"),
            OwnMoveFeatures(present=True, name="tackle", disabled=True),
        )
        benched = own_pokemon(
            slot=1,
            active=False,
            moves=(
                OwnMoveFeatures(
                    present=True, name="tackle", current_pp=27, max_pp=35
                ),
            ),
        )
        features = make_features(
            own=(own_pokemon(moves=moves), benched),
            available_actions=(move_action(1, current_pp=8, max_pp=16),),
        )
        observation = t.BattleTensorizer().tensorize(features).move_numeric

        torch.testing.assert_close(
            observation[0, 0, 4:10],
            torch.tensor([30 / 64, 1, 35 / 64, 1, 1, 1]),
        )
        torch.testing.assert_close(
            observation[0, 1, 4:10], torch.tensor([8 / 64, 1, 16 / 64, 1, 0, 1])
        )
        torch.testing.assert_close(
            observation[0, 2, 4:10],
            torch.tensor([0, 0, 0, 0, 1, 1], dtype=torch.float32),
        )
        torch.testing.assert_close(
            observation[0, 3, 4:10],
            torch.tensor([0, 0, 0, 0, 1, 1], dtype=torch.float32),
        )
        # PP is explicit on a benched move, but action-derived disable status is
        # only known for the active Pokémon's current move request.
        torch.testing.assert_close(
            observation[1, 0, 4:10],
            torch.tensor([27 / 64, 1, 35 / 64, 1, 0, 0]),
        )

    def test_disabled_false_is_not_inferred_without_a_move_request(self):
        features = make_features(
            own=(
                own_pokemon(
                    moves=(
                        OwnMoveFeatures(
                            present=True,
                            name="tackle",
                            current_pp=10,
                            max_pp=20,
                        ),
                    )
                ),
            )
        )
        numeric = t.BattleTensorizer().tensorize(features).move_numeric
        torch.testing.assert_close(
            numeric[0, 0, 4:10], torch.tensor([10 / 64, 1, 20 / 64, 1, 0, 0])
        )

    def test_volatiles_trick_room_and_schema2_legacy_dimensions(self):
        volatile_names = (
            "confusion",
            "taunt",
            "encore",
            "substitute",
            "trapped",
            "partiallytrapped",
        )
        features = make_features(
            own=(own_pokemon(status=StatusFeatures(minor=volatile_names)),),
            field_conditions=(SideConditionFeatures("trickroom", 2),),
        )
        current = t.BattleTensorizer(schema_version=3).tensorize(features)
        legacy = t.BattleTensorizer(schema_version=2).tensorize(features)

        torch.testing.assert_close(
            current.pokemon_numeric[0, 25:31], torch.ones(6)
        )
        self.assertEqual(current.field_numeric.shape, (t.FIELD_NUMERIC_DIM,))
        self.assertEqual(
            current.field_numeric[t.LEGACY_FIELD_NUMERIC_DIM].item(), 1
        )
        self.assertEqual(legacy.pokemon_numeric.shape[1], 25)
        self.assertEqual(legacy.move_numeric.shape[-1], 4)
        self.assertEqual(legacy.field_numeric.shape, (32,))
        torch.testing.assert_close(
            current.pokemon_numeric[:, :25], legacy.pokemon_numeric
        )
        torch.testing.assert_close(
            current.move_numeric[..., :4], legacy.move_numeric
        )
        torch.testing.assert_close(
            current.field_numeric[:32], legacy.field_numeric
        )

    def test_installed_sdk_fields_required_by_new_mappings(self):
        required = {
            OwnMoveFeatures: ("present", "current_pp", "max_pp", "disabled"),
            MoveActionFeatures: (
                "request_index",
                "current_pp",
                "max_pp",
                "disabled",
            ),
            StatusFeatures: ("minor", "perish_count", "must_recharge"),
            SideConditionFeatures: ("name", "value"),
            PokemonRefFeatures: ("side", "slot", "pokemon_id", "species"),
            EventFeatures: (
                "turn",
                "action_id",
                "source",
                "target",
                "hp_ratio",
                "payload",
            ),
        }
        for cls, names in required.items():
            with self.subTest(cls=cls.__name__):
                self.assertTrue(
                    set(names).issubset(field.name for field in fields(cls))
                )


class HistoryTests(unittest.TestCase):
    def test_hp_identity_aliases_join_across_slot_and_id_sequences(self):
        actor = PokemonRefFeatures(
            "self", slot=0, pokemon_id="p1a: Pikachu", species="pikachu"
        )
        rich_target = PokemonRefFeatures(
            "opponent", slot=2, pokemon_id="p2b: Deoxys", species="deoxys"
        )
        slot_target = PokemonRefFeatures("opponent", slot=2, species="deoxys")
        id_target = PokemonRefFeatures(
            "opponent", pokemon_id="p2b: Deoxys", species="deoxys"
        )

        cases = (
            (("opponent", "p2b: Deoxys"), slot_target, id_target),
            (("opponent", 2), id_target, slot_target),
        )
        for initial_key, move_target, later_target in cases:
            with self.subTest(initial_key=initial_key):
                history = build_simplified_history(
                    (
                        EventFeatures(
                            event_type="move",
                            turn=7,
                            action_id=42,
                            source=actor,
                            target=move_target,
                            move="tackle",
                        ),
                        EventFeatures(
                            event_type="damage",
                            turn=7,
                            action_id=42,
                            target=rich_target,
                            hp_ratio=0.25,
                            crit=True,
                            effectiveness=2.0,
                        ),
                        EventFeatures(
                            event_type="heal",
                            turn=7,
                            action_id=42,
                            target=later_target,
                            hp_ratio=0.75,
                        ),
                    ),
                    initial_hp_by_pokemon={initial_key: 1.0},
                )
                self.assertEqual(len(history), 1)
                move = history[0]
                if not isinstance(move, MoveTacticalEntry):
                    self.fail(
                        f"Expected a move entry, got {type(move).__name__}"
                    )
                self.assertEqual(len(move.hp_changes), 2)
                self.assertEqual(
                    [change.hp_before for change in move.hp_changes],
                    [1.0, 0.25],
                )
                self.assertEqual(
                    [change.hp_delta for change in move.hp_changes],
                    [-0.75, 0.5],
                )
                for change in move.hp_changes:
                    target = change.target
                    if target is None:
                        self.fail("HP changes lost the target reference")
                    self.assertEqual(target.slot, 2)
                    self.assertEqual(target.pokemon_id, "p2b: Deoxys")

                summary = torch.zeros(t.HISTORY_NUMERIC_DIM)
                t.BattleTensorizer()._fill_move_hp_summary(
                    row=summary, entry=move
                )
                torch.testing.assert_close(
                    summary[7:15],
                    torch.tensor(
                        [-0.25, 1, 0, 0, 1, 1, 0.5, 1], dtype=torch.float32
                    ),
                )

    def test_move_failure_and_cant_reason_vocabularies(self):
        reasons = (*t.MOVE_FAILURE_REASON_NAMES, "futurefailure", None)
        history = tuple(
            MoveTacticalEntry(turn=1, move="tackle", failure_reason=reason)
            for reason in reasons
        ) + (CantTacticalEntry(turn=1, move="tackle", reason="par"),)
        tensorizer = t.BattleTensorizer(max_history=16)
        encoded = tensorizer._tensorize_history(history=history, current_turn=2)

        expected = [t.MOVE_FAILURE_REASON_IDS[name] for name in reasons[:4]]
        expected += [
            t.MOVE_FAILURE_REASON_OTHER,
            t.NONE_ID,
            t.CANT_REASON_IDS["par"],
        ]
        self.assertEqual(
            encoded["history_reason"][: len(expected)].tolist(), expected
        )
        self.assertTrue(
            all(
                reason < tensorizer.history_reason_vocab_size
                for reason in encoded["history_reason"]
            )
        )

        legacy = t.BattleTensorizer(max_history=16, schema_version=2)
        legacy_encoded = legacy._tensorize_history(
            history=history, current_turn=2
        )
        self.assertEqual(
            legacy_encoded["history_reason"][: len(reasons)].tolist(),
            [t.NONE_ID] * len(reasons),
        )
        self.assertEqual(
            legacy_encoded["history_reason"][len(reasons)].item(),
            t.CANT_REASON_IDS["par"],
        )


class TreeCompatibilityTests(unittest.TestCase):
    def test_tree_features_match_each_versioned_schema(self):
        features = make_features(
            own=(own_pokemon(moves=(OwnMoveFeatures(True, "tackle"),)),)
        )
        for schema_version in (2, 3):
            with self.subTest(schema_version=schema_version):
                observation = t.BattleTensorizer(
                    max_history=4, schema_version=schema_version
                ).tensorize(features)
                tree = tree_features_batch(observation.batched())
                self.assertEqual(tree.dtype, np.dtype("float32"))
                self.assertEqual(
                    tree.shape,
                    (1, tree_feature_dim(4, schema_version=schema_version)),
                )


if __name__ == "__main__":
    unittest.main()
