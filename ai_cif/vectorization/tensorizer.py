from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

# The installed SDK has a features <-> classes import cycle. Initializing
# classes first is its working import order; do not move this below features.
import showdown_sdk.classes as _showdown_sdk_classes  # noqa: F401
import torch
from showdown_sdk.classes.combat_handler.utils import type_multiplier
from showdown_sdk.features import (
    BattleFeatures,
    Knowledge,
    MoveMechanicsFeatures,
    PokemonRefFeatures,
    SideConditionFeatures,
)
from showdown_sdk.models import dex
from showdown_sdk.vectorizer.vocabulary import (
    ability_id,
    id_limits,
    item_id,
    move_id,
    pokemon_id,
)
from torch import Tensor

from ai_cif.vectorization.simplified_history import (
    CantTacticalEntry,
    MoveTacticalEntry,
    SimplifiedHistoryEntry,
    SwitchTacticalEntry,
    build_recent_simplified_history,
)

type DeviceLike = str | torch.device


## Public schema constants

TEAM_SIZE: Final = 6
POKEMON_SLOTS: Final = TEAM_SIZE * 2
MOVES_PER_POKEMON: Final = 4
ACTION_COUNT: Final = 10
DEFAULT_MAX_HISTORY: Final = 32
DEFAULT_VOCAB_GEN: Final = 4

TENSOR_SCHEMA_VERSION: Final = 3
TENSOR_SCHEMA_VERSION_PROSPECTIVE: Final = 4
DEFAULT_TENSOR_SCHEMA_VERSION: Final = TENSOR_SCHEMA_VERSION
LEGACY_TENSOR_SCHEMA_VERSION: Final = 2
SUPPORTED_TENSOR_SCHEMA_VERSIONS: Final = frozenset({2, 3, 4})

# Schema 2 encoded SDK form 0 as token 1, colliding with UNKNOWN. Schema 3
# allocates token 2 to every base/cosmetic form and token raw_form + 2 to every
# alternate form. Form embeddings therefore gain one row and alternate-form
# rows move up by one. New checkpoints MUST persist ``schema_version: 3``.
# Missing checkpoint schema metadata means schema 2; load those checkpoints
# with BattleTensorizer(schema_version=2). Migrating schema-2 weights cannot
# recover the formerly shared base/UNKNOWN embedding: create a fresh base row
# and shift alternate-form rows explicitly instead of reusing the old indices.

# Categorical IDs always reserve:
#
#   0 = NONE / padding / known absence
#   1 = UNKNOWN
#   2+ = concrete values
#
NONE_ID: Final = 0
UNKNOWN_ID: Final = 1
REAL_ID_OFFSET: Final = 1  # non-form SDK IDs start at 1; token = raw + 1
FORM_BASE_ID: Final = 2
FORM_ID_OFFSET: Final = 2  # schema 3: raw form 0..N -> token 2..N+2

HISTORY_KIND_PAD: Final = 0
HISTORY_KIND_MOVE: Final = 1
HISTORY_KIND_SWITCH: Final = 2
HISTORY_KIND_CANT: Final = 3
HISTORY_KIND_VOCAB_SIZE: Final = 4

# Stable Pokémon references used inside simplified history.
#
#   0      = none / padding
#   1..6   = own slots 0..5
#   7..12  = opponent slots 0..5
#   13     = own Pokémon, slot unresolved
#   14     = opponent Pokémon, slot unresolved
HISTORY_REF_NONE: Final = 0
HISTORY_REF_SELF_UNKNOWN: Final = 13
HISTORY_REF_OPPONENT_UNKNOWN: Final = 14
HISTORY_REF_VOCAB_SIZE: Final = 15

STATUS_NAMES: Final = ("brn", "frz", "par", "psn", "slp", "tox", "fnt")
STATUS_IDS: Final = {name: i + 2 for i, name in enumerate(STATUS_NAMES)}
STATUS_VOCAB_SIZE: Final = 2 + len(STATUS_NAMES)

WEATHER_NAMES: Final = (
    "raindance",
    "sunnyday",
    "sandstorm",
    "hail",
    "snow",
    "desolateland",
    "primordialsea",
    "deltastream",
)
WEATHER_IDS: Final = {name: i + 2 for i, name in enumerate(WEATHER_NAMES)}
WEATHER_VOCAB_SIZE: Final = 2 + len(WEATHER_NAMES)

# Conditions relevant to the intended Gen 1-4 scope and already represented by
# the SDK feature layer / baseline vectorizer.
SIDE_CONDITION_NAMES: Final = (
    "stealthrock",
    "spikes",
    "toxicspikes",
    "reflect",
    "lightscreen",
    "safeguard",
    "mist",
    "tailwind",
)
SIDE_CONDITION_INDEX: Final = {
    name: i for i, name in enumerate(SIDE_CONDITION_NAMES)
}

CANT_REASON_NAMES: Final = (
    "slp",
    "frz",
    "par",
    "flinch",
    "recharge",
    "trapped",
    "partiallytrapped",
    "disable",
    "taunt",
    "encore",
    "confusion",
)
CANT_REASON_IDS: Final = {
    name: i + 2 for i, name in enumerate(CANT_REASON_NAMES)
}
LEGACY_CANT_REASON_VOCAB_SIZE: Final = 2 + len(CANT_REASON_NAMES)

# Exact MoveEvent.failure_reason values emitted by the pinned SDK, followed by
# a concrete fallback for a present but previously unseen failure string. The
# fallback is deliberately distinct from UNKNOWN_ID=1 and absent=NONE_ID=0.
MOVE_FAILURE_REASON_NAMES: Final = ("miss", "immune", "fail", "notarget")
MOVE_FAILURE_REASON_IDS: Final = {
    name: LEGACY_CANT_REASON_VOCAB_SIZE + i
    for i, name in enumerate(MOVE_FAILURE_REASON_NAMES)
}
MOVE_FAILURE_REASON_OTHER: Final = LEGACY_CANT_REASON_VOCAB_SIZE + len(
    MOVE_FAILURE_REASON_NAMES
)
HISTORY_REASON_VOCAB_SIZE: Final = MOVE_FAILURE_REASON_OTHER + 1
# Backward-compatible public name used by the existing history encoder.
CANT_REASON_VOCAB_SIZE: Final = HISTORY_REASON_VOCAB_SIZE


# Pokémon numeric schema:
#
#  0 present/revealed
#  1 active
#  2 fainted
#  3 HP ratio
#  4 HP known
#  5 level / 100
#  6 level known
#  7 transformed
#  8 has type override
#  9 atk stage / 6
# 10 def stage / 6
# 11 spa stage / 6
# 12 spd stage / 6
# 13 spe stage / 6
# 14 accuracy stage / 6
# 15 evasion stage / 6
# 16 perish count / 4
# 17 perish count known
# 18 must recharge
# 19 attack stat / 500
# 20 defense stat / 500
# 21 special attack stat / 500
# 22 special defense stat / 500
# 23 speed stat / 500
# 24 exact stats known
# 25 confusion
# 26 taunt
# 27 encore
# 28 substitute
# 29 trapped
# 30 partially trapped
POKEMON_NUMERIC_DIM: Final = 31
LEGACY_POKEMON_NUMERIC_DIM: Final = 25
# Schema 4 adds per-slot prospective switch features after the schema-3 fields.
PROSPECTIVE_SWITCH_INCOMING_DAMAGE_INDEX: Final = POKEMON_NUMERIC_DIM
PROSPECTIVE_SWITCH_HAZARD_DAMAGE_INDEX: Final = POKEMON_NUMERIC_DIM + 1
PROSPECTIVE_POKEMON_NUMERIC_DIM: Final = POKEMON_NUMERIC_DIM + 2
VOLATILE_NAMES: Final = (
    "confusion",
    "taunt",
    "encore",
    "substitute",
    "trapped",
    "partiallytrapped",
)

# Field numeric schema:
#
#  0 generation / 4
#  1 turn / 100
#  2 Gen 1 desync flag
#  3 forced switch flag
#  4 own active slot / 5
#  5 own active slot known
#  6 opponent active slot / 5
#  7 opponent active slot known
#  8..15  own side conditions
# 16..23  opponent side conditions
# 24..31  field conditions (unused by the legacy side-condition vocabulary)
# 32      Trick Room present
FIELD_CONDITION_NAMES: Final = ("trickroom",)
LEGACY_FIELD_NUMERIC_DIM: Final = 8 + 3 * len(SIDE_CONDITION_NAMES)
FIELD_NUMERIC_DIM: Final = LEGACY_FIELD_NUMERIC_DIM + len(FIELD_CONDITION_NAMES)

# Simplified history numeric schema:
#
#  0 age in turns / max_history
#  1 success
#  2 success known
#  3 does_hit
#  4 does_hit known
#  5 hit_count / 5
#  6 hit_count known
#  7 direct target HP delta
#  8 direct target HP delta known
#  9 actor HP delta (recoil/drain/recovery)
# 10 actor HP delta known
# 11 crit
# 12 crit known
# 13 effectiveness / 4
# 14 effectiveness known
# 15 switch HP ratio
# 16 switch HP known
# 17 baton pass
HISTORY_NUMERIC_DIM: Final = 18

## Moves data

TYPE_NAMES: Final = (
    "normal",
    "fire",
    "water",
    "electric",
    "grass",
    "ice",
    "fighting",
    "poison",
    "ground",
    "flying",
    "psychic",
    "bug",
    "rock",
    "ghost",
    "dragon",
    "dark",
    "steel",
    "fairy",
)

TYPE_INDEX: Final = {name: i for i, name in enumerate(TYPE_NAMES)}
TYPE_COUNT: Final = len(TYPE_NAMES)

BASE_STATS_DIM: Final = 6

MOVE_CATEGORY_NAMES: Final = ("physical", "special", "status")
MOVE_CATEGORY_INDEX: Final = {
    name: i for i, name in enumerate(MOVE_CATEGORY_NAMES)
}
MOVE_CATEGORY_COUNT: Final = len(MOVE_CATEGORY_NAMES)

# 0 base power / 200
# 1 accuracy / 100
# 2 always-hits
# 3 priority / 7
# 4 current PP / 64
# 5 current PP known
# 6 max PP / 64
# 7 max PP known
# 8 move disabled
# 9 disabled known
MOVE_NUMERIC_DIM: Final = 10
LEGACY_MOVE_NUMERIC_DIM: Final = 4
# Schema 4 adds prospective per-move features against the active opponent.
PROSPECTIVE_MOVE_TYPE_EFFECTIVENESS_INDEX: Final = MOVE_NUMERIC_DIM
PROSPECTIVE_MOVE_STAB_INDEX: Final = MOVE_NUMERIC_DIM + 1
PROSPECTIVE_MOVE_DAMAGE_FRACTION_INDEX: Final = MOVE_NUMERIC_DIM + 2
PROSPECTIVE_MOVE_KO_PROBABILITY_INDEX: Final = MOVE_NUMERIC_DIM + 3
PROSPECTIVE_MOVE_SPEED_ADVANTAGE_INDEX: Final = MOVE_NUMERIC_DIM + 4
PROSPECTIVE_MOVE_NUMERIC_DIM: Final = MOVE_NUMERIC_DIM + 5
MOVE_CURRENT_PP_INDEX: Final = 4
MOVE_CURRENT_PP_KNOWN_INDEX: Final = 5
MOVE_MAX_PP_INDEX: Final = 6
MOVE_MAX_PP_KNOWN_INDEX: Final = 7
MOVE_DISABLED_INDEX: Final = 8
MOVE_DISABLED_KNOWN_INDEX: Final = 9


def validate_tensor_schema_version(schema_version: int) -> int:
    if type(schema_version) is not int or schema_version not in (
        SUPPORTED_TENSOR_SCHEMA_VERSIONS
    ):
        supported = sorted(SUPPORTED_TENSOR_SCHEMA_VERSIONS)
        raise ValueError(
            f"Unsupported tensor schema_version={schema_version!r}; "
            f"expected one of {supported}"
        )
    return schema_version


def tensor_numeric_dims(
    schema_version: int = DEFAULT_TENSOR_SCHEMA_VERSION,
) -> tuple[int, int, int, int]:
    """Return Pokémon, move, field, and history widths for one schema."""

    validate_tensor_schema_version(schema_version)
    if schema_version == LEGACY_TENSOR_SCHEMA_VERSION:
        return (
            LEGACY_POKEMON_NUMERIC_DIM,
            LEGACY_MOVE_NUMERIC_DIM,
            LEGACY_FIELD_NUMERIC_DIM,
            HISTORY_NUMERIC_DIM,
        )
    if schema_version == TENSOR_SCHEMA_VERSION_PROSPECTIVE:
        return (
            PROSPECTIVE_POKEMON_NUMERIC_DIM,
            PROSPECTIVE_MOVE_NUMERIC_DIM,
            FIELD_NUMERIC_DIM,
            HISTORY_NUMERIC_DIM,
        )
    return (
        POKEMON_NUMERIC_DIM,
        MOVE_NUMERIC_DIM,
        FIELD_NUMERIC_DIM,
        HISTORY_NUMERIC_DIM,
    )


def history_reason_vocab_size(
    schema_version: int = DEFAULT_TENSOR_SCHEMA_VERSION,
) -> int:
    validate_tensor_schema_version(schema_version)
    if schema_version == LEGACY_TENSOR_SCHEMA_VERSION:
        return LEGACY_CANT_REASON_VOCAB_SIZE
    return HISTORY_REASON_VOCAB_SIZE


def checkpoint_tensor_schema_version(
    metadata: Mapping[str, object] | None,
) -> int:
    """Resolve checkpoint metadata; pre-versioned checkpoints are schema 2."""

    value = (
        LEGACY_TENSOR_SCHEMA_VERSION
        if metadata is None
        else metadata.get("schema_version", LEGACY_TENSOR_SCHEMA_VERSION)
    )
    if type(value) is not int:
        raise ValueError(
            f"Checkpoint schema_version must be an integer, got {value!r}"
        )
    return validate_tensor_schema_version(value)


## Tensor containers


@dataclass(frozen=True)
class BattleTensors:
    """One unbatched model observation.

    Shapes:
        base_species_ids:    [12]
        species_ids:         [12]
        form_ids:            [12]
        pokemon_types:       [12, 18]
        pokemon_base_stats:  [12, 6]
        move_ids:            [12, 4]
        move_types:          [12, 4, 18]
        move_categories:     [12, 4, 3]
        move_numeric:        [12, 4, MOVE_NUMERIC_DIM]
        item_ids:            [12]
        ability_ids:         [12]
        status_ids:          [12]
        pokemon_numeric:     [12, POKEMON_NUMERIC_DIM]
        pokemon_mask:        [12]

        weather_id:          []
        field_numeric:       [FIELD_NUMERIC_DIM]

        history_kind:        [H]
        history_move:        [H]
        history_species:     [H]
        history_form:        [H]
        history_actor:       [H]
        history_target:      [H]
        history_reason:      [H]
        history_numeric:     [H, HISTORY_NUMERIC_DIM]
        history_mask:        [H]
        history_length:      []

        action_mask:         [10]
    """

    base_species_ids: Tensor
    species_ids: Tensor
    form_ids: Tensor
    pokemon_types: Tensor
    pokemon_base_stats: Tensor
    move_ids: Tensor
    move_types: Tensor
    move_categories: Tensor
    move_numeric: Tensor
    item_ids: Tensor
    ability_ids: Tensor
    status_ids: Tensor
    pokemon_numeric: Tensor
    pokemon_mask: Tensor

    weather_id: Tensor
    field_numeric: Tensor

    history_kind: Tensor
    history_move: Tensor
    history_species: Tensor
    history_form: Tensor
    history_actor: Tensor
    history_target: Tensor
    history_reason: Tensor
    history_numeric: Tensor
    history_mask: Tensor
    history_length: Tensor

    action_mask: Tensor

    @property
    def device(self) -> torch.device:
        """The common observation device used by oracle construction."""

        return self.base_species_ids.device

    def batched(self) -> BattleBatch:
        """Add a batch dimension of size one."""

        return BattleBatch(
            base_species_ids=self.base_species_ids.unsqueeze(0),
            species_ids=self.species_ids.unsqueeze(0),
            form_ids=self.form_ids.unsqueeze(0),
            pokemon_types=self.pokemon_types.unsqueeze(0),
            pokemon_base_stats=self.pokemon_base_stats.unsqueeze(0),
            move_ids=self.move_ids.unsqueeze(0),
            move_types=self.move_types.unsqueeze(0),
            move_categories=self.move_categories.unsqueeze(0),
            move_numeric=self.move_numeric.unsqueeze(0),
            item_ids=self.item_ids.unsqueeze(0),
            ability_ids=self.ability_ids.unsqueeze(0),
            status_ids=self.status_ids.unsqueeze(0),
            pokemon_numeric=self.pokemon_numeric.unsqueeze(0),
            pokemon_mask=self.pokemon_mask.unsqueeze(0),
            weather_id=self.weather_id.unsqueeze(0),
            field_numeric=self.field_numeric.unsqueeze(0),
            history_kind=self.history_kind.unsqueeze(0),
            history_move=self.history_move.unsqueeze(0),
            history_species=self.history_species.unsqueeze(0),
            history_form=self.history_form.unsqueeze(0),
            history_actor=self.history_actor.unsqueeze(0),
            history_target=self.history_target.unsqueeze(0),
            history_reason=self.history_reason.unsqueeze(0),
            history_numeric=self.history_numeric.unsqueeze(0),
            history_mask=self.history_mask.unsqueeze(0),
            history_length=self.history_length.unsqueeze(0),
            action_mask=self.action_mask.unsqueeze(0),
        )

    def to(self, device: DeviceLike) -> BattleTensors:
        return BattleTensors(
            base_species_ids=self.base_species_ids.to(device),
            species_ids=self.species_ids.to(device),
            form_ids=self.form_ids.to(device),
            pokemon_base_stats=self.pokemon_base_stats.to(device),
            pokemon_types=self.pokemon_types.to(device),
            move_ids=self.move_ids.to(device),
            move_types=self.move_types.to(device),
            move_categories=self.move_categories.to(device),
            move_numeric=self.move_numeric.to(device),
            item_ids=self.item_ids.to(device),
            ability_ids=self.ability_ids.to(device),
            status_ids=self.status_ids.to(device),
            pokemon_numeric=self.pokemon_numeric.to(device),
            pokemon_mask=self.pokemon_mask.to(device),
            weather_id=self.weather_id.to(device),
            field_numeric=self.field_numeric.to(device),
            history_kind=self.history_kind.to(device),
            history_move=self.history_move.to(device),
            history_species=self.history_species.to(device),
            history_form=self.history_form.to(device),
            history_actor=self.history_actor.to(device),
            history_target=self.history_target.to(device),
            history_reason=self.history_reason.to(device),
            history_numeric=self.history_numeric.to(device),
            history_mask=self.history_mask.to(device),
            history_length=self.history_length.to(device),
            action_mask=self.action_mask.to(device),
        )


@dataclass(frozen=True)
class BattleBatch:
    """Batched version of BattleTensors.

    Every field has a leading batch dimension B.
    """

    base_species_ids: Tensor
    species_ids: Tensor
    form_ids: Tensor
    pokemon_types: Tensor
    pokemon_base_stats: Tensor
    move_ids: Tensor
    move_types: Tensor
    move_categories: Tensor
    move_numeric: Tensor
    item_ids: Tensor
    ability_ids: Tensor
    status_ids: Tensor
    pokemon_numeric: Tensor
    pokemon_mask: Tensor

    weather_id: Tensor
    field_numeric: Tensor

    history_kind: Tensor
    history_move: Tensor
    history_species: Tensor
    history_form: Tensor
    history_actor: Tensor
    history_target: Tensor
    history_reason: Tensor
    history_numeric: Tensor
    history_mask: Tensor
    history_length: Tensor

    action_mask: Tensor

    def to(self, device: DeviceLike) -> BattleBatch:
        return BattleBatch(
            base_species_ids=self.base_species_ids.to(device),
            species_ids=self.species_ids.to(device),
            form_ids=self.form_ids.to(device),
            pokemon_types=self.pokemon_types.to(device),
            pokemon_base_stats=self.pokemon_base_stats.to(device),
            move_ids=self.move_ids.to(device),
            move_types=self.move_types.to(device),
            move_categories=self.move_categories.to(device),
            move_numeric=self.move_numeric.to(device),
            item_ids=self.item_ids.to(device),
            ability_ids=self.ability_ids.to(device),
            status_ids=self.status_ids.to(device),
            pokemon_numeric=self.pokemon_numeric.to(device),
            pokemon_mask=self.pokemon_mask.to(device),
            weather_id=self.weather_id.to(device),
            field_numeric=self.field_numeric.to(device),
            history_kind=self.history_kind.to(device),
            history_move=self.history_move.to(device),
            history_species=self.history_species.to(device),
            history_form=self.history_form.to(device),
            history_actor=self.history_actor.to(device),
            history_target=self.history_target.to(device),
            history_reason=self.history_reason.to(device),
            history_numeric=self.history_numeric.to(device),
            history_mask=self.history_mask.to(device),
            history_length=self.history_length.to(device),
            action_mask=self.action_mask.to(device),
        )

    @property
    def batch_size(self) -> int:
        return int(self.base_species_ids.shape[0])

    def index_select(self, indices: Tensor) -> BattleBatch:
        if indices.ndim != 1:
            raise ValueError("BattleBatch indices must be 1-D")

        if indices.dtype != torch.long:
            raise TypeError("BattleBatch indices must use torch.long dtype")

        return BattleBatch(
            base_species_ids=self.base_species_ids.index_select(0, indices),
            species_ids=self.species_ids.index_select(0, indices),
            form_ids=self.form_ids.index_select(0, indices),
            pokemon_types=self.pokemon_types.index_select(0, indices),
            pokemon_base_stats=self.pokemon_base_stats.index_select(0, indices),
            move_ids=self.move_ids.index_select(0, indices),
            move_types=self.move_types.index_select(0, indices),
            move_categories=self.move_categories.index_select(0, indices),
            move_numeric=self.move_numeric.index_select(0, indices),
            item_ids=self.item_ids.index_select(0, indices),
            ability_ids=self.ability_ids.index_select(0, indices),
            status_ids=self.status_ids.index_select(0, indices),
            pokemon_numeric=self.pokemon_numeric.index_select(0, indices),
            pokemon_mask=self.pokemon_mask.index_select(0, indices),
            weather_id=self.weather_id.index_select(0, indices),
            field_numeric=self.field_numeric.index_select(0, indices),
            history_kind=self.history_kind.index_select(0, indices),
            history_move=self.history_move.index_select(0, indices),
            history_species=self.history_species.index_select(0, indices),
            history_form=self.history_form.index_select(0, indices),
            history_actor=self.history_actor.index_select(0, indices),
            history_target=self.history_target.index_select(0, indices),
            history_reason=self.history_reason.index_select(0, indices),
            history_numeric=self.history_numeric.index_select(0, indices),
            history_mask=self.history_mask.index_select(0, indices),
            history_length=self.history_length.index_select(0, indices),
            action_mask=self.action_mask.index_select(0, indices),
        )

    @classmethod
    def cat(cls, batches: list[BattleBatch]) -> BattleBatch:
        if not batches:
            raise ValueError("Cannot concatenate an empty BattleBatch list")

        return cls(
            base_species_ids=torch.cat(
                [batch.base_species_ids for batch in batches], dim=0
            ),
            species_ids=torch.cat(
                [batch.species_ids for batch in batches], dim=0
            ),
            form_ids=torch.cat([batch.form_ids for batch in batches], dim=0),
            pokemon_types=torch.cat(
                [batch.pokemon_types for batch in batches], dim=0
            ),
            pokemon_base_stats=torch.cat(
                [batch.pokemon_base_stats for batch in batches], dim=0
            ),
            move_ids=torch.cat([batch.move_ids for batch in batches], dim=0),
            move_types=torch.cat(
                [batch.move_types for batch in batches], dim=0
            ),
            move_categories=torch.cat(
                [batch.move_categories for batch in batches], dim=0
            ),
            move_numeric=torch.cat(
                [batch.move_numeric for batch in batches], dim=0
            ),
            item_ids=torch.cat([batch.item_ids for batch in batches], dim=0),
            ability_ids=torch.cat(
                [batch.ability_ids for batch in batches], dim=0
            ),
            status_ids=torch.cat(
                [batch.status_ids for batch in batches], dim=0
            ),
            pokemon_numeric=torch.cat(
                [batch.pokemon_numeric for batch in batches], dim=0
            ),
            pokemon_mask=torch.cat(
                [batch.pokemon_mask for batch in batches], dim=0
            ),
            weather_id=torch.cat(
                [batch.weather_id for batch in batches], dim=0
            ),
            field_numeric=torch.cat(
                [batch.field_numeric for batch in batches], dim=0
            ),
            history_kind=torch.cat(
                [batch.history_kind for batch in batches], dim=0
            ),
            history_move=torch.cat(
                [batch.history_move for batch in batches], dim=0
            ),
            history_species=torch.cat(
                [batch.history_species for batch in batches], dim=0
            ),
            history_form=torch.cat(
                [batch.history_form for batch in batches], dim=0
            ),
            history_actor=torch.cat(
                [batch.history_actor for batch in batches], dim=0
            ),
            history_target=torch.cat(
                [batch.history_target for batch in batches], dim=0
            ),
            history_reason=torch.cat(
                [batch.history_reason for batch in batches], dim=0
            ),
            history_numeric=torch.cat(
                [batch.history_numeric for batch in batches], dim=0
            ),
            history_mask=torch.cat(
                [batch.history_mask for batch in batches], dim=0
            ),
            history_length=torch.cat(
                [batch.history_length for batch in batches], dim=0
            ),
            action_mask=torch.cat(
                [batch.action_mask for batch in batches], dim=0
            ),
        )

    def model_kwargs(self) -> dict[str, Tensor]:
        """Keyword arguments for a model whose forward() follows this schema."""

        return {
            "base_species_ids": self.base_species_ids,
            "species_ids": self.species_ids,
            "form_ids": self.form_ids,
            "pokemon_types": self.pokemon_types,
            "pokemon_base_stats": self.pokemon_base_stats,
            "move_ids": self.move_ids,
            "move_types": self.move_types,
            "move_categories": self.move_categories,
            "move_numeric": self.move_numeric,
            "item_ids": self.item_ids,
            "ability_ids": self.ability_ids,
            "status_ids": self.status_ids,
            "pokemon_numeric": self.pokemon_numeric,
            "pokemon_mask": self.pokemon_mask,
            "weather_id": self.weather_id,
            "field_numeric": self.field_numeric,
            "history_kind": self.history_kind,
            "history_move": self.history_move,
            "history_species": self.history_species,
            "history_form": self.history_form,
            "history_actor": self.history_actor,
            "history_target": self.history_target,
            "history_reason": self.history_reason,
            "history_numeric": self.history_numeric,
            "history_mask": self.history_mask,
            "history_length": self.history_length,
            "action_mask": self.action_mask,
        }


## Tensorizer


class BattleTensorizer:
    """Deterministic BattleFeatures -> BattleTensors converter."""

    def __init__(
        self,
        *,
        max_history: int = DEFAULT_MAX_HISTORY,
        vocab_gen: int = DEFAULT_VOCAB_GEN,
        schema_version: int = DEFAULT_TENSOR_SCHEMA_VERSION,
    ) -> None:
        if max_history <= 0:
            raise ValueError("max_history must be > 0")

        if vocab_gen < 1:
            raise ValueError("vocab_gen must be >= 1")

        self.max_history = max_history
        self.vocab_gen = vocab_gen
        self.schema_version = validate_tensor_schema_version(schema_version)
        (
            self.pokemon_numeric_dim,
            self.move_numeric_dim,
            self.field_numeric_dim,
            self.history_numeric_dim,
        ) = tensor_numeric_dims(self.schema_version)
        self.history_reason_vocab_size = history_reason_vocab_size(
            self.schema_version
        )

        limits = id_limits(vocab_gen)

        # Non-form SDK IDs start at 1 and need one offset for 0=NONE/1=UNKNOWN.
        # Schema 3 needs a second form offset for its distinct base-form token.
        self.species_vocab_size = limits.pokemon + 2
        self.form_vocab_size = limits.form + (
            2 if self.schema_version == LEGACY_TENSOR_SCHEMA_VERSION else 3
        )
        self.move_vocab_size = limits.move + 2
        self.ability_vocab_size = limits.ability + 2
        self.item_vocab_size = limits.item + 2
        self._move_mechanics_cache: dict[
            MoveMechanicsFeatures, tuple[Tensor, Tensor, Tensor]
        ] = {}

    @property
    def checkpoint_metadata(self) -> dict[str, int]:
        """Schema fields required to reconstruct this tensor encoding."""

        return {
            "schema_version": self.schema_version,
            "vocab_gen": self.vocab_gen,
            "max_history": self.max_history,
        }

    def _cached_move_mechanics(
        self, mechanics: MoveMechanicsFeatures
    ) -> tuple[Tensor, Tensor, Tensor]:
        cached = self._move_mechanics_cache.get(mechanics)

        if cached is not None:
            return cached

        move_type = torch.zeros(TYPE_COUNT, dtype=torch.float32)
        move_category = torch.zeros(MOVE_CATEGORY_COUNT, dtype=torch.float32)
        move_numeric = torch.zeros(self.move_numeric_dim, dtype=torch.float32)

        if mechanics.move_type is not None:
            type_index = TYPE_INDEX.get(mechanics.move_type)

            if type_index is not None:
                move_type[type_index] = 1.0

        if mechanics.category is not None:
            category_index = MOVE_CATEGORY_INDEX.get(mechanics.category)

            if category_index is not None:
                move_category[category_index] = 1.0

        if mechanics.base_power is not None:
            move_numeric[0] = _clamp_float(
                mechanics.base_power / 200.0, 0.0, 1.0
            )

        if mechanics.accuracy is not None:
            move_numeric[1] = _clamp_float(mechanics.accuracy / 100.0, 0.0, 1.0)

        move_numeric[2] = float(mechanics.always_hits)
        move_numeric[3] = _clamp_float(mechanics.priority / 7.0, -1.0, 1.0)

        cached = (move_type, move_category, move_numeric)

        self._move_mechanics_cache[mechanics] = cached

        return cached

    def _tensorize_pokemon_mechanics(
        self, features: BattleFeatures
    ) -> tuple[Tensor, Tensor]:
        types = torch.zeros((POKEMON_SLOTS, TYPE_COUNT), dtype=torch.float32)

        base_stats = torch.zeros(
            (POKEMON_SLOTS, BASE_STATS_DIM), dtype=torch.float32
        )

        pokemon = (*features.own_team, *features.enemy_team)

        for row, mon in enumerate(pokemon):
            mechanics = mon.mechanics

            if mechanics is None:
                continue

            for type_name in mechanics.types:
                index = TYPE_INDEX.get(type_name)
                if index is not None:
                    types[row, index] = 1.0

            stats = mechanics.base_stats
            if stats is None:
                continue

            base_stats[row, 0] = _normalize_base_stat(stats.hp)
            base_stats[row, 1] = _normalize_base_stat(stats.attack)
            base_stats[row, 2] = _normalize_base_stat(stats.defense)
            base_stats[row, 3] = _normalize_base_stat(stats.special_attack)
            base_stats[row, 4] = _normalize_base_stat(stats.special_defense)
            base_stats[row, 5] = _normalize_base_stat(stats.speed)

        return types, base_stats

    def _tensorize_move_mechanics(
        self, features: BattleFeatures
    ) -> tuple[Tensor, Tensor, Tensor]:
        move_types = torch.zeros(
            (POKEMON_SLOTS, MOVES_PER_POKEMON, TYPE_COUNT), dtype=torch.float32
        )

        move_categories = torch.zeros(
            (POKEMON_SLOTS, MOVES_PER_POKEMON, MOVE_CATEGORY_COUNT),
            dtype=torch.float32,
        )

        move_numeric = torch.zeros(
            (POKEMON_SLOTS, MOVES_PER_POKEMON, self.move_numeric_dim),
            dtype=torch.float32,
        )

        def fill(
            row: int, move_slot: int, mechanics: MoveMechanicsFeatures | None
        ) -> None:
            if mechanics is None:
                return

            cached_type, cached_category, cached_numeric = (
                self._cached_move_mechanics(mechanics)
            )

            move_types[row, move_slot].copy_(cached_type)
            move_categories[row, move_slot].copy_(cached_category)
            move_numeric[row, move_slot].copy_(cached_numeric)

        # Own moves are always represented directly.
        for row, pokemon in enumerate(features.own_team):
            if not pokemon.present:
                continue

            for move_slot, move in enumerate(pokemon.moves[:MOVES_PER_POKEMON]):
                if not move.present:
                    continue

                fill(row, move_slot, move.mechanics)

        # Enemy move mechanics follow the same knowledge semantics as move IDs.
        for enemy_index, pokemon in enumerate(features.enemy_team):
            if not pokemon.revealed:
                continue

            row = TEAM_SIZE + enemy_index

            for move_slot, mechanics_knowledge in enumerate(
                pokemon.move_mechanics[:MOVES_PER_POKEMON]
            ):
                if not mechanics_knowledge.known:
                    continue

                fill(row, move_slot, mechanics_knowledge.value)

        if self.schema_version >= TENSOR_SCHEMA_VERSION:
            self._fill_own_move_state(features, move_numeric)

        return move_types, move_categories, move_numeric

    def _fill_prospective_features(
        self,
        features: BattleFeatures,
        move_numeric: Tensor,
        pokemon_numeric: Tensor | None = None,
    ) -> None:
        """Fill schema-4 public prospective mechanics features."""

        gen = features.format.gen
        if gen is None:
            return

        own_active_slot = features.own_active_slot
        own_active = (
            features.own_team[features.own_active_slot]
            if features.own_active_slot is not None
            and 0 <= features.own_active_slot < len(features.own_team)
            and features.own_team[features.own_active_slot].present
            else None
        )
        enemy_active = (
            features.enemy_team[features.enemy_active_slot]
            if features.enemy_active_slot is not None
            and 0 <= features.enemy_active_slot < len(features.enemy_team)
            and features.enemy_team[features.enemy_active_slot].revealed
            else None
        )

        enemy_types = (
            self._feature_types(enemy_active, gen)
            if enemy_active is not None
            else []
        )

        hazard_conditions = {
            condition.name: condition.value
            for condition in features.field.own_side_conditions
        }

        for row, mon in enumerate(features.own_team):
            if not mon.present:
                continue

            mon_types = self._feature_types(mon, gen)
            hazard_damage = self._entry_hazard_damage_fraction(
                mon, mon_types, hazard_conditions, gen
            )
            switch_incoming = 0.0
            if enemy_active is not None and enemy_types:
                switch_incoming = self._max_incoming_damage_fraction(
                    attacker=enemy_active,
                    attacker_types=enemy_types,
                    defender=mon,
                    defender_types=mon_types,
                    gen=gen,
                )
            if pokemon_numeric is not None:
                pokemon_numeric[
                    row, PROSPECTIVE_SWITCH_INCOMING_DAMAGE_INDEX
                ] = _clamp_float(switch_incoming, 0.0, 1.0)
                pokemon_numeric[
                    row, PROSPECTIVE_SWITCH_HAZARD_DAMAGE_INDEX
                ] = _clamp_float(hazard_damage, 0.0, 1.0)

        if own_active is None or enemy_active is None:
            return

        own_types = self._feature_types(own_active, gen)
        speed_advantage = self._speed_advantage(
            own_active, enemy_active, gen
        )
        trick_room = any(
            condition.name == "trickroom" and condition.value > 0
            for condition in features.field.field_conditions
        )
        if trick_room:
            speed_advantage = -speed_advantage

        for move_slot, move in enumerate(
            own_active.moves[:MOVES_PER_POKEMON]
        ):
            mechanics = move.mechanics
            if not move.present or mechanics is None:
                continue

            move_type = mechanics.move_type
            effectiveness = (
                type_multiplier(move_type, enemy_types, gen)
                if move_type is not None and enemy_types
                else 1.0
            )
            stab = move_type is not None and move_type in own_types
            damage_fraction, ko_probability = self._estimate_move_damage(
                attacker=own_active,
                attacker_types=own_types,
                defender=enemy_active,
                defender_types=enemy_types,
                mechanics=mechanics,
                gen=gen,
            )

            row = move_numeric[own_active_slot, move_slot]
            row[PROSPECTIVE_MOVE_TYPE_EFFECTIVENESS_INDEX] = _clamp_float(
                effectiveness / 4.0, 0.0, 1.0
            )
            row[PROSPECTIVE_MOVE_STAB_INDEX] = 1.0 if stab else 0.0
            row[PROSPECTIVE_MOVE_DAMAGE_FRACTION_INDEX] = _clamp_float(
                damage_fraction, 0.0, 1.0
            )
            row[PROSPECTIVE_MOVE_KO_PROBABILITY_INDEX] = _clamp_float(
                ko_probability, 0.0, 1.0
            )
            row[PROSPECTIVE_MOVE_SPEED_ADVANTAGE_INDEX] = _clamp_float(
                speed_advantage, -1.0, 1.0
            )

    def _feature_types(
        self, mon: object, gen: int
    ) -> list[str]:
        type_override = getattr(mon, "type_override", None)
        if type_override:
            return list(type_override)
        mechanics = getattr(mon, "mechanics", None)
        if mechanics is not None and mechanics.types:
            return list(mechanics.types)
        species = getattr(mon, "current_species", None) or getattr(
            mon, "species", None
        )
        if not species:
            return []
        try:
            raw = _dex_pokemon(species, gen)
        except (KeyError, TypeError, ValueError):
            return []
        raw_types = raw.get("types")
        if isinstance(raw_types, list):
            return [str(value).lower() for value in raw_types]
        return []

    def _entry_hazard_damage_fraction(
        self,
        mon: object,
        mon_types: Sequence[str],
        conditions: Mapping[str, int],
        gen: int,
    ) -> float:
        ability = getattr(mon, "current_ability", None) or getattr(
            mon, "base_ability", None
        )
        grounded = "flying" not in mon_types and ability != "levitate"
        damage = 0.0
        stealth_rock = int(conditions.get("stealthrock", 0) or 0)
        if stealth_rock > 0:
            damage += 0.125 * type_multiplier("rock", mon_types, gen)
        spikes = int(conditions.get("spikes", 0) or 0)
        if spikes > 0 and grounded:
            damage += (0.125, 1.0 / 6.0, 0.25)[min(spikes, 3) - 1]
        return _clamp_float(damage, 0.0, 1.0)

    def _max_incoming_damage_fraction(
        self,
        *,
        attacker: object,
        attacker_types: Sequence[str],
        defender: object,
        defender_types: Sequence[str],
        gen: int,
    ) -> float:
        best = 0.0
        known_moves = getattr(attacker, "move_mechanics", ())
        for knowledge in known_moves[:MOVES_PER_POKEMON]:
            if not getattr(knowledge, "known", False):
                continue
            mechanics = knowledge.value
            if mechanics is None:
                continue
            damage, _ = self._estimate_move_damage(
                attacker=attacker,
                attacker_types=attacker_types,
                defender=defender,
                defender_types=defender_types,
                mechanics=mechanics,
                gen=gen,
            )
            best = max(best, damage)

        if best > 0.0:
            return _clamp_float(best, 0.0, 1.0)

        attack_physical = self._stat_value(
            attacker, "attack", gen
        ) >= self._stat_value(attacker, "special_attack", gen)
        category = "physical" if attack_physical else "special"
        for move_type in attacker_types:
            mechanics = MoveMechanicsFeatures(
                move_type=move_type,
                category=category,
                base_power=80,
                accuracy=None,
                always_hits=True,
                priority=0,
            )
            damage, _ = self._estimate_move_damage(
                attacker=attacker,
                attacker_types=attacker_types,
                defender=defender,
                defender_types=defender_types,
                mechanics=mechanics,
                gen=gen,
            )
            best = max(best, damage)
        return _clamp_float(best, 0.0, 1.0)

    def _estimate_move_damage(
        self,
        *,
        attacker: object,
        attacker_types: Sequence[str],
        defender: object,
        defender_types: Sequence[str],
        mechanics: MoveMechanicsFeatures,
        gen: int,
    ) -> tuple[float, float]:
        power = mechanics.base_power
        category = mechanics.category
        if power is None or power <= 0 or category == "status":
            return 0.0, 0.0

        level = getattr(attacker, "level", None) or 100
        attack_physical = category == "physical"
        attack_stat = self._stat_value(
            attacker,
            "attack" if attack_physical else "special_attack",
            gen,
        )
        defense_stat = self._stat_value(
            defender,
            "defense" if attack_physical else "special_defense",
            gen,
        )

        base_damage = (
            (2.0 * level / 5.0 + 2.0)
            * power
            * attack_stat
            / max(defense_stat, 1.0)
        ) / 50.0 + 2.0
        move_type = mechanics.move_type
        effectiveness = (
            type_multiplier(move_type, defender_types, gen)
            if move_type is not None and defender_types
            else 1.0
        )
        stab = (
            1.5
            if move_type is not None and move_type in attacker_types
            else 1.0
        )
        accuracy = (
            1.0
            if mechanics.always_hits or mechanics.accuracy is None
            else _clamp_float(mechanics.accuracy / 100.0, 0.0, 1.0)
        )
        damage = base_damage * effectiveness * stab * accuracy

        defender_max_hp = max(self._stat_value(defender, "hp", gen), 1.0)
        damage_fraction = damage / defender_max_hp

        hp_ratio = getattr(defender, "hp_ratio", None)
        current_hp = (
            max((hp_ratio if hp_ratio is not None else 1.0), 0.0)
            * defender_max_hp
        )
        if damage <= 0.0:
            ko_probability = 0.0
        elif 0.85 * damage >= current_hp:
            ko_probability = 1.0
        elif damage < current_hp:
            ko_probability = 0.0
        else:
            ko_probability = _clamp_float(
                (1.0 - current_hp / damage) / 0.15, 0.0, 1.0
            )
        return _clamp_float(damage_fraction, 0.0, 1.0), ko_probability

    def _speed_advantage(
        self, own: object, enemy: object, gen: int
    ) -> float:
        own_speed = max(self._stat_value(own, "speed", gen), 1.0)
        enemy_speed = max(self._stat_value(enemy, "speed", gen), 1.0)
        return _clamp_float(
            (own_speed - enemy_speed) / (own_speed + enemy_speed),
            -1.0,
            1.0,
        )

    def _stat_value(self, mon: object, stat: str, gen: int) -> float:
        attr = {
            "hp": "hp",
            "attack": "attack",
            "defense": "defense",
            "special_attack": "special_attack",
            "special_defense": "special_defense",
            "speed": "speed",
        }[stat]

        stats = getattr(mon, "stats", None)
        value = getattr(stats, attr, None) if stats is not None else None
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and value > 0
        ):
            base_value = float(value)
        else:
            mechanics = getattr(mon, "mechanics", None)
            base_stats = mechanics.base_stats if mechanics is not None else None
            base = (
                getattr(base_stats, attr, None)
                if base_stats is not None
                else None
            )
            if not isinstance(base, (int, float)) or isinstance(base, bool):
                species = getattr(mon, "current_species", None) or getattr(
                    mon, "species", None
                )
                base = 80.0
                if species:
                    try:
                        raw = _dex_pokemon(species, gen).get("baseStats", {})
                        key = {
                            "hp": "hp",
                            "attack": "atk",
                            "defense": "def",
                            "special_attack": "spa",
                            "special_defense": "spd",
                            "speed": "spe",
                        }[stat]
                        raw_value = raw.get(key) if isinstance(raw, dict) else None
                        if (
                            isinstance(raw_value, (int, float))
                            and not isinstance(raw_value, bool)
                        ):
                            base = float(raw_value)
                    except (KeyError, TypeError, ValueError):
                        pass
            level = getattr(mon, "level", None) or 100
            if stat == "hp":
                base_value = (
                    ((2.0 * float(base) + 31.0) * level) / 100.0 + level + 10.0
                )
            else:
                base_value = (
                    ((2.0 * float(base) + 31.0) * level) / 100.0 + 5.0
                )

        if stat != "hp":
            status = getattr(mon, "status", None)
            stage_attr = {
                "attack": "attack_stage",
                "defense": "defense_stage",
                "special_attack": "special_attack_stage",
                "special_defense": "special_defense_stage",
                "speed": "speed_stage",
            }.get(stat)
            stage = (
                getattr(status, stage_attr, 0)
                if status is not None and stage_attr
                else 0
            )
            if isinstance(stage, int):
                multiplier = (
                    (2.0 + stage) / 2.0
                    if stage > 1
                    else 2.0 / (2.0 - stage)
                )
                base_value *= multiplier
        return max(base_value, 1.0)

    def _fill_own_move_state(
        self, features: BattleFeatures, move_numeric: Tensor
    ) -> None:
        """Fill PP and disable state exposed by move/action features only.

        With no active move request, disabled=False on an empty/default move
        feature is not enough evidence to call every move enabled. If at least
        one move action is present, however, the active Pokémon's omitted move
        slots are known to be disabled, matching available_actions semantics.
        """

        move_actions = {
            action.move.request_index: action.move
            for action in features.available_actions
            if not features.force_switch
            and action.kind == "move"
            and action.move is not None
        }

        for row, pokemon in enumerate(features.own_team):
            if not pokemon.present:
                continue

            request_observed = pokemon.active and bool(move_actions)

            for move_slot, move in enumerate(pokemon.moves[:MOVES_PER_POKEMON]):
                if not move.present:
                    continue

                state = move_numeric[row, move_slot]
                self._fill_pp_state(
                    state, current_pp=move.current_pp, max_pp=move.max_pp
                )

                if move.disabled:
                    state[MOVE_DISABLED_INDEX] = 1.0
                    state[MOVE_DISABLED_KNOWN_INDEX] = 1.0

                if not request_observed:
                    continue

                action_move = move_actions.get(move_slot)
                state[MOVE_DISABLED_INDEX] = float(
                    action_move is None or action_move.disabled
                )
                state[MOVE_DISABLED_KNOWN_INDEX] = 1.0

                if action_move is not None:
                    self._fill_pp_state(
                        state,
                        current_pp=action_move.current_pp,
                        max_pp=action_move.max_pp,
                    )

    @staticmethod
    def _fill_pp_state(
        row: Tensor, *, current_pp: int | None, max_pp: int | None
    ) -> None:
        if current_pp is not None:
            row[MOVE_CURRENT_PP_INDEX] = _clamp_float(
                current_pp / 64.0, 0.0, 1.0
            )
            row[MOVE_CURRENT_PP_KNOWN_INDEX] = 1.0
        if max_pp is not None:
            row[MOVE_MAX_PP_INDEX] = _clamp_float(max_pp / 64.0, 0.0, 1.0)
            row[MOVE_MAX_PP_KNOWN_INDEX] = 1.0

    def tensorize(
        self, features: BattleFeatures, *, device: DeviceLike | None = None
    ) -> BattleTensors:
        """Tensorize one battle observation."""

        gen = features.format.gen
        if gen is None:
            raise ValueError("BattleFeatures.format.gen must be known")

        if gen > self.vocab_gen:
            raise ValueError(
                f"Battle generation {gen} exceeds vocabulary generation "
                f"{self.vocab_gen}; increase vocab_gen before training on it"
            )

        if len(features.own_team) != TEAM_SIZE:
            raise ValueError(
                f"Expected {TEAM_SIZE} own Pokémon slots, got {len(features.own_team)}"
            )

        if len(features.enemy_team) != TEAM_SIZE:
            raise ValueError(
                f"Expected {TEAM_SIZE} enemy Pokémon slots, "
                f"got {len(features.enemy_team)}"
            )

        categorical = self._tensorize_pokemon_categoricals(features)
        pokemon_numeric, pokemon_mask = self._tensorize_pokemon_numeric(
            features
        )

        field_numeric = self._tensorize_field(features)
        weather_id = torch.tensor(
            self._weather_token(features.field.weather), dtype=torch.long
        )

        history = build_recent_simplified_history(
            features.history, max_entries=self.max_history
        )
        history_tensors = self._tensorize_history(
            history=history, current_turn=features.field.turn
        )

        action_mask = self._tensorize_action_mask(features)
        pokemon_types, pokemon_base_stats = self._tensorize_pokemon_mechanics(
            features
        )
        move_types, move_categories, move_numeric = (
            self._tensorize_move_mechanics(features)
        )

        if self.schema_version >= TENSOR_SCHEMA_VERSION_PROSPECTIVE:
            self._fill_prospective_features(
                features, move_numeric, pokemon_numeric
            )

        output = BattleTensors(
            base_species_ids=categorical["base_species_ids"],
            species_ids=categorical["species_ids"],
            form_ids=categorical["form_ids"],
            pokemon_types=pokemon_types,
            pokemon_base_stats=pokemon_base_stats,
            move_ids=categorical["move_ids"],
            move_types=move_types,
            move_categories=move_categories,
            move_numeric=move_numeric,
            item_ids=categorical["item_ids"],
            ability_ids=categorical["ability_ids"],
            status_ids=categorical["status_ids"],
            pokemon_numeric=pokemon_numeric,
            pokemon_mask=pokemon_mask,
            weather_id=weather_id,
            field_numeric=field_numeric,
            history_kind=history_tensors["history_kind"],
            history_move=history_tensors["history_move"],
            history_species=history_tensors["history_species"],
            history_form=history_tensors["history_form"],
            history_actor=history_tensors["history_actor"],
            history_target=history_tensors["history_target"],
            history_reason=history_tensors["history_reason"],
            history_numeric=history_tensors["history_numeric"],
            history_mask=history_tensors["history_mask"],
            history_length=history_tensors["history_length"],
            action_mask=action_mask,
        )

        self._validate_shapes(output)

        if device is not None:
            return output.to(device)

        return output

    def _tensorize_enemy_categoricals(
        self, features: BattleFeatures
    ) -> dict[str, Tensor]:
        base_species_ids = torch.zeros(TEAM_SIZE, dtype=torch.long)
        species_ids = torch.zeros(TEAM_SIZE, dtype=torch.long)
        form_ids = torch.zeros(TEAM_SIZE, dtype=torch.long)
        move_ids = torch.zeros((TEAM_SIZE, MOVES_PER_POKEMON), dtype=torch.long)
        item_ids = torch.zeros(TEAM_SIZE, dtype=torch.long)
        ability_ids = torch.zeros(TEAM_SIZE, dtype=torch.long)
        status_ids = torch.zeros(TEAM_SIZE, dtype=torch.long)

        for row, pokemon in enumerate(features.enemy_team):
            if not pokemon.revealed:
                base_species_ids[row] = UNKNOWN_ID
                species_ids[row] = UNKNOWN_ID
                form_ids[row] = UNKNOWN_ID
                move_ids[row].fill_(UNKNOWN_ID)

                item_ids[row] = self._enemy_item_token(
                    pokemon.item, gen=features.format.gen
                )
                ability_ids[row] = self._enemy_ability_token(
                    pokemon.current_ability, gen=features.format.gen
                )
                status_ids[row] = NONE_ID
                continue

            base_species, _ = self._species_token(pokemon.species)
            current_species, current_form = self._species_token(
                pokemon.current_species or pokemon.species
            )

            base_species_ids[row] = base_species
            species_ids[row] = current_species
            form_ids[row] = current_form

            for move_slot, move in enumerate(pokemon.moves[:MOVES_PER_POKEMON]):
                move_ids[row, move_slot] = self._knowledge_move_token(move)

            item_ids[row] = self._enemy_item_token(
                pokemon.item, gen=features.format.gen
            )
            ability_ids[row] = self._enemy_ability_token(
                pokemon.current_ability, gen=features.format.gen
            )
            status_ids[row] = self._status_token(pokemon.status.major)

        return {
            "base_species_ids": base_species_ids,
            "species_ids": species_ids,
            "form_ids": form_ids,
            "move_ids": move_ids,
            "item_ids": item_ids,
            "ability_ids": ability_ids,
            "status_ids": status_ids,
        }

    def _tensorize_enemy_numeric(
        self, features: BattleFeatures
    ) -> tuple[Tensor, Tensor]:
        numeric = torch.zeros(
            (TEAM_SIZE, self.pokemon_numeric_dim), dtype=torch.float32
        )
        mask = torch.zeros(TEAM_SIZE, dtype=torch.bool)

        for row, pokemon in enumerate(features.enemy_team):
            if not pokemon.revealed:
                continue

            mask[row] = True

            self._fill_common_pokemon_numeric(
                numeric[row],
                present=True,
                active=pokemon.active,
                fainted=pokemon.fainted,
                hp_ratio=pokemon.hp_ratio,
                level=pokemon.level,
                transformed=pokemon.transformed,
                has_type_override=pokemon.type_override is not None,
                attack_stage=pokemon.status.attack_stage,
                defense_stage=pokemon.status.defense_stage,
                special_attack_stage=pokemon.status.special_attack_stage,
                special_defense_stage=pokemon.status.special_defense_stage,
                speed_stage=pokemon.status.speed_stage,
                accuracy_stage=pokemon.status.accuracy_stage,
                evasion_stage=pokemon.status.evasion_stage,
                perish_count=pokemon.status.perish_count,
                must_recharge=pokemon.status.must_recharge,
                minor_statuses=pokemon.status.minor,
                schema_version=self.schema_version,
            )

            if pokemon.stats is not None:
                stats = pokemon.stats
                numeric[row, 19] = _normalize_stat(stats.attack)
                numeric[row, 20] = _normalize_stat(stats.defense)
                numeric[row, 21] = _normalize_stat(stats.special_attack)
                numeric[row, 22] = _normalize_stat(stats.special_defense)
                numeric[row, 23] = _normalize_stat(stats.speed)
                numeric[row, 24] = 1.0

        return numeric, mask

    def _tensorize_enemy_mechanics(
        self, features: BattleFeatures
    ) -> tuple[Tensor, Tensor]:
        types = torch.zeros((TEAM_SIZE, TYPE_COUNT), dtype=torch.float32)
        base_stats = torch.zeros(
            (TEAM_SIZE, BASE_STATS_DIM), dtype=torch.float32
        )

        for row, pokemon in enumerate(features.enemy_team):
            mechanics = pokemon.mechanics

            if mechanics is None:
                continue

            for type_name in mechanics.types:
                index = TYPE_INDEX.get(type_name)
                if index is not None:
                    types[row, index] = 1.0

            stats = mechanics.base_stats

            if stats is None:
                continue

            base_stats[row, 0] = _normalize_base_stat(stats.hp)
            base_stats[row, 1] = _normalize_base_stat(stats.attack)
            base_stats[row, 2] = _normalize_base_stat(stats.defense)
            base_stats[row, 3] = _normalize_base_stat(stats.special_attack)
            base_stats[row, 4] = _normalize_base_stat(stats.special_defense)
            base_stats[row, 5] = _normalize_base_stat(stats.speed)

        return types, base_stats

    def _tensorize_enemy_move_mechanics(
        self, features: BattleFeatures
    ) -> tuple[Tensor, Tensor, Tensor]:
        move_types = torch.zeros(
            (TEAM_SIZE, MOVES_PER_POKEMON, TYPE_COUNT), dtype=torch.float32
        )
        move_categories = torch.zeros(
            (TEAM_SIZE, MOVES_PER_POKEMON, MOVE_CATEGORY_COUNT),
            dtype=torch.float32,
        )
        move_numeric = torch.zeros(
            (TEAM_SIZE, MOVES_PER_POKEMON, self.move_numeric_dim),
            dtype=torch.float32,
        )

        for row, pokemon in enumerate(features.enemy_team):
            if not pokemon.revealed:
                continue

            for move_slot, mechanics_knowledge in enumerate(
                pokemon.move_mechanics[:MOVES_PER_POKEMON]
            ):
                if not mechanics_knowledge.known:
                    continue

                mechanics = mechanics_knowledge.value

                if mechanics is None:
                    continue

                cached_type, cached_category, cached_numeric = (
                    self._cached_move_mechanics(mechanics)
                )

                move_types[row, move_slot].copy_(cached_type)
                move_categories[row, move_slot].copy_(cached_category)
                move_numeric[row, move_slot].copy_(cached_numeric)

        return move_types, move_categories, move_numeric

    def tensorize_oracle_from_public(
        self, features: BattleFeatures, public: BattleTensors
    ) -> BattleTensors:
        """Tensorize privileged enemy information while reusing public tensors."""

        gen = features.format.gen

        if gen is None:
            raise ValueError("BattleFeatures.format.gen must be known")

        if gen > self.vocab_gen:
            raise ValueError(
                f"Battle generation {gen} exceeds vocabulary generation "
                f"{self.vocab_gen}; increase vocab_gen before training on it"
            )

        if len(features.own_team) != TEAM_SIZE:
            raise ValueError(
                f"Expected {TEAM_SIZE} own Pokémon slots, got "
                f"{len(features.own_team)}"
            )

        if len(features.enemy_team) != TEAM_SIZE:
            raise ValueError(
                f"Expected {TEAM_SIZE} enemy Pokémon slots, got "
                f"{len(features.enemy_team)}"
            )

        categorical = self._tensorize_enemy_categoricals(features)
        enemy_numeric, enemy_mask = self._tensorize_enemy_numeric(features)
        enemy_types, enemy_base_stats = self._tensorize_enemy_mechanics(
            features
        )
        (enemy_move_types, enemy_move_categories, enemy_move_numeric) = (
            self._tensorize_enemy_move_mechanics(features)
        )

        base_species_ids = public.base_species_ids.clone()
        species_ids = public.species_ids.clone()
        form_ids = public.form_ids.clone()
        move_ids = public.move_ids.clone()
        item_ids = public.item_ids.clone()
        ability_ids = public.ability_ids.clone()
        status_ids = public.status_ids.clone()

        pokemon_numeric = public.pokemon_numeric.clone()
        pokemon_mask = public.pokemon_mask.clone()
        pokemon_types = public.pokemon_types.clone()
        pokemon_base_stats = public.pokemon_base_stats.clone()

        move_types = public.move_types.clone()
        move_categories = public.move_categories.clone()
        move_numeric = public.move_numeric.clone()

        def copy_enemy(destination: Tensor, source: Tensor) -> None:
            destination[TEAM_SIZE:] = source.to(
                device=destination.device, dtype=destination.dtype
            )

        copy_enemy(base_species_ids, categorical["base_species_ids"])
        copy_enemy(species_ids, categorical["species_ids"])
        copy_enemy(form_ids, categorical["form_ids"])
        copy_enemy(move_ids, categorical["move_ids"])
        copy_enemy(item_ids, categorical["item_ids"])
        copy_enemy(ability_ids, categorical["ability_ids"])
        copy_enemy(status_ids, categorical["status_ids"])

        copy_enemy(pokemon_numeric, enemy_numeric)
        copy_enemy(pokemon_mask, enemy_mask)
        copy_enemy(pokemon_types, enemy_types)
        copy_enemy(pokemon_base_stats, enemy_base_stats)

        copy_enemy(move_types, enemy_move_types)
        copy_enemy(move_categories, enemy_move_categories)
        copy_enemy(move_numeric, enemy_move_numeric)

        # Oracle enemy_active_slot can differ from public knowledge.
        field_numeric = self._tensorize_field(features, device=public.device)

        output = BattleTensors(
            base_species_ids=base_species_ids,
            species_ids=species_ids,
            form_ids=form_ids,
            pokemon_types=pokemon_types,
            pokemon_base_stats=pokemon_base_stats,
            move_ids=move_ids,
            move_types=move_types,
            move_categories=move_categories,
            move_numeric=move_numeric,
            item_ids=item_ids,
            ability_ids=ability_ids,
            status_ids=status_ids,
            pokemon_numeric=pokemon_numeric,
            pokemon_mask=pokemon_mask,
            weather_id=public.weather_id,
            field_numeric=field_numeric,
            history_kind=public.history_kind,
            history_move=public.history_move,
            history_species=public.history_species,
            history_form=public.history_form,
            history_actor=public.history_actor,
            history_target=public.history_target,
            history_reason=public.history_reason,
            history_numeric=public.history_numeric,
            history_mask=public.history_mask,
            history_length=public.history_length,
            action_mask=public.action_mask,
        )

        self._validate_shapes(output)

        return output

    ## Pokémon

    def _tensorize_pokemon_categoricals(
        self, features: BattleFeatures
    ) -> dict[str, Tensor]:
        base_species_ids = torch.zeros(POKEMON_SLOTS, dtype=torch.long)
        species_ids = torch.zeros(POKEMON_SLOTS, dtype=torch.long)
        form_ids = torch.zeros(POKEMON_SLOTS, dtype=torch.long)
        move_ids = torch.zeros(
            (POKEMON_SLOTS, MOVES_PER_POKEMON), dtype=torch.long
        )
        item_ids = torch.zeros(POKEMON_SLOTS, dtype=torch.long)
        ability_ids = torch.zeros(POKEMON_SLOTS, dtype=torch.long)
        status_ids = torch.zeros(POKEMON_SLOTS, dtype=torch.long)

        for row, pokemon in enumerate(features.own_team):
            if not pokemon.present:
                continue

            base_species, _ = self._species_token(pokemon.species)
            current_species, current_form = self._species_token(
                pokemon.current_species or pokemon.species
            )

            base_species_ids[row] = base_species
            species_ids[row] = current_species
            form_ids[row] = current_form

            for move_slot, move in enumerate(pokemon.moves[:MOVES_PER_POKEMON]):
                if move.present:
                    move_ids[row, move_slot] = self._move_token(move.name)

            item_ids[row] = self._item_token_known(
                pokemon.item, gen=features.format.gen
            )
            ability_ids[row] = self._ability_token_known(
                pokemon.current_ability
                if pokemon.current_ability is not None
                else pokemon.base_ability,
                gen=features.format.gen,
            )
            status_ids[row] = self._status_token(pokemon.status.major)

        for enemy_index, pokemon in enumerate(features.enemy_team):
            row = TEAM_SIZE + enemy_index

            if not pokemon.revealed:
                # The slot itself exists, but all identity information is
                # unrevealed rather than known-absent.
                base_species_ids[row] = UNKNOWN_ID
                species_ids[row] = UNKNOWN_ID
                form_ids[row] = UNKNOWN_ID
                move_ids[row].fill_(UNKNOWN_ID)

                item_ids[row] = self._enemy_item_token(
                    pokemon.item, gen=features.format.gen
                )
                ability_ids[row] = self._enemy_ability_token(
                    pokemon.current_ability, gen=features.format.gen
                )
                status_ids[row] = NONE_ID
                continue

            base_species, _ = self._species_token(pokemon.species)
            current_species, current_form = self._species_token(
                pokemon.current_species or pokemon.species
            )

            base_species_ids[row] = base_species
            species_ids[row] = current_species
            form_ids[row] = current_form

            for move_slot, move in enumerate(pokemon.moves[:MOVES_PER_POKEMON]):
                move_ids[row, move_slot] = self._knowledge_move_token(move)

            item_ids[row] = self._enemy_item_token(
                pokemon.item, gen=features.format.gen
            )
            ability_ids[row] = self._enemy_ability_token(
                pokemon.current_ability, gen=features.format.gen
            )
            status_ids[row] = self._status_token(pokemon.status.major)

        return {
            "base_species_ids": base_species_ids,
            "species_ids": species_ids,
            "form_ids": form_ids,
            "move_ids": move_ids,
            "item_ids": item_ids,
            "ability_ids": ability_ids,
            "status_ids": status_ids,
        }

    def _tensorize_pokemon_numeric(
        self, features: BattleFeatures
    ) -> tuple[Tensor, Tensor]:
        numeric = torch.zeros(
            (POKEMON_SLOTS, self.pokemon_numeric_dim), dtype=torch.float32
        )
        mask = torch.zeros(POKEMON_SLOTS, dtype=torch.bool)

        for row, pokemon in enumerate(features.own_team):
            if not pokemon.present:
                continue

            mask[row] = True
            self._fill_common_pokemon_numeric(
                numeric[row],
                present=True,
                active=pokemon.active,
                fainted=pokemon.fainted,
                hp_ratio=pokemon.hp_ratio,
                level=pokemon.level,
                transformed=pokemon.transformed,
                has_type_override=pokemon.type_override is not None,
                attack_stage=pokemon.status.attack_stage,
                defense_stage=pokemon.status.defense_stage,
                special_attack_stage=pokemon.status.special_attack_stage,
                special_defense_stage=pokemon.status.special_defense_stage,
                speed_stage=pokemon.status.speed_stage,
                accuracy_stage=pokemon.status.accuracy_stage,
                evasion_stage=pokemon.status.evasion_stage,
                perish_count=pokemon.status.perish_count,
                must_recharge=pokemon.status.must_recharge,
                minor_statuses=pokemon.status.minor,
                schema_version=self.schema_version,
            )

            if pokemon.stats is not None:
                stats = pokemon.stats
                numeric[row, 19] = _normalize_stat(stats.attack)
                numeric[row, 20] = _normalize_stat(stats.defense)
                numeric[row, 21] = _normalize_stat(stats.special_attack)
                numeric[row, 22] = _normalize_stat(stats.special_defense)
                numeric[row, 23] = _normalize_stat(stats.speed)
                numeric[row, 24] = 1.0

        for enemy_index, pokemon in enumerate(features.enemy_team):
            row = TEAM_SIZE + enemy_index

            if not pokemon.revealed:
                continue

            mask[row] = True
            self._fill_common_pokemon_numeric(
                numeric[row],
                present=True,
                active=pokemon.active,
                fainted=pokemon.fainted,
                hp_ratio=pokemon.hp_ratio,
                level=pokemon.level,
                transformed=pokemon.transformed,
                has_type_override=pokemon.type_override is not None,
                attack_stage=pokemon.status.attack_stage,
                defense_stage=pokemon.status.defense_stage,
                special_attack_stage=pokemon.status.special_attack_stage,
                special_defense_stage=pokemon.status.special_defense_stage,
                speed_stage=pokemon.status.speed_stage,
                accuracy_stage=pokemon.status.accuracy_stage,
                evasion_stage=pokemon.status.evasion_stage,
                perish_count=pokemon.status.perish_count,
                must_recharge=pokemon.status.must_recharge,
                minor_statuses=pokemon.status.minor,
                schema_version=self.schema_version,
            )

            if pokemon.stats is not None:
                stats = pokemon.stats
                numeric[row, 19] = _normalize_stat(stats.attack)
                numeric[row, 20] = _normalize_stat(stats.defense)
                numeric[row, 21] = _normalize_stat(stats.special_attack)
                numeric[row, 22] = _normalize_stat(stats.special_defense)
                numeric[row, 23] = _normalize_stat(stats.speed)
                numeric[row, 24] = 1.0

        return numeric, mask

    @staticmethod
    def _fill_common_pokemon_numeric(
        row: Tensor,
        *,
        present: bool,
        active: bool,
        fainted: bool,
        hp_ratio: float | None,
        level: int | None,
        transformed: bool,
        has_type_override: bool,
        attack_stage: int,
        defense_stage: int,
        special_attack_stage: int,
        special_defense_stage: int,
        speed_stage: int,
        accuracy_stage: int,
        evasion_stage: int,
        perish_count: int | None,
        must_recharge: bool,
        minor_statuses: tuple[str, ...] = (),
        schema_version: int = DEFAULT_TENSOR_SCHEMA_VERSION,
    ) -> None:
        row[0] = float(present)
        row[1] = float(active)
        row[2] = float(fainted)

        if hp_ratio is not None:
            row[3] = _clamp_float(hp_ratio, 0.0, 1.0)
            row[4] = 1.0

        if level is not None:
            row[5] = _clamp_float(level / 100.0, 0.0, 1.0)
            row[6] = 1.0

        row[7] = float(transformed)
        row[8] = float(has_type_override)

        row[9] = _normalize_stage(attack_stage)
        row[10] = _normalize_stage(defense_stage)
        row[11] = _normalize_stage(special_attack_stage)
        row[12] = _normalize_stage(special_defense_stage)
        row[13] = _normalize_stage(speed_stage)
        row[14] = _normalize_stage(accuracy_stage)
        row[15] = _normalize_stage(evasion_stage)

        if perish_count is not None:
            row[16] = _clamp_float(perish_count / 4.0, 0.0, 1.0)
            row[17] = 1.0

        row[18] = float(must_recharge)

        if schema_version >= TENSOR_SCHEMA_VERSION:
            minor = set(minor_statuses)
            volatile_offset = LEGACY_POKEMON_NUMERIC_DIM
            for index, name in enumerate(VOLATILE_NAMES, start=volatile_offset):
                row[index] = float(name in minor)
        # StatusFeatures exposes minor-status names, perish count, and recharge,
        # but no minor/field-condition durations. Encoding invented turn counts
        # would make identical observations depend on guessed SDK internals.

    ## Field

    def _tensorize_field(
        self, features: BattleFeatures, *, device: DeviceLike | None = None
    ) -> Tensor:
        field = torch.zeros(
            self.field_numeric_dim, dtype=torch.float32, device=device
        )

        gen = features.format.gen
        assert gen is not None

        field[0] = gen / float(self.vocab_gen)
        field[1] = min(features.field.turn, 100) / 100.0
        field[2] = float(features.field.gen_1_desync)
        field[3] = float(features.force_switch)

        if features.own_active_slot is not None:
            field[4] = features.own_active_slot / 5.0
            field[5] = 1.0

        if features.enemy_active_slot is not None:
            field[6] = features.enemy_active_slot / 5.0
            field[7] = 1.0

        own = self._side_condition_vector(
            features.field.own_side_conditions, device=field.device
        )
        enemy = self._side_condition_vector(
            features.field.enemy_side_conditions, device=field.device
        )
        global_conditions = self._side_condition_vector(
            features.field.field_conditions, device=field.device
        )

        offset = 8
        width = len(SIDE_CONDITION_NAMES)

        field[offset : offset + width] = own
        offset += width
        field[offset : offset + width] = enemy
        offset += width
        field[offset : offset + width] = global_conditions

        if self.schema_version >= TENSOR_SCHEMA_VERSION:
            field[LEGACY_FIELD_NUMERIC_DIM] = float(
                any(
                    condition.name == "trickroom" and condition.value > 0
                    for condition in features.field.field_conditions
                )
            )

        return field

    @staticmethod
    def _side_condition_vector(
        conditions: tuple[SideConditionFeatures, ...],
        *,
        device: DeviceLike | None = None,
    ) -> Tensor:
        vector = torch.zeros(
            len(SIDE_CONDITION_NAMES), dtype=torch.float32, device=device
        )

        for condition in conditions:
            index = SIDE_CONDITION_INDEX.get(condition.name)
            if index is None:
                continue

            # Layered hazards need counts; binary conditions are naturally 1.
            vector[index] = _clamp_float(condition.value / 3.0, 0.0, 1.0)

        return vector

    ## Simplified history

    def _tensorize_history(
        self, *, history: tuple[SimplifiedHistoryEntry, ...], current_turn: int
    ) -> dict[str, Tensor]:
        h = self.max_history

        history_kind = torch.zeros(h, dtype=torch.long)
        history_move = torch.zeros(h, dtype=torch.long)
        history_species = torch.zeros(h, dtype=torch.long)
        history_form = torch.zeros(h, dtype=torch.long)
        history_actor = torch.zeros(h, dtype=torch.long)
        history_target = torch.zeros(h, dtype=torch.long)
        history_reason = torch.zeros(h, dtype=torch.long)
        history_numeric = torch.zeros(
            (h, HISTORY_NUMERIC_DIM), dtype=torch.float32
        )
        history_mask = torch.zeros(h, dtype=torch.bool)

        if len(history) > h:
            raise ValueError(
                f"Received {len(history)} tactical entries for max_history={h}"
            )

        for index, entry in enumerate(history):
            history_mask[index] = True

            turn = entry.turn
            if turn is not None:
                age = max(current_turn - turn, 0)
                history_numeric[index, 0] = min(age, h) / float(h)

            if isinstance(entry, MoveTacticalEntry):
                history_kind[index] = HISTORY_KIND_MOVE
                history_move[index] = self._move_token(entry.move)
                history_actor[index] = self._ref_token(entry.actor)
                history_target[index] = self._ref_token(entry.target)
                if self.schema_version >= TENSOR_SCHEMA_VERSION:
                    history_reason[index] = self._move_failure_reason_token(
                        entry.failure_reason
                    )

                if entry.success is not None:
                    history_numeric[index, 1] = float(entry.success)
                    history_numeric[index, 2] = 1.0

                if entry.does_hit is not None:
                    history_numeric[index, 3] = float(entry.does_hit)
                    history_numeric[index, 4] = 1.0

                if entry.hit_count is not None:
                    history_numeric[index, 5] = min(entry.hit_count, 5) / 5.0
                    history_numeric[index, 6] = 1.0

                self._fill_move_hp_summary(
                    row=history_numeric[index], entry=entry
                )

            elif isinstance(entry, SwitchTacticalEntry):
                history_kind[index] = HISTORY_KIND_SWITCH
                history_actor[index] = self._ref_token(entry.pokemon)

                species, form = self._species_token(entry.species)
                history_species[index] = species
                history_form[index] = form

                if entry.hp_ratio is not None:
                    history_numeric[index, 15] = _clamp_float(
                        entry.hp_ratio, 0.0, 1.0
                    )
                    history_numeric[index, 16] = 1.0

                history_numeric[index, 17] = float(entry.baton_pass)

            elif isinstance(entry, CantTacticalEntry):
                history_kind[index] = HISTORY_KIND_CANT
                history_actor[index] = self._ref_token(entry.pokemon)
                history_move[index] = self._move_token(entry.move)
                history_reason[index] = self._cant_reason_token(entry.reason)

            else:
                raise TypeError(
                    f"Unsupported tactical history entry: {type(entry).__name__}"
                )

        return {
            "history_kind": history_kind,
            "history_move": history_move,
            "history_species": history_species,
            "history_form": history_form,
            "history_actor": history_actor,
            "history_target": history_target,
            "history_reason": history_reason,
            "history_numeric": history_numeric,
            "history_mask": history_mask,
            "history_length": torch.tensor(len(history), dtype=torch.long),
        }

    def _fill_move_hp_summary(
        self, *, row: Tensor, entry: MoveTacticalEntry
    ) -> None:
        target_delta = 0.0
        target_delta_known = False

        actor_delta = 0.0
        actor_delta_known = False

        crit: bool | None = None
        effectiveness: float | None = None

        for hp_change in entry.hp_changes:
            if hp_change.hp_delta is not None and _same_ref(
                hp_change.target, entry.target
            ):
                target_delta += hp_change.hp_delta
                target_delta_known = True

                if crit is None and hp_change.crit is not None:
                    crit = hp_change.crit

                if (
                    effectiveness is None
                    and hp_change.effectiveness is not None
                ):
                    effectiveness = hp_change.effectiveness

            if hp_change.hp_delta is not None and _same_ref(
                hp_change.target, entry.actor
            ):
                actor_delta += hp_change.hp_delta
                actor_delta_known = True

        if target_delta_known:
            row[7] = _clamp_float(target_delta, -1.0, 1.0)
            row[8] = 1.0

        if actor_delta_known:
            row[9] = _clamp_float(actor_delta, -1.0, 1.0)
            row[10] = 1.0

        if crit is not None:
            row[11] = float(crit)
            row[12] = 1.0

        if effectiveness is not None:
            row[13] = _clamp_float(effectiveness / 4.0, 0.0, 1.0)
            row[14] = 1.0

    ## Actions

    @staticmethod
    def _tensorize_action_mask(features: BattleFeatures) -> Tensor:
        mask = torch.zeros(ACTION_COUNT, dtype=torch.bool)

        for action in features.available_actions:
            if action.kind == "move":
                move = action.move
                if move is None:
                    raise ValueError(
                        "ActionFeatures(kind='move') has no move payload"
                    )

                index = move.request_index
                if not 0 <= index < 4:
                    raise ValueError(
                        f"Move request_index must be in [0, 3], got {index}"
                    )

                mask[index] = True
                continue

            if action.kind == "switch":
                switch = action.switch
                if switch is None:
                    raise ValueError(
                        "ActionFeatures(kind='switch') has no switch payload"
                    )

                slot = switch.team_slot
                if not 0 <= slot < TEAM_SIZE:
                    raise ValueError(
                        f"Switch team_slot must be in [0, 5], got {slot}"
                    )

                mask[4 + slot] = True
                continue

            raise ValueError(f"Unknown action kind: {action.kind!r}")

        return mask

    ## Vocabulary helpers

    def _species_token(self, name: str | None) -> tuple[int, int]:
        if name is None or name == "":
            return NONE_ID, NONE_ID

        # DexDataError/VectorizationError are deliberately not converted to
        # UNKNOWN: unknown observability and a broken vocabulary are different.
        species, form = pokemon_id(name, self.vocab_gen)
        form_offset = (
            REAL_ID_OFFSET
            if self.schema_version == LEGACY_TENSOR_SCHEMA_VERSION
            else FORM_ID_OFFSET
        )
        return species + REAL_ID_OFFSET, form + form_offset

    def _move_token(self, name: str | None) -> int:
        if name is None or name == "":
            return NONE_ID
        return move_id(name, self.vocab_gen) + REAL_ID_OFFSET

    def _item_token_known(self, name: str | None, *, gen: int | None) -> int:
        # Held items do not exist in Gen 1 battles.
        if gen == 1:
            return NONE_ID

        if name is None or name == "":
            return NONE_ID

        return item_id(name, self.vocab_gen) + REAL_ID_OFFSET

    def _ability_token_known(self, name: str | None, *, gen: int | None) -> int:
        # Abilities do not exist before Gen 3.
        if gen is not None and gen <= 2:
            return NONE_ID

        if name is None or name == "":
            return NONE_ID

        return ability_id(name, self.vocab_gen) + REAL_ID_OFFSET

    def _knowledge_move_token(self, value: Knowledge[str]) -> int:
        if not value.known:
            return UNKNOWN_ID
        return self._move_token(value.value)

    def _enemy_item_token(
        self, value: Knowledge[str], *, gen: int | None
    ) -> int:
        if gen == 1:
            return NONE_ID

        if not value.known:
            return UNKNOWN_ID

        return self._item_token_known(value.value, gen=gen)

    def _enemy_ability_token(
        self, value: Knowledge[str], *, gen: int | None
    ) -> int:
        if gen is not None and gen <= 2:
            return NONE_ID

        if not value.known:
            return UNKNOWN_ID

        return self._ability_token_known(value.value, gen=gen)

    @staticmethod
    def _status_token(name: str | None) -> int:
        if name is None or name == "":
            return NONE_ID
        return STATUS_IDS.get(name, UNKNOWN_ID)

    @staticmethod
    def _weather_token(name: str | None) -> int:
        if name is None or name == "":
            return NONE_ID
        return WEATHER_IDS.get(name, UNKNOWN_ID)

    @staticmethod
    def _cant_reason_token(reason: str | None) -> int:
        if reason is None or reason == "":
            return NONE_ID
        return CANT_REASON_IDS.get(reason, UNKNOWN_ID)

    @staticmethod
    def _move_failure_reason_token(reason: str | None) -> int:
        if reason is None:
            return NONE_ID
        return MOVE_FAILURE_REASON_IDS.get(reason, MOVE_FAILURE_REASON_OTHER)

    @staticmethod
    def _ref_token(ref: PokemonRefFeatures | None) -> int:
        if ref is None:
            return HISTORY_REF_NONE

        if ref.side == "self":
            if ref.slot is None:
                return HISTORY_REF_SELF_UNKNOWN
            if not 0 <= ref.slot < TEAM_SIZE:
                return HISTORY_REF_SELF_UNKNOWN
            return 1 + ref.slot

        if ref.side == "opponent":
            if ref.slot is None:
                return HISTORY_REF_OPPONENT_UNKNOWN
            if not 0 <= ref.slot < TEAM_SIZE:
                return HISTORY_REF_OPPONENT_UNKNOWN
            return 7 + ref.slot

        return HISTORY_REF_NONE

    ## Validation

    def _validate_shapes(self, tensors: BattleTensors) -> None:
        expected = {
            "base_species_ids": (POKEMON_SLOTS,),
            "species_ids": (POKEMON_SLOTS,),
            "form_ids": (POKEMON_SLOTS,),
            "move_ids": (POKEMON_SLOTS, MOVES_PER_POKEMON),
            "pokemon_types": (POKEMON_SLOTS, TYPE_COUNT),
            "pokemon_base_stats": (POKEMON_SLOTS, BASE_STATS_DIM),
            "move_types": (POKEMON_SLOTS, MOVES_PER_POKEMON, TYPE_COUNT),
            "move_categories": (
                POKEMON_SLOTS,
                MOVES_PER_POKEMON,
                MOVE_CATEGORY_COUNT,
            ),
            "move_numeric": (
                POKEMON_SLOTS,
                MOVES_PER_POKEMON,
                self.move_numeric_dim,
            ),
            "item_ids": (POKEMON_SLOTS,),
            "ability_ids": (POKEMON_SLOTS,),
            "status_ids": (POKEMON_SLOTS,),
            "pokemon_numeric": (POKEMON_SLOTS, self.pokemon_numeric_dim),
            "pokemon_mask": (POKEMON_SLOTS,),
            "weather_id": (),
            "field_numeric": (self.field_numeric_dim,),
            "history_kind": (self.max_history,),
            "history_move": (self.max_history,),
            "history_species": (self.max_history,),
            "history_form": (self.max_history,),
            "history_actor": (self.max_history,),
            "history_target": (self.max_history,),
            "history_reason": (self.max_history,),
            "history_numeric": (self.max_history, HISTORY_NUMERIC_DIM),
            "history_mask": (self.max_history,),
            "history_length": (),
            "action_mask": (ACTION_COUNT,),
        }

        actual = {
            "base_species_ids": tuple(tensors.base_species_ids.shape),
            "species_ids": tuple(tensors.species_ids.shape),
            "form_ids": tuple(tensors.form_ids.shape),
            "pokemon_types": tuple(tensors.pokemon_types.shape),
            "pokemon_base_stats": tuple(tensors.pokemon_base_stats.shape),
            "move_ids": tuple(tensors.move_ids.shape),
            "move_types": tuple(tensors.move_types.shape),
            "move_categories": tuple(tensors.move_categories.shape),
            "move_numeric": tuple(tensors.move_numeric.shape),
            "item_ids": tuple(tensors.item_ids.shape),
            "ability_ids": tuple(tensors.ability_ids.shape),
            "status_ids": tuple(tensors.status_ids.shape),
            "pokemon_numeric": tuple(tensors.pokemon_numeric.shape),
            "pokemon_mask": tuple(tensors.pokemon_mask.shape),
            "weather_id": tuple(tensors.weather_id.shape),
            "field_numeric": tuple(tensors.field_numeric.shape),
            "history_kind": tuple(tensors.history_kind.shape),
            "history_move": tuple(tensors.history_move.shape),
            "history_species": tuple(tensors.history_species.shape),
            "history_form": tuple(tensors.history_form.shape),
            "history_actor": tuple(tensors.history_actor.shape),
            "history_target": tuple(tensors.history_target.shape),
            "history_reason": tuple(tensors.history_reason.shape),
            "history_numeric": tuple(tensors.history_numeric.shape),
            "history_mask": tuple(tensors.history_mask.shape),
            "history_length": tuple(tensors.history_length.shape),
            "action_mask": tuple(tensors.action_mask.shape),
        }

        for name, expected_shape in expected.items():
            if actual[name] != expected_shape:
                raise RuntimeError(
                    f"{name} has shape {actual[name]}, expected {expected_shape}"
                )


def _dex_pokemon(species: str, gen: int) -> dict[str, object]:
    raw = dex.gen(gen).pokemon(species)
    if not isinstance(raw, dict):
        raise TypeError(f"Invalid dex species data for {species!r}: {raw!r}")
    return raw


## Helpers

def _normalize_base_stat(value: int | None) -> float:
    if value is None:
        return 0.0

    return _clamp_float(value / 255.0, 0.0, 1.0)


## Batching


def collate_battles(examples: list[BattleTensors]) -> BattleBatch:
    """Stack equally configured BattleTensors into a training batch."""

    if not examples:
        raise ValueError("Cannot collate an empty batch")

    history_size = examples[0].history_kind.shape[0]

    for example in examples[1:]:
        if example.history_kind.shape[0] != history_size:
            raise ValueError(
                "All examples in a batch must use the same max_history"
            )

    return BattleBatch(
        base_species_ids=torch.stack([x.base_species_ids for x in examples]),
        species_ids=torch.stack([x.species_ids for x in examples]),
        form_ids=torch.stack([x.form_ids for x in examples]),
        pokemon_types=torch.stack([x.pokemon_types for x in examples]),
        pokemon_base_stats=torch.stack(
            [x.pokemon_base_stats for x in examples]
        ),
        move_ids=torch.stack([x.move_ids for x in examples]),
        move_types=torch.stack([x.move_types for x in examples]),
        move_categories=torch.stack([x.move_categories for x in examples]),
        move_numeric=torch.stack([x.move_numeric for x in examples]),
        item_ids=torch.stack([x.item_ids for x in examples]),
        ability_ids=torch.stack([x.ability_ids for x in examples]),
        status_ids=torch.stack([x.status_ids for x in examples]),
        pokemon_numeric=torch.stack([x.pokemon_numeric for x in examples]),
        pokemon_mask=torch.stack([x.pokemon_mask for x in examples]),
        weather_id=torch.stack([x.weather_id for x in examples]),
        field_numeric=torch.stack([x.field_numeric for x in examples]),
        history_kind=torch.stack([x.history_kind for x in examples]),
        history_move=torch.stack([x.history_move for x in examples]),
        history_species=torch.stack([x.history_species for x in examples]),
        history_form=torch.stack([x.history_form for x in examples]),
        history_actor=torch.stack([x.history_actor for x in examples]),
        history_target=torch.stack([x.history_target for x in examples]),
        history_reason=torch.stack([x.history_reason for x in examples]),
        history_numeric=torch.stack([x.history_numeric for x in examples]),
        history_mask=torch.stack([x.history_mask for x in examples]),
        history_length=torch.stack([x.history_length for x in examples]),
        action_mask=torch.stack([x.action_mask for x in examples]),
    )


## Helpers


def _same_ref(
    left: PokemonRefFeatures | None, right: PokemonRefFeatures | None
) -> bool:
    if left is None or right is None:
        return False

    if left.side != right.side:
        return False

    if left.slot is not None and right.slot is not None:
        return left.slot == right.slot

    if left.pokemon_id is not None and right.pokemon_id is not None:
        return left.pokemon_id == right.pokemon_id

    if left.species is not None and right.species is not None:
        return left.species == right.species

    return False


def _normalize_stage(value: int) -> float:
    return _clamp_float(value / 6.0, -1.0, 1.0)


def _normalize_stat(value: int | None) -> float:
    if value is None:
        return 0.0
    return _clamp_float(value / 500.0, 0.0, 2.0)


def _clamp_float(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, float(value)))


__all__ = [
    "ACTION_COUNT",
    "CANT_REASON_VOCAB_SIZE",
    "DEFAULT_MAX_HISTORY",
    "DEFAULT_VOCAB_GEN",
    "FIELD_NUMERIC_DIM",
    "HISTORY_KIND_VOCAB_SIZE",
    "HISTORY_NUMERIC_DIM",
    "HISTORY_REF_VOCAB_SIZE",
    "MOVES_PER_POKEMON",
    "NONE_ID",
    "POKEMON_NUMERIC_DIM",
    "POKEMON_SLOTS",
    "STATUS_VOCAB_SIZE",
    "TEAM_SIZE",
    "UNKNOWN_ID",
    "WEATHER_VOCAB_SIZE",
    "BattleBatch",
    "BattleTensorizer",
    "BattleTensors",
    "collate_battles",
]
