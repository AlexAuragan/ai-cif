import numpy as np
import torch
import torch.nn.functional as F

from ai_cif.vectorization.tensorizer import (
    DEFAULT_TENSOR_SCHEMA_VERSION,
    HISTORY_KIND_VOCAB_SIZE,
    HISTORY_REF_VOCAB_SIZE,
    MOVE_CATEGORY_COUNT,
    MOVES_PER_POKEMON,
    POKEMON_SLOTS,
    STATUS_VOCAB_SIZE,
    SUPPORTED_TENSOR_SCHEMA_VERSIONS,
    TYPE_COUNT,
    WEATHER_VOCAB_SIZE,
    BattleBatch,
    BattleTensors,
    history_reason_vocab_size,
    tensor_numeric_dims,
)

BASE_STATS_DIM = 6
ACTION_COUNT = 10


def tree_feature_dim(
    max_history: int, *, schema_version: int = DEFAULT_TENSOR_SCHEMA_VERSION
) -> int:
    (
        pokemon_numeric_dim,
        move_numeric_dim,
        field_numeric_dim,
        history_numeric_dim,
    ) = tensor_numeric_dims(schema_version)

    pokemon_features = (
        POKEMON_SLOTS * pokemon_numeric_dim
        + POKEMON_SLOTS * TYPE_COUNT
        + POKEMON_SLOTS * BASE_STATS_DIM
        + POKEMON_SLOTS * MOVES_PER_POKEMON * TYPE_COUNT
        + POKEMON_SLOTS * MOVES_PER_POKEMON * MOVE_CATEGORY_COUNT
        + POKEMON_SLOTS * MOVES_PER_POKEMON * move_numeric_dim
        + POKEMON_SLOTS
        + POKEMON_SLOTS * STATUS_VOCAB_SIZE
    )

    field_features = WEATHER_VOCAB_SIZE + field_numeric_dim

    history_features = (
        max_history * history_numeric_dim
        + max_history * HISTORY_KIND_VOCAB_SIZE
        + max_history * HISTORY_REF_VOCAB_SIZE * 2
        + max_history * history_reason_vocab_size(schema_version)
        + max_history
        + 1
    )

    return pokemon_features + field_features + history_features + ACTION_COUNT


def _one_hot(values: torch.Tensor, classes: int) -> torch.Tensor:
    return F.one_hot(values.long(), num_classes=classes).float()


def tree_features_batch(observations: BattleBatch) -> np.ndarray:
    batch_size = observations.batch_size
    max_history = observations.history_kind.shape[-1]
    pokemon_dim = observations.pokemon_numeric.shape[-1]
    matching_schemas = [
        version
        for version in SUPPORTED_TENSOR_SCHEMA_VERSIONS
        if tensor_numeric_dims(version)[0] == pokemon_dim
    ]
    if len(matching_schemas) != 1:
        raise ValueError(
            f"Cannot infer tensor schema from Pokémon width {pokemon_dim}"
        )
    schema_version = matching_schemas[0]
    history_reason_size = history_reason_vocab_size(schema_version)

    pieces = [
        observations.pokemon_numeric.float().reshape(batch_size, -1),
        observations.pokemon_types.float().reshape(batch_size, -1),
        observations.pokemon_base_stats.float().reshape(batch_size, -1),
        observations.move_types.float().reshape(batch_size, -1),
        observations.move_categories.float().reshape(batch_size, -1),
        observations.move_numeric.float().reshape(batch_size, -1),
        observations.pokemon_mask.float().reshape(batch_size, -1),
        _one_hot(observations.status_ids, STATUS_VOCAB_SIZE).reshape(
            batch_size, -1
        ),
        _one_hot(observations.weather_id, WEATHER_VOCAB_SIZE).reshape(
            batch_size, -1
        ),
        observations.field_numeric.float().reshape(batch_size, -1),
        observations.history_numeric.float().reshape(batch_size, -1),
        _one_hot(observations.history_kind, HISTORY_KIND_VOCAB_SIZE).reshape(
            batch_size, -1
        ),
        _one_hot(observations.history_actor, HISTORY_REF_VOCAB_SIZE).reshape(
            batch_size, -1
        ),
        _one_hot(observations.history_target, HISTORY_REF_VOCAB_SIZE).reshape(
            batch_size, -1
        ),
        _one_hot(observations.history_reason, history_reason_size).reshape(
            batch_size, -1
        ),
        observations.history_mask.float().reshape(batch_size, -1),
        observations.history_length.float().reshape(batch_size, 1),
        observations.action_mask.float().reshape(batch_size, -1),
    ]

    features = torch.cat(pieces, dim=1)
    expected_dim = tree_feature_dim(max_history, schema_version=schema_version)
    if features.shape[1] != expected_dim:
        raise RuntimeError(
            f"Tree features have width {features.shape[1]}, "
            f"expected {expected_dim} for schema {schema_version}"
        )

    return features.detach().cpu().numpy().astype(np.float32, copy=False)


def tree_features(observation: BattleTensors) -> np.ndarray:
    return tree_features_batch(observation.batched())[0]
