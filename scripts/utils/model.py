import hashlib
import inspect
import re
from collections.abc import Mapping
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Literal

import torch

# The SDK's feature package imports Client indirectly. Initialize its public
# entry point first so importing this helper cannot trigger that SDK cycle.
from showdown_sdk.classes.client import Client as _SdkClient  # noqa: F401

from ai_cif.model.config import ModelConfig
from ai_cif.model.model import BattleModel, TransformerBattleModel
from ai_cif.rl.storage import atomic_save
from ai_cif.vectorization.tensorizer import (
    BASE_STATS_DIM,
    MOVE_CATEGORY_COUNT,
    MOVES_PER_POKEMON,
    TYPE_COUNT,
    BattleTensorizer,
    history_reason_vocab_size,
    tensor_numeric_dims,
)

type AnyBattleModel = BattleModel | TransformerBattleModel
type Architecture = Literal[
    "mlp", "transformer_v1", "transformer_v2", "transformer_v3"
]

CHECKPOINT_FORMAT_VERSION = 2


def create_model(
    device: torch.device,
    model_config: ModelConfig,
    model_type: Literal["mlp", "transfomer"],
    starting_weights: Path | None = None,
    *,
    tensorizer: BattleTensorizer | None = None,
) -> AnyBattleModel:
    """Create a training model; ``transfomer`` is the historic public alias."""
    if tensorizer is None:
        (
            pokemon_numeric_dim,
            move_numeric_dim,
            field_numeric_dim,
            history_numeric_dim,
        ) = tensor_numeric_dims(3)
    else:
        pokemon_numeric_dim = tensorizer.pokemon_numeric_dim
        move_numeric_dim = tensorizer.move_numeric_dim
        field_numeric_dim = tensorizer.field_numeric_dim
        history_numeric_dim = tensorizer.history_numeric_dim

    torch.manual_seed(model_config.seed)
    if model_type == "mlp":
        model = BattleModel(
            config=model_config,
            pokemon_numeric_feature_count=pokemon_numeric_dim,
            field_numeric_feature_count=field_numeric_dim,
            tactical_numeric_feature_count=history_numeric_dim,
            move_numeric_feature_count=move_numeric_dim,
        )
    elif model_type == "transfomer":
        model = TransformerBattleModel(
            config=model_config,
            pokemon_numeric_feature_count=pokemon_numeric_dim,
            field_numeric_feature_count=field_numeric_dim,
            tactical_numeric_feature_count=history_numeric_dim,
            move_numeric_feature_count=move_numeric_dim,
        )
    else:
        raise ValueError(f"Unknown model type: {model_type!r}")

    if starting_weights is not None:
        checkpoint = _read_checkpoint(starting_weights)
        model_state = _model_state(checkpoint, starting_weights)
        validate_resume_identity(
            model, model_state, checkpoint, starting_weights
        )

        legacy_checkpoint = _load_model_state(model, model_state)

        if legacy_checkpoint:
            print(
                "Loaded legacy actor weights and initialized "
                "privileged critic from public critic"
            )

        print(f"Loaded starting weights from {starting_weights}")

    model.to(device)
    return model


def tensorizer_metadata(tensorizer: BattleTensorizer) -> dict[str, int]:
    """Return the complete, loadable tensorizer identity for a checkpoint."""
    # Tensorizers predating explicit schemas are the original schema 2.
    schema_version = getattr(tensorizer, "schema_version", 2)
    return {
        "schema_version": int(schema_version),
        "max_history": int(tensorizer.max_history),
        "vocab_gen": int(tensorizer.vocab_gen),
    }


def tensorizer_from_metadata(metadata: object | None) -> BattleTensorizer:
    """Construct a tensorizer, treating absent metadata as legacy schema 2."""
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, Mapping):
        raise TypeError("Checkpoint tensorizer metadata must be a mapping")

    def integer(name: str, default: int) -> int:
        value = metadata.get(name, default)
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"Tensorizer metadata {name!r} must be an integer")
        return value

    schema_version = integer("schema_version", 2)
    if schema_version not in (2, 3, 4):
        raise ValueError(
            f"Unsupported tensorizer schema version: {schema_version!r}"
        )

    kwargs: dict[str, int] = {
        "max_history": integer("max_history", 32),
        "vocab_gen": integer("vocab_gen", 4),
    }
    # The feature-detecting fallback also lets old source trees load their own
    # schema-2 checkpoints while rolling out the schema-aware vectorizer.
    if "schema_version" in inspect.signature(BattleTensorizer).parameters:
        kwargs["schema_version"] = schema_version
    elif schema_version != 2:
        raise RuntimeError("This BattleTensorizer does not support schema 3")

    tensorizer = BattleTensorizer(**kwargs)
    actual = tensorizer_metadata(tensorizer)
    if actual != kwargs | {"schema_version": schema_version}:
        raise RuntimeError(
            "BattleTensorizer did not honor checkpoint metadata: "
            f"requested={kwargs | {'schema_version': schema_version}}, "
            f"actual={actual}"
        )
    return tensorizer


def _validate_tensorizer(
    expected_metadata: object | None, actual: BattleTensorizer, path: Path
) -> None:
    expected = tensorizer_metadata(tensorizer_from_metadata(expected_metadata))
    observed = tensorizer_metadata(actual)
    if observed != expected:
        raise ValueError(
            f"Tensorizer is incompatible with checkpoint {path}: "
            f"checkpoint={expected}, supplied={observed}"
        )


def checkpoint_file_fingerprint(path: str | Path) -> str:
    """SHA-256 checkpoint bytes, a conservative identity for result caching.

    A metadata-only edit may invalidate results too, but changed weights can
    never reuse an earlier result with a different byte-level fingerprint.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprinted_checkpoint_label(
    path: str | Path,
    *,
    root: str | Path | None = None,
    fingerprint: str | None = None,
) -> str:
    """Create a path-qualified and weight-sensitive, filesystem-safe label."""
    checkpoint = Path(path).resolve()
    if root is None:
        display_path = checkpoint
    else:
        try:
            display_path = checkpoint.relative_to(Path(root).resolve())
        except ValueError:
            display_path = checkpoint

    display = display_path.as_posix()
    if display_path.suffix == ".pt":
        display = display[: -len(".pt")]
    if fingerprint is None:
        fingerprint = checkpoint_file_fingerprint(checkpoint)
    return f"{display}@{fingerprint[:16]}"


def _read_checkpoint(path: str | Path) -> dict[str, Any]:
    # CPU mapping avoids briefly duplicating optimizer and rollout state on GPU.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Checkpoint {path} must contain a dict")
    return checkpoint


def _model_state(
    checkpoint: dict[str, Any], path: str | Path
) -> dict[str, Any]:
    model_state = checkpoint.get("model", checkpoint)
    if not isinstance(model_state, dict):
        raise TypeError(f"Checkpoint {path} has invalid model state")
    if not model_state or not all(isinstance(key, str) for key in model_state):
        raise TypeError(f"Checkpoint {path} has invalid model state keys")
    return model_state


def _checkpoint_format_version(
    checkpoint: Mapping[str, Any], path: str | Path
) -> int:
    version = checkpoint.get("checkpoint_version", 1)
    if type(version) is not int or version not in (
        1,
        CHECKPOINT_FORMAT_VERSION,
    ):
        raise ValueError(
            f"Checkpoint {path} has unsupported checkpoint_version={version!r}; "
            f"supported versions are 1 and {CHECKPOINT_FORMAT_VERSION}"
        )
    return version


def _legacy_architecture(
    model_state: Mapping[str, Any], path: Path
) -> Architecture:
    keys = model_state.keys()
    if any(
        key == "state_token"
        or key.startswith(("transformer.", "pokemon_projection."))
        for key in keys
    ):
        return "transformer_v1"
    if any(key.startswith("trunk.") for key in keys):
        return "mlp"
    raise ValueError(
        f"Cannot safely infer the architecture of legacy checkpoint {path}; "
        "re-save it with architecture/model_config/tensorizer metadata"
    )


def _validate_architecture_state(
    architecture: Architecture,
    model_state: Mapping[str, Any],
    path: Path,
    *,
    legacy: bool,
) -> None:
    """Reject known cross-version layouts before strict state loading."""
    has_v2_heads = any(
        key.startswith(("move_policy_head.", "switch_policy_head."))
        for key in model_state
    )
    has_v1_policy = "policy_head.weight" in model_state
    has_v3_head = any(
        key.startswith("move_scoring_head.") for key in model_state
    )
    if architecture == "mlp":
        return
    if architecture == "transformer_v2" and has_v1_policy:
        raise ValueError(
            f"Checkpoint {path} declares transformer_v2 but contains V1 "
            "policy_head weights; convert explicitly instead of loading by shape"
        )
    if architecture == "transformer_v3" and (
        has_v1_policy or not has_v3_head or "move_policy_head.weight" in model_state
    ):
        raise ValueError(
            f"Checkpoint {path} declares transformer_v3 but does not have "
            "the expected shared move_scoring_head weights"
        )
    if architecture == "transformer_v1" and (has_v2_heads or has_v3_head):
        detail = "metadata-less V2 weights" if legacy else "V2 policy heads"
        raise ValueError(
            f"Checkpoint {path} contains {detail}; save explicit "
            "transformer_v2 architecture/model_config/tensorizer metadata"
        )


def validate_resume_identity(
    model: AnyBattleModel,
    model_state: Mapping[str, Any],
    checkpoint: Mapping[str, Any],
    path: Path,
) -> None:
    """Do not let training resume reinterpret a different architecture."""
    raw_architecture = checkpoint.get("architecture")
    if raw_architecture is None:
        inferred = _legacy_architecture(model_state, path)
        _validate_architecture_state(inferred, model_state, path, legacy=True)
        if inferred != model.architecture:
            raise ValueError(
                f"Checkpoint {path} is inferred {inferred}, but the training "
                f"model is {model.architecture}"
            )
        return
    if raw_architecture != model.architecture:
        raise ValueError(
            f"Checkpoint {path} architecture={raw_architecture!r} does not "
            f"match training model architecture={model.architecture!r}"
        )
    raw_config = checkpoint.get("model_config")
    if not isinstance(raw_config, Mapping):
        raise TypeError(f"Checkpoint {path} has no model_config mapping")
    _config_for_architecture(
        model.config, model.architecture, raw_config=raw_config, path=path
    )
    if _checkpoint_format_version(
        checkpoint, path
    ) == CHECKPOINT_FORMAT_VERSION and dict(raw_config) != asdict(model.config):
        raise ValueError(
            f"Checkpoint {path} model_config differs from the training model; "
            "start an explicit conversion/new run instead of silently resuming"
        )


def _shape(model_state: Mapping[str, Any], key: str, path: Path) -> torch.Size:
    if key not in model_state:
        raise ValueError(f"Checkpoint {path} is missing tensor {key!r}")
    tensor = model_state[key]
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Checkpoint {path} entry {key!r} must be a tensor")
    return tensor.shape


def _legacy_model_config(
    model_state: Mapping[str, Any], architecture: Architecture, path: Path
) -> ModelConfig:
    """Infer original shapes; legacy bounded outputs must not become linear."""
    embedding_keys = {
        "species_count": "pokemon_encoder.species_embedding.weight",
        "form_count": "pokemon_encoder.form_embedding.weight",
        "move_count": "pokemon_encoder.move_embedding.weight",
        "item_count": "pokemon_encoder.item_embedding.weight",
        "ability_count": "pokemon_encoder.ability_embedding.weight",
        "status_count": "pokemon_encoder.status_embedding.weight",
        "weather_count": "field_encoder.weather_embedding.weight",
        "tactical_event_type_count": "history_encoder.kind_embedding.weight",
        "history_ref_count": "history_encoder.ref_embedding.weight",
        "history_reason_count": "history_encoder.reason_embedding.weight",
    }
    settings: dict[str, Any] = {
        name: _shape(model_state, key, path)[0]
        for name, key in embedding_keys.items()
    }
    settings["bounded_value_output"] = True

    dimension_keys = {
        "species_embedding_dim": "pokemon_encoder.species_embedding.weight",
        "form_embedding_dim": "pokemon_encoder.form_embedding.weight",
        "move_embedding_dim": "pokemon_encoder.move_embedding.weight",
        "item_embedding_dim": "pokemon_encoder.item_embedding.weight",
        "ability_embedding_dim": "pokemon_encoder.ability_embedding.weight",
        "status_embedding_dim": "pokemon_encoder.status_embedding.weight",
        "weather_embedding_dim": "field_encoder.weather_embedding.weight",
        "event_type_embedding_dim": "history_encoder.kind_embedding.weight",
        "history_ref_embedding_dim": "history_encoder.ref_embedding.weight",
        "history_reason_embedding_dim": "history_encoder.reason_embedding.weight",
        "pokemon_hidden_dim": "pokemon_encoder.network.0.weight",
        "pokemon_output_dim": "pokemon_encoder.network.2.weight",
        "field_hidden_dim": "field_encoder.network.0.weight",
        "field_output_dim": "field_encoder.network.2.weight",
        "tactical_entry_hidden_dim": "history_encoder.entry_encoder.0.weight",
        "tactical_entry_output_dim": "history_encoder.entry_encoder.2.weight",
    }
    for name, key in dimension_keys.items():
        shape = _shape(model_state, key, path)
        settings[name] = shape[1 if name.endswith("embedding_dim") else 0]

    settings["history_hidden_dim"] = _shape(
        model_state, "history_encoder.gru.weight_hh_l0", path
    )[1]

    if architecture == "mlp":
        settings["trunk_hidden_dim"] = _shape(
            model_state, "trunk.0.weight", path
        )[0]
        settings["trunk_output_dim"] = _shape(
            model_state, "trunk.2.weight", path
        )[0]
    else:
        settings["transformer_dim"] = _shape(
            model_state, "pokemon_projection.weight", path
        )[0]
        settings["transformer_ff_dim"] = _shape(
            model_state, "transformer.layers.0.linear1.weight", path
        )[0]
        layer_indices = {
            int(match.group(1))
            for key in model_state
            if (match := re.match(r"transformer\.layers\.(\d+)\.", key))
        }
        if not layer_indices:
            raise ValueError(f"Legacy Transformer {path} has no encoder layers")
        settings["transformer_layers"] = max(layer_indices) + 1
        settings["transformer_version"] = 1

    settings["action_count"] = _shape(model_state, "policy_head.weight", path)[
        0
    ]
    config = ModelConfig(**settings)

    if (
        architecture == "transformer_v1"
        and config.transformer_dim % config.transformer_heads != 0
    ):
        raise ValueError(
            f"Cannot infer non-standard attention-head count for {path}; "
            "provide a checkpoint with model_config metadata"
        )
    return config


def _config_for_architecture(
    config: ModelConfig,
    architecture: Architecture,
    *,
    raw_config: object,
    path: Path,
) -> ModelConfig:
    """Make architecture/version gating explicit and reject contradictions."""
    if architecture == "mlp":
        if (
            isinstance(raw_config, Mapping)
            and "bounded_value_output" not in raw_config
        ):
            # Pre-versioned BC checkpoints stored model_config but every value
            # head was Sequential(Linear, Tanh). The new dataclass default is
            # intentionally linear, so missing legacy metadata needs this pin.
            return replace(config, bounded_value_output=True)
        return config

    expected_version = {
        "transformer_v1": 1,
        "transformer_v2": 2,
        "transformer_v3": 3,
    }[architecture]
    if isinstance(raw_config, Mapping):
        declared_version = raw_config.get(
            "transformer_version", expected_version
        )
        if declared_version != expected_version:
            raise ValueError(
                f"Checkpoint {path} architecture={architecture!r} conflicts "
                f"with model_config.transformer_version={declared_version!r}"
            )
        if (
            architecture == "transformer_v1"
            and raw_config.get("bounded_value_output", True) is not True
        ):
            raise ValueError(
                f"Legacy transformer checkpoint {path} must use the original "
                "bounded value output"
            )

    if architecture == "transformer_v1":
        return replace(config, transformer_version=1, bounded_value_output=True)
    if architecture == "transformer_v3":
        return replace(
            config, transformer_version=3, bounded_value_output=False
        )
    return replace(config, transformer_version=2)


def _numeric_feature_counts(
    config: ModelConfig,
    model_state: Mapping[str, Any],
    path: Path,
    *,
    move_numeric_feature_count: int,
) -> tuple[int, int, int]:
    """Infer serialized widths without constructing RNG-consuming encoders."""
    # Constructing throwaway encoders here would advance the training RNG on
    # every save. Match their static input-width arithmetic instead.
    baseline = (
        2 * config.species_embedding_dim
        + config.form_embedding_dim
        + MOVES_PER_POKEMON
        * (
            config.move_embedding_dim
            + TYPE_COUNT
            + MOVE_CATEGORY_COUNT
            + move_numeric_feature_count
        )
        + config.item_embedding_dim
        + config.ability_embedding_dim
        + config.status_embedding_dim
        + 4  # side embedding
        + TYPE_COUNT
        + BASE_STATS_DIM,
        config.weather_embedding_dim,
        config.event_type_embedding_dim
        + config.move_embedding_dim
        + config.species_embedding_dim
        + config.form_embedding_dim
        + 2 * config.history_ref_embedding_dim
        + config.history_reason_embedding_dim,
    )
    target = (
        _shape(model_state, "pokemon_encoder.network.0.weight", path)[1],
        _shape(model_state, "field_encoder.network.0.weight", path)[1],
        _shape(model_state, "history_encoder.entry_encoder.0.weight", path)[1],
    )
    counts = (
        target[0] - baseline[0],
        target[1] - baseline[1],
        target[2] - baseline[2],
    )
    if any(count < 0 for count in counts):
        raise ValueError(f"Checkpoint {path} has inconsistent encoder widths")
    return counts


def _validate_model_tensorizer_compatibility(
    config: ModelConfig,
    numeric_counts: tuple[int, int, int],
    tensorizer: BattleTensorizer,
    path: str | Path,
) -> None:
    """Bind serialized tensor semantics to model shapes before inference."""
    schema_version = tensorizer_metadata(tensorizer)["schema_version"]
    pokemon_dim, move_dim, field_dim, history_dim = tensor_numeric_dims(
        schema_version
    )
    expected_counts = (pokemon_dim, field_dim, history_dim)
    if numeric_counts != expected_counts:
        raise ValueError(
            f"Checkpoint {path} tensorizer schema {schema_version} is "
            f"incompatible with serialized numeric widths: expected "
            f"{expected_counts}, inferred {numeric_counts}"
        )
    actual_move_dim = getattr(tensorizer, "move_numeric_dim", move_dim)
    if actual_move_dim != move_dim:
        raise ValueError(
            f"Checkpoint {path} has inconsistent move width {actual_move_dim}; "
            f"schema {schema_version} requires {move_dim}"
        )

    minimum_vocabularies = {
        "species_count": tensorizer.species_vocab_size,
        "form_count": tensorizer.form_vocab_size,
        "move_count": tensorizer.move_vocab_size,
        "item_count": tensorizer.item_vocab_size,
        "ability_count": tensorizer.ability_vocab_size,
        "history_reason_count": history_reason_vocab_size(schema_version),
    }
    for name, minimum in minimum_vocabularies.items():
        actual = getattr(config, name)
        if actual < minimum:
            raise ValueError(
                f"Checkpoint {path} has {name}={actual}, but tensorizer "
                f"schema {schema_version} requires at least {minimum}"
            )


def load_model_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
    tensorizer: BattleTensorizer | None = None,
) -> tuple[AnyBattleModel, BattleTensorizer, dict[str, Any]]:
    """Load an inference model with its exact architecture and tensorizer.

    New checkpoints carry ``architecture``, ``model_config`` and ``tensorizer``.
    With no such metadata, schema 2 is assumed and MLP versus Transformer V1 is
    inferred from unambiguous state keys. The returned payload is augmented with
    the effective metadata and its source; the file itself is never rewritten.
    """
    checkpoint_path = Path(path)
    payload = _read_checkpoint(checkpoint_path)
    model_state = _model_state(payload, checkpoint_path)

    checkpoint_version = _checkpoint_format_version(payload, checkpoint_path)
    raw_architecture = payload.get("architecture")
    raw_config = payload.get("model_config")
    metadata = payload.get("tensorizer")

    if raw_architecture is None:
        architecture = _legacy_architecture(model_state, checkpoint_path)
        _validate_architecture_state(
            architecture, model_state, checkpoint_path, legacy=True
        )
        if isinstance(raw_config, Mapping):
            config = ModelConfig(**raw_config)
        else:
            config = _legacy_model_config(
                model_state, architecture, checkpoint_path
            )
        metadata_inferred = True
    else:
        if raw_architecture not in (
            "mlp",
            "transformer_v1",
            "transformer_v2",
            "transformer_v3",
        ):
            raise ValueError(
                f"Checkpoint {checkpoint_path} has unsupported architecture "
                f"{raw_architecture!r}"
            )
        architecture = raw_architecture
        if not isinstance(raw_config, Mapping):
            raise TypeError(
                f"Checkpoint {checkpoint_path} has architecture metadata but "
                "no model_config mapping"
            )
        config = ModelConfig(**raw_config)
        metadata_inferred = False

    config = _config_for_architecture(
        config, architecture, raw_config=raw_config, path=checkpoint_path
    )
    # Architecture-labelled V2 files predate the format marker in some local
    # experiments, but they still must not fall back to legacy tensor semantics.
    current_mlp = (
        raw_architecture == "mlp"
        and isinstance(raw_config, Mapping)
        and raw_config.get("bounded_value_output") is False
    )
    if (
        raw_architecture in ("transformer_v2", "transformer_v3")
        or current_mlp
    ) and not isinstance(metadata, Mapping):
        raise ValueError(
            f"Current checkpoint {checkpoint_path} is missing tensorizer "
            "metadata; refusing to assume legacy schema 2"
        )

    if checkpoint_version == CHECKPOINT_FORMAT_VERSION:
        if (
            not isinstance(raw_architecture, str)
            or not isinstance(raw_config, Mapping)
            or not isinstance(metadata, Mapping)
        ):
            raise ValueError(
                f"Checkpoint {checkpoint_path} declares format v2 but is "
                "missing architecture/model_config/tensorizer metadata"
            )
        declared_schema = metadata.get("schema_version")
        if type(declared_schema) is not int:
            raise ValueError(
                f"Checkpoint {checkpoint_path} format v2 requires an integer "
                "tensorizer.schema_version"
            )

    if tensorizer is None:
        tensorizer = tensorizer_from_metadata(metadata)
    else:
        _validate_tensorizer(metadata, tensorizer, checkpoint_path)

    _validate_architecture_state(
        architecture,
        model_state,
        checkpoint_path,
        legacy=raw_architecture is None,
    )
    schema_version = tensorizer_metadata(tensorizer)["schema_version"]
    move_numeric_dim = tensor_numeric_dims(schema_version)[1]
    numeric_counts = _numeric_feature_counts(
        config,
        model_state,
        checkpoint_path,
        move_numeric_feature_count=move_numeric_dim,
    )
    _validate_model_tensorizer_compatibility(
        config, numeric_counts, tensorizer, checkpoint_path
    )
    model_class = (
        BattleModel if architecture == "mlp" else TransformerBattleModel
    )
    model = model_class(
        config=config,
        pokemon_numeric_feature_count=numeric_counts[0],
        field_numeric_feature_count=numeric_counts[1],
        tactical_numeric_feature_count=numeric_counts[2],
        move_numeric_feature_count=move_numeric_dim,
    )
    _load_model_state(model, model_state)
    model.to(torch.device(device))
    model.eval()

    loaded_payload = dict(payload)
    loaded_payload.update(
        architecture=architecture,
        model_config=asdict(model.config),
        tensorizer=tensorizer_metadata(tensorizer),
        checkpoint_metadata_source=(
            "inferred_legacy"
            if metadata_inferred or not isinstance(metadata, Mapping)
            else "checkpoint"
        ),
    )
    loaded_payload.setdefault("checkpoint_version", 1)
    return model, tensorizer, loaded_payload


def snapshot_model(model: BattleModel) -> dict[str, torch.Tensor]:
    """Create a stable CPU snapshot that can be sent to rollout processes."""
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }


def save_checkpoint(
    *,
    path: Path,
    model: AnyBattleModel,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    tensorizer: BattleTensorizer | None = None,
    extra_payload: Mapping[str, Any] | None = None,
) -> None:
    """Atomically save resumable weights and complete inference metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)

    architecture = getattr(model, "architecture", None)
    if architecture not in (
        "mlp",
        "transformer_v1",
        "transformer_v2",
        "transformer_v3",
    ):
        raise TypeError(f"Model has no valid architecture metadata: {model!r}")
    if type(iteration) is not int or iteration < 0:
        raise ValueError(
            f"Checkpoint iteration must be a nonnegative int: {iteration!r}"
        )

    if tensorizer is None:
        legacy_schema = architecture == "transformer_v1" or (
            architecture == "mlp" and model.config.bounded_value_output
        )
        tensorizer = BattleTensorizer(schema_version=2 if legacy_schema else 3)

    schema_version = tensorizer_metadata(tensorizer)["schema_version"]
    model_state = model.state_dict()
    _validate_architecture_state(architecture, model_state, path, legacy=False)
    numeric_counts = _numeric_feature_counts(
        model.config,
        model_state,
        path,
        move_numeric_feature_count=tensor_numeric_dims(schema_version)[1],
    )
    _validate_model_tensorizer_compatibility(
        model.config, numeric_counts, tensorizer, path
    )

    payload: dict[str, Any] = {
        "checkpoint_version": CHECKPOINT_FORMAT_VERSION,
        "iteration": iteration,
        "architecture": architecture,
        "model_config": asdict(model.config),
        "tensorizer": tensorizer_metadata(tensorizer),
        "model": model_state,
        "optimizer": optimizer.state_dict(),
    }
    if extra_payload:
        collisions = payload.keys() & extra_payload.keys()
        if collisions:
            raise ValueError(
                f"Reserved checkpoint payload keys: {sorted(collisions)}"
            )
        payload.update(extra_payload)

    atomic_save(payload, path)


def load_checkpoint(
    *,
    path: Path,
    model: AnyBattleModel,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> int:
    """Restore training state, including model-only or legacy actor weights."""
    checkpoint = _read_checkpoint(path)
    model_state = _model_state(checkpoint, path)
    validate_resume_identity(model, model_state, checkpoint, path)
    legacy_checkpoint = _load_model_state(model, model_state)

    optimizer_state = checkpoint.get("optimizer")
    if optimizer_state is not None and not legacy_checkpoint:
        if not isinstance(optimizer_state, dict):
            raise TypeError(f"Checkpoint {path} has invalid optimizer state")
        optimizer.load_state_dict(optimizer_state)
    elif optimizer_state is not None and legacy_checkpoint:
        print(
            "Skipping legacy optimizer state because the model "
            "now contains privileged critic parameters"
        )

    iteration = checkpoint.get("iteration", 0)
    if isinstance(iteration, bool) or not isinstance(iteration, int):
        raise TypeError(
            f"Checkpoint {path} has invalid iteration {iteration!r}"
        )
    return iteration


def _load_model_state(
    model: AnyBattleModel, model_state: Mapping[str, Any]
) -> bool:
    """Load weights and initialize only a genuinely missing legacy critic."""
    has_privileged_critic = any(
        name.startswith("critic_") for name in model_state
    )
    if has_privileged_critic:
        model.load_state_dict(model_state)
        return False

    result = model.load_state_dict(model_state, strict=False)
    unexpected = set(result.unexpected_keys)
    missing = set(result.missing_keys)
    expected_missing = {
        name for name in model.state_dict() if name.startswith("critic_")
    }
    if unexpected:
        raise RuntimeError(
            f"Legacy checkpoint has unexpected model keys: {sorted(unexpected)}"
        )
    if missing != expected_missing:
        raise RuntimeError(
            "Legacy checkpoint is missing unexpected model keys: "
            f"{sorted(missing - expected_missing)}"
        )

    model.reset_privileged_critic_from_public()
    return True
