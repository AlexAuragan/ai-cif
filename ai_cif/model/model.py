from copy import deepcopy
from dataclasses import replace
from typing import Literal, cast

import torch
from torch import Tensor, nn
from torch.nn.functional import pad

from ai_cif.model.config import ModelConfig
from ai_cif.model.encoders import (
    FieldEncoder,
    PokemonEncoder,
    SimplifiedHistoryEncoder,
)
from ai_cif.vectorization.tensorizer import (
    HISTORY_KIND_VOCAB_SIZE,
    HISTORY_REF_VOCAB_SIZE,
    MOVE_CATEGORY_COUNT,
    MOVE_NUMERIC_DIM,
    POKEMON_SLOTS,
    STATUS_VOCAB_SIZE,
    TEAM_SIZE,
    TYPE_COUNT,
    WEATHER_VOCAB_SIZE,
    BattleBatch,
    BattleTensorizer,
)

type BattleModelType = Literal[
    "normal",
    "mlp",
    "normal_legacy",
    "transformer",
    "transformer_v1",
    "transformer_v2",
    "transformer_v3",
]
"""Factory names.

``normal`` is the backwards-compatible spelling of the current ``mlp`` model.
``normal_legacy`` reconstructs the original Tanh-valued MLP. ``transformer``
and ``transformer_v2`` select the V2 architecture; ``transformer_v3`` adds the
schema-4 prospective features and shared move-scoring head; ``transformer_v1``
reconstructs the original slot-invariant, Tanh-valued Transformer.
"""


def _encode_pokemon(encoder: PokemonEncoder, batch: BattleBatch) -> Tensor:
    return encoder(
        base_species=batch.base_species_ids,
        species=batch.species_ids,
        form=batch.form_ids,
        pokemon_types=batch.pokemon_types,
        pokemon_base_stats=batch.pokemon_base_stats,
        moves=batch.move_ids,
        move_types=batch.move_types,
        move_categories=batch.move_categories,
        move_numeric=batch.move_numeric,
        item=batch.item_ids,
        ability=batch.ability_ids,
        status=batch.status_ids,
        numeric=batch.pokemon_numeric,
    )


def _encode_history(
    encoder: SimplifiedHistoryEncoder, batch: BattleBatch
) -> Tensor:
    return encoder(
        kind=batch.history_kind,
        move=batch.history_move,
        species=batch.history_species,
        form=batch.history_form,
        actor=batch.history_actor,
        target=batch.history_target,
        reason=batch.history_reason,
        numeric=batch.history_numeric,
        length=batch.history_length,
    )


def _make_value_head(input_dim: int, bounded: bool) -> nn.Module:
    linear = nn.Linear(input_dim, 1)
    if bounded:
        return nn.Sequential(linear, nn.Tanh())
    return linear


def _masked_policy_logits(logits: Tensor, action_mask: Tensor) -> Tensor:
    return logits.masked_fill(
        ~action_mask.bool(), torch.finfo(logits.dtype).min
    )


class BattleModel(nn.Module):
    """MLP battle model; linear values by default, Tanh for legacy configs."""

    def __init__(
        self,
        config: ModelConfig,
        pokemon_numeric_feature_count: int,
        field_numeric_feature_count: int,
        tactical_numeric_feature_count: int,
        move_numeric_feature_count: int = MOVE_NUMERIC_DIM,
    ) -> None:
        super().__init__()

        self.config = replace(config)
        self.architecture: Literal["mlp"] = "mlp"

        self.pokemon_encoder = PokemonEncoder(
            self.config,
            pokemon_numeric_feature_count,
            move_numeric_feature_count=move_numeric_feature_count,
        )

        self.field_encoder = FieldEncoder(
            self.config, field_numeric_feature_count
        )

        self.history_encoder = SimplifiedHistoryEncoder(
            self.config, tactical_numeric_feature_count
        )

        state_dim = (
            POKEMON_SLOTS * self.config.pokemon_output_dim
            + self.config.field_output_dim
            + self.config.history_hidden_dim
        )

        self.trunk = nn.Sequential(
            nn.Linear(state_dim, self.config.trunk_hidden_dim),
            nn.ReLU(),
            nn.Linear(
                self.config.trunk_hidden_dim, self.config.trunk_output_dim
            ),
            nn.ReLU(),
        )

        self.policy_head = nn.Linear(
            self.config.trunk_output_dim, self.config.action_count
        )

        self.value_head = _make_value_head(
            self.config.trunk_output_dim, self.config.bounded_value_output
        )

        self.critic_pokemon_encoder = deepcopy(self.pokemon_encoder)
        self.critic_field_encoder = deepcopy(self.field_encoder)
        self.critic_history_encoder = deepcopy(self.history_encoder)
        self.critic_trunk = deepcopy(self.trunk)
        self.critic_value_head = deepcopy(self.value_head)

    def forward(
        self, batch: BattleBatch, oracle_batch: BattleBatch | None = None
    ) -> tuple[Tensor, Tensor]:
        """Return policy logits and the selected (oracle or public) values."""
        logits, _, selected_values = self.forward_with_values(
            batch, oracle_batch=oracle_batch
        )
        return logits, selected_values

    def forward_with_values(
        self, batch: BattleBatch, oracle_batch: BattleBatch | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute policy and both values with one public actor pass."""
        hidden = self._public_hidden(batch)
        logits = _masked_policy_logits(
            self.policy_head(hidden), batch.action_mask
        )
        public_values = self.value_head(hidden).squeeze(-1)
        selected_values = (
            public_values
            if oracle_batch is None
            else self._privileged_value(oracle_batch)
        )
        return logits, public_values, selected_values

    def _public_hidden(self, batch: BattleBatch) -> Tensor:
        pokemon = _encode_pokemon(self.pokemon_encoder, batch).flatten(
            start_dim=1
        )
        field = self.field_encoder(
            weather=batch.weather_id, numeric=batch.field_numeric
        )
        history = _encode_history(self.history_encoder, batch)
        state = torch.cat((pokemon, field, history), dim=-1)
        return self.trunk(state)

    def reset_privileged_critic_from_public(self) -> None:
        """Initialize the privileged critic from the public value network."""
        self.critic_pokemon_encoder.load_state_dict(
            self.pokemon_encoder.state_dict()
        )
        self.critic_field_encoder.load_state_dict(
            self.field_encoder.state_dict()
        )
        self.critic_history_encoder.load_state_dict(
            self.history_encoder.state_dict()
        )
        self.critic_trunk.load_state_dict(self.trunk.state_dict())
        self.critic_value_head.load_state_dict(self.value_head.state_dict())

    def _privileged_value(self, batch: BattleBatch) -> Tensor:
        pokemon = _encode_pokemon(self.critic_pokemon_encoder, batch).flatten(
            start_dim=1
        )
        field = self.critic_field_encoder(
            weather=batch.weather_id, numeric=batch.field_numeric
        )
        history = _encode_history(self.critic_history_encoder, batch)
        state = torch.cat((pokemon, field, history), dim=-1)
        hidden = self.critic_trunk(state)
        return self.critic_value_head(hidden).squeeze(-1)


class TransformerBattleModel(nn.Module):
    """Entity-token Transformer with explicit V1 checkpoint compatibility."""

    def __init__(
        self,
        config: ModelConfig,
        pokemon_numeric_feature_count: int,
        field_numeric_feature_count: int,
        tactical_numeric_feature_count: int,
        move_numeric_feature_count: int = MOVE_NUMERIC_DIM,
    ) -> None:
        super().__init__()

        version = config.transformer_version
        if version not in (1, 2, 3):
            raise ValueError(
                "ModelConfig.transformer_version must be 1, 2 or 3, "
                f"got {version!r}"
            )

        # V1 is solely for reconstructing old models, whose value heads were
        # bounded. V2/V3 follow the config flag and default to linear outputs.
        bounded_value_output = (
            True if version == 1 else config.bounded_value_output
        )
        self.config = replace(
            config,
            transformer_version=version,
            bounded_value_output=bounded_value_output,
        )
        self.architecture: Literal[
            "transformer_v1", "transformer_v2", "transformer_v3"
        ] = {
            1: "transformer_v1",
            2: "transformer_v2",
            3: "transformer_v3",
        }[version]

        if version >= 2 and self.config.action_count != 4 + TEAM_SIZE:
            raise ValueError(
                "Transformer V2/V3 requires four move actions followed by six "
                f"switch actions; got action_count={self.config.action_count}"
            )

        self.pokemon_encoder = PokemonEncoder(
            self.config,
            pokemon_numeric_feature_count,
            move_numeric_feature_count=move_numeric_feature_count,
        )

        self.field_encoder = FieldEncoder(
            self.config, field_numeric_feature_count
        )

        self.history_encoder = SimplifiedHistoryEncoder(
            self.config, tactical_numeric_feature_count
        )

        d_model = self.config.transformer_dim

        self.pokemon_projection = nn.Linear(
            self.config.pokemon_output_dim, d_model
        )
        self.field_projection = nn.Linear(self.config.field_output_dim, d_model)
        self.history_projection = nn.Linear(
            self.config.history_hidden_dim, d_model
        )

        self.state_token = nn.Parameter(torch.zeros(1, 1, d_model))

        transformer_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=self.config.transformer_heads,
            dim_feedforward=self.config.transformer_ff_dim,
            dropout=self.config.transformer_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            transformer_layer, num_layers=self.config.transformer_layers
        )
        self.output_norm = nn.LayerNorm(d_model)

        if version == 1:
            self.policy_head = nn.Linear(d_model, self.config.action_count)
        elif version == 2:
            # Own-party tokens are at 1..6. Their action scores therefore stay
            # attached to their party slots instead of only passing through a
            # permutation-invariant state summary.
            self.move_policy_head = nn.Linear(d_model, 4)
            self.switch_policy_head = nn.Linear(d_model, 1)
        else:
            # V3 scores each move through a shared head conditioned on the
            # state and active Pokémon token, so a move transfers across slots.
            self.switch_policy_head = nn.Linear(d_model, 1)
            move_input_dim = (
                self.config.move_embedding_dim
                + TYPE_COUNT
                + MOVE_CATEGORY_COUNT
                + move_numeric_feature_count
            )
            self.move_context_projection = nn.Linear(
                move_input_dim, d_model
            )
            self.move_scoring_head = nn.Sequential(
                nn.Linear(3 * d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, 1),
            )

        self.value_head = _make_value_head(d_model, bounded_value_output)

        nn.init.normal_(self.state_token, mean=0.0, std=0.02)

        self.critic_pokemon_encoder = deepcopy(self.pokemon_encoder)
        self.critic_field_encoder = deepcopy(self.field_encoder)
        self.critic_history_encoder = deepcopy(self.history_encoder)
        self.critic_pokemon_projection = deepcopy(self.pokemon_projection)
        self.critic_field_projection = deepcopy(self.field_projection)
        self.critic_history_projection = deepcopy(self.history_projection)
        self.critic_state_token = nn.Parameter(
            self.state_token.detach().clone()
        )
        self.critic_transformer = deepcopy(self.transformer)
        self.critic_output_norm = deepcopy(self.output_norm)
        self.critic_value_head = deepcopy(self.value_head)

    def forward(
        self, batch: BattleBatch, oracle_batch: BattleBatch | None = None
    ) -> tuple[Tensor, Tensor]:
        """Return policy logits and the selected (oracle or public) values."""
        logits, _, selected_values = self.forward_with_values(
            batch, oracle_batch=oracle_batch
        )
        return logits, selected_values

    def forward_with_values(
        self, batch: BattleBatch, oracle_batch: BattleBatch | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute policy and both values with one public actor pass."""
        encoded = self._encode_tokens(batch, privileged=False)

        if self.config.transformer_version == 1:
            hidden = self.output_norm(encoded[:, 0])
            logits = self.policy_head(hidden)
        else:
            # Normalize the state and aligned own-party tokens together. This
            # avoids normalizing opponent tokens that none of the heads consume.
            policy_tokens = self.output_norm(encoded[:, : TEAM_SIZE + 1])
            hidden = policy_tokens[:, 0]
            move_logits = self._move_logits(
                batch, hidden, policy_tokens[:, 1:]
            )
            switch_logits = self.switch_policy_head(
                policy_tokens[:, 1:]
            ).squeeze(-1)
            logits = torch.cat((move_logits, switch_logits), dim=-1)

        logits = _masked_policy_logits(logits, batch.action_mask)
        public_values = self.value_head(hidden).squeeze(-1)
        selected_values = (
            public_values
            if oracle_batch is None
            else self._privileged_value(oracle_batch)
        )
        return logits, public_values, selected_values

    def _move_logits(
        self,
        batch: BattleBatch,
        hidden: Tensor,
        own_tokens: Tensor,
    ) -> Tensor:
        if self.config.transformer_version == 2:
            return self.move_policy_head(hidden)

        batch_size = hidden.shape[0]
        device = hidden.device
        batch_indices = torch.arange(batch_size, device=device)

        own_numeric = batch.pokemon_numeric[:, :TEAM_SIZE]
        active_flags = own_numeric[:, :, 1]
        active_slot = active_flags.argmax(dim=1)
        has_active = active_flags.max(dim=1).values > 0.0

        field_slot = torch.round(batch.field_numeric[:, 4] * 5).long()
        field_slot = field_slot.clamp(0, TEAM_SIZE - 1)
        field_known = batch.field_numeric[:, 5] > 0.0
        active_slot = torch.where(
            has_active,
            active_slot,
            torch.where(field_known, field_slot, torch.zeros_like(field_slot)),
        )

        move_ids = batch.move_ids[batch_indices, active_slot]
        move_types = batch.move_types[batch_indices, active_slot]
        move_categories = batch.move_categories[batch_indices, active_slot]
        move_numeric = batch.move_numeric[batch_indices, active_slot]

        move_embeddings = self.pokemon_encoder.move_embedding(move_ids)
        move_features = torch.cat(
            (move_embeddings, move_types, move_categories, move_numeric),
            dim=-1,
        )
        move_encoded = self.move_context_projection(move_features)

        active_token = own_tokens[batch_indices, active_slot]
        context = torch.cat(
            (
                hidden.unsqueeze(1).expand(-1, 4, -1),
                active_token.unsqueeze(1).expand(-1, 4, -1),
                move_encoded,
            ),
            dim=-1,
        )
        return self.move_scoring_head(context).squeeze(-1)

    def _encode_tokens(self, batch: BattleBatch, *, privileged: bool) -> Tensor:
        if privileged:
            pokemon_encoder = self.critic_pokemon_encoder
            field_encoder = self.critic_field_encoder
            history_encoder = self.critic_history_encoder
            pokemon_projection = self.critic_pokemon_projection
            field_projection = self.critic_field_projection
            history_projection = self.critic_history_projection
            state_token = self.critic_state_token
            transformer = self.critic_transformer
        else:
            pokemon_encoder = self.pokemon_encoder
            field_encoder = self.field_encoder
            history_encoder = self.history_encoder
            pokemon_projection = self.pokemon_projection
            field_projection = self.field_projection
            history_projection = self.history_projection
            state_token = self.state_token
            transformer = self.transformer

        pokemon = _encode_pokemon(pokemon_encoder, batch)
        pokemon_tokens = pokemon_projection(pokemon)
        pokemon_padding: Tensor | None = None

        if self.config.transformer_version >= 2:
            # A padded query is not disabled by src_key_padding_mask. Zero its
            # input as well as masking its key so stale absent-row features
            # cannot affect that slot's switch logit through the residual path.
            pokemon_padding = batch.pokemon_numeric[..., 0] <= 0
            pokemon_tokens = pokemon_tokens.masked_fill(
                pokemon_padding.unsqueeze(-1), 0.0
            )

        field = field_encoder(
            weather=batch.weather_id, numeric=batch.field_numeric
        )
        field_token = field_projection(field).unsqueeze(1)

        history = _encode_history(history_encoder, batch)
        history_token = history_projection(history).unsqueeze(1)

        state = state_token.expand(pokemon.shape[0], -1, -1)
        tokens = torch.cat(
            (state, pokemon_tokens, field_token, history_token), dim=1
        )

        if self.config.transformer_version == 1:
            return transformer(tokens)

        # Column zero is the numeric present/revealed flag. State, field, and
        # history remain valid keys even if every Pokémon slot is absent, so an
        # all-absent party cannot make an entire attention row NaN.
        # V1 returned above; V2 always populated this mask before tokenization.
        padding_mask = pad(cast(Tensor, pokemon_padding), (1, 2), value=False)
        return transformer(tokens, src_key_padding_mask=padding_mask)

    def reset_privileged_critic_from_public(self) -> None:
        self.critic_pokemon_encoder.load_state_dict(
            self.pokemon_encoder.state_dict()
        )
        self.critic_field_encoder.load_state_dict(
            self.field_encoder.state_dict()
        )
        self.critic_history_encoder.load_state_dict(
            self.history_encoder.state_dict()
        )
        self.critic_pokemon_projection.load_state_dict(
            self.pokemon_projection.state_dict()
        )
        self.critic_field_projection.load_state_dict(
            self.field_projection.state_dict()
        )
        self.critic_history_projection.load_state_dict(
            self.history_projection.state_dict()
        )
        with torch.no_grad():
            self.critic_state_token.copy_(self.state_token)
        self.critic_transformer.load_state_dict(self.transformer.state_dict())
        self.critic_output_norm.load_state_dict(self.output_norm.state_dict())
        self.critic_value_head.load_state_dict(self.value_head.state_dict())

    def _privileged_value(self, batch: BattleBatch) -> Tensor:
        encoded = self._encode_tokens(batch, privileged=True)
        hidden = self.critic_output_norm(encoded[:, 0])
        return self.critic_value_head(hidden).squeeze(-1)


def create_battle_model(
    *,
    device: str | torch.device = "cpu",
    max_history: int = 32,
    vocab_gen: int = 4,
    model_type: BattleModelType = "normal",
) -> tuple[BattleModel | TransformerBattleModel, BattleTensorizer]:
    """Construct a model and tensorizer.

    See ``BattleModelType`` for current and legacy factory aliases.
    """
    legacy = model_type in ("normal_legacy", "transformer_v1")
    schema_version = (
        2
        if legacy
        else 4
        if model_type == "transformer_v3"
        else 3
    )
    tensorizer = BattleTensorizer(
        max_history=max_history,
        vocab_gen=vocab_gen,
        schema_version=schema_version,
    )

    config = ModelConfig(
        species_count=tensorizer.species_vocab_size,
        form_count=tensorizer.form_vocab_size,
        move_count=tensorizer.move_vocab_size,
        item_count=tensorizer.item_vocab_size,
        ability_count=tensorizer.ability_vocab_size,
        status_count=STATUS_VOCAB_SIZE,
        weather_count=WEATHER_VOCAB_SIZE,
        tactical_event_type_count=HISTORY_KIND_VOCAB_SIZE,
        history_ref_count=HISTORY_REF_VOCAB_SIZE,
        history_reason_count=tensorizer.history_reason_vocab_size,
    )

    if model_type in ("normal", "mlp", "normal_legacy"):
        config = replace(
            config, bounded_value_output=model_type == "normal_legacy"
        )
        model = BattleModel(
            config=config,
            pokemon_numeric_feature_count=tensorizer.pokemon_numeric_dim,
            field_numeric_feature_count=tensorizer.field_numeric_dim,
            tactical_numeric_feature_count=tensorizer.history_numeric_dim,
            move_numeric_feature_count=tensorizer.move_numeric_dim,
        )
    elif model_type in (
        "transformer",
        "transformer_v1",
        "transformer_v2",
        "transformer_v3",
    ):
        version = {
            "transformer_v1": 1,
            "transformer_v2": 2,
            "transformer_v3": 3,
        }.get(model_type, 2)
        config = replace(
            config,
            transformer_version=version,
            bounded_value_output=version == 1,
        )
        model = TransformerBattleModel(
            config=config,
            pokemon_numeric_feature_count=tensorizer.pokemon_numeric_dim,
            field_numeric_feature_count=tensorizer.field_numeric_dim,
            tactical_numeric_feature_count=tensorizer.history_numeric_dim,
            move_numeric_feature_count=tensorizer.move_numeric_dim,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type!r}")

    model.to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    trainable_parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print(f"Parameters: {parameter_count:,}")
    print(f"Trainable: {trainable_parameter_count:,}")

    return model, tensorizer
