from dataclasses import dataclass, field
from typing import Literal

# The installed SDK has a features <-> classes import cycle. Initializing
# classes first is its working import order; do not move this below features.
import showdown_sdk.classes as _showdown_sdk_classes  # noqa: F401
from showdown_sdk.features import EventFeatures, PokemonRefFeatures

type HpChangeKind = Literal["damage", "heal", "sethp"]


@dataclass(frozen=True)
class HpChange:
    """One immediate HP consequence attached to a move action.

    hp_delta is signed and expressed as a fraction of max HP:

        -0.35 -> lost 35% HP
        +0.20 -> recovered 20% HP
    """

    kind: HpChangeKind
    target: PokemonRefFeatures | None

    hp_before: float | None
    hp_after: float | None
    hp_delta: float | None

    source_type: str | None = None
    crit: bool | None = None
    effectiveness: float | None = None


@dataclass(frozen=True)
class MoveTacticalEntry:
    """One move attempt plus the immediate HP effects caused by that action."""

    kind: Literal["move"] = field(default="move", init=False)

    turn: int | None = None
    action_id: int | None = None

    actor: PokemonRefFeatures | None = None
    target: PokemonRefFeatures | None = None
    move: str | None = None

    success: bool | None = None
    does_hit: bool | None = None
    failure_reason: str | None = None
    hit_count: int | None = None

    hp_changes: tuple[HpChange, ...] = ()


@dataclass(frozen=True)
class SwitchTacticalEntry:
    """A Pokémon entering the field."""

    kind: Literal["switch"] = field(default="switch", init=False)

    turn: int | None = None
    pokemon: PokemonRefFeatures | None = None
    species: str | None = None
    hp_ratio: float | None = None
    baton_pass: bool = False


@dataclass(frozen=True)
class CantTacticalEntry:
    """A Pokémon was unable to take its intended action."""

    kind: Literal["cant"] = field(default="cant", init=False)

    turn: int | None = None
    pokemon: PokemonRefFeatures | None = None
    move: str | None = None
    reason: str | None = None


type SimplifiedHistoryEntry = (
    MoveTacticalEntry | SwitchTacticalEntry | CantTacticalEntry
)


@dataclass
class _MoveBuilder:
    turn: int | None
    action_id: int | None
    actor: PokemonRefFeatures | None
    target: PokemonRefFeatures | None
    move: str | None
    success: bool | None
    does_hit: bool | None
    failure_reason: str | None
    hit_count: int | None
    hp_changes: list[HpChange] = field(default_factory=list)

    def freeze(self) -> MoveTacticalEntry:
        return MoveTacticalEntry(
            turn=self.turn,
            action_id=self.action_id,
            actor=self.actor,
            target=self.target,
            move=self.move,
            success=self.success,
            does_hit=self.does_hit,
            failure_reason=self.failure_reason,
            hit_count=self.hit_count,
            hp_changes=tuple(self.hp_changes),
        )


type _InternalEntry = _MoveBuilder | SwitchTacticalEntry | CantTacticalEntry


def build_simplified_history(
    history: tuple[EventFeatures, ...],
    initial_hp_by_pokemon: dict[tuple[str, int | str], float] | None = None,
) -> tuple[SimplifiedHistoryEntry, ...]:
    """Compress full semantic history into tactical history.

    Causal rule
    -----------
    HP changes are attached to a move only when:

    1. the HP event carries an action_id,
    2. a move with the same action_id exists, and
    3. both events happened on the same turn.

    The same-turn check matters because delayed effects can retain information
    about the move that originally created them.  Folding later residual damage
    back into an old move would destroy temporal ordering.

    Everything else is ignored unless it is needed to maintain HP observations.
    In particular, item/ability/weather/status/stat events are expected to be
    represented by the current battle state.
    """

    entries: list[_InternalEntry] = []
    moves_by_action_id: dict[int, _MoveBuilder] = {}
    hp_by_pokemon = _HpTracker(initial_hp_by_pokemon)

    for event in history:
        # A reference carrying both the team slot and protocol ID joins the two
        # namespaces. Later events may legitimately provide only one of them.
        hp_by_pokemon.observe(event.source)
        hp_by_pokemon.observe(event.target)

        event_type = event.event_type

        if event_type == "move":
            builder = _MoveBuilder(
                turn=event.turn,
                action_id=event.action_id,
                actor=_tracked_ref(hp_by_pokemon, event.source),
                target=_tracked_ref(hp_by_pokemon, event.target),
                move=event.move,
                success=event.success,
                does_hit=event.does_hit,
                failure_reason=_payload_str(event, "failure_reason"),
                hit_count=event.hit_count,
            )
            entries.append(builder)

            if event.action_id is not None:
                moves_by_action_id[event.action_id] = builder

            continue

        if event_type == "pokemonswitch":
            state = hp_by_pokemon.observe(event.source)
            if state is not None and event.hp_ratio is not None:
                state.hp_ratio = event.hp_ratio

            entries.append(
                SwitchTacticalEntry(
                    turn=event.turn,
                    pokemon=_tracked_ref(hp_by_pokemon, event.source),
                    species=event.species,
                    hp_ratio=event.hp_ratio,
                    baton_pass=_payload_bool(event, "baton_pass"),
                )
            )
            continue

        if event_type == "cant":
            entries.append(
                CantTacticalEntry(
                    turn=event.turn,
                    pokemon=_tracked_ref(hp_by_pokemon, event.source),
                    move=event.move,
                    reason=_payload_str(event, "reason"),
                )
            )
            continue

        if event_type in {"damage", "heal", "sethp"}:
            _consume_hp_event(
                event=event,
                kind=event_type,
                hp_by_pokemon=hp_by_pokemon,
                moves_by_action_id=moves_by_action_id,
            )

    frozen: list[SimplifiedHistoryEntry] = []

    for entry in entries:
        if isinstance(entry, _MoveBuilder):
            frozen.append(entry.freeze())
        else:
            frozen.append(entry)

    return tuple(frozen)


def tail_simplified_history(
    history: tuple[SimplifiedHistoryEntry, ...], max_entries: int = 32
) -> tuple[SimplifiedHistoryEntry, ...]:
    """Return the most recent tactical entries without changing compression.

    Keeping truncation separate lets model experiments change sequence length
    without changing the meaning of the tactical-history schema.
    """

    if max_entries < 0:
        raise ValueError("max_entries must be >= 0")

    if max_entries == 0:
        return ()

    return history[-max_entries:]


def build_recent_simplified_history(
    history: tuple[EventFeatures, ...], max_entries: int = 32
) -> tuple[SimplifiedHistoryEntry, ...]:
    """Convenience wrapper for the common build-then-tail operation."""

    return tail_simplified_history(
        build_simplified_history(history), max_entries=max_entries
    )


def _consume_hp_event(
    *,
    event: EventFeatures,
    kind: str,
    hp_by_pokemon: _HpTracker,
    moves_by_action_id: dict[int, _MoveBuilder],
) -> None:
    target = event.target

    hp_before: float | None = None
    hp_after = event.hp_ratio

    if target is not None:
        state = hp_by_pokemon.observe(target)
        assert state is not None
        hp_before = state.hp_ratio
        target = state.reference or target

        if hp_after is not None:
            state.hp_ratio = hp_after

    hp_delta: float | None = None
    if hp_before is not None and hp_after is not None:
        hp_delta = hp_after - hp_before

    action_id = event.action_id
    if action_id is None:
        return

    move = moves_by_action_id.get(action_id)
    if move is None:
        return

    if move.turn != event.turn:
        return

    if kind == "damage":
        hp_kind: HpChangeKind = "damage"
    elif kind == "heal":
        hp_kind = "heal"
    elif kind == "sethp":
        hp_kind = "sethp"
    else:
        raise ValueError(f"Unsupported HP event type: {kind!r}")

    move.hp_changes.append(
        HpChange(
            kind=hp_kind,
            target=target,
            hp_before=hp_before,
            hp_after=hp_after,
            hp_delta=hp_delta,
            source_type=event.effect_source_type,
            crit=event.crit if hp_kind == "damage" else None,
            effectiveness=(
                event.effectiveness if hp_kind == "damage" else None
            ),
        )
    )


type _PokemonKey = tuple[str, str, int | str]


@dataclass(eq=False)
class _HpState:
    hp_ratio: float | None = None
    reference: PokemonRefFeatures | None = None


class _HpTracker:
    """HP observations shared by all known aliases of one Pokémon.

    The public initial-HP mapping predates explicit key namespaces. Its keys
    are converted once, then references carrying slot and ID join those keys
    into one mutable observation. No species or slot is guessed from an ID.
    """

    def __init__(
        self, initial: dict[tuple[str, int | str], float] | None
    ) -> None:
        self._states: dict[_PokemonKey, _HpState] = {}

        for key, hp_ratio in (initial or {}).items():
            self._states[_legacy_key(key)] = _HpState(hp_ratio)

    def observe(self, ref: PokemonRefFeatures | None) -> _HpState | None:
        if ref is None:
            return None

        keys = _pokemon_keys(ref)
        states = [
            state
            for key in keys
            if (state := self._states.get(key)) is not None
        ]

        # Each key can have at most one state, but slot and ID may independently
        # resolve to states created at different times. Merge those states when
        # a richer reference proves that they identify the same Pokémon.
        unique_states: list[_HpState] = []
        for state in states:
            if state not in unique_states:
                unique_states.append(state)

        if unique_states:
            state = unique_states[0]
            for alias_state in unique_states[1:]:
                if state.hp_ratio is None:
                    state.hp_ratio = alias_state.hp_ratio
                state.reference = _merge_refs(
                    state.reference, alias_state.reference
                )
                for key, value in list(self._states.items()):
                    if value is alias_state:
                        self._states[key] = state
        else:
            state = _HpState()

        state.reference = _merge_refs(state.reference, ref)
        for key in keys:
            self._states[key] = state

        return state


def _tracked_ref(
    tracker: _HpTracker, ref: PokemonRefFeatures | None
) -> PokemonRefFeatures | None:
    state = tracker.observe(ref)
    return state.reference if state is not None else ref


def _merge_refs(
    left: PokemonRefFeatures | None, right: PokemonRefFeatures | None
) -> PokemonRefFeatures | None:
    if left is None:
        return right
    if right is None:
        return left
    return PokemonRefFeatures(
        side=left.side,
        slot=left.slot if left.slot is not None else right.slot,
        pokemon_id=(
            left.pokemon_id if left.pokemon_id is not None else right.pokemon_id
        ),
        species=right.species or left.species,
    )


def _legacy_key(key: tuple[str, int | str]) -> _PokemonKey:
    side, identity = key
    if isinstance(identity, int):
        return (side, "slot", identity)
    if identity.startswith("species:"):
        return (side, "species", identity.removeprefix("species:"))
    if identity == "unknown":
        return (side, "unknown", "unknown")
    return (side, "id", identity)


def _pokemon_keys(ref: PokemonRefFeatures) -> tuple[_PokemonKey, ...]:
    """Return the explicit, non-conflicting identities present on a reference."""

    keys: list[_PokemonKey] = []
    if ref.slot is not None:
        keys.append((ref.side, "slot", ref.slot))
    if ref.pokemon_id is not None:
        keys.append((ref.side, "id", ref.pokemon_id))
    if keys:
        return tuple(keys)
    if ref.species is not None:
        # Last-resort fallback: duplicate species may still be indistinguishable.
        return ((ref.side, "species", ref.species),)
    return ((ref.side, "unknown", "unknown"),)


def _payload_str(event: EventFeatures, key: str) -> str | None:
    value = event.payload.get(key)
    return value if isinstance(value, str) else None


def _payload_bool(event: EventFeatures, key: str) -> bool:
    value = event.payload.get(key)
    return value if isinstance(value, bool) else False


__all__ = [
    "CantTacticalEntry",
    "HpChange",
    "MoveTacticalEntry",
    "SimplifiedHistoryEntry",
    "SwitchTacticalEntry",
    "build_recent_simplified_history",
    "build_simplified_history",
    "tail_simplified_history",
]
