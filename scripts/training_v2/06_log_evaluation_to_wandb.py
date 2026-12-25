"""Log a finished evaluation CSV (stage 5) to W&B.

`scripts.eval_gpu` / `05_evaluate_population.py` stay W&B-free and resumable:
their only output is the score CSV. This sidecar reads that CSV and publishes
it to W&B, with per-checkpoint series indexed by population iteration so
snapshots taken every N iterations can be compared in one chart.

It also logs the checkpoint-vs-checkpoint breakdown (an agent against its own
older/newer snapshots and against other population members) in a detail table,
plus aggregate win rates vs the built-in policies.

Usage:
    uv run --no-sync scripts/training_v2/06_log_evaluation_to_wandb.py \
      --scores experiments/run-1000/scores.csv
"""

import argparse
import csv
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Keep in sync with `scripts.eval_gpu.HEURISTIC_NAMES` plus the
# `BetterHeuristics` participant. Importing eval_gpu would pull in torch and the
# battle SDK, which this cheap CSV sidecar should not require.
BUILTIN_OPPONENTS = (
    "random",
    "MaxBasePower",
    "SimpleHeuristics",
    "BetterHeuristics",
)

CSV_COLUMNS = (
    "format",
    "model_1",
    "model_2",
    "winrate",
    "variance",
    "nb_battles",
    "wins",
    "losses",
    "ties",
)

VS_HEURISTICS = "vs_heuristics"
VS_CHECKPOINTS = "vs_checkpoints"
VS_OWN_HISTORY = "vs_own_history"
VS_OWN_OLDER = "vs_own_older"
VS_OWN_NEWER = "vs_own_newer"
VS_OTHER_MEMBERS = "vs_other_members"

_LABEL_SANITIZE = re.compile(r"[^A-Za-z0-9_.-]+")


def sanitize_label(value: str) -> str:
    return _LABEL_SANITIZE.sub("_", value).strip("_") or "unknown"


@dataclass(frozen=True)
class Participant:
    """One side of an evaluation matchup, derived from its CSV label."""

    label: str
    member: str
    iteration: int | None
    fingerprint: str
    checkpoint: str | None

    @property
    def is_builtin(self) -> bool:
        return self.label in BUILTIN_OPPONENTS


@dataclass(frozen=True)
class ScoreRow:
    fmt: str
    model_1: str
    model_2: str
    nb_battles: int
    wins: int
    losses: int
    ties: int


@dataclass
class Tally:
    wins: int = 0
    losses: int = 0
    ties: int = 0

    @property
    def battles(self) -> int:
        return self.wins + self.losses + self.ties

    @property
    def score_sum(self) -> float:
        return self.wins + 0.5 * self.ties

    @property
    def winrate(self) -> float:
        if self.battles == 0:
            return 0.0
        return self.score_sum / self.battles

    @property
    def standard_error(self) -> float:
        if self.battles <= 1:
            return 0.0
        score_squared_sum = self.wins + 0.25 * self.ties
        mean = self.winrate
        numerator = score_squared_sum - self.battles * mean * mean
        variance = max(0.0, numerator / (self.battles - 1))
        return (variance / self.battles) ** 0.5

    def add(self, other: Tally) -> None:
        self.wins += other.wins
        self.losses += other.losses
        self.ties += other.ties


def root_path(value: Path) -> Path:
    return (
        (ROOT / value).resolve() if not value.is_absolute() else value.resolve()
    )


def parse_participant_label(label: str) -> Participant:
    path_part, _, fingerprint = label.partition("@")
    path = Path(path_part)
    iteration = None
    match = re.search(r"iteration_(\d+)$", path.stem)
    if match is not None:
        iteration = int(match.group(1))
    else:
        legacy = re.search(r"_(\d+)$", path.stem)
        if legacy is not None:
            iteration = int(legacy.group(1))
    if path.parent.name:
        member = path.parent.name
    else:
        member = path.stem
    checkpoint = str(path) if fingerprint else None
    return Participant(
        label=label,
        member=member,
        iteration=iteration,
        fingerprint=fingerprint,
        checkpoint=checkpoint,
    )


def load_score_rows(path: Path) -> list[ScoreRow]:
    if not path.is_file():
        raise FileNotFoundError(f"Scores CSV does not exist: {path}")

    rows: list[ScoreRow] = []
    with path.open("r", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"Scores CSV has no header: {path}")
        missing = [c for c in CSV_COLUMNS if c not in reader.fieldnames]
        if missing:
            raise ValueError(f"{path} is missing CSV columns: {missing}")
        for line, raw in enumerate(reader, start=2):
            try:
                battles = int(raw["nb_battles"])
                wins = int(raw["wins"])
                losses = int(raw["losses"])
                ties = int(raw["ties"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid integer on {path}:{line}") from error
            if battles <= 0:
                raise ValueError(f"Non-positive battles on {path}:{line}")
            if wins + losses + ties != battles:
                raise ValueError(
                    f"Inconsistent result on {path}:{line}: "
                    f"battles={battles} W/L/T={wins}/{losses}/{ties}"
                )
            rows.append(
                ScoreRow(
                    fmt=raw["format"],
                    model_1=raw["model_1"],
                    model_2=raw["model_2"],
                    nb_battles=battles,
                    wins=wins,
                    losses=losses,
                    ties=ties,
                )
            )
    return rows


@dataclass
class EvaluationSummary:
    """Per-checkpoint aggregate results extracted from a score CSV."""

    participants: dict[str, Participant] = field(default_factory=dict)
    # key: (label, opponent_name or aggregate name)
    tallies: dict[tuple[str, str], Tally] = field(default_factory=dict)
    # key: (label, opponent_label) for checkpoint-vs-checkpoint detail
    pairwise: dict[tuple[str, str], Tally] = field(default_factory=dict)

    def add(self, label: str, opponent: str, tally: Tally) -> None:
        self.tallies.setdefault((label, opponent), Tally()).add(tally)

    def add_pair(self, label: str, opponent: str, tally: Tally) -> None:
        self.pairwise.setdefault((label, opponent), Tally()).add(tally)

    def models(self) -> list[Participant]:
        return [
            participant
            for participant in self.participants.values()
            if not participant.is_builtin
        ]

    def tally(self, label: str, opponent: str) -> Tally | None:
        return self.tallies.get((label, opponent))

    def iterated_models(self) -> list[Participant]:
        return [
            participant
            for participant in self.models()
            if participant.iteration is not None
        ]

    def member_series_names(self) -> dict[str, str]:
        """Stable, collision-free series name per model label."""
        grouped: dict[tuple[str, int | None], list[Participant]] = defaultdict(
            list
        )
        for participant in self.iterated_models():
            grouped[(participant.member, participant.iteration)].append(
                participant
            )

        names: dict[str, str] = {}
        for (member, _iteration), participants in grouped.items():
            if len(participants) == 1:
                names[participants[0].label] = sanitize_label(member)
                continue
            for participant in participants:
                suffix = (participant.fingerprint or "x")[:6]
                names[participant.label] = sanitize_label(f"{member}_{suffix}")
        return names

    def history_rows(self) -> list[tuple[int, dict[str, float]]]:
        """One row per iteration, with one metric set per member series."""
        names = self.member_series_names()
        by_iteration: dict[int, dict[str, float]] = defaultdict(dict)

        for participant in self.iterated_models():
            if participant.iteration is None:
                continue
            series = names[participant.label]
            row = by_iteration[participant.iteration]

            total_battles = 0
            for opponent in BUILTIN_OPPONENTS:
                tally = self.tally(participant.label, opponent)
                if tally is None or tally.battles == 0:
                    continue
                total_battles += tally.battles
                row[f"eval/{series}/win_rate_vs_{opponent}"] = tally.winrate
                row[f"eval/{series}/std_error_vs_{opponent}"] = (
                    tally.standard_error
                )

            heuristics = self.tally(participant.label, VS_HEURISTICS)
            if heuristics is not None and heuristics.battles > 0:
                row[f"eval/{series}/win_rate_vs_heuristics"] = (
                    heuristics.winrate
                )
                row[f"eval/{series}/std_error_win_rate_vs_heuristics"] = (
                    heuristics.standard_error
                )

            checkpoints = self.tally(participant.label, VS_CHECKPOINTS)
            if checkpoints is not None and checkpoints.battles > 0:
                total_battles += checkpoints.battles
                row[f"eval/{series}/win_rate_vs_checkpoints"] = (
                    checkpoints.winrate
                )
                row[f"eval/{series}/std_error_win_rate_vs_checkpoints"] = (
                    checkpoints.standard_error
                )

            for aggregate, metric in (
                (VS_OWN_HISTORY, "win_rate_vs_own_history"),
                (VS_OWN_OLDER, "win_rate_vs_own_older"),
                (VS_OWN_NEWER, "win_rate_vs_own_newer"),
                (VS_OTHER_MEMBERS, "win_rate_vs_other_members"),
            ):
                tally = self.tally(participant.label, aggregate)
                if tally is None or tally.battles == 0:
                    continue
                row[f"eval/{series}/{metric}"] = tally.winrate
                row[f"eval/{series}/std_error_{metric}"] = tally.standard_error

            row[f"eval/{series}/battles"] = float(total_battles)

        return sorted(by_iteration.items())

    def detail_rows(self) -> list[list[object]]:
        rows: list[list[object]] = []
        names = self.member_series_names()
        participants = {p.label: p for p in self.models()}
        for participant in self.models():
            series = names.get(participant.label, participant.member)
            entries: list[tuple[str, str, Tally, Participant | None]] = []
            for opponent in BUILTIN_OPPONENTS:
                tally = self.tally(participant.label, opponent)
                if tally is not None and tally.battles:
                    entries.append(("builtin", opponent, tally, None))
            for aggregate in (
                VS_HEURISTICS,
                VS_CHECKPOINTS,
                VS_OWN_HISTORY,
                VS_OWN_OLDER,
                VS_OWN_NEWER,
                VS_OTHER_MEMBERS,
            ):
                tally = self.tally(participant.label, aggregate)
                if tally is not None and tally.battles:
                    entries.append(("aggregate", aggregate, tally, None))
            for (label, opponent_label), tally in sorted(self.pairwise.items()):
                if label != participant.label or tally.battles == 0:
                    continue
                opponent_participant = participants.get(opponent_label)
                opponent_series = names.get(
                    opponent_label,
                    opponent_participant.member
                    if opponent_participant
                    else opponent_label,
                )
                opponent_display = opponent_series
                if opponent_participant and opponent_participant.iteration:
                    opponent_display = (
                        f"{opponent_series}@{opponent_participant.iteration}"
                    )
                entries.append(
                    (
                        "checkpoint",
                        opponent_display,
                        tally,
                        opponent_participant,
                    )
                )
            for kind, opponent, tally, opponent_participant in entries:
                rows.append(
                    [
                        series,
                        participant.member,
                        participant.iteration,
                        participant.fingerprint,
                        kind,
                        opponent,
                        tally.battles,
                        tally.winrate,
                        tally.standard_error,
                        participant.checkpoint,
                        opponent_participant.member
                        if opponent_participant
                        else None,
                        opponent_participant.iteration
                        if opponent_participant
                        else None,
                        opponent_participant.checkpoint
                        if opponent_participant
                        else None,
                    ]
                )
        return rows


def summarize(rows: list[ScoreRow]) -> EvaluationSummary:
    summary = EvaluationSummary()

    for row in rows:
        if row.model_1 == row.model_2:
            continue

        first = parse_participant_label(row.model_1)
        second = parse_participant_label(row.model_2)
        summary.participants.setdefault(first.label, first)
        summary.participants.setdefault(second.label, second)

        if first.is_builtin and second.is_builtin:
            continue

        first_tally = Tally(wins=row.wins, losses=row.losses, ties=row.ties)
        second_tally = Tally(wins=row.losses, losses=row.wins, ties=row.ties)

        def classify(
            model: Participant, opponent: Participant, tally: Tally
        ) -> None:
            if opponent.is_builtin:
                summary.add(model.label, opponent.label, tally)
                summary.add(model.label, VS_HEURISTICS, tally)
                return
            summary.add(model.label, VS_CHECKPOINTS, tally)
            summary.add_pair(model.label, opponent.label, tally)
            if model.member == opponent.member:
                summary.add(model.label, VS_OWN_HISTORY, tally)
                if (
                    model.iteration is not None
                    and opponent.iteration is not None
                ):
                    if opponent.iteration < model.iteration:
                        summary.add(model.label, VS_OWN_OLDER, tally)
                    elif opponent.iteration > model.iteration:
                        summary.add(model.label, VS_OWN_NEWER, tally)
            else:
                summary.add(model.label, VS_OTHER_MEMBERS, tally)

        if not first.is_builtin:
            classify(first, second, first_tally)
        if not second.is_builtin:
            classify(second, first, second_tally)

    return summary


def format_text_summary(summary: EvaluationSummary) -> str:
    names = summary.member_series_names()
    models = summary.models()
    lines = [f"Checkpoints: {len(models)}"]
    lines.append(
        f"{'series':24s} {'step':>6s} {'vs_heur':>8s} {'vs_ckpts':>8s} "
        f"{'own_hist':>8s} {'other':>8s} {'battles':>8s}"
    )
    iterated = sorted(
        summary.iterated_models(),
        key=lambda p: (p.iteration or 0, names[p.label]),
    )
    for participant in iterated:
        series = names[participant.label]
        heuristics = summary.tally(participant.label, VS_HEURISTICS)
        checkpoints = summary.tally(participant.label, VS_CHECKPOINTS)
        own_history = summary.tally(participant.label, VS_OWN_HISTORY)
        other_members = summary.tally(participant.label, VS_OTHER_MEMBERS)
        battles = (heuristics.battles if heuristics else 0) + (
            checkpoints.battles if checkpoints else 0
        )
        heur_text = f"{heuristics.winrate:.3f}" if heuristics else "n/a"
        ckpt_text = f"{checkpoints.winrate:.3f}" if checkpoints else "n/a"
        own_text = f"{own_history.winrate:.3f}" if own_history else "n/a"
        other_text = f"{other_members.winrate:.3f}" if other_members else "n/a"
        lines.append(
            f"{series:24s} {participant.iteration!s:>6s} {heur_text:>8s} "
            f"{ckpt_text:>8s} {own_text:>8s} {other_text:>8s} "
            f"{battles:>8d}"
        )
    return "\n".join(lines)


def default_run_name(scores: Path) -> str:
    if scores.stem == "scores":
        base = f"eval-{scores.parent.name}"
    else:
        base = f"eval-{scores.stem}"
    return sanitize_label(base)


def log_to_wandb(
    *, summary: EvaluationSummary, scores: Path, args: argparse.Namespace
) -> None:
    import wandb

    run_name = args.wandb_name or default_run_name(scores)
    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=run_name,
        group=args.wandb_group,
        config={
            "scores": str(scores),
            "checkpoints": len(summary.models()),
            "members": sorted(
                {participant.member for participant in summary.models()}
            ),
            "iterations": sorted(
                {
                    participant.iteration
                    for participant in summary.iterated_models()
                }
            ),
        },
    )
    wandb.define_metric("iteration")
    history = summary.history_rows()
    # The self-hosted server does not expand metric globs (a bare
    # `define_metric("eval/*", step_metric="iteration")` is stored but
    # ignored), so every scalar must be registered explicitly to get the
    # iteration x-axis in charts.
    metric_names = sorted({key for _, metrics in history for key in metrics})
    for metric_name in metric_names:
        wandb.define_metric(metric_name, step_metric="iteration")

    detail_columns = [
        "series",
        "member",
        "iteration",
        "fingerprint",
        "opponent_kind",
        "opponent",
        "battles",
        "winrate",
        "standard_error",
        "checkpoint",
        "opponent_member",
        "opponent_iteration",
        "opponent_checkpoint",
    ]
    detail_table = wandb.Table(
        columns=detail_columns, data=summary.detail_rows()
    )

    for index, (iteration, metrics) in enumerate(history):
        payload: dict[str, object] = {"iteration": iteration, **metrics}
        if index == len(history) - 1:
            payload["evaluation/details"] = detail_table
        # Log with the population iteration as the W&B step as well, so the
        # default `_step` axis matches the iteration even if the server ignores
        # the custom step metric.
        wandb.log(payload, step=iteration)
    if not history:
        wandb.log({"evaluation/details": detail_table}, step=0)
    print(f"Logged evaluation to W&B run {run.id} ({run.name})")


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read a stage-5 evaluation CSV and log per-checkpoint win rates to "
            "W&B. Charts use population iteration as the x-axis so snapshots "
            "taken every N iterations compare directly."
        )
    )
    parser.add_argument(
        "--scores",
        type=Path,
        required=True,
        help="Score CSV produced by eval_gpu.py / 05_evaluate_population.py",
    )
    parser.add_argument("--wandb-project", default="ai-cif")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument(
        "--wandb-name",
        default=None,
        help="W&B run name (default: eval-<scores directory>)",
    )
    parser.add_argument("--wandb-group", default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the summary without logging to W&B",
    )
    args = parser.parse_args()

    args.scores = root_path(args.scores)
    if not args.scores.is_file():
        parser.error(f"scores CSV does not exist: {args.scores}")
    return args


def main() -> None:
    args = parse_args()
    rows = load_score_rows(args.scores)
    summary = summarize(rows)
    if not summary.models():
        raise SystemExit("No neural checkpoints found in the score CSV")
    print(format_text_summary(summary))
    if args.dry_run:
        return
    log_to_wandb(summary=summary, scores=args.scores, args=args)


if __name__ == "__main__":
    main()
