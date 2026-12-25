"""Log a finished evaluation CSV (stage 5) to W&B.

`scripts.eval_gpu` / `05_evaluate_population.py` stay W&B-free and resumable:
their only output is the score CSV. This sidecar reads that CSV and publishes
it to W&B, with per-checkpoint series indexed by population iteration so
snapshots taken every N iterations can be compared in one chart.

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
    # key: (label, opponent_name or VS_HEURISTICS/VS_CHECKPOINTS)
    tallies: dict[tuple[str, str], Tally] = field(default_factory=dict)

    def add(self, label: str, opponent: str, tally: Tally) -> None:
        self.tallies.setdefault((label, opponent), Tally()).add(tally)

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
                total_battles += heuristics.battles
                row[f"eval/{series}/win_rate_vs_heuristics"] = (
                    heuristics.winrate
                )

            checkpoints = self.tally(participant.label, VS_CHECKPOINTS)
            if checkpoints is not None and checkpoints.battles > 0:
                row[f"eval/{series}/win_rate_vs_checkpoints"] = (
                    checkpoints.winrate
                )

            row[f"eval/{series}/battles"] = float(total_battles)

        return sorted(by_iteration.items())

    def detail_rows(self) -> list[list[object]]:
        rows: list[list[object]] = []
        names = self.member_series_names()
        for participant in self.models():
            series = names.get(participant.label, participant.member)
            entries: list[tuple[str, str, Tally]] = []
            for opponent in BUILTIN_OPPONENTS:
                tally = self.tally(participant.label, opponent)
                if tally is not None and tally.battles:
                    entries.append(("builtin", opponent, tally))
            for aggregate in (VS_HEURISTICS, VS_CHECKPOINTS):
                tally = self.tally(participant.label, aggregate)
                if tally is not None and tally.battles:
                    entries.append(("aggregate", aggregate, tally))
            for kind, opponent, tally in entries:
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

        if not first.is_builtin:
            if second.is_builtin:
                summary.add(first.label, second.label, first_tally)
                summary.add(first.label, VS_HEURISTICS, first_tally)
            else:
                summary.add(first.label, VS_CHECKPOINTS, first_tally)

        if not second.is_builtin:
            if first.is_builtin:
                summary.add(second.label, first.label, second_tally)
                summary.add(second.label, VS_HEURISTICS, second_tally)
            else:
                summary.add(second.label, VS_CHECKPOINTS, second_tally)

    return summary


def format_text_summary(summary: EvaluationSummary) -> str:
    names = summary.member_series_names()
    models = summary.models()
    lines = [f"Checkpoints: {len(models)}"]
    lines.append(
        f"{'series':24s} {'step':>6s} {'vs_heur':>8s} {'vs_ckpts':>8s} "
        f"{'battles':>8s}"
    )
    iterated = sorted(
        summary.iterated_models(),
        key=lambda p: (p.iteration or 0, names[p.label]),
    )
    for participant in iterated:
        series = names[participant.label]
        heuristics = summary.tally(participant.label, VS_HEURISTICS)
        checkpoints = summary.tally(participant.label, VS_CHECKPOINTS)
        battles = (heuristics.battles if heuristics else 0) + (
            checkpoints.battles if checkpoints else 0
        )
        heur_text = f"{heuristics.winrate:.3f}" if heuristics else "n/a"
        ckpt_text = f"{checkpoints.winrate:.3f}" if checkpoints else "n/a"
        lines.append(
            f"{series:24s} {participant.iteration!s:>6s} {heur_text:>8s} "
            f"{ckpt_text:>8s} {battles:>8d}"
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
    wandb.define_metric("eval/*", step_metric="iteration")

    history = summary.history_rows()
    for iteration, metrics in history:
        wandb.log({"iteration": iteration, **metrics})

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
    ]
    detail_table = wandb.Table(
        columns=detail_columns, data=summary.detail_rows()
    )

    final_iteration = history[-1][0] if history else 0
    wandb.log(
        {"iteration": final_iteration, "evaluation/details": detail_table}
    )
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
