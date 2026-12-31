#!/usr/bin/env bash
# Four independent PPO runs from the same reward-matched critic warmup.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
if [[ $# -eq 0 || $1 == --help ]]; then
    echo "Usage: $0 ranger-PREFIX [reward_key=value ...]"
    echo "Env: RANGER_STEPS=300 RANGER_WARMUP_BATTLES=5000 RANGER_EVAL_BATTLES=1000 RANGER_INPUT=checkpoints/bc-v3/best.pt"
    exit 0
fi
prefix=$1
shift
reward=("$@")
steps=${RANGER_STEPS:-300}
warmup_battles=${RANGER_WARMUP_BATTLES:-5000}
eval_battles=${RANGER_EVAL_BATTLES:-1000}
input=${RANGER_INPUT:-checkpoints/bc-v3/best.pt}

if [[ ! $prefix =~ ^ranger-[[:alnum:]_-]+$ ]]; then
    echo "Use a unique ranger- prefix (letters, digits, underscores, hyphens)." >&2
    exit 2
fi
for count in "$steps" "$warmup_battles" "$eval_battles"; do
    if [[ ! $count =~ ^[1-9][0-9]*$ ]]; then
        echo "Battle and step counts must be positive integers." >&2
        exit 2
    fi
done
if (( steps % 10 != 0 )); then
    echo "RANGER_STEPS must be a multiple of 10." >&2
    exit 2
fi
[[ -f $input ]] || { echo "Missing input: $input" >&2; exit 2; }
for assignment in "${reward[@]}"; do
    [[ $assignment == *=* && $assignment != -* ]] || {
        echo "Reward overrides must be KEY=VALUE: $assignment" >&2
        exit 2
    }
done

out="experiments/$prefix"
warm="checkpoints/$prefix-initial-1/iteration_01000.pt"
last=$((1000 + steps))
printf -v iteration '%05d' "$last"
scripts=scripts/training_v3
mkdir -p "$out"

# Reuse a completed warmup only when the exact experiment settings match.
# The flock also prevents two invocations from sharing a checkpoint prefix.
exec 9>"$out/.lock"
flock -n 9 || { echo "Experiment already running: $prefix" >&2; exit 1; }
input_hash=$(sha256sum "$input")
config=$(printf '%q ' "$input_hash" "$steps" "$warmup_battles" "$eval_battles" "${reward[@]}")
if [[ -f $out/config.txt ]]; then
    [[ $(cat "$out/config.txt") == "$config" ]] || {
        echo "Settings changed: use a new prefix." >&2
        exit 2
    }
else
    if [[ -e $warm ]]; then
        echo "Existing warmup without matching experiment config." >&2
        exit 2
    fi
    for variant in 256-e2 256-e4 128-e2 128-e4; do
        if [[ -e checkpoints/$prefix-$variant || -e checkpoints/$prefix-$variant-1 ]]; then
            echo "Existing checkpoints without matching experiment config." >&2
            exit 2
        fi
    done
    printf '%s\n' "$config" > "$out/config.txt"
fi

run() {
    printf '\n> '
    printf '%q ' "$@"
    printf '\n'
    time "$@"
}

if [[ ! -f $warm ]]; then
    run uv run --no-sync "$scripts/03_warm_oracle_critic.py" \
        --input "$input" --output "$warm" --battles "$warmup_battles" \
        --team-seed 42 --set-reward "${reward[@]}"
fi

checkpoints=(--checkpoint "$warm")
for variant in 256-e2 256-e4 128-e2 128-e4; do
    battles=${variant%-e*}
    epochs=${variant##*-e}
    name="$prefix-$variant"
    checkpoint="checkpoints/$name-1/iteration_$iteration.pt"
    if [[ ! -f $out/$variant.done ]]; then
        run uv run --no-sync "$scripts/04_train_population.py" \
            --population-prefix "$name" --wandb-group "$prefix" \
            --initial-weights "$warm" --population-size 1 \
            --historical-pool-size 3 --steps-per-round 10 \
            --last-step "$last" --max-recovery-blocks 0 \
            --set-training rollout_battles="$battles" team_seed=42 eval_interval=100 \
            --set-ppo epochs="$epochs" --set-reward "${reward[@]}"
        [[ -f $checkpoint ]] || { echo "Missing final checkpoint: $checkpoint" >&2; exit 1; }
        touch "$out/$variant.done"
    fi
    [[ -f $checkpoint ]] || { echo "Missing final checkpoint: $checkpoint" >&2; exit 1; }
    checkpoints+=(--checkpoint "$checkpoint")
done

run uv run --no-sync "$scripts/05_evaluate_population.py" \
    "${checkpoints[@]}" --scores "$out/scores.csv" \
    --battles "$eval_battles" --team-seed 42
echo "Finished. Scores: $out/scores.csv"
