#!/usr/bin/env bash
# arXiv 2603.14694 (Mouradi & Kshirsagar), their best configuration, classification only.
#
#   bash scripts/run_paper2.sh --plan
#   nohup caffeinate -i bash scripts/run_paper2.sh > logs/paper2.log 2>&1 &
#
# Their best is "Two-Stage Ensemble + RGB + Unsharp + DA", macro-F1 0.5552 on Ida-BD.
# Ported here:
#   unsharp-masked RGB   U = I + a(I - G_s * I), deterministic, train AND eval
#   supervised DA        SEQUENTIAL: train on source, then fine-tune on labelled target
# Not ported, and out of scope for building-crop classification:
#   the stage-1 localisation model, and the 12-model xView2 ensemble (4 archs x 3 seeds).
# Our numbers are therefore NOT comparable to their 0.5552 - they score whole-image
# segmentation on the xView2 metric. This measures their approach on our data.
#
# Two runs, in order:
#   src_unsharp        stage 1: source only, unsharp            (the init for stage 2)
#   finetune_unsharp   stage 2: fine-tune on labelled target    <- the paper's method
#
# finetune_unsharp READS THE TARGET LABELS. It is a ceiling, never a row in the UDA table.

set -u
SEED="${SEED:-3}"
EPOCHS="${EPOCHS:-25}"
UNSHARP="${UNSHARP:-1.0}"
EXTRA="${EXTRA:-}"
PLAN_ONLY=0
[ "${1:-}" = "--plan" ] && PLAN_ONLY=1

mkdir -p logs
[ -f "crops/wind_64/manifest.csv" ] || { echo "crops/wind_64/manifest.csv not found"; exit 1; }
[ -f "configs/finetune.yaml" ] || { echo "configs/finetune.yaml missing"; exit 1; }

echo "seed $SEED, $EPOCHS epochs, unsharp amount $UNSHARP"
printf "%-22s %-10s %6s\n" "run group" "stage" "est"
printf "%-22s %-10s %6s\n" "src_unsharp" "source" "27m"
printf "%-22s %-10s %6s\n" "finetune_unsharp" "finetune" "35m"
echo
echo "estimated total: 1h 02m"
[ "$PLAN_ONLY" = "1" ] && { echo; echo "--plan given, nothing was run."; exit 0; }

run () {   # group, config, extras..., log
    local group="$1" cfg="$2"; shift 2
    local log="logs/${group}_seed${SEED}.log"
    if compgen -G "runs/${group}/seed${SEED}_*/metrics.json" >/dev/null; then
        echo "--- $group   already finished, skipping"; return 0
    fi
    echo "--- $group   started $(date '+%a %H:%M:%S')   -> $log"
    # shellcheck disable=SC2086
    PYTHONUNBUFFERED=1 python -m src.train --config "configs/${cfg}.yaml" --set \
        run.seed="$SEED" optim.epochs="$EPOCHS" optim.early_stop=0 run.group="$group" \
        log.progress=false "$@" $EXTRA > "$log" 2>&1 \
      && echo "    done   $(grep -m1 'best macro_f1' "$log" || true)" \
      || { echo "    FAILED - last lines:"; tail -5 "$log" | sed 's/^/      /'; return 1; }
}

echo; echo "started : $(date)"

run src_unsharp baseline "data.unsharp=${UNSHARP}" || exit 1

CK=$(ls -dt runs/src_unsharp/seed${SEED}_*/best.pt 2>/dev/null | head -1)
[ -n "$CK" ] || { echo "no stage-1 checkpoint under runs/src_unsharp/"; exit 1; }
echo "    stage-2 init: $CK"

run finetune_unsharp finetune "data.unsharp=${UNSHARP}" "model.init_from=$CK"

echo; echo "finished: $(date)"
echo
python scripts/summarize.py 2>/dev/null || true
