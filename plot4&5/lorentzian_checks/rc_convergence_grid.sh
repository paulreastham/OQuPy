#!/bin/zsh
# Run rc_reset_check.py over a grid of (levels dkmax dt_scale epsrel pre_time).
# Each run logs to logs/grid_<config>.log; one-line results go to
# logs/grid_summary.log. Pass configs as quoted arguments to override the grid:
#   ./rc_convergence_grid.sh "3 100 1 1e-7 3" "4 100 1 1e-7 3"
cd "${0:A:h}"
PY=${PYTHON:-python}
mkdir -p logs
configs=("$@")
(( ${#configs} )) || configs=("3 50 2 3e-8 3" "3 100 1 1e-7 3" \
                              "3 100 1 3e-8 3" "3 200 0.5 1e-7 3")
for cfg in $configs; do
  tag=${cfg// /_}
  start=$(date +%s)
  $PY -W ignore rc_reset_check.py ${=cfg} > logs/grid_$tag.log 2>&1
  echo "[$tag] exit $? after $(( $(date +%s) - start ))s:" \
       "$(grep '^levels' logs/grid_$tag.log)" >> logs/grid_summary.log
done
echo "ALL DONE" >> logs/grid_summary.log
