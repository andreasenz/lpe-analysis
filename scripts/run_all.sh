#!/bin/bash
# Submit all experiments to SLURM in the correct order.
# Exp 2/6 depend on Exp 1/5 finishing first — use --dependency.
# Exp D (scatter) is a post-processing figure that reads exp_a + exp7 results.

set -e
SCRIPTS="$(dirname "$0")"

mkdir -p logs

# Wave 1: fully independent
JID1=$(sbatch --parsable "$SCRIPTS/submit_exp1.sh")
JID3=$(sbatch --parsable "$SCRIPTS/submit_exp3.sh")
JID4=$(sbatch --parsable "$SCRIPTS/submit_exp4.sh")
JID5=$(sbatch --parsable "$SCRIPTS/submit_exp5.sh")
JID7=$(sbatch --parsable "$SCRIPTS/submit_exp7.sh")
JIDA=$(sbatch --parsable "$SCRIPTS/submit_exp_a.sh")   # Exp A: position regression (fast, CPU)
JIDC=$(sbatch --parsable "$SCRIPTS/submit_exp_c.sh")   # Exp C: skip-position attack

echo "Wave 1 submitted:"
echo "  exp1=$JID1  exp3=$JID3  exp4=$JID4  exp5=$JID5  exp7=$JID7"
echo "  exp_a=$JIDA  exp_c=$JIDC"

# Wave 2: depends on exp1 / exp5 completing
JID2=$(sbatch --parsable --dependency=afterok:$JID1 "$SCRIPTS/submit_exp2.sh")
JID6=$(sbatch --parsable --dependency=afterok:$JID5 "$SCRIPTS/submit_exp6.sh")

echo "Wave 2 submitted: exp2=$JID2 (after $JID1)  exp6=$JID6 (after $JID5)"
echo ""
echo "Monitor with: squeue -u \$USER"
echo "After all complete, run: python analysis/plot_paper.py"
echo "(Fig 5 / Exp D scatter reads exp_a + exp7 results automatically)"
