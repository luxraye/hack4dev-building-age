#!/bin/bash
# wait until team/final/job1.py has finished (its log ends with DONE), then run the full active-selection experiment
cd /home/participant-f1/.h4d/S
while ! grep -q DONE /home/participant-f1/.h4d/final/job1.log; do sleep 30; done
echo "job1 done, starting $(date)"
/shared/venv/bin/python -u active.py --trials 10
