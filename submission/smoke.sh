# smoke test + full run as executed on the hub (python = /shared/venv/bin/python)
cd /home/participant-f1/.h4d/submission
/shared/venv/bin/python -u run_all.py --trials 2 --shots 5,25,200 --no_cv --tag smoke > smoke.log 2>&1
/shared/venv/bin/python -u stage2_amsterdam.py --n 25 --inductive >> smoke.log 2>&1
/shared/venv/bin/python -u stage2_amsterdam.py --n 5 --selection representative --pool test >> smoke.log 2>&1
echo SMOKE_DONE >> smoke.log
/shared/venv/bin/python -u run_all.py > full_run.log 2>&1
