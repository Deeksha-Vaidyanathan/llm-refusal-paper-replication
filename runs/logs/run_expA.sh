cd /Users/deekshavaidyanathan/Downloads/llm-refusal-paper-replication
PYTHONUNBUFFERED=1 /opt/homebrew/bin/uv run python scripts/expA_data_size.py >> runs/logs/expA.log 2>&1
PYTHONUNBUFFERED=1 /opt/homebrew/bin/uv run python scripts/03_safety_judge.py --glob 'expA/*/harmful_ablate.json' >> runs/logs/judge_exp.log 2>&1
echo CHAIN2_DONE >> runs/logs/judge_exp.log
