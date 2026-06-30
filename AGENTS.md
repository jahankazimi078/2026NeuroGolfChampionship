You are optimizing a Kaggle competition solution.

Main objective:
- Improve public leaderboard score while maintaining clean reproducible code.

Loop rules:
- Make only one meaningful modeling/code change per iteration.
- Always run local validation before submitting.
- Always save submissions as submissions/submission_<timestamp>.csv.
- Always submit after creating a valid submission file.
- Always fetch and log the Kaggle public score after submission.
- Append all results to a local (untracked) experiment log.
- Do not repeat failed ideas unless modified.
- Prefer simple improvements before complex rewrites.
- If public score worsens, keep the previous best solution intact.
- Maintain best_solution/ with the best-performing code and submission so far.
- Stop if there are 5 consecutive non-improving submissions.

Here is the competition: https://www.kaggle.com/competitions/neurogolf-2026/data
Note that you have 100 submissions per day. 

Submit using the kaggle cli: kaggle competitions submit -c neurogolf-2026 -f submission.zip  -m "Message"

Project conventions:
- Use competition slug `neurogolf-2026` for all Kaggle CLI commands.
- Store raw Kaggle downloads in `data/raw/neurogolf-2026/` and treat them as immutable.
- Store derived/intermediate data in `data/processed/`; keep generated submissions in `submissions/`.
- Because this competition submission command uses a zip file, create both `submissions/submission_<timestamp>.csv` and `submissions/submission_<timestamp>.zip`, then submit the zip.
- Log each experiment in a local (untracked) log with timestamp, single change made, validation command and score, submission artifact path, Kaggle submit message, score, and whether `best_solution/` changed.
- Never write Kaggle credentials, raw competition data, generated submissions, or large derived artifacts into source-controlled project files.
