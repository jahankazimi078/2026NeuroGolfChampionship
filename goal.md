Objective: Improve this Kaggle competition solution using the daily submission budget wisely.
Before starting:
- Identify the competition slug from the project files or ask me if missing.
- Read experiments.md if it exists.
- Find the current best public score.
- Confirm the competition allows 100 submissions per day.
Loop:
1. Make one focused improvement.
2. Run local validation.
3. Create a valid submission CSV.
4. Submit to Kaggle.
5. Fetch the public score.
6. Append the change, local score, public score, and filename to experiments.md.
7. Keep the best-performing version in best_solution/.
8. Use the 100 daily submissions wisely by avoiding duplicate ideas, broken submissions, and changes that are unlikely to improve the score.
- There are 10 consecutive submissions with no improvement and the next step should be reconsidered before continuing, or
- A technical issue prevents valid submissions.
Important:
- Do not stop after only one public score improvement.
- Continue searching for further improvements until the stopping rules are met.
- Never delete or overwrite the current best solution.
- Keep every submission file in submissions/.