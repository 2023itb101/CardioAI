# Baseline heartbeat pipelines

Run `.\.venv\Scripts\python.exe train_models.py --smoke` and then
`.\.venv\Scripts\python.exe train_models.py` from the repository root.
The existing dataset exports are required; the signal-processing pipeline is
not rerun. Full-run pipelines and `model_metadata.json` are written here;
the training-only smoke writes to `smoke/`.

`selected_model.joblib` is the configuration chosen using training patient-grouped
cross-validation alone. The complete schema guard, median imputer, optional
standardizer and classifier are persisted together. Supply a Pandas DataFrame
containing only the 21 features in their recorded order. For exported heartbeat
tables, use `src.model_training.select_features` to select the explicit allowlist.

Fitted Joblib files are generated locally and ignored by Git. Metadata records
software versions, input/model hashes, parameters, features and evaluation.
Reload only trusted artifacts in a compatible software environment. The saved
models perform offline classification of eligible matched heartbeat windows;
they are not diagnostic tools or future cardiovascular risk predictors.
