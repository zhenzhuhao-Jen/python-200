from prefect import task
# -------- Part 1: Warmup ------------
# Prefect Orchestration
# Prefect Question 1

#  the difference between a @task and a @flow in Prefect:
# Prefect organizes work into two building blocks. A task is a single, focused unit of work — loading data, calling an API, writing to a database.
# A flow is the orchestrator that calls tasks in order and manages the run as a whole. 
# I wouldn't decorate the helper function with @task. Because it's deterministic code task with no I/O or transient failure modes, so @task orchestration overhead isn't needed.


# Prefect Question 2
# Write just the decorator line for a task named call_api that retries up to 3 times with a 30-second delay between attempts.
@task(retries=3, retry_delay_seconds=30)
def call_api():
    ...

# Prefect Question 3
# If a task fails, it shows in Failed state (red). Click the failed task and open the Logs tab to find the exception traceback.
# Tasks that completed successfully remain green, so you can see exactly where in the pipeline the failure occurred without re-running the whole thing.


# ---- Production Patterns ---

# Production Question 1
# In case of errors happen, raise_for_status() propagates immediately:
# Prefect marks the task as Failed; The error appears clearly in the logs; Downstream tasks do not run; The bad data never gets written
# writing if response.status_code != 200: print("error"), if the API returns a 404 or 500, the pipeline continues with an empty or malformed response.
# That can lead to corrupted downstream data, misleading results, or a pipeline that appears successful even though the data is wrong.


# Production Question 2
# what does upsert protect you from in this scenario, and what would happen if you had used plain insert instead?
# The upsert would prevent duplicating records if re-run the pipeline. If use "insert" instead, there would be duplicated records that require fix.

# Production Question 3
from prefect.logging import get_run_logger

@task
def load_enriched(enrichment_records: list) -> None:
    logger = get_run_logger()
    logger.info(f"Upserting {len(enrichment_records)} enrichment records")


# Production Question 4

# the incremental processing check in the transform task makes sure the data that was already transformed won't be transformed again. 
# If you removed it and the pipeline ran the ML and LLM steps on all 365 records every time, the practical consequences are extra API costs.