

# ML vs. LLM in Pipelines

# ML/LLM Question 1
# explain the difference between what the ML classifier produces and what the LLM produces in this week's pipeline.
#A: Ml produces binary output, while LLM produces natural human like languages.
#.  ML was trained on structured data to predict numeric value or categorical classification. LLM was trained on large amount of text to generate human like languages.
#   if they were swapped, It will cost more money and time to run LLM on structured data output. And ML would fail at generating human like languages.


# ML/LLM Question 2
#whether you would use a trained ML model, an LLM, or deterministic code, and why:

# 1. Converting a date string like "2023-07-04" to day-of-week
#    ML model, because the date and days of week are structured data could be easily trained with ML model.

# 2. Classifying a job posting as "entry-level", "mid-level", or "senior" based on freeform text
#    LLM model, LLM was trained with massive texts, so it understands better on freeform text.

# 3. Predicting customer churn given 15 numeric features and a labeled training dataset
#.   ML model, 15 numeric features and a labeled training dataset are structued data, and it wants prediction of customer churn which is structured output,

# 4. Normalizing inconsistent city names ("NYC", "New York City", "New York, NY") to a canonical form
#.   LLM model, with LLM's language understanding, it'll do a great job normalizing irregular inputs.

# 5. Summing a column of revenue figures
#   deterministic code, this task could be done in a simple line of code, no need for models.



# ML/LLM Question 3
# what is incremental processing, and why is it important for this pipeline? 
# incremental processing is a load pattern — the pipeline advances forward without redoing completed work.
# for this pipeline, there is no reason to re-run inference on records that have already processed.

# What would happen — in terms of cost and data correctness — if the transform script re-processed all 365 records every time it ran?
# With re-processing all 365 records every time it ran, there'd be more API calls and longer processing time which cause extra cost. in term of correctness,
# I don't think re-running the pipeline affect the correctness of the output.



# Prompt Design

# Prompt Question 1
# SYSTEM_PROMPT :
#   "You are writing a two-sentence running recommendation for a daily weather summary app. "
#   "You will receive weather conditions for a single day and a machine learning prediction "
#   "about whether the day is good for running. "
#   "the first sentence states the prediction and the second sentence explains the reasoning. Be direct, practical, and specific to the conditions. "
#   "Do not use bullet points, headers, or phrases like 'Based on the data'."

# what would you need to change in the validation logic to accommodate two sentences instead of one?
# In the validation logic, we need to change the function where the len(sentence) > 2 to len(sentence) > 3.


# Prompt Question 2 
import time


def call_with_retry(client, messages, max_retries=3):
    
    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",  # or the model used in your course
                messages=messages,
            )
            return response
        except Exception as e:
            if attempt < max_retries:
                print(f"Attempt {attempt + 1} failed ({e}). Retrying in 2 seconds...")
                time.sleep(2)
            else:
                print(f"All {max_retries + 1} attempts failed ({e}).")

    return None
# When to use in a production pipeline:
# Use this in automated batch or scheduled pipelines (for example, classifying
# or summarizing hundreds of records) where temporary network glitches,
# timeouts, or rate limits happen occasionally. Retrying with a short pause
# prevents a single blip from failing the whole run, and returning None lets
# the pipeline log the failed record and continue processing the rest.

    
    