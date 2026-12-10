# Video link:
# https://youtu.be/PGs26xmqRNY

import os
from dotenv import load_dotenv
from supabase import create_client
from openai import OpenAI
from weather_model import WeatherClassifier
from prefect import task, flow


load_dotenv()
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))
openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

# Load the Week 4 component
classifier = WeatherClassifier("assignments_10/models/weather_classifier.pkl")

SYSTEM_PROMPT = (
    "You are writing a one-sentence running recommendation for a daily weather summary app. "
    "You will receive weather conditions for a single day and a machine learning prediction "
    "about whether the day is good for running. The days were classified based on the following constraints:"
    "temperature_2m_max: 7 to 26 C, temperature_2m_min: >= 0 C, precipitation_sum: < 3 mm, wind_speed_10m_max: < 30 km/h."
    "Write exactly one sentence — direct, practical, and specific to the conditions. "
    "Do not use bullet points, headers, or phrases like 'Based on the data'."
)

# Step 1: Incremental Read
# Fetch all rows from weather_raw. Fetch all dates already present in weather_enriched. Determine which records still need processing.

# The read task fetches the new records, applying the incremental check from the ML lesson:
@task
def read_new_records():
    raw_rows = supabase.table("weather_raw").select("*").execute().data
    already_done = {r["date"] for r in supabase.table("weather_enriched").select("date").execute().data}
    to_classify = [row for row in raw_rows if row["date"] not in already_done]
    print(f"Fetched {len(raw_rows)} rows from weather_raw, {len(already_done)} records are already enriched. {len(to_classify)} records will be processed in this run.")

    return to_classify
   


# Step 2: ML Transform
# The classify task runs the WeatherClassifier component and builds the enrichment records:
@task
def classify(records):
    predictions = classifier.predict(records)

    # Print a summary of the predictions: how many days were classified as good, and what is the confidence range?
    good = sum(1 for p in predictions if p.label == "good")
    confidences = [p.probability for p in predictions]
    print(f"Good days predicted: {good} / {len(predictions)}")
    print(f"Confidence range: {min(confidences):.2f} – {max(confidences):.2f}")

    return [
        {
            "date":             row["date"],
            "good_for_running": pred.label == "good",
            "confidence":       round(pred.probability, 4),
            "llm_summary":      None,
        }
        for row, pred in zip(records, predictions)
    ]
    


# Step 3: LLM Transform

# The enrich task adds the LLM recommendation to each record. This is the loop from the enrichment lesson:

@task
def enrich(enrichment_records, raw_records):
    by_date = {r["date"]: r for r in raw_records}
    for i, record in enumerate(enrichment_records):
        raw = by_date[record["date"]]
        prediction_text = "good for running" if record["good_for_running"] else "not ideal for running"
        user_message = (
            f"Date: {raw['date']}\n"
            f"High: {raw['temperature_2m_max']}°C, Low: {raw['temperature_2m_min']}°C\n"
            f"Precipitation: {raw['precipitation_sum']} mm\n"
            f"Max wind speed: {raw['wind_speed_10m_max']} km/h\n"
            f"Model prediction: {prediction_text} (confidence: {record['confidence']:.0%})"
        )
        try:
            response = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                max_tokens=100,
            )
            record["llm_summary"] = response.choices[0].message.content.strip() or "Recommendation unavailable."
        except Exception as e:
            print(f"API error on {record['date']}: {e}")
            record["llm_summary"] = "Recommendation unavailable."

        # Add a progress print every 50 records.
        if (i + 1) % 50 == 0:
            print(f"  Processed {i + 1} / {len(enrichment_records)}")

    return enrichment_records
    


# Step 4: Load
# Upsert all enrichment records into weather_enriched. Print the number of rows upserted.
@task
def load(enrichment_records):
    result = supabase.table("weather_enriched").upsert(enrichment_records, on_conflict="date").execute()
    return len(result.data)


# The flow calls the tasks in order and passes the output of one to the next.
@flow(log_prints=True)
def double_transform_flow():
    records = read_new_records()
    if not records:
        print("Nothing to do — all records already enriched.")
        return

    print(f"Processing {len(records)} new records")
    enrichment_records = classify(records)
    enrichment_records = enrich(enrichment_records, records)
    count = load(enrichment_records)
    print(f"Loaded {count} enriched records")


if __name__ == "__main__":
    double_transform_flow()






# Step 5: Verify
# The total number of rows
total_row = (
    supabase.table("weather_enriched")
    .select("date", count="exact")
    .execute()
)
print(f"Total number of rows in weather_enriched: {total_row.count}")

# Five sample rows showing date, good_for_running, confidence, and llm_summary
check = supabase.table("weather_enriched").select("*").limit(5).execute()
for row in check.data:
    print(f"{row['date']} | good={row['good_for_running']} | conf={row['confidence']:.2f}")
    print(f"  {row['llm_summary']}")
    print()

# Count how many were classified as good
good_count = (
    supabase.table("weather_enriched")
    .select("date", count="exact")
    .eq("good_for_running", True)
    .execute()
)
print(f"Good-for-running days in weather_enriched: {good_count.count}")

# Add a comment: look at a few of the LLM summaries. Do they accurately reflect the weather features and the model's prediction? 
# Pick one you think is particularly good and one that seems off — what might have caused the weaker one?

# With the summaries shown, they do accurately reflect the weather features and the model's prediction.
# good: 2023-01-08 had a confidence score of 0.0 and the llm summary is Today is not ideal for running due to low temperatures and minimal precipitation, so consider postponing your run.
# bad:  2023-01-26 had a confidence score of 0.2 due to low temp. but the llm summarized "Although the weather conditions are within acceptable ranges, including a high of 8.1°C and no precipitation, the model suggests it's not ideal for running today."
# the model classified it not good for running, but the weather features are all within acceptable range. this conflict might lean toward to ML model's unreasonable predict.



# Step 8: Reflect
# 1. Your ML classifier was trained on one particular city's data (whichever city you chose in Week 3). If you loaded weather for a different city in Week 9 than the one your model was trained on, do you expect the classifier's predictions to be accurate? Why or why not?
# A: No, I expect the classifier's predictions to be not as accurate. Because a different city might have different climate and weather patterns than the city the model was originally trained on.

# 2. The LLM recommendations are generated from the model's prediction and the weather features. Does the LLM have any ability to "override" the classifier, or is it purely additive? What are the implications of that?
# A: the LLM doesn't have any ability to "override" the classifier, it is purely additive.
#.   If the classifier gets a borderline or wrong day, the LLM may give advice that seems to contradict the label, creating mixed signals for a reader.

# 3. If you ran this pipeline on 50,000 records instead of 365, what would be your main concern: cost, latency, or something else? How would you address it?
# A: Cost is manageable with smaller, efficient models. Latency is the bigger concern. Each API call takes roughly 0.5 to 2 seconds. Calling an LLM sequentially for 10,000 records takes two to six hours of wall-clock time. 
# For most course-scale pipelines, sequential calls are fine. At production scale, engineers introduce batching, concurrency, or OpenAI's Batch API (which processes requests asynchronously at reduced cost).