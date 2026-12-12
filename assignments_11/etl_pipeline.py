# Video Link: 
# https://youtu.be/f-G5_BQ0jU4

# Part 2: Project — Full ETL Pipeline
import os
import json
from dotenv import load_dotenv
from supabase import create_client
from openai import OpenAI
import requests
from prefect import task
import joblib
import pandas as pd
from prefect import flow

# set up
load_dotenv()
#create clients
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))
openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
# get features from weather model metadata
with open("assignments_11/models/weather_classifier_metadata.json") as f:
    metadata = json.load(f)
FEATURES = metadata['features']
# set up system prompt for llm
SYSTEM_PROMPT = (
    "You are writing a one-sentence running recommendation for a daily weather summary app. "
    "You will receive weather conditions for a single day and a machine learning prediction "
    "about whether the day is good for running. The days were classified based on the following constraints:"
    "temperature_2m_max: 7 to 26 C, temperature_2m_min: >= 0 C, precipitation_sum: < 3 mm, wind_speed_10m_max: < 30 km/h."
    "Write exactly one sentence — direct, practical, and specific to the conditions. "
    "Do not use bullet points, headers, or phrases like 'Based on the data'."
)


# ---------- extract task ----------

# city fairfax of Virginia
LATITUDE  = 38.83
LONGITUDE = -77.28

@task(retries=2, retry_delay_seconds=10)
def extract() -> list:
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude":   LATITUDE,
        "longitude":  LONGITUDE,
        "start_date": "2023-01-01",
        "end_date":   "2023-12-31",
        "daily": FEATURES,
        "timezone": "America/New_York",
    }
    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()
    # Converts the columnar API response into a list of row dictionaries
    daily = response.json()["daily"]
    records = [
        {
            "date":               daily["time"][i],
            "temperature_2m_max": daily["temperature_2m_max"][i],
            "temperature_2m_min": daily["temperature_2m_min"][i],
            "precipitation_sum":  daily["precipitation_sum"][i],
            "wind_speed_10m_max": daily["wind_speed_10m_max"][i],
        }
        for i in range(len(daily["time"]))
    ]
    # Prints a confirmation with the record count
    print(f"Extracted {len(records)} daily records from Open-Meteo")
    return records


# ---------- load_raw task ----------
@task(retries=2, retry_delay_seconds=5)
def load_raw(records: list) -> None:
    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")
        .execute()
    )
    # Prints a confirmation with the upserted row count
    print(f"upserted {len(response.data)} rows into weather_raw")


# ---------- transform task ----------
@task
def transform(raw_records: list) -> list:
    # Performs an incremental check: fetches dates already in weather_enriched and skips them
    
    already_done = {row["date"] for row in supabase.table("weather_enriched").select("date").execute().data}
    to_classify = [row for row in raw_records if row["date"] not in already_done]
    print(f"Records to transform: {len(to_classify)}, (skipping {len(already_done)} already enriched)")
    if not to_classify:
        print("All records already enriched - nothing to do.")
        return []

    # classify records
    clf = joblib.load("assignments_11/models/weather_classifier.pkl")
    df = pd.DataFrame(to_classify)
    X = df[FEATURES]
    predictions = clf.predict(X)
    probabilities = clf.predict_proba(X)[:, 1]
    print(f"ML classification complete. Good days: {int(predictions.sum())} / {len(predictions)}")

    # create  readings 
    enrichment_records = [
        {
            "date":             to_classify[i]["date"],
            "good_for_running": bool(predictions[i]),
            "confidence":       round(float(probabilities[i]), 4),
            "llm_summary":      None,
        }
        for i in range(len(to_classify))
    ]

    # Calls the OpenAI API to generate a one-sentence recommendation for each record
    for i, record in enumerate(enrichment_records):
        raw_row = to_classify[i]
        prediction_text = "good for running" if record["good_for_running"] else "not ideal for running" 
        user_message = (
            f"Date: {raw_row["date"]}\n"
            f"High: {raw_row["temperature_2m_max"]}°C, Low: {raw_row["temperature_2m_min"]}°C\n"
            f"Precipitation: {raw_row["precipitation_sum"]}mm\n"
            f"Max wind speed: {raw_row['wind_speed_10m_max']}km/h\n"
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

            record["llm_summary"] = response.choice[0].message.content.strip() or "Recommendation unavailable."
        # Handles LLM errors gracefully with a fallback string
        except Exception as e:
            print(f"LLM error on {record['date']}: {e}")
            record['llm_summary'] = "Recommendation unavailable."

        # Prints progress every 50 records
        if(i + 1) % 50 == 0:
            print(f"LLM enriched {i + 1} / {len(enrichment_records)} records.")

    # Returns the complete list of enrichment records
    print(f"Transform complete: {len(enrichment_records)} records enriched")
    return enrichment_records


# ---------- load_enriched task ----------
@task(retries=2, retry_delay_seconds=5)
def load_enriched(enrichment_records: list) ->  None:
    if not enrichment_records:
        print("No new enrichment records to load")
        return

    # Upserts enrichment records into weather_enriched using on_conflict="date"
    response = (
        supabase.table("weather_enriched")
        .upsert(enrichment_records, on_conflict="date")
        .execute()
    )
    # Prints a confirmation with the upserted row count
    print(f"Upserted {len(enrichment_records)} records into weather_enriched.")


# ---------- Flow ----------
@flow(log_prints=True)
# Calls all four tasks in the correct order
def etl_pipeline():
    raw_records = extract()
    load_raw(raw_records)
    enrichment_records = transform(raw_records)
    load_enriched(enrichment_records)
    print("Pipeline complete.")

# pipeline guard
if __name__ == "__main__":
    etl_pipeline()