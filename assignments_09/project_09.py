# Video link
# https://youtu.be/ikEQVYqXxT8

import requests
import os
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))

LATITUDE  = 38.83
LONGITUDE = -77.28
#Part 2: Project — Extract + Load Pipeline
# Step 1

# Fetch weather data in city of fairfax in Virginia
url = "https://archive-api.open-meteo.com/v1/archive"
params = {
    "latitude":  LATITUDE,
    "longitude": LONGITUDE,
    "start_date": "2023-01-01",
    "end_date":   "2023-12-31",
    "daily": [
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum",
        "wind_speed_10m_max",
    ],
    "timezone": "America/New_York",
}

response = requests.get(url, params=params)
response.raise_for_status()
data = response.json()
#print(data)

# summary
# Once you get `data` / `response` back:
print(f"Fetched {len(data["daily"]["time"])} weather records.")
print(f"Date range: {data["daily"]["time"][0]} to {data["daily"]["time"][-1]}")
#print(f"Sample record: {records[0]}")


# Step 2: Transform

daily = data["daily"]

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

print(f"Prepared {len(records)} records")
# Print the first and last record to confirm the transformation looks correct.
print("First record:", records[0])
print("Last record:", records[-1])

# how many records do you expect for a full year, 
# and how many did you get? If the numbers differ, what might explain the discrepancy?

# For a full year, I expect 365 records.
# I got 365 weather records for fairfax Virginia in 2023.


# Step 3: Load
# load the weather records list into table weather_raw 
load_dotenv()
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))
response = (
    supabase.table("weather_raw")
    .upsert(records, on_conflict="date")
    .execute()
)
print(f"upserted {len(response.data)} rows into weather_raw")
# what does this tell you about idempotency?
# This upsert data action is safe for running multiple times without causing duplicates or errors.


# Step 4: Verify
# Row count
count_response = supabase.table("weather_raw").select("date", count="exact").execute()
print(f"Rows in weather_raw: {count_response.count}")

# Spot-check: first and last record
first = supabase.table("weather_raw").select("*").eq("date", "2023-01-01").execute()
last  = supabase.table("weather_raw").select("*").eq("date", "2023-12-31").execute()
print("First record:", first.data)
print("Last record: ", last.data)

# Prints the row for 2023-07-04
test_row = supabase.table("weather_raw").select("*").eq("date", "2023-07-04").execute()
print("the row record for 2023-07-04:", test_row.data)



