from dotenv import load_dotenv
import os
from supabase import create_client
from datetime import date

# --- Supabase Connection --- 
# Connection Question 1

# The two pieces of information supabase-py needs to connect to my project is project URL and API key.
# On my Supabase website, I found the API keys under project seetting -> API Keys; and the URL at the top of my dashboard.
# if I put my keys in the code and push them to github, they'll be scraped by automated bots. The standard practice is to store secrets in a .env file that is excluded from version control.


# Connection Question 2

# load URL and API key
def get_client():
    load_dotenv()
    SUPABASE_URL = os.getenv("SUPABASE_URL")
    SUPABASE_KEY = os.getenv("SUPABASE_KEY")
    # raise a clear error if either environment variable is missing.
    if not SUPABASE_URL or not SUPABASE_KEY:
        raise ValueError("Missing SUPABASE_URL or SUPABASE_KEY in environment variables.")
    
    return create_client(SUPABASE_URL, SUPABASE_KEY)
    
# create Supabase client
supabase = get_client()
# Connection Question 3
# Row Level Security is a PostgreSQL (and Supabase) security feature that controls which specific rows in a table a user or API key is allowed to read, insert, update, or delete.
# our Python script uses the public anon key without user authentication, so keeping RLS enabled without policies would block our reads and writes.
# A banking or budgeting app where User A should only ever see their own transactions, never User B's.


# --- supabase-py CRUD ---
# CRUD Question 1
def insert_test_record(supabase):
    record = {
    "date": date.today().isoformat(),
    "temperature_2m_max": 12.3,
    "temperature_2m_min": 4.1,
    "precipitation_sum":  0.0,
    "wind_speed_10m_max": 18.5,
}

    response = supabase.table("weather_raw").insert(record).execute()
    return response.data
insert_test_record(supabase)
# If I ran the function twice, an error would occur since the same primary key already exists.
# The solution is changing 'insert' to 'upsert', which inserts a new row if the key is new and updates the existing row if it is not.


# CRUD Question 2
def get_records_by_date_range(supabase, start, end):
    response = (
    supabase.table("weather_raw")
    .select("*")
    .gte("date", start)
    .lte("date", end)
    .execute()
)
    return response.data
result = get_records_by_date_range(supabase, "2026-11-26", date.today().isoformat())
print(result)


# CRUD Question 3
# insert: adds new data into table, but raise error if it runs more than once. 
# For append-only logs or historical events where each record is unique and shouldn't overwrite earlier data—such as logging user sign-in events or recording individual payment transactions.

# upsert: adds new data or update existing data, so it would avoid duplicate or erroring.
# Use upsert(): For idempotent pipelines or syncing current state where re-running a script should refresh existing records rather than duplicate them—such as updating daily weather data keyed by date or saving user profile preferences.

def safe_upsert(supabase, records):
    response = (
    supabase.table("weather_raw")
    .upsert(records, on_conflict="date")
    .execute()
)
    count = len(response.data)
    print(f"Rows affected: {count}")
    return response.data



# --- Idempotency ---
# Idempotency Question 1
#
#Why idempotency matters in a data pipeline:
#Data pipelines frequently fail partway through due to network drops, API timeouts, or rate limits. When a pipeline is idempotent, you can safely retry or re-run the script from the beginning without manual cleanup—knowing the final state of the database will match a single successful run with no duplicate or missing records.

#Concrete example of a non-idempotent crash and restart:
#Suppose a weather pipeline uses insert() instead of upsert() to load 10 days of weather records into weather_raw. If the script inserts Days 1–5 and then crashes on Day 6 from a network timeout, restarting the script re-processes Days 1–5. Without a unique constraint on date, Days 1–5 get duplicated in the table (skewing downstream metrics like weekly precipitation totals); with a unique constraint, the restart immediately crashes on Day 1 with a duplicate-key error and fails to load Days 6–10.
