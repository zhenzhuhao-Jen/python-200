
-- Step 5: Verify with SQL
-- SELECT COUNT(*), MIN(salary), MAX(salary) FROM employees;
-- Row count and date range. Write one query that returns the total number of rows in weather_raw, 
-- the earliest date, and the latest date. Use COUNT, MIN, and MAX.

query = """
SELECT COUNT(*) AS row_count, MIN(date) AS earliest_date, MAX(date) AS latest_date
FROM weather_raw;
"""
-- Result:
-- row_count | earliest_date | latest_date
-- 365       | 2023-01-01    | 2023-12-31



-- Missing values. Write one query that counts 
--how many rows in weather_raw have a NULL value in at least one of the four weather columns. Use IS NULL and OR.
query = """
SELECT COUNT(*)
FROM weather_raw
WHERE temperature_2m_max IS NULL 
OR temperature_2m_min IS NULL
OR precipitation_sum IS NULL
OR wind_speed_10m_max IS NULL;
"""
-- Result:
-- count
--   0


--1. Do your SQL results match your Python results from Step 4?
-- my SQL results match my python results.
-- 2. Is the row count exactly what you expected for one year of daily data? Is the latest date what you expected? If either one is different, explain why. Look back at every place in this assignment where you wrote rows to weather_raw.
-- the row count  is exactly what you expected for one year of daily data. the latest date 2023-12-31 is what you expected.