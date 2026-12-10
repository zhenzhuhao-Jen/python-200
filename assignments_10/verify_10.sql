
-- 1. Dates with no enrichment.
SELECT COUNT(*) AS row_count, MIN(weather_raw.date) AS first_date, MAX(weather_raw.date) AS last_date
FROM weather_raw
LEFT JOIN weather_enriched
ON weather_raw.date = weather_enriched.date
WHERE weather_enriched.date IS NULL

-- First run result: 
--row_count | first_date | last_date
--  365     | 2023-01-01 | 2023-12-31

-- second run result: 
--row_count | first_date | last_date
--  0       |   NULL     | NULL

-- 2. Good vs. not good.
SELECT good_for_running, COUNT(*)
FROM weather_enriched
GROUP BY good_for_running;

-- Result:
-- good_for_running | count
--    false         |  210
--    true          |  155

-- 1. How did the result of Query 1 change between the two runs? What does that tell you about the incremental processing in Step 1?
--  Before transform, there were 365 rows in weather_raw that don't match with weather_enriched. after transformation, there were 0 row don't match which means all the rows match in both tables.
--  The incremental processing in Step 1 made sure that the rows only get transforned once by taking out the matching rows in both table before transforming.

-- 2. Does the result of Query 2 match the good-day count your Python code printed in Step 5?
--  Yes, the query 2 result match with my python code result in step 5.