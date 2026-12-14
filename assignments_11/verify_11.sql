-- 1. Raw table summary. 
SELECT COUNT(*) AS row_count, MAX(loaded_at) AS recent_timestamp
FROM weather_raw;

-- result:
-- row_count | recent_timestamp
--  365      | 2026-12-06 20:52:55.528301+00


-- 2. Enriched table summary.

SELECT
  COUNT(*) AS row_count,
  MAX(enriched_at) AS recent_timestamp,
  ROUND(
    100.0 * COUNT(*) FILTER (WHERE good_for_running = TRUE) / COUNT(*), 1
  ) AS good_day_percentage
FROM weather_enriched;

-- result:
-- row_count |    recent_timestamp           |    good_day_percentage
--  365      | 2026-12-10 04:31:53.179754+00 |        42.0


-- looking the timestamps, they are from the first I created the tables. They didn't run today because the incremental process skips the records already exist in the table.

-- Yes, the percentage of good days is what I expected in my city. My city has four seasons, so when there're about half the time the weather is a bit extreme.