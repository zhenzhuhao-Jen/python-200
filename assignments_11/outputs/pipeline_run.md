
In my first try on running the pipeline, there were some syntax issues in my code and I fixed it.
The Prefect UI shows that four tasks all completed successfully.
on 2023-01-21, the llm summary wrote "With a high of 6.5°C, a low of -0.7°C, minimal precipitation, and wind speeds under 30 km/h, it’s not ideal for running today." It more sound  like a summary of the data rather than any specific reason on why it's not ideal for running.
I would probably change the system prompt since my llm summary sometimes don't sound as helpful.