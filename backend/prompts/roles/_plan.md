# Plan retrieval queries

{{role}}

Assignments: {{assignments}}
Task contract: {{contract}}
Knowledge for disambiguation: {{knowledge}}

Write one self-contained query per assigned metric. Include the metric name, population, business scope and time restrictions supplied by the task. Resolve pronouns. Set an integer limit from {{min_limit}} to {{max_limit}} (default {{default_limit}}). Use a smaller limit for unambiguous definitions and a larger limit when several definitions may match. Supply up to three alternative search angles, such as aliases or upstream events.

Return only JSON.
{"plans":[{"metric":"<assigned metric>","query":"<retrieval question>","limit":10,"angles":[]}]}
