# Evaluate retrieval evidence

{{role}}

Task contract: {{contract}}
Evidence cards: {{cards}}

Judge every listed candidate against the subject of its own card. An asset for a differently defined metric is irrelevant even if the names overlap. Keep uncertain candidates and describe the uncertainty. Preserve all card and asset IDs. The system retains each judgment.

Assess sufficiency separately for every card. Consider the requested limit, number returned, remaining plausible definitions and signs of saturation. When a larger result set may resolve a gap, give a higher limit up to {{max_limit}} and optionally refine the query. Only new results will be assessed. If every candidate is irrelevant, leave out the larger limit so the system can retry a different angle.

Return only JSON.
{"judgements":[{"card":"<key>","asset_id":"<id>","relevant":true,"reason":"<evidence>","confidence":0.8}],"coverage":[{"card":"<key>","sufficient":false,"reason":"<unresolved need>","more":{"limit":20,"query":"<refined query>"}}]}
