# Select a primary asset for one metric

Metric definition: {{caliber}}
Task contract: {{intent}}
Upstream warnings: {{intent_warnings}}
Knowledge evidence: {{knowledge_context}}
Resolved dimension values: {{dim_value_refs}}
Candidate assets: {{candidates}}

Classify each candidate ID exactly once. Choose one primary when there is an eligible asset. Return empty tiers for an empty pool. If no candidate supports the metric or a required named filter, explain the missing evidence and leave the primary empty. A hard rejection in hints precludes promotion. Keep permission-denied assets as alternatives when access is the only barrier.

Read definition conflicts and verify the business domain before ranking. Connect business terms to fields through the supplied knowledge. Use upstream evidence for grain, freshness, relevance and corroboration. For a ranking request, identify the ranked entity, scope, filters, grouping field and measure. Record any inferred ranking measure. For a dataset, distinguish business date from partition metadata. Identify evidence for required filters, values, text conditions and measurement definitions. A date field alone does not establish partition availability. Flag incomplete metadata.

A chart is eligible as primary only when strict matching and permission are granted, its metric IDs agree with the definition and its supported dimensions cover the request. An empty supported dimension list is unrestricted. For other assets, verify the target field, key grain, grouping dimensions and population scope. Prefer coverage first, then asset type, then application-layer summaries, using popularity only to break material ties. Give overview dashboards extra weight for trend or overview queries with comparable coverage. Prefer a source that covers the full request without cube filters. If using a cube, list every required slice and its value. For user-grain DAU or UV summary measures, identify the required slice before summing. Distinguish this case from raw user activity that needs deduplication.

Return only JSON. Use concise English for all explanatory text. Copy matched candidate text exactly, including key markers, and identify its location. Use exact, synonym, partial or inferred for how. Cite only supplied signal strings as gaps. Give the physical field name for each primary query field. Use supplied dimension values and knowledge IDs only.

{"primary":[{"asset_id":"<candidate id>","reason":{"conclusion":"<selection rationale>","hits":[{"term":"platform","kind":"dimension","matched":"<exact candidate text>","location":"fields[1]","how":"exact"}],"misses":[{"term":"<term>","kind":"metric","detail":"<missing support>"}],"rules":[],"downweights":[],"gaps":[]},"query_fields":[{"field_name":"platform","field_alias":"Platform","role":"dimension","dim_values":[]}]}],"alternates":[],"discarded":[],"knowledge_refs":[]}

Give each alternate and discarded asset an asset_id and a reason with a conclusion.
