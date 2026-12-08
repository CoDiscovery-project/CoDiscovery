# Assess goal coverage

Assess each metric and dimension in the request using the supplied evidence. The system combines these judgments into a workflow level.

Query: {{query}}
Intent: {{intent_type}}
Requested definition: {{caliber}}
Required asset types per metric: {{required_types}}
Goals: {{goals}}
Assets confirmed in this session: {{confirmed}}
Definition conflicts: {{conflicts}}
<recalled_knowledge>
{{knowledge}}
</recalled_knowledge>

Preserve confirmed assignments (L0). For each remaining metric, check whether a knowledge item identifies the required source, gives a compatible definition, and supports the requested filters and fields (L1). Count a BI asset or a qualified detail table according to its requested type. Retrieval score alone cannot establish coverage. If a named source has an ambiguous definition, a truncated description or a missing filter, request verification (L2). Assign L3 when the source is missing, has an incompatible definition or lacks a required asset type.

Map L0 and L1 to covered, L2 to doubtful and L3 to uncovered. A dimension is covered if linked to an asset field, doubtful if defined without a field binding, and uncovered if absent. Return one entry per input goal in JSON. Preserve each name and kind. Cite the level and evidence ID in the reason, and use only asset IDs from the evidence.

{"goals":[{"kind":"metric","name":"DAU","status":"uncovered","reason":"L3. No source identifies the activity definition.","asset_ids":[]}]}
