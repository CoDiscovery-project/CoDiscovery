# Propose retrieval workflows

Task context: {{context}}
Available roles: {{roles}}

Propose up to three distinct alternatives to the rule-generated workflow graphs. Each node assigns a recall role to one or more metrics from calibers. Omitting targets assigns all metrics. Channels come from the role. Coverage is measured over metric-channel pairs, including pairs already covered by injection. Prioritize pending_pairs.

Use role@target1+target2 to refer to a node. Edges must connect declared nodes and form a directed acyclic graph. Use dep for a data dependency and then for sequencing. Respect max_parallel and the max_concurrency of each role under earliest-start scheduling. At least one role must supply each required evaluation dimension. BI checks grain and freshness, lineage checks dimension coverage, definition lookup checks caliber and omni_discovery covers all three channels.

The system scores proposals as weighted coverage plus parallelism minus cost. Coverage is the fraction of metric-channel pairs covered. Parallelism depends on makespan relative to total work. Cost grows with agent count. Batching saves agents but serializes work within a node. Duplicate probes add cost without increasing coverage.

Return JSON with the following shape. Use an empty candidates list if no feasible alternative is available.

{"candidates":[{"name":"Parallel metric searches","rationale":"Independent metrics can run concurrently.","nodes":[{"role":"omni_discovery","targets":["DAU"]}],"edges":[]}]}
