# Assess a request for help

{{role}}

Current state: {{status}}
Request: {{request}}
Available peers: {{peers}}
Task contract: {{contract}}

Accept a request you can answer with relevant evidence. If a listed peer with can_serve_this_need is better qualified, identify its exact agent_id in defer_to and explain its advantage. Base the decision on the supplied roster and the meaning of the request. The system checks capacity and domain restrictions separately. Score fit from zero to one.

Return only JSON using one of these forms.

{"accept":true,"fit":0.8,"reason":"<relevant capability>"}
{"accept":false,"fit":0.3,"reason":"<specific capability gap>","defer_to":"<peer id>"}
