// Local responses for the unmodified walkthrough. Each Run owns its own plan and recall.
function createMockApi(examples) {
  const runs = new Map();
  let sequence = 0;
  const channels = {
    bi_asset_discovery: ['assets'],
    lineage_discovery: ['lineage'],
    caliber_lookup: ['caliber'],
    omni_discovery: ['assets', 'lineage', 'caliber'],
    dim_value_resolver: ['dimension']
  };
  const roles = Object.entries(channels).map(([name, channels]) => ({
    name, channels, phase: 'recall', max_concurrency: 4
  }));

  function knowledge(c, budget) {
    const pairs = c.history.map(([query, asset, answer], i) => ({
      pair_id: `pair-${i}`, query, asset_ids: [asset], knowledge_titles: [answer]
    }));
    const items = pairs.map((p, i) => ({
      id: p.pair_id, source_pair_id: p.pair_id, kind: 'pair', asset_ids: p.asset_ids,
      title: `${c.leaves[i][0]} · ${p.knowledge_titles[0]}`, content: c.leaves[i][1]
    }));
    c.terms.forEach(([title, content], i) => items.push({
      id: `term-${i}`, kind: i === 0 ? 'business_term' : 'metric_def', title, content, asset_ids: []
    }));
    items.push({id: 'definition', kind: 'metric_def', title: `${c.metric} · numerator and denominator`,
      content: c.numerator + ' ' + c.denominator, asset_ids: []});
    items.forEach((item, i) => {
      item.token_cost = Math.ceil((item.title.length + item.content.length) / 4);
      item.gain = [0.98, 0.96, 0.66, 0.74, 0.85][i];
    });
    const stats = rows => ({
      count: rows.length, tokens: rows.reduce((n, r) => n + r.token_cost, 0),
      kinds: rows.reduce((counts, r) => ({...counts, [r.kind]: (counts[r.kind] || 0) + 1}), {})
    });
    const injected = [], trace = [];
    let used = 0, value = 0;
    for (const item of [...items].sort((a, b) => b.gain / b.token_cost - a.gain / a.token_cost)) {
      if (used + item.token_cost > budget) continue;
      used += item.token_cost;
      value += item.gain;
      injected.push(item);
      trace.push({item_id: item.id, cost: item.token_cost, delta: item.gain,
        ratio: item.gain / item.token_cost, step: trace.length + 1, utility: value});
    }
    return {injected, trace, candidate_count: items.length, total_value: value, used_tokens: used,
      token_budget: budget, pair_matches: pairs, route_status: {pair: 'ok', retrieval: 'ok'},
      route_stats: {pair: stats(items.slice(0, pairs.length)), retrieval: stats(items.slice(pairs.length))}};
  }

  function requirements(c, knowledge) {
    const campaign = c.id === 'spring_campaign_d7';
    const leaves = c.leaves.map(([label, evidence], i) => ({
      id: `local-${i}`, parent: i === 0 ? 'membership' : 'metric', kind: 'leaf',
      label: label + ' · ' + (campaign ? ['campaign totals lack user_id', 'user activity lacks campaign_id'] :
        ['daily coupon totals lack order_id', 'refund events lack coupon_id'])[i],
      covered: knowledge.injected.some(item => item.source_pair_id === `pair-${i}`),
      evidence, asset_ids: [c.history[i][1]]
    }));
    return [
      {id: 'metric', parent: null, kind: 'root', label: `${c.metric} for ${c.entity}`,
        covered: false, evidence: c.gap, asset_ids: []},
      {id: 'membership', parent: 'metric', kind: 'view',
        label: campaign ? 'Identify campaign members · no shared user-level attribution key' :
          'Identify coupon orders and payment times · no shared order-level key',
        covered: false, evidence: c.gap, asset_ids: []}, ...leaves
    ];
  }

  function evaluate(graph, tasks, limit) {
    const members = graph.nodes.map(n => ({...n, phase: 'recall'}));
    const ids = new Set(members.map(n => n.id));
    const owners = graph.requirement_owners || {};
    const violations = [];
    if (!members.length || members.length > limit) violations.push(`Choose 1 to ${limit} agents.`);
    if (ids.size !== members.length || members.some(n => !Object.hasOwn(channels, n.role)))
      violations.push('Each member needs a unique ID and a supported role.');
    if (tasks.some(t => !t.covered && !ids.has(owners[t.id])))
      violations.push('Assign one member to each open requirement.');
    const edges = graph.edges || [];
    if (edges.some(e => !ids.has(e.src) || !ids.has(e.dst))) violations.push('A dependency has an unknown endpoint.');
    const pending = new Set(ids);
    while (pending.size) {
      const ready = [...pending].filter(id => !edges.some(e => e.dst === id && pending.has(e.src)));
      if (!ready.length) { violations.push('Dependencies must be acyclic.'); break; }
      ready.forEach(id => pending.delete(id));
    }
    return {graph: {...graph, nodes: members, edges, requirement_owners: owners},
      feasible: !violations.length, violations, score: violations.length ? 0 : (members.length > 1 ? 0.94 : 0.86)};
  }

  function planRun(run, limit) {
    const c = run.example, tasks = requirements(c, run.knowledge);
    function team(roleNames) {
      const nodes = roleNames.map((role, i) => ({id: `analyst-${i + 1}`, role, targets: [c.metric]}));
      const requirement_owners = {};
      for (const t of tasks.filter(t => !t.covered)) {
        requirement_owners[t.id] = (t.id === 'metric' || t.id === 'local-1' ? nodes.at(-1) : nodes[0]).id;
      }
      const edges = nodes.length > 1 ? [{src: nodes[0].id, dst: nodes[1].id, kind: 'dep'}] : [];
      return evaluate({nodes, edges, requirement_owners}, tasks, limit);
    }
    const candidates = [];
    if (limit > 1) candidates.push(team([
      c.id === 'spring_campaign_d7' ? 'lineage_discovery' : 'bi_asset_discovery', 'omni_discovery'
    ]));
    candidates.push(team(['omni_discovery']));
    return {level: 'L2', mode: 'recall_and_select', max_parallel: limit,
      requirements: tasks, sub_goals: tasks.map(t => ({name: t.label, status: t.covered ? 'covered' : 'uncovered',
        kind: t.kind, reason: t.evidence})), candidates, chosen: candidates[0], notes: [], degraded: false,
      context: {metrics: [c.metric], role_channels: channels, role_phase: Object.fromEntries(roles.map(r => [r.name, r.phase])),
        units: tasks.map(t => ({caliber: t.label, channel: 'assets', covered: t.covered}))}};
  }

  function retrieve(c, graph) {
    const owners = graph.requirement_owners;
    const member = owners.membership, metric = owners.metric;
    const agents = graph.nodes.map(n => ({agent_id: n.id, role: n.role, status: 'ok',
      requirement_ids: Object.keys(owners).filter(k => owners[k] === n.id), produced: [], reused: [],
      asks_made: 0, asks_served: 0, declined: 0, handoffs: 0}));
    const byId = new Map(agents.map(a => [a.agent_id, a]));
    const events = [], cards = [], evidences = [], candidates = [], retrievals = [], reuse = [];
    function event(kind, a, need_key, b) {
      events.push({seq: events.length + 1, kind, a, need_key, ...(b ? {b} : {})});
    }
    function probe(id, author, statement) {
      const asset = c.assets.find(a => a.id === id);
      const evidenceId = `schema/${id}`;
      const key = `assets:${id}`, cardId = `card/${id}`;
      const role = byId.get(author).role;
      retrievals.push(key);
      event('probe', author, asset.name);
      byId.get(author).produced.push(cardId);
      candidates.push({asset_id: id, name: asset.name, asset_type: id.endsWith('_board') ? 'dashboard' : 'table',
        retrieval_score: asset.score, meta: {fields: asset.fields, description: asset.grain}});
      evidences.push({id: evidenceId, subject: id, kind: 'schema', role, source: 'Sample catalog',
        statement: `${asset.grain}. Fields: ${asset.fields.join(', ')}. ${statement}`});
      cards.push({id: cardId, key, kind: 'asset_meta', author, asset_ids: [id], evidence_ids: [evidenceId],
        summary: statement, channels: ['assets'], reuse_count: 0});
    }
    const [local, recovered] = c.rounds;
    probe(local.assets[0], owners['local-0'] || member, local.events[0][1]);
    probe(local.assets[1], owners['local-1'] || metric, local.events[1][1]);
    if (member !== metric) {
      event('ask', metric, c.gap_title, member);
      byId.get(metric).asks_made++;
      byId.get(member).asks_served++;
    }
    probe(recovered.assets[0], member, recovered.events[0][1]);
    const card = cards.at(-1);
    if (member !== metric) {
      event('reuse', metric, 'Verified cohort membership', member);
      byId.get(metric).reused.push(card.id);
      card.reuse_count++;
      reuse.push({author: member, by: metric, card_id: card.id, need_key: card.key});
    }
    event('check', metric, recovered.events[1][1]);
    const verificationId = 'verification/cohort';
    card.evidence_ids.push(verificationId);
    evidences.push({id: verificationId, subject: c.entity, role: byId.get(metric).role, kind: 'verification',
      source: 'Sample records', statement: recovered.events[1][1]});
    return {candidates, evidences, cards, conflicts: [], role_reports: agents.map(a => ({
      node_id: a.agent_id, status: a.status, elapsed_ms: 12 * a.produced.length
    })), collab: {agents, events, retrievals, reuse, stats: {retrievals: retrievals.length,
      reuse_hits: reuse.length, asks: reuse.length, directed: reuse.length, broadcast: 0, declined: 0, handoffs: 0}}};
  }

  function select(c, recall) {
    const campaign = c.id === 'spring_campaign_d7';
    const needs = campaign ? [
      ['CAMPAIGN MEMBERSHIP', ['campaign_id', 'user_id', 'signup_date']],
      ['DAY-7 ACTIVITY', ['user_id', 'signup_date', 'active_d7']]
    ] : [['SEVEN-DAY REFUND RATE', ['order_id', 'coupon_id', 'paid_at', 'first_successful_refund_at']]];
    const groups = needs.map(([caliber, fields]) => ({caliber, fields, primary: recall.candidates.find(a =>
      fields.every(f => a.meta.fields.includes(f)))?.asset_id}));
    const complete = groups.every(group => group.primary);
    let proof = '';
    if (complete) {
      const {cohort, matched} = calculateCohort(c);
      const rate = cohort.length ? (100 * matched.length / cohort.length).toFixed(1) + '%' : 'undefined (empty cohort)';
      proof = `${c.metric}: ${rate} (${matched.length} of ${cohort.length} ${c.unit}).`;
      proof += ` ${c.cohort_label}: ${cohort.join(', ')}. ${c.matched_label}: ${matched.join(', ')}.`;
    }
    function decision(asset, group) {
      const hits = (group?.fields || []).map(f => ({term: f, matched: f, type: 'field', location: asset.id, how: 'Exact schema match'}));
      const coverage = Math.max(...needs.map(([, fields]) =>
        fields.filter(f => asset.fields.includes(f)).length / fields.length));
      // Use the walkthrough's standard score weights. The fixtures supply no usage history or catalog layer.
      const weights = {coverage: 0.5, type_rank: 0.1, layer_rank: 0.1, heat: 0.2, retrieval: 0.1};
      const dims = {coverage, type_rank: asset.id.endsWith('_board') ? 1 : 0.5, layer_rank: 0.5,
        heat: 0, retrieval: asset.score};
      const total = Object.keys(weights).reduce((sum, key) => sum + weights[key] * dims[key], 0);
      return {asset_id: asset.id, role: group ? 'primary' : 'alternate', covers: group ? [group.caliber] : [],
        score: {asset_id: asset.id, weights, dims, total},
        reason: {conclusion: group ? `${proof} ${asset.reason}` : `${asset.reason} ${c.baseline_issue}`,
          hits, rules: group ? [c.method] : [], downweights: []},
        evidence_ids: [`schema/${asset.id}`, ...(group ? ['verification/cohort'] : [])]};
    }
    const assetById = new Map(c.assets.map(a => [a.id, a]));
    const primary = groups.filter(g => g.primary).map(g => decision(assetById.get(g.primary), g));
    const alternates = recall.candidates.filter(a => !groups.some(g => g.primary === a.asset_id))
      .map(a => decision(assetById.get(a.asset_id)));
    return {primary, alternates, discarded: [], groups, mode: 'recall_and_select', risk_flags: []};
  }

  const normalize = q => String(q || '').trim().toLowerCase().replace(/[?.]+$/, '');
  return function respond(path, body = {}) {
    if (path === '/api/roles') return roles;
    if (path === '/api/stage1') {
      const c = examples.find(c => [c.query, c.label].some(q => normalize(q) === normalize(body.query)));
      if (!c) throw new Error('Choose one of the two sample queries.');
      const run_id = `local-${++sequence}`;
      const result = knowledge(c, body.token_budget ?? 500);
      runs.set(run_id, {example: c, knowledge: result});
      return {run_id, result};
    }
    const run = runs.get(body.run_id);
    if (!run) throw new Error('Run a sample query first.');
    const c = run.example, run_id = body.run_id;
    if (body.query && ![c.query, c.label].some(q => normalize(q) === normalize(body.query)))
      throw new Error('The question changed. Start a new run.');
    if (path === '/api/stage3') {
      run.plan = planRun(run, body.max_agents || body.max_parallel || 4);
      run.recall = null;
      return {run_id, status: 'ready', plan: run.plan, contract: {open_questions: [], metrics: [c.metric]}};
    }
    if (!run.plan) throw new Error('Plan the query first.');
    if (path === '/api/plan/evaluate' || path === '/api/stage4') {
      const chosen = evaluate(body.graph, run.plan.requirements, body.max_parallel || run.plan.max_parallel);
      if (path === '/api/plan/evaluate') return chosen;
      if (!chosen.feasible) throw new Error(chosen.violations.join(' '));
      run.recall = retrieve(c, chosen.graph);
      run.plan = {...run.plan, chosen};
      return {run_id, plan: run.plan, recall: run.recall};
    }
    if (path === '/api/stage5' && run.recall) return {run_id, status: 'ready', recall: run.recall,
      selection: select(c, run.recall), recall_reused: true, demo_answer: c.reference_assets};
    throw new Error('This request is unavailable in the local preview.');
  };
}

function startMockPreview() {
  window.DD_DEMO = true;
  const cases = JSON.parse(document.getElementById('cohort-examples').textContent);
  const url = new URL(location.href);
  if (!url.searchParams.has('view')) {
    url.searchParams.set('view', 'classic');
    if (url.protocol === 'file:') location.replace(url.href);
    else history.replaceState(null, '', url);
  }
  const initial = cases.find(c => c.id === url.searchParams.get('example')) || cases[0];
  document.getElementById('q').value = initial.query;
  const chips = document.getElementById('chips');
  const template = chips.querySelector('.chip');
  chips.replaceChildren(...cases.map(c => {
    const button = template.cloneNode(false);
    button.dataset.q = c.query;
    button.textContent = c.label;
    button.title = c.query;
    return button;
  }));
  const respond = createMockApi(cases);
  window.fetch = async (input, init = {}) => {
    const path = new URL(typeof input === 'string' ? input : input.url, location.href).pathname;
    try {
      const data = respond(path, init.body ? JSON.parse(init.body) : {});
      return Response.json(data);
    } catch (error) {
      return Response.json({detail: error.message}, {status: 422});
    }
  };
}
if (typeof document !== 'undefined') startMockPreview();
