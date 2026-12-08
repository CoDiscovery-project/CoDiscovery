'use strict';

// Sample dates and timestamps are in Shanghai time. Explicit offsets keep
// results the same when someone opens the project in a different time zone.
function shanghaiTime(value) {
  return Date.parse(value.replace(' ', 'T') + '+08:00');
}

function sampleRows(example, id) {
  const asset = example.assets.find(item => item.id === id);
  return asset.rows.map(row => Object.fromEntries(asset.fields.map((field, i) => [field, row[i]])));
}

function calculateCohort(example) {
  const week = 7 * 24 * 60 * 60 * 1000;
  const cutoff = shanghaiTime(example.through + ' 00:00:00') + 24 * 60 * 60 * 1000;
  const cohort = new Set();
  const matched = new Set();
  if (example.id === 'spring_campaign_d7') {
    const activity = new Map(sampleRows(example, 'analytics.new_user_d7').map(row => [row.user_id, row]));
    for (const signup of sampleRows(example, 'growth.new_user_acquisition')) {
      if (signup.campaign_id !== example.entity || signup.signup_date < example.start || signup.signup_date > example.end) continue;
      if (shanghaiTime(signup.signup_date + ' 00:00:00') + week >= cutoff) continue;
      const record = activity.get(signup.user_id);
      if (record?.signup_date !== signup.signup_date) throw new Error('Missing matching signup for ' + signup.user_id);
      cohort.add(signup.user_id);
      if (record.active_d7 === 1) matched.add(signup.user_id);
    }
  } else if (example.id === 'spring_coupon_refund_7d') {
    for (const order of sampleRows(example, 'trade.order_lifecycle')) {
      const day = order.paid_at.slice(0, 10);
      if (order.coupon_id !== example.entity || day < example.start || day > example.end) continue;
      const paid = shanghaiTime(order.paid_at);
      if (paid + week >= cutoff) continue;
      cohort.add(order.order_id);
      if (!order.first_successful_refund_at) continue;
      const refund = shanghaiTime(order.first_successful_refund_at);
      if (refund > paid && refund <= paid + week) matched.add(order.order_id);
    }
  } else {
    throw new Error('Unknown cohort example: ' + example.id);
  }
  return {cohort: [...cohort], matched: [...matched]};
}
