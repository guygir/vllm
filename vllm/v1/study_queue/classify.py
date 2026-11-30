"""Native state taxonomy. Credit includes accepted KV, not only GPU compute."""
def classify(snapshot):
 target=snapshot['target_id'];queues=snapshot['queues'];order=[]
 for q in ['running','holding_skipped_this_step','holding_waiting','ordinary_skipped_this_step','ordinary_waiting']:order+=queues[q]
 if target not in order or len(order)!=len(set(order)):raise ValueError('order')
 rank={rid:i for i,rid in enumerate(order)};out=[]
 for r in snapshot['requests']:
  rid=r['request_id']
  if rid not in rank:continue
  relation='target' if rid==target else ('before_in_snapshot' if rank[rid]<rank[target] else 'after_in_snapshot')
  receive=r.get('receive_state','not_pending')
  if receive=='complete_pending_acceptance':phase='kv_arrived_not_accepted'
  elif receive in ['pending','failed']:phase='kv_blocked'
  elif r.get('connector_lookup_pending') or r['category']=='ordinary_waiter_cache_unknown':phase='lookup_or_decision_unresolved'
  elif r['category']=='running_prefill':phase='running_partial_prefill'
  elif r['category']=='ready_holder':phase='accepted_kv_waiting_for_compute'
  else:phase=r['category']
  known=r.get('remaining_is_observed_accounting',False)
  remaining=r.get('remaining_prompt_tokens') if known else None
  if remaining is not None and not 0<=remaining<=r['prompt_tokens']:raise ValueError('remaining work')
  out.append({'request_id':rid,'relation':relation,'phase':phase,'remaining_tokens':remaining,
              'remaining_fraction':remaining/r['prompt_tokens'] if remaining is not None and r['prompt_tokens'] else None,
              'prior_inflight_tokens':r.get('previous_inflight_prompt_tokens'),
              'selected_this_step_tokens':r.get('current_selected_prompt_tokens'),
              'undispatched_tokens':r.get('unscheduled_prompt_tokens'),
              'already_completed_compute_fraction':None,
              'future_precedence_guaranteed':False})
 return out
