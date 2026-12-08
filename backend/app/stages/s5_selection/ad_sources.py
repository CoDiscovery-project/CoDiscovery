"""Select complementary spending and delivery sources for underspecified professional-account KPI requests."""
import json
import re

from ...errors import UpstreamError
from ...schemas.selection import AssetDecision, FieldRef, GroupOutcome, Reason, SelectionResult
from ..s2_coordination.agent import parse_llm_json

_ACCOUNT = re.compile(r"professional account|brand account|business account|brand_(?:account|user)|pro(?:fessional)?_user",re.I)
_SPEND = re.compile(r"(?<![a-z])(?:cost|spend|revenue|amount)(?![a-z])",re.I)
_IMP = re.compile(r"(?:^|_)(?:imp|impressions?|show)(?:_|$)",re.I)
_CLICK = re.compile(r"(?:^|_)clicks?(?:_|$)",re.I)
_CONV = re.compile(r"(?:^|_)(?:conversions?|leads?)(?:_|$)",re.I)
_NOT_AMOUNT = re.compile(r"(?:^|_)(?:is|ratio|flag|type|date|tag|tier|rate|target|time|first|last)(?:_|$)",re.I)
_DATE = re.compile(r"^(?:dt|dtm|ds|date|date_key|stat_date|biz_date|day)$",re.I)
_FACETS = {"spend":"advertising spend","delivery":"delivery performance"}


def account_overview(inp):
    # Extra scenarios, comparisons or explicit metrics need the general selection rules.
    q=inp.contract.query
    if not re.search(r"(?:ad|advertising|delivery)\s+(?:metrics|data|performance|results)",q):
        return False
    if not re.search(r"professional account|business account|brand account",q) or re.search(r"compare|month.over.month|year.over.year|region|industry|livestream|search|group by",q):
        return False
    return any(c.meta.extra.get("first_round_views") for c in inp.candidates)


def ad_cards(inp):
    from .rules import build_facts, query_scope
    facts=build_facts(inp)
    scope=query_scope(inp.contract)
    result=[]
    for a in inp.candidates:
        if a.asset_type not in {"table","dataset"} or a.asset_id in inp.perms or a.meta.extra.get("has_perm") is False:
            continue
        if facts[a.asset_id].scope and not facts[a.asset_id].scope <= scope:
            continue
        if a.meta.grain in {"week","month","quarter","year"} and inp.contract.grain.value == "day":
            continue
        parts={k:[] for k in ("account","date","spend","impressions","clicks","conversion")}
        for name in a.meta.fields:
            alias=a.meta.field_aliases.get(name,"")
            text=name+" "+alias
            if _ACCOUNT.search(text) and re.search(r"id|identifier",text,re.I):
                parts["account"].append([name,alias])
            if name == a.meta.partition_field or _DATE.search(name):
                parts["date"].append([name,alias])
            if _NOT_AMOUNT.search(text):
                continue
            for group,pattern in (("spend",_SPEND),("impressions",_IMP),("clicks",_CLICK),("conversion",_CONV)):
                if pattern.search(text):
                    parts[group].append([name,alias])
        if parts["account"] and parts["date"] and (parts["spend"] or parts["impressions"] and parts["clicks"]):
            # Prefer base measures to pre-windowed and narrowly sliced measures in the displayed evidence.
            fields={k:sorted(v,key=lambda f:(bool(re.search(r"_\d+[dwh](?:_|$)",f[0])),len(f[0])))[:12] for k,v in parts.items()}
            result.append(dict(id=a.asset_id,name=a.name,**fields,recall_views=a.meta.extra.get("first_round_views",{})))
    return result


async def select_ad_sources(inp,llm):
    cards=ad_cards(inp)
    if not cards:
        return None
    prompt="""Select the smallest set of sources for an advertiser account overview. Check spend and delivery separately. Prefer daily ledger data for actual spend. Distinguish total charges, cash payments and subsidies. For delivery, verify clicks, impressions and any applicable conversion measure. Check the account identifier and date. A single candidate may support both groups. Use the exact physical column names from each candidate. Return a JSON object keyed by spend and delivery. Each value must contain id, account, date, measures and reason. Return null for a group with insufficient evidence. Do not claim a row-level or cross-table verification."""
    try:
        obj=parse_llm_json(await llm.complete(prompt=prompt+json.dumps({"query":inp.contract.query,"sources":cards},ensure_ascii=False,separators=(",",":")),json_mode=True))
    except (UpstreamError,ValueError):
        return None
    choices={}
    groups=[]
    by_id={c["id"]:c for c in cards}
    for facet,label in _FACETS.items():
        item=obj.get(facet) if isinstance(obj,dict) else None
        if not isinstance(item,dict) or not isinstance(item.get("id"),str) or item["id"] not in by_id:
            return None
        c=by_id[item["id"]]
        names={k:{v[0] for v in c[k]} for k in ("account","date","spend","impressions","clicks","conversion")}
        cols=item.get("measures")
        if (not isinstance(item.get("account"),str) or not isinstance(item.get("date"),str)
                or item.get("account") not in names["account"] or item.get("date") not in names["date"]
                or not isinstance(cols,list) or not cols or not all(isinstance(f,str) for f in cols)):
            return None
        selected=set(cols)
        if facet=="spend" and not selected <= names["spend"]:
            return None
        if facet=="delivery" and (not selected <= names["impressions"]|names["clicks"]|names["conversion"]
                                   or not selected & names["impressions"] or not selected & names["clicks"]):
            return None
        decision=choices.setdefault(c["id"],AssetDecision(asset_id=c["id"],role="primary",reason=Reason(),rule_ids=["ad_account_verified_schema"]))
        decision.covers.append(label)
        decision.reason.conclusion += ("; " if decision.reason.conclusion else "") + label+": "+str(item.get("reason") or "Verified the account, date and metric columns.")
        seen={f.field_name for f in decision.query_fields}
        for name in [item["account"],item["date"],*cols]:
            if name not in seen:
                decision.query_fields.append(FieldRef(field_name=name,role="metric" if name in selected else "dimension"))
                seen.add(name)
        groups.append(GroupOutcome(caliber=label,primary=c["id"],mode="llm"))
    # Retain candidate status/permission notes from the normal rule classifier.
    from .rules import rule_select
    original=rule_select(inp)
    remaining=[d for d in [*original.primary,*original.alternates] if d.asset_id not in choices]
    return SelectionResult(primary=list(choices.values()),groups=groups,mode="llm",
        alternates=[d.model_copy(update={"role":"alternate"}) for d in remaining],
        discarded=[d for d in original.discarded if d.asset_id not in choices],dataset_checks=inp.dataset_checks,
        warnings=["Spend and delivery are inferred from the overview request. Row values and cross-table joins have not been verified."])
