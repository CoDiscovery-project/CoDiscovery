"""Apply column metadata supplied by an in-memory reader."""
import asyncio


async def hydrate_tables(candidates, blocked, reader, query, cookie):
    if reader is None:
        return
    ids = list(dict.fromkeys(c.asset_id for c in candidates if c.asset_type == "table"
               and c.asset_id not in blocked and c.meta.extra.get("has_perm") is not False))
    limit = asyncio.Semaphore(4)
    async def lookup(aid):
        async with limit:
            return await reader.fetch(aid,query,cookie)
    results = dict(zip(ids, await asyncio.gather(*(lookup(aid) for aid in ids))))
    for i,c in enumerate(candidates):
        schema = results.get(c.asset_id)
        if schema is None:
            continue
        copy = c.model_copy(deep=True)
        m = copy.meta
        m.fields = [f for f in dict.fromkeys([*schema.fields,*m.fields]) if f not in schema.excluded]
        m.field_aliases = {f:a for f,a in (m.field_aliases | schema.field_aliases).items() if f in m.fields}
        m.primary_keys = [f for f in dict.fromkeys([*schema.primary_keys,*m.primary_keys]) if f not in schema.excluded]
        m.partition_field = next((f for f in (schema.partition_field,m.partition_field) if f and f not in schema.excluded),None)
        candidates[i] = copy
