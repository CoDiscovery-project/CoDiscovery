"""Check a proposed aggregate against a transient schema without executing its query."""
import re
import sqlite3
from contextlib import closing

DERIVED = re.compile(r"ratio|rate|share|mean|per capita|average|repeat purchase|retention|year.over.year|month.over.month|total|count|distribution|coverage|arpu", re.I)
_AGG = {"avg", "count", "sum", "min", "max", "total"}
_ALLOWED = _AGG | {"nullif", "coalesce", "round", "abs", "date", "strftime", "row_number", "rank",
                   "dense_rank", "lag", "lead", "lower", "upper", "substr", "length", "like", "iif"}


def verified_expression(plan, fields, metric):
    if not isinstance(plan, dict) or not DERIVED.search(metric):
        return None
    sql = plan.get("sql")
    names = plan.get("fields")
    if not isinstance(sql, str) or len(sql) > 5000 or not re.match(r"^\s*(select|with)\b", sql, re.I):
        return None
    if not isinstance(names,list) or not 1 <= len(names) <= 40 or not all(isinstance(n,str) and n in fields for n in names):
        return None
    if re.search(r"ratio|rate|share", metric, re.I) and "/" not in sql and not re.search(r"\bavg\s*\(",sql,re.I):
        return None
    quoted = ", ".join('"'+n.replace('"','""')+'"' for n in dict.fromkeys(names))
    reads, functions = set(), set()
    def allow(action, first, second, db, source):
        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ and first == "asset":
            if second:
                reads.add(second)
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and second in _ALLOWED:
            functions.add(second)
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY
    try:
        with closing(sqlite3.connect(":memory:")) as db:
            db.setlimit(sqlite3.SQLITE_LIMIT_EXPR_DEPTH, 80)
            db.execute("CREATE TABLE asset ("+quoted+")")
            db.execute("PRAGMA query_only=ON")
            db.set_authorizer(allow)
            aggregate = any(op[1] == "AggStep" for op in db.execute("EXPLAIN "+sql))
    except (sqlite3.Error, ValueError):
        return None
    if aggregate and functions & _AGG and reads == set(names):
        return sql
    return None
