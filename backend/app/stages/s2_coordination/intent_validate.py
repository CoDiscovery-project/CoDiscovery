"""Normalize intent fields and report conflicts with the domain vocabulary."""
from __future__ import annotations

from typing import Any

from .taxonomy import (
    COMMERCIALIZATION_STRONG_TOKENS, DOMAIN_ENUM, ECOM_LIVE_TOKENS, INNER_LOOP_TOKENS, LIVE_FLOW_TOKENS,
    RESOURCE_COST_STRONG_TOKENS, SOCIAL_LIVE_TOKENS, SUB_DOMAIN_ENUM, find_hits, has,
)

__all__ = [
    "DOMAIN_ENUM", "SUB_DOMAIN_ENUM", "normalize_intent_lists", "drop_invalid_sub_domains",
    "detect_domain_concept_conflict", "validate_intent",
]

# Normalize list-valued intent fields before validation.
# A single string denotes one item, not a sequence of characters.
_LIST_FIELDS = ("sub_domain", "keywords", "dim_terms", "asset_refs", "kb_intents")


def normalize_intent_lists(intent: dict[str, Any]) -> dict[str, Any]:
    """Convert a string to a singleton list and an empty string to an empty list."""
    if not isinstance(intent, dict):
        return intent
    for key in _LIST_FIELDS:
        val = intent.get(key)
        if isinstance(val, str):
            intent[key] = [val] if val.strip() else []
    return intent


def drop_invalid_sub_domains(intent: dict[str, Any]) -> dict[str, Any]:
    """Remove subdomains outside the recognized domain's vocabulary."""
    if not isinstance(intent, dict):
        return intent
    valid = SUB_DOMAIN_ENUM.get((intent.get("domain") or "").strip())
    subs = intent.get("sub_domain")
    if valid and isinstance(subs, list):
        intent["sub_domain"] = [sd for sd in subs if sd in valid]
    return intent


def detect_domain_concept_conflict(intent: dict[str, Any], text: str | None = None) -> list[str]:
    """Report conflicts between domain labels and strong signals in the query."""
    warns: list[str] = []
    query = text if text is not None else (intent.get("query") or "")
    domain = (intent.get("domain") or "").strip()
    if not query or not domain:
        return warns

    hit_comm = find_hits(query, COMMERCIALIZATION_STRONG_TOKENS)
    inner_loop_hit = find_hits(query, INNER_LOOP_TOKENS)
    social_live = has(query, *SOCIAL_LIVE_TOKENS, "co-hosted stream")

    if inner_loop_hit and domain == "transaction":
        warns.append(
            f"The query contains closed-loop advertising terms {inner_loop_hit} but the predicted domain is transaction. "
            f"These metrics belong to closed-loop commerce advertising, including requests about DGMV. "
            f"Consider commercialization with the closed-loop commerce advertising subdomain."
        )

    if has(query, "interactive livestream") and domain != "community":
        warns.append(
            f"Interactive livestreams belong to community. Predicted domain: {domain}."
        )
    if has(query, "tipping", "ACU", "streamer revenue", "live event") and domain == "transaction":
        warns.append("Livestream engagement terms suggest community. The predicted domain is transaction.")

    has_ecom_live = has(query, *ECOM_LIVE_TOKENS)
    is_live_flow_only = has(query, "livestream") and has(query, *LIVE_FLOW_TOKENS) and not social_live
    if has_ecom_live and domain == "community":
        warns.append(
            "Commerce livestream terms suggest transaction. The predicted domain is community. "
            "Traffic, views and watch time also apply to commerce livestreams."
        )
    elif is_live_flow_only and domain == "community":
        warns.append(
            "Livestream traffic defaults to transaction when the query provides no community signals. "
            "Specify an engagement metric such as tipping or ACU for a community stream."
        )

    if has(query, "e-commerce") and domain == "commercialization" and not inner_loop_hit:
        warns.append(
            "The query mentions e-commerce and has been assigned to commercialization. "
            "Consider transaction unless the question concerns closed-loop advertising."
        )
    if has(query, "commercialization", "advertiser", "ad spend", "ad transactions") and domain == "transaction":
        warns.append("Advertising terms suggest commercialization. The predicted domain is transaction.")

    if hit_comm and domain == "transaction" and not inner_loop_hit:
        warns.append(f"Advertising terms {hit_comm[:3]} may conflict with the transaction classification.")

    hit_rc = find_hits(query, RESOURCE_COST_STRONG_TOKENS)
    if hit_rc and domain != "resource_cost":
        warns.append(
            f"Resource-cost signals {hit_rc[:3]} may conflict with the predicted domain {domain}. "
            f"Classify GPU capacity and token usage under resource_cost."
        )
    return warns


def validate_intent(intent: dict[str, Any], text: str | None = None) -> list[str]:
    """Return warnings about invalid domains, subdomains and contradictory query evidence."""
    warns: list[str] = []
    domain = (intent.get("domain") or "").strip()
    if domain and domain not in DOMAIN_ENUM:
        warns.append(f"Unknown domain {domain!r}. Allowed values: {sorted(DOMAIN_ENUM)}. Treating it as unspecified.")
        return warns  # Validate a subdomain only after recognizing the domain.

    sub_doms = intent.get("sub_domain")
    if sub_doms is not None and not isinstance(sub_doms, list):
        warns.append(f"Expected a list of subdomains, received {type(sub_doms).__name__}.")
        return warns

    if domain and sub_doms:
        valid = SUB_DOMAIN_ENUM.get(domain, set())
        for sd in sub_doms:
            if sd not in valid:
                hits = sorted(v for v in valid if sd in v or v in sd)
                hint = f". Suggested values: {hits}" if hits else ". See the subdomain vocabulary."
                warns.append(f"Unknown subdomain {sd!r} for domain {domain!r}{hint}")
    elif domain and not sub_doms:
        warns.append(f"The recognized domain {domain!r} has no subdomain. Check the classification.")

    warns.extend(detect_domain_concept_conflict(intent, text))
    return warns
