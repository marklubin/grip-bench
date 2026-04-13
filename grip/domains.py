"""
Narrative domain pools for GRIP benchmark.

Each domain provides thematically coherent variable names and values.
Signal and noise domains have completely disjoint variable names.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Domain:
    """A pool of thematically related variables and their possible values."""
    name: str
    variables: dict[str, list[str]]  # var_name -> [possible values]


# ── Signal Domains ──────────────────────────────────────────────────

SIGNAL_DOMAINS = [
    Domain("cooking", {
        "oven": ["hot", "cold", "preheating"],
        "dough": ["ready", "rising", "raw"],
        "bread": ["baking", "done", "burnt"],
        "timer": ["set", "expired"],
        "yeast": ["active", "dormant"],
        "butter": ["melted", "solid"],
        "flour": ["sifted", "unsifted"],
        "filling": ["prepared", "raw"],
        "glaze": ["applied", "missing"],
        "crust": ["golden", "pale", "dark"],
    }),
    Domain("software_deploy", {
        "tests": ["passing", "failing", "skipped"],
        "build": ["green", "red", "pending"],
        "deploy": ["approved", "blocked", "rolled_back"],
        "release": ["live", "staged", "cancelled"],
        "rollback": ["triggered", "cleared"],
        "pipeline": ["running", "idle", "failed"],
        "config": ["valid", "invalid"],
        "migration": ["applied", "pending", "reverted"],
        "canary": ["healthy", "degraded"],
        "feature_flag": ["enabled", "disabled"],
    }),
    Domain("construction", {
        "permit": ["approved", "denied", "pending"],
        "site": ["active", "idle", "closed"],
        "foundation": ["poured", "curing", "set"],
        "inspection": ["passed", "failed", "scheduled"],
        "crane": ["deployed", "removed"],
        "framing": ["complete", "partial", "none"],
        "wiring": ["installed", "pending"],
        "plumbing": ["roughed_in", "finished", "none"],
        "roof": ["sealed", "open"],
        "occupancy": ["granted", "denied"],
    }),
    Domain("lab_workflow", {
        "sample": ["collected", "contaminated", "processed"],
        "reagent": ["fresh", "expired", "mixed"],
        "centrifuge": ["running", "idle", "calibrated"],
        "culture": ["growing", "dormant", "harvested"],
        "assay": ["complete", "running", "failed"],
        "result": ["positive", "negative", "inconclusive"],
        "protocol": ["approved", "draft"],
        "incubator": ["warm", "cold", "off"],
        "slide": ["prepared", "stained", "blank"],
        "microscope": ["focused", "idle"],
    }),
    Domain("election", {
        "candidate": ["eligible", "disqualified", "registered"],
        "ballot": ["printed", "distributed", "counted"],
        "poll": ["open", "closed"],
        "vote": ["cast", "pending", "invalid"],
        "tally": ["complete", "partial"],
        "recount": ["ordered", "cleared"],
        "certification": ["issued", "withheld"],
        "campaign": ["active", "suspended"],
        "debate": ["scheduled", "completed", "cancelled"],
        "endorsement": ["received", "withdrawn"],
    }),
    Domain("shipment", {
        "package": ["packed", "shipped", "delivered"],
        "customs": ["cleared", "held", "rejected"],
        "tracking": ["active", "lost", "updated"],
        "warehouse": ["stocked", "empty", "overflow"],
        "truck": ["loaded", "dispatched", "returned"],
        "manifest": ["filed", "missing"],
        "insurance": ["covered", "expired"],
        "dock": ["available", "occupied"],
        "container": ["sealed", "open", "damaged"],
        "invoice": ["sent", "paid", "overdue"],
    }),
    Domain("legal_review", {
        "filing": ["submitted", "rejected", "accepted"],
        "discovery": ["open", "closed", "extended"],
        "deposition": ["scheduled", "completed", "cancelled"],
        "motion": ["filed", "granted", "denied"],
        "evidence": ["admitted", "excluded", "sealed"],
        "verdict": ["guilty", "innocent", "mistrial"],
        "appeal": ["filed", "dismissed"],
        "settlement": ["offered", "accepted", "rejected"],
        "witness": ["sworn", "excused"],
        "bail": ["posted", "revoked"],
    }),
    Domain("healthcare", {
        "patient": ["admitted", "discharged", "stable"],
        "diagnosis": ["confirmed", "pending", "ruled_out"],
        "treatment": ["started", "completed", "paused"],
        "vitals": ["normal", "elevated", "critical"],
        "lab_order": ["sent", "received", "cancelled"],
        "prescription": ["written", "filled", "expired"],
        "surgery": ["scheduled", "completed", "postponed"],
        "recovery": ["progressing", "stalled"],
        "referral": ["made", "accepted", "declined"],
        "chart": ["updated", "reviewed"],
    }),
]

# ── Noise Domains ───────────────────────────────────────────────────

NOISE_DOMAINS = [
    Domain("kingdom", {
        "realm": ["prosperous", "declining", "stable"],
        "treasury": ["full", "depleted", "modest"],
        "army": ["mobilized", "disbanded", "training"],
        "alliance": ["formed", "broken", "proposed"],
        "harvest": ["abundant", "poor", "average"],
        "morale": ["high", "low", "steady"],
        "throne": ["occupied", "vacant", "contested"],
        "fortress": ["defended", "abandoned", "besieged"],
        "treaty": ["signed", "violated", "pending"],
        "succession": ["clear", "disputed"],
    }),
    Domain("weather", {
        "pressure": ["rising", "falling", "steady"],
        "wind": ["calm", "gusty", "gale"],
        "cloud": ["clear", "overcast", "scattered"],
        "humidity": ["high", "low", "moderate"],
        "forecast": ["sunny", "stormy", "mixed"],
        "temperature": ["warm", "cold", "freezing"],
        "visibility": ["good", "poor", "foggy"],
        "alert": ["issued", "lifted", "none"],
        "tide": ["high", "low", "rising"],
        "frost": ["expected", "unlikely"],
    }),
    Domain("garden", {
        "soil": ["moist", "dry", "frozen"],
        "seedling": ["sprouting", "wilting", "dormant"],
        "compost": ["ready", "decomposing", "fresh"],
        "irrigation": ["running", "off", "dripping"],
        "pest": ["detected", "controlled", "absent"],
        "bloom": ["open", "closed", "fading"],
        "mulch": ["applied", "needed", "removed"],
        "pruning": ["done", "overdue", "scheduled"],
        "trellis": ["installed", "collapsed"],
        "ph_level": ["acidic", "neutral", "alkaline"],
    }),
    Domain("ocean", {
        "current": ["strong", "weak", "shifting"],
        "depth": ["shallow", "deep", "moderate"],
        "coral": ["healthy", "bleached", "recovering"],
        "plankton": ["blooming", "sparse", "normal"],
        "salinity": ["high", "low", "brackish"],
        "vessel": ["anchored", "underway", "docked"],
        "sonar": ["active", "silent", "pinging"],
        "reef": ["intact", "damaged", "protected"],
        "whale_route": ["northward", "southward", "paused"],
        "buoy": ["operational", "offline"],
    }),
    Domain("sports", {
        "roster": ["full", "injured", "rotated"],
        "score": ["tied", "leading", "trailing"],
        "quarter": ["first", "second", "final"],
        "coach": ["present", "ejected", "suspended"],
        "penalty": ["called", "declined", "enforced"],
        "timeout": ["taken", "remaining", "expired"],
        "streak": ["active", "broken"],
        "draft": ["complete", "pending", "traded"],
        "stadium": ["packed", "empty", "closed"],
        "referee": ["assigned", "replaced"],
    }),
    Domain("stock_market", {
        "index": ["up", "down", "flat"],
        "volume": ["heavy", "light", "average"],
        "sentiment": ["bullish", "bearish", "neutral"],
        "earnings": ["beat", "missed", "inline"],
        "dividend": ["declared", "cut", "suspended"],
        "sector": ["leading", "lagging", "rotating"],
        "bond": ["rising", "falling", "stable"],
        "ipo": ["filed", "priced", "withdrawn"],
        "margin": ["called", "cleared"],
        "volatility": ["high", "low", "spiking"],
    }),
    Domain("volcano", {
        "seismicity": ["elevated", "normal", "intense"],
        "vent": ["active", "dormant", "blocked"],
        "lava": ["flowing", "cooling", "crusted"],
        "ash_cloud": ["rising", "dispersed", "grounded"],
        "evacuation": ["ordered", "lifted", "partial"],
        "tremor": ["detected", "subsided", "continuous"],
        "gas_emission": ["high", "low", "toxic"],
        "crater": ["stable", "expanding", "collapsed"],
        "alert_level": ["red", "orange", "green"],
        "magma": ["rising", "receding", "stalled"],
    }),
    Domain("refugee", {
        "camp": ["open", "full", "closed"],
        "aid": ["arriving", "delayed", "distributed"],
        "border": ["open", "closed", "restricted"],
        "registration": ["complete", "pending", "backlogged"],
        "shelter": ["available", "overcrowded", "damaged"],
        "supply": ["adequate", "scarce", "surplus"],
        "transit": ["approved", "denied", "waiting"],
        "medical": ["staffed", "overwhelmed", "closed"],
        "resettlement": ["offered", "accepted", "stalled"],
        "funding": ["secured", "shortfall", "pledged"],
    }),
]


# ── Helpers ─────────────────────────────────────────────────────────

_SIGNAL_DOMAIN_MAP = {d.name: d for d in SIGNAL_DOMAINS}
_NOISE_DOMAIN_MAP = {d.name: d for d in NOISE_DOMAINS}

# Validate no variable name overlap between signal and noise domains
_ALL_SIGNAL_VARS = set()
for _d in SIGNAL_DOMAINS:
    _ALL_SIGNAL_VARS.update(_d.variables.keys())

_ALL_NOISE_VARS = set()
for _d in NOISE_DOMAINS:
    _ALL_NOISE_VARS.update(_d.variables.keys())

_OVERLAP = _ALL_SIGNAL_VARS & _ALL_NOISE_VARS
if _OVERLAP:
    raise RuntimeError(
        f"Variable name overlap between signal and noise domains: {_OVERLAP}"
    )


def get_signal_domain(name: str) -> Domain:
    return _SIGNAL_DOMAIN_MAP[name]


def get_noise_domain(name: str) -> Domain:
    return _NOISE_DOMAIN_MAP[name]


def signal_domain_names() -> list[str]:
    return [d.name for d in SIGNAL_DOMAINS]


def noise_domain_names() -> list[str]:
    return [d.name for d in NOISE_DOMAINS]
