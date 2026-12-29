"""
Rule-based query router for recall().

Classifies a query string into a SearchType without calling an LLM. Rules are
checked in order and the first match wins; anything unmatched goes to
HYBRID_COMPLETION.

Auto-routing may only pick a strategy that is at least as good as the HYBRID
default on a default-built graph and does not add LLM calls without an
unambiguous signal. HYBRID already searches document chunks, summaries, and the
entity neighbourhood in one LLM call, so a rule here fires either on an input
for which HYBRID is the wrong operation rather than a worse one — one that is
not a natural-language question, a question about code (HYBRID cannot reach
the code graph), or a count or a complete list (HYBRID sees only the passages most
similar to the question) — or — TEMPORAL only — on a question scoped
to an absolute date, where the target is HYBRID's own candidates reranked by
that date and never a smaller context. Other question-shaped intent (summary,
reasoning, context extension) stays reachable only through an explicit
``query_type``.

The rules see only the query text. What the deployment can run is applied
afterwards, in one place, from ``RoutingConstraints``: whether an LLM is
available, whether Cypher queries are allowed, and, when the request carries a
``node_name`` filter, which types can apply it (a pick that cannot resolves to
the fallback, which applies every filter). A scoped lexical pick uses the
fallback with ``only_context=True`` even when an LLM is available, preserving
document and DLT retrieval without generating an answer. With no LLM the router
still routes, but only to types that can execute without one: retrieval-only types
run as they are, completion types whose single LLM call is the final answer run
with ``only_context=True`` (recall returns the assembled prompt, the session
layer is read-only), and types that need an LLM during retrieval resolve to the
fallback. A pinned ``query_type`` is not rerouted: it runs as given, except that
with no LLM a pinned completion type also runs with ``only_context=True``
(``pinned_route``).
"""

import re
from dataclasses import dataclass, replace

from cognee.modules.engine.models.node_set import NodeSet
from cognee.modules.search.types import SearchType
from cognee.shared.logging_utils import get_logger

logger = get_logger("query_router")

ROUTER_FALLBACK_TYPE = SearchType.HYBRID_COMPLETION


@dataclass(frozen=True)
class RoutingConstraints:
    """What the deployment can run, read once per recall.

    ``llm_available`` is ``llm_available()`` from the preflight: the configured
    provider either needs no key, has one, or has a live sampling session.
    ``cypher_allowed`` is the ``ALLOW_CYPHER_QUERY`` gate the retriever factory
    enforces. Both default to True so callers without a deployment in hand (tests,
    tooling) get the unconstrained router. ``scoped_types`` is set when the request
    carries a ``node_name`` filter: the types that can apply it (``node_name_scope``),
    since a type that cannot refuses the filter with an error. None means no filter.
    """

    llm_available: bool = True
    cypher_allowed: bool = True
    scoped_types: frozenset[SearchType] | None = None

    @classmethod
    def from_config(
        cls,
        llm_config=None,
        node_type: type | None = NodeSet,
        node_name: list[str] | None = None,
    ) -> "RoutingConstraints":
        """Constraints for this deployment and request.

        ``node_type`` says what ``node_name`` names (``NodeSet``, the default, means
        node-set tags; another graph node type means a typed graph scope), so the
        scoped types are the ones that honour that scope. An explicit ``None`` with
        names is refused here, before anything is routed, by the same rule
        ``search()`` applies.
        """
        from cognee.modules.preflight import llm_available
        from cognee.modules.search.methods.node_name_scope import lucky_search_types
        from cognee.modules.search.search_type_policy import cypher_queries_allowed

        return cls(
            llm_available=llm_available(llm_config),
            cypher_allowed=cypher_queries_allowed(),
            scoped_types=lucky_search_types(node_type, node_name),
        )


@dataclass(frozen=True)
class RouteDecision:
    """Routing decision: the search type, the rule that picked it, whether the
    search must return context instead of generating an answer,
    and the retriever config the type needs (CODE: which operation to run)."""

    search_type: SearchType
    rule: str
    only_context: bool = False
    retriever_config: dict | None = None


# The temporal signal: a time preposition followed directly by an absolute date
# — `in 2019`, `before 1900`, `between 1910 and 1920`, `in July 1969`,
# `on 7 November 1867`, `on 2024-03-01`, `in the 1990s`, `in early 2024`,
# `scheduled for 2031`. A year must be four digits and sit right after the
# preposition (modifier allowed), so `the 2019 report`, `ticket 2048`, `Q4 2024`
# and a bare `when` or `since monday` do not fire: the retriever's interval
# extraction would spend an LLM call to find no window in those.
_TIME_PREPOSITION = (
    r"(?:in|during|before|after|since|until|till|between|from|by|on|around|circa"
    r"|as of|prior to|through|throughout)"
)
_YEAR = r"(?:1[0-9]{3}|20[0-9]{2})"
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
_MONTH = (
    r"(?:january|february|march|april|may|june|july|august|september|october|november"
    r"|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.?"
)
_ABSOLUTE_DATE = (
    rf"(?:{_YEAR}-\d{{2}}-\d{{2}}"  # 2024-03-01
    rf"|(?:{_DAY}\s+)?{_MONTH}\s+(?:{_DAY},?\s+)?{_YEAR}"  # 7 November 1867, July 1969, March 1, 2024
    rf"|(?:(?:early|late|mid)[-\s]+)?{_YEAR}s?)"  # 1915, early 2024, 1990s
)
# `for` takes a quantity as readily as a date (`for 2000 users`, `for 1500
# guests`), so after `for` a bare year must end the phrase: followed by nothing,
# punctuation, or a conjunction joining another date — never by a noun.
_YEAR_AS_OBJECT = rf"{_YEAR}s?(?!\s+(?!(?:and|or|to|through|until|till)\b)[a-z])"
_FOR_DATE = (
    rf"\bfor\s+(?:{_YEAR}-\d{{2}}-\d{{2}}"
    rf"|(?:{_DAY}\s+)?{_MONTH}\s+(?:{_DAY},?\s+)?{_YEAR}"
    rf"|(?:(?:early|late|mid)[-\s]+)?{_YEAR_AS_OBJECT}"
    rf"|the\s+{_YEAR_AS_OBJECT})"
)

_CODE_VERB = (
    r"(?i:calls?|imports?|references?|overrides?|implements?"
    r"|inherits?\s+from|subclass(?:es)?|depends?\s+on)"
)
# An optional article before an identifier: `the add_data_points function`.
_THE = r"(?:(?i:the)\s+)?"
# A gap of up to five words. Bounded, unlike `.*`, so a long query is matched in
# linear time.
_AT_MOST_5_WORDS = r"(?:\s+\S+){0,5}?\s+"

# `\b` never matches between a CJK character and an ASCII letter (both are
# word characters), so the boundary is a lookbehind that excludes only ASCII
# identifier characters: equivalent for English, and `了parse_config` matches.
_IDENTIFIER = (
    r"(?:"
    r"(?<![A-Za-z0-9_])_*[A-Za-z][A-Za-z0-9]*_\w+"  # snake_case: parse_config, MAX_SIZE
    r"|(?<![A-Za-z0-9_])[A-Z][a-z0-9]+[A-Z]\w*"  # UpperCamelCase: CodeRetriever
    r"|(?<![A-Za-z0-9_])[a-z][a-z0-9]*[A-Z]\w*"  # lowerCamelCase: getUser
    r"|(?<![A-Za-z0-9_])\w+\(\)"  # call: foo()
    r")"
)

# Chinese alternatives for the same four signals (#6990). Each holds its English
# counterpart's precision bar, so a bare `多少` (amounts), a year that names a
# thing (`2019年的报告`), or a sentence without an identifier stays on the default.
# `编码` means both coding and encoding; keeping it recovers `编码规范` at the cost
# of `UTF-8 是什么编码标准` -> CODING_RULES, a documented tradeoff.
_CN_COUNT = r"一共有多少|总共有多少|共有多少|多少[条个份位只项笔次页种篇]|总数[是为]多少"
_CN_DATE = r"(?:1[0-9]{3}|20[0-9]{2})年(?:(?:\d{1,2})月)?(?:(?:\d{1,2})(?:日|号))?代?"
_CN_TIME_SCOPED = (
    rf"截至{_CN_DATE}"
    rf"|从{_CN_DATE}到{_CN_DATE}"
    rf"|{_CN_DATE}(?:之前|以来|以后|之后)"
    rf"|{_CN_DATE}到{_CN_DATE}"
)
_CN_CODING_RULES = r"编码规范|编码标准|代码规范|代码审查清单|代码风格指南|代码风格规范"
_CN_CODE_VERB = r"调用了?|引用了?|继承了"
# The identifier requirement is what keeps `谁调用了会议室` and `这个函数在哪里定义`
# on the default, like their English analogs.
_CN_CODE_QUESTION = (
    rf"(?:(?:谁|哪些[\u4e00-\u9fff]{{0,4}}|哪个[\u4e00-\u9fff]{{0,4}})\s*(?:{_CN_CODE_VERB})?\s*{_IDENTIFIER}"
    rf"|{_IDENTIFIER}\s*被谁(?:调用|引用)"
    rf"|{_IDENTIFIER}\s*在哪里定义"
    rf"|{_IDENTIFIER}\s*的调用者)"
)

# Which functions call resolve_extractor / What does extract_code_docs depend on
_CODE_VERB_QUESTION = (
    rf"(?i:\b(?:what|who|which)\b){_AT_MOST_5_WORDS}"
    rf"(?:\b{_CODE_VERB}\s+{_THE}{_IDENTIFIER}|{_IDENTIFIER}\s+{_CODE_VERB}\b)"
)

# Where is the add_data_points function defined
_CODE_DEFINITION = (
    rf"(?i:\bwhere\s+(?:is|are)\b){_AT_MOST_5_WORDS}"
    rf"{_IDENTIFIER}(?:\s+\S+)?\s+(?i:defined|declared|implemented)\b"
)

# callers of authorized_search
_CODE_USAGE = (
    r"(?i:\b(?:callers?|call\s+sites?|usages?|implement(?:ation|er|or)s?)\s+of)\s+"
    rf"{_THE}{_IDENTIFIER}"
)

# The code signal: a question routes to CODE only when it has code phrasing
# (`where is … defined`, `what calls …`) with an identifier (`parse_config`,
# `CodeRetriever`, `foo()`) right next to the code word. A wrong guess costs a
# wasted CODE search before the default answers, so neither alone is enough:
# `what calls the billing service?` has no identifier, `what did Alice say about
# parse_config?` has no code phrasing, and `who calls the shots at YouTube?` has
# the identifier too far from the verb. Case-sensitive, because CamelCase is
# detected by its capital letters.
_CODE_QUESTION = re.compile(
    rf"{_CODE_VERB_QUESTION}|{_CODE_DEFINITION}|{_CODE_USAGE}|{_CN_CODE_QUESTION}"
)

# Routed types that never call an LLM: with no LLM they run as they are. Any other
# routed type that is not in COMPLETION_ONLY_TYPES resolves to the fallback, so a new
# LLM-free rule target must be added here to keep its own type on a keyless install.
LLM_FREE_TYPES: frozenset[SearchType] = frozenset(
    {SearchType.CHUNKS_LEXICAL, SearchType.CODING_RULES, SearchType.CODE}
)
# The only LLM call is the final completion: runs with only_context=True with no LLM,
# returning the prompt the completion would have received.
COMPLETION_ONLY_TYPES: frozenset[SearchType] = frozenset(
    {
        SearchType.HYBRID_COMPLETION,
        SearchType.GRAPH_COMPLETION,
        SearchType.RAG_COMPLETION,
    }
)
# Run the query text as Cypher, directly or after an LLM writes it.
CYPHER_TYPES: frozenset[SearchType] = frozenset({SearchType.CYPHER, SearchType.NATURAL_LANGUAGE})

# (rule name, pattern, search type). Shape rules (what the input looks like) come
# first and win: a quoted string is handled as what it is, even when its text
# also reads as intent — `"coding rules"` is a lexical search. A code question
# that counts or lists goes to CODE, because BROAD reads document text and code has
# none. A count or a complete list scoped to a date goes to BROAD, because TEMPORAL
# only reranks HYBRID's top results: it cannot count, and it cannot return everything.
# The temporal rule is last so an explicit coding-rules phrase keeps its route.
# No query in the golden table depends on the order (test_no_query_matches_two_rules).
#
# CYPHER is deliberately NOT routable. A retriever runs the query text verbatim
# through graph_engine.query(), and the whole recall path only ever checks read
# permission, so auto-routing would let `{"query": "MATCH (n) DETACH DELETE n"}`
# mutate the graph for anyone who can read it. Reaching CYPHER takes an explicit
# query_type, which is a deliberate act by the caller rather than whatever text
# arrived in a request body.
_RULES: tuple[tuple[str, re.Pattern, SearchType], ...] = (
    (
        "quoted_phrase",
        re.compile(r'^"[^"]+"$'),
        SearchType.CHUNKS_LEXICAL,
    ),
    (
        "coding_rules_intent",
        re.compile(
            rf"\b(?:coding (?:rules?|standards?|conventions?|guidelines?)"
            rf"|code review (?:guidelines?|rules?|standards?|checklist|conventions?))\b"
            rf"|{_CN_CODING_RULES}",
            re.IGNORECASE,
        ),
        SearchType.CODING_RULES,
    ),
    (
        "code_question",
        _CODE_QUESTION,
        SearchType.CODE,
    ),
    (
        "count_question",
        re.compile(
            rf"^\s*(?:how\s+many"
            rf"|(?:what(?:'s|\s+is|\s+was|\s+are)\s+the\s+)?total\s+number\s+of)\b"
            rf"|{_CN_COUNT}",
            re.IGNORECASE,
        ),
        SearchType.BROAD,
    ),
    (
        # A request that opens by asking for everything: the answer is wrong when one
        # record is missing, and the passages most similar to the question are not all
        # of them. "List the ..." without all/every/each is often a summary, so it
        # stays on the default.
        "list_question",
        re.compile(
            r"^\s*(?:(?:please\s+)?(?:list|enumerate|name)\s+(?:all|every|each)"
            r"|(?:give|show)\s+(?:me\s+)?(?:a|the)\s+(?:full|complete)\s+list\s+of)\b",
            re.IGNORECASE,
        ),
        SearchType.BROAD,
    ),
    (
        "time_scoped_question",
        re.compile(
            rf"(?:\b{_TIME_PREPOSITION}\s+(?:{_ABSOLUTE_DATE}|the\s+{_YEAR}s)\b|{_FOR_DATE}\b"
            rf"|(?:{_CN_TIME_SCOPED}))",
            re.IGNORECASE,
        ),
        SearchType.TEMPORAL,
    ),
)


def _retriever_config(search_type: SearchType, query: str) -> dict | None:
    """The retriever config a routed type needs, or None when it needs none.

    CODE runs ``ask`` over the query's identifiers only, so words like
    `defined` or `calls` do not become search terms.
    """
    if search_type is not SearchType.CODE:
        return None
    # `foo()` is asked as `foo`, so it still matches the symbol name exactly.
    names = dict.fromkeys(name.removesuffix("()") for name in re.findall(_IDENTIFIER, query))
    return {"operation": "ask", "question": " ".join(names)}


def default_route(constraints: RoutingConstraints | None = None) -> RouteDecision:
    """The decision for a query no rule matched, under the given constraints."""
    return constrain(RouteDecision(search_type=ROUTER_FALLBACK_TYPE, rule="default"), constraints)


def pinned_route(query_type: SearchType, constraints: RoutingConstraints) -> RouteDecision:
    """The decision for a caller's explicit type: never rerouted, but with no LLM a
    completion type runs with ``only_context=True`` instead of failing at the answer."""
    forced = not constraints.llm_available and query_type in COMPLETION_ONLY_TYPES
    return RouteDecision(search_type=query_type, rule="pinned", only_context=forced)


def _constrain_scope(
    decision: RouteDecision, scoped_types: frozenset[SearchType] | None
) -> RouteDecision:
    """Resolve an unsupported scope while preserving retrieval-only requests."""
    if scoped_types is None or decision.search_type in scoped_types:
        return decision

    # Hybrid honours every scope and includes DLT rows; CHUNKS covers documents only.
    only_context = decision.only_context or decision.search_type is SearchType.CHUNKS_LEXICAL
    logger.info(
        "query_router: %s cannot apply the node_name filter; using %s%s",
        decision.search_type.value,
        ROUTER_FALLBACK_TYPE.value,
        " with only_context=True (no answer is generated)" if only_context else "",
    )
    return replace(
        decision,
        search_type=ROUTER_FALLBACK_TYPE,
        only_context=only_context,
        retriever_config=None,
    )


def _constrain_llm(decision: RouteDecision, llm_available: bool) -> RouteDecision:
    """Restrict execution to what the LLM configuration can run."""
    if llm_available or decision.search_type in LLM_FREE_TYPES:
        return decision

    if decision.search_type not in COMPLETION_ONLY_TYPES:
        logger.debug(
            "query_router: %s needs an LLM during retrieval and none is available; using fallback",
            decision.search_type.value,
        )
        decision = replace(decision, search_type=ROUTER_FALLBACK_TYPE, retriever_config=None)
    return replace(decision, only_context=True)


def constrain(
    decision: RouteDecision, constraints: RoutingConstraints | None = None
) -> RouteDecision:
    """Apply scope, Cypher, and LLM constraints to a route in that order."""
    if constraints is None:
        return decision

    decision = _constrain_scope(decision, constraints.scoped_types)
    if not constraints.cypher_allowed and decision.search_type in CYPHER_TYPES:
        logger.debug(
            "query_router: %s disabled by ALLOW_CYPHER_QUERY; using fallback",
            decision.search_type.value,
        )
        decision = replace(decision, search_type=ROUTER_FALLBACK_TYPE, retriever_config=None)

    return _constrain_llm(decision, constraints.llm_available)


def route_query(query: str, constraints: RoutingConstraints | None = None) -> RouteDecision:
    """Classify a query into a SearchType using ordered rules, then apply the constraints.

    Args:
        query: The user's natural-language query.
        constraints: What the deployment can run; ``None`` means unconstrained.

    Returns:
        RouteDecision with the chosen search_type, the name of the rule that
        matched (``"default"`` when nothing did), whether the search must run
        with ``only_context=True``, and the retriever config the type needs.
    """
    stripped = query.strip()

    for rule, pattern, search_type in _RULES:
        if pattern.search(stripped):
            logger.debug("query_router: rule=%s routed=%s", rule, search_type.value)
            decision = constrain(RouteDecision(search_type=search_type, rule=rule), constraints)
            # The config of the type the constraints left, so a CODE pick that fell
            # back to the default carries no ``ask`` config.
            return replace(
                decision, retriever_config=_retriever_config(decision.search_type, stripped)
            )

    logger.debug("query_router: rule=default routed=%s", ROUTER_FALLBACK_TYPE.value)
    return default_route(constraints)
