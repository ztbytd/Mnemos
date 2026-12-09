"""Source-bound answer plans. Structural validation is not semantic entailment."""

import json
from datetime import datetime


PLAN_RULES = """
Return answer_plan alongside the evidence selection:
{"basis":"recorded|live", "live_request_quote":null,
 "form":"source|unknown|compose", "sources":[{"memory_id":1,"event_id":"actual UUID"}],
 "risks":["inference|identity|conflict|multiple_parts"]}.
Freeze the interpretation of the ORIGINAL question for subsequent answering.
recorded means answer from the latest applicable known record, preserving its
time and qualifiers. Ordinary questions about where something is kept do not
request live observation. A current temporal retrieval hint is NOT a demand
to re-confirm a recorded location on the query date. Use live only for explicit
real-time verification; live_request_quote must be an exact nonempty span of
the original question expressing that demand. Records cannot provide live proof.
Use source only when ONE selected answer memory, ONE requirement, and ONE full
user source text directly answer the whole question, with no external identity
bridge, partial support, contradiction, or inference. The application will quote
the ENTIRE source text, including negation, time, plans and limitations; it will
not generate a paraphrase or accept a model-supplied answer value. If the full
source is not a suitable concise answer, choose compose. Never choose source
merely because a short substring matches an answer value.
Use unknown for an unanswerable personal-record question with no selected
evidence, or for live verification unavailable from these records. Missing one
requested fact does not mean the entity itself is unidentified. For general
knowledge/advice, partial answers, multi-part questions and reasoning use compose,
retaining all necessary evidence and listing applicable risks. Confidence is
not permission to bypass validation. Do not add another requested relation.
"""


def validate_plan(plan, *, query, selected, sources, status, requirements, roles, checks):
    """Validate model plan pointers against the already verified selection."""
    if plan is None or query is None:
        return None
    if sources is None and not (isinstance(plan, dict) and plan.get("form") == "unknown"
                                and not selected and not plan.get("sources")):
        return None  # No-original ablations cannot gain source-based answering.
    if not isinstance(plan, dict):
        raise ValueError("answer_plan must be an object")
    basis, form = plan.get("basis"), plan.get("form")
    if basis not in ("recorded", "live") or form not in ("source", "unknown", "compose"):
        raise ValueError("Invalid answer plan basis/form")
    live_quote = plan.get("live_request_quote")
    if basis == "live":
        if not isinstance(live_quote, str) or not live_quote.strip() or live_quote not in query:
            raise ValueError("Live verification needs an exact original request quote")
        if form != "unknown":
            raise ValueError("Stored records cannot satisfy live verification")
    elif live_quote is not None:
        raise ValueError("Recorded answers cannot carry a live-verification demand")
    risks, refs = plan.get("risks"), plan.get("sources")
    if (not isinstance(risks, list) or any(r not in ("inference", "identity", "conflict", "multiple_parts") for r in risks)
            or len(risks) != len(set(risks)) or not isinstance(refs, list)):
        raise ValueError("Invalid answer plan risks/sources")
    selected_ids = {memory.id for memory, _ in selected}
    for ref in refs:
        if (not isinstance(ref, dict) or type(ref.get("memory_id")) is not int
                or ref["memory_id"] not in selected_ids or not isinstance(ref.get("event_id"), str)
                or not any(str(e.get("event_id")) == ref["event_id"] for e in sources.get(ref["memory_id"], []))):
            raise ValueError("Answer plan references an unselected original")
    if form == "source":
        if (basis != "recorded" or risks or len(selected_ids) != 1 or len(refs) != 1
                or len(requirements) != 1 or status != "selected"):
            raise ValueError("Source answers require one complete direct evidence group")
        mid = refs[0]["memory_id"]
        check = next((c for c in checks if c.get("memory_id") == mid), {})
        if (roles.get(mid) != "answer" or requirements[0].get("bridge_ids")
                or check.get("identity") != "direct" or check.get("verdict") != "supported"
                or check.get("bridge_ids")
                or not check.get("evidence_quotes")
                or any(q.get("event_id") != refs[0]["event_id"] for q in check["evidence_quotes"])):
            raise ValueError("Source answers cannot bypass identity/inference checks")
    if form == "unknown" and basis == "recorded" and (selected_ids or refs):
        raise ValueError("Partial or conflicting evidence requires a composed answer")
    return {"question": query, "basis": basis, "live_request_quote": live_quote,
            "form": form, "sources": refs, "risks": risks}


def render_plan(plan, *, question, recalled, visible, history=None, as_of=None):
    """Quote full delivered originals; never manufacture a semantic answer value."""
    if not isinstance(plan, dict) or plan.get("question") != question or history:
        return None
    if plan.get("form") == "unknown":
        if plan.get("basis") == "live":
            return "现有记录无法实时核实你所问的情况。"
        if not recalled:
            return "现有记录没有提供你所问的信息，暂时无法确认。"
        return None
    if plan.get("form") != "source" or plan.get("basis") != "recorded" or plan.get("risks"):
        return None
    refs = plan.get("sources", [])
    if len(refs) != 1 or len(recalled) != 1:
        return None
    ref, item = refs[0], recalled[0]
    mid, eid = ref["memory_id"], ref["event_id"]
    if item.memory.id != mid or getattr(item, "evidence_role", None) != "answer":
        return None
    if eid not in {str(e) for e in item.source_ref.event_ids}:
        return None
    event = next((e for e in item.source_events if str(e.event_id) == eid), None)
    if event is None or not isinstance(event.content, dict) or event.content.get("role") != "user":
        return None
    value = event.content.get("text")
    if not isinstance(value, str) or not value.strip() or len(value) > 600:
        return None
    # Marker-looking source text must not become an executable citation pointer.
    if "【" in value or "】" in value:
        return None
    if as_of is not None:
        created = getattr(event, "created_at", None)
        if not isinstance(created, datetime) or created.tzinfo is None or created > as_of:
            return None
    encoded = json.dumps(value, ensure_ascii=False)[1:-1]
    if not any(encoded in excerpt for excerpt in (visible or {}).get(eid, [])):
        return None
    return f"按你此前的记录，原话是：“{value}”【M:{mid}】"


def interpretation_prompt(plan):
    if not plan:
        return ""
    return ("\n共享的问题解释（仅作为任务约束，不是事实证据）："
            + json.dumps(plan, ensure_ascii=False)
            + "\n保持原问题的关系与时间范围。recorded按已知记录回答；不要额外要求查询当天重新确认。"
            "没有所问事实的证据不等于对象不存在或身份不明。只审查答案是否偏离已选证据，"
            "不要把未问的持续状态加入覆盖要求。")
