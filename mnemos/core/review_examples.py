"""Illustrative review boundaries; examples are never runtime evidence."""

RECORDED_STATE_RULES = """
Explicit states/changes answer the latest known record without query-day
reconfirmation. A past-only record cannot establish current state. Old unfinished
or negative progress needs its recorded status and unknown subsequent completion.
Later changes supersede the SAME matter's overturned restriction; independent
restrictions survive. Handoff does not prove downstream completion. Reference
time is a history cutoff; explicit live verification needs live evidence or unknown.
"""

EXTRACTION_DRAFT_EXAMPLES = """
虚构示例，不是本次证据：旧“零件还在质检，不能装配”，拆为731质检中、
732不能装配；新“质检完了，已交给装配组”。质检完成 replace 731，
前置限制已失去依据则 retract 732，交付另行 assert；不改写为能装配或装配完成。
不同关系的交付不替换可行性槽位。旧句没写“因为/暂时”不等于存在独立
障碍。反例：旧原文另说“装配线故障”，新原文未说修好，则保留独立限制。
逐项核对实际原文和候选ID，不因草稿先选assert就默认其他旧状态应保留。
"""

EXTRACTION_REVIEW_EXAMPLES = """
Illustrations only: the fictional texts and IDs below are NOT evidence for the
current request. Apply the extraction schema and select only its allowed source indices.

Pair 1 — independently account for every changed old state.
Old source: "零件还在质检，不能装配。"
Current candidates: 731 "零件仍在质检"; 732 "零件不能装配".
New source: "质检完成了，已经交给装配组。"
GOOD: replace 731 with quality check complete; retract 732, whose old prerequisite
restriction has lost its basis; separately assert handoff. No opposite feasibility
value is asserted, and handoff is not used to replace a different relation's slot.
BAD: replace only 731, assert handoff, and keep 732 current because assembly itself
has not completed. Inability to proceed and completion are different relations.
The finished prerequisite and handoff end the old stage restriction; they do NOT prove assembly has
started or completed. Return only the supported quality-check and handoff facts.
Operation-field illustration (fill the COMPLETE actual review schema and actual
source selections, never copy these IDs):
{"memories":[
 {"content":"零件质检已完成。","operation":"replace","target_memory_id":731},
 {"content":"零件不能装配。","operation":"retract","target_memory_id":732},
 {"content":"零件已交给装配组。","operation":"assert","target_memory_id":null}
]}
The retract content identifies the withdrawn OLD claim; it is not a new assertion.
Its semantic_decision selects the new prerequisite resolution as fact evidence and
the actual old target as replacement evidence; identity bindings remain per item.
state_review: 731 replaced -> result_indices:[0]; 732 retracted -> [1], each with
its actual old original source_index. BAD: omit 732 or call its reason independent merely
because the old sentence has no explicit "because" or "temporary". Read the stage
relationship from the whole original; a cause lost in a summary is not a new fault.
这里旧的“不能进入下一阶段”属于前置流程未完成的临时限制；新消息已结束
该前置流程并交付下一阶段。不得用“下一阶段尚未完成”继续保留旧临时限制。

Pair 2 — an independent restriction survives an unrelated update.
Old source: "零件还在质检；装配线故障，暂时不能装配。"
New source: "质检完成了，已经交给装配组。"
GOOD: replace the quality-check state and assert handoff; retain the independent
assembly-line fault and its restriction. Handoff does not establish fault repair.
BAD: retire that independent restriction because quality check finished or the
parts were handed over. The original reason for the restriction changes the result.
The difference from Pair 1 is evidence for each exact changed relation, not a
particular noun or how recent the message is. If a temporary restriction was only
due to an unfinished stage, inspect whether the new source resolves that stage
and establishes readiness or actual handoff; do not invent completion of the
next stage, or silently preserve an obsolete stage restriction as current.

Pair 3 — preserve the identity premise separately on split facts.
Old source: "这个待校准的样机是南区传感器。"
New source: "校准好了，也提交验收了。"
GOOD: each atomic fact naming the sensor has its own actual historical identity
source_index selection and matching context_memory_ids. A replaced target also has replacement
evidence. BAD: supply identity evidence only for the first returned fact, or count
role=replacement as role=identity. Use distinct role entries when one source
supplies both, and never copy the fictional IDs used in these illustrations.
For evidence return only {"source_index":0,"role":"identity"} or, in state_review,
{"source_index":0}. Zero is illustrative: choose the actual allowed index for
the relevant old memory. UUID, exact quote, evidence memory_id and digest are
filled and verified by the application. BAD: emit an event_id/quote or guess a
nearby index when the requested original is unavailable.
"""

ANSWER_SCOPE_RULES = """
先确定用户所问的关系，不扩大成另一个问题：
- “是否已经完成”询问截至参照时间前的完成事实。原文明确完成且没有相反证据时，
  按记录直接回答；事实发生在过去不使完成事实变成未知。“现在/目前”本身不要求实时调查。
- “现在仍在哪里、还剩多少、是否仍可用”询问持续状态；过去完成某事不能单独证明这些状态。
- 未完成的旧进度不能证明后来完成；对象、时间或所问关系确实缺证据时，保留必要的不确定性。
- 答完所问事实即可。不要另行引出未问的持有、位置、消耗、后续变化等未知事项。
  必要的范围限定可用“按记录”；只有影响所问答案的缺口才需要说明“无法确认”。
- 问题含多项要求时，回答有依据的部分并明确其余未知项，不能为简洁而删掉必要拒答。
这些规则按实际问题和原文语义应用，不按某个关键词或特定物品套用。
"""

CITATION_REVIEW_EXAMPLES = """
Fictional examples, NOT evidence:
1. Visible 731 -> [731], never ["731"]/UUID; UUID only in evidence_quotes.event_id.
Return one claim_checks row per stable segment index, including already cited
segments. No assignments list or second index space. If segment 0 lacks a marker
and segment 1 is already cited, review BOTH rows; the application inserts only
the missing marker. If neither is missing, still review both, without extra rows.
2. 已完成的历史事实与实时状态：在 recorded_history 范围，先按完整回答明确
的记录范围理解短句，再逐句核对原文。“是否已经收到”询问截至参照时点前
的收货事实，不等同于“物品此刻是否仍在收货点”。“现在/目前”本身不要求
实时调查；已完成的收货不会因为来源早于查询日就变成未确认的收货事实。
GOOD: 12日原文“样机收到了”，15日问“样机现在收到了吗？”；回答
“收到了。按你此前的记录，样机在12日已经收到。【M:731】”。两行判定应为
{"claim_checks":[{"index":0,"kind":"direct_fact","verdict":"supported","memory_ids":[731]},
{"index":1,"kind":"direct_fact","verdict":"supported","memory_ids":[731]}]}，
两行均需各自引用同一实际收货原文，不能因首句没重复“按记录”判 partial。
BAD: 只有“准备发货”或“尚未收到”，不能证明后来收到；明确问此刻仍在何处
或是否可用，旧收货不能证明实时位置或功能。对象有歧义时不得假定同一件。
问题与相邻回答只解释省略的主语和范围，不是事实证据，也不能借用相邻行的
判定或引用。实际响应仍须完整合同及真实可见 L0 引句，不得照抄示例 ID。
3. Passed, deployment MAY follow: inspection-result answer needs no optional
deployment. Asked BOTH result/time: acknowledge unknown time; no invented completion.
"""

HISTORY_REVIEW_EXAMPLES = """
Fictional historical-scope examples; these texts are NOT current evidence.
GOOD: Original "原定周一下午进行设备演示。"; question asks the original
scheduled time before a change. "原先计划周一下午" is supported, preserving
planned status. The old value answers this question without an additional
account of the later change. Do not add a missing element merely because the
original does not literally repeat the question's phrase "改期前".
BAD: Question asks how the schedule changed; only the old schedule is visible.
Do not claim a new date or a completed change; acknowledge the missing new state.
BAD: Multiple revisions or ambiguous demonstrations leave which prior schedule
was requested unresolved. Do not pick one by ranking or assume the question's
premise is evidence. Resolve identity and chronology from actual visible sources.
An ended record can support its past value; a planned schedule cannot prove an
event actually occurred or recurs every week. Apply scope, not phrase matching.
"""
