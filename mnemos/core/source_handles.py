"""Request-local original pointers; pointer validity never proves entailment."""

import json
from bisect import bisect_left, bisect_right

from mnemos.core.references import source_content_text


class SourceHandles:
    def __init__(self):
        self.entries = {}

    def add(self, memory_id, event_id, text):
        handles = []
        for start in range(0, len(text), 4000):
            handle = f"E{len(self.entries) + 1}"
            self.entries[handle] = {"memory_id": memory_id, "event_id": str(event_id),
                                    "quote": text[start:start + 4000]}
            handles.append(handle)
        return handles

    def resolve(self, refs, path):
        if not isinstance(refs, list) or len(refs) > 24:
            raise ValueError(f"{path}: expected a source-handle array (at most 24)")
        if any(not isinstance(r, str) or r not in self.entries for r in refs):
            raise ValueError(f"{path}: unknown source handle")
        if len(refs) != len(set(refs)):
            raise ValueError(f"{path}: duplicate source handle")
        return [dict(self.entries[r]) for r in refs]

    def visible_entries(self):
        return [{"source_ref": key, "memory_id": row["memory_id"], "text": row["quote"]}
                for key, row in self.entries.items()]

    def bind(self, refs, memory_ids, path):
        """Bind a chosen original to explicitly requested linked premises.

        One original may have been retained on several atomic memories. Choosing
        its other handle is the same original, not a new semantic premise.
        """
        chosen = self.resolve(refs, path)
        bound = {}
        for source in chosen:
            matches = [row for row in self.entries.values()
                       if row["memory_id"] in memory_ids and row["event_id"] == source["event_id"]
                       and row["quote"] == source["quote"]]
            if not matches:
                raise ValueError(f"{path}: original is not linked to any declared fact/premise")
            for row in matches:
                bound[(row["memory_id"], row["event_id"], row["quote"])] = dict(row)
        return list(bound.values())

    @classmethod
    def for_review(cls, recalled, visible):
        """Expose only exact spans that were actually delivered to the answerer."""
        catalog = cls()
        for item in recalled:
            linked = {str(e) for e in getattr(getattr(item, "source_ref", None), "event_ids", [])}
            for event in getattr(item, "source_events", []):
                eid = str(event.event_id)
                if eid not in linked or not isinstance(event.content, dict):
                    continue
                original = source_content_text(event.content)
                for shown in (visible or {}).get(eid, []):
                    # Only the content actually rendered in the evidence block.
                    try:
                        content = json.loads(shown)
                        value = source_content_text(content) if isinstance(content, dict) else content
                    except (ValueError, TypeError):
                        # Budgeted previews can be slices of serialized JSON.
                        # Locate an EXACT contiguous displayed span; never fill
                        # the removed text or cut through a JSON escape sequence.
                        encoded_parts = [json.dumps(c, ensure_ascii=False)[1:-1] for c in original]
                        encoded = "".join(encoded_parts)
                        serialized = json.dumps(event.content, ensure_ascii=False)
                        excerpt = shown.removeprefix("…").removesuffix("…")
                        excerpt_start, text_start = serialized.find(excerpt), serialized.find(encoded)
                        if not excerpt or excerpt_start < 0 or text_start < 0:
                            continue
                        span_start = max(0, excerpt_start - text_start)
                        span_end = min(len(encoded), excerpt_start + len(excerpt) - text_start)
                        if span_end <= span_start:
                            continue
                        offsets = [0]
                        for part in encoded_parts:
                            offsets.append(offsets[-1] + len(part))
                        start = bisect_left(offsets, span_start)
                        end = bisect_right(offsets, span_end) - 1
                        value = original[start:end]
                    if isinstance(value, str) and value and value in original:
                        encoded_value = json.dumps(value, ensure_ascii=False)[1:-1]
                        if encoded_value in shown:
                            catalog.add(item.memory.id, eid, value)
        return catalog

    def expand_review(self, data):
        if not isinstance(data, dict):
            return data
        for index, row in enumerate(data.get("claim_checks", [])):
            if isinstance(row, dict) and "decision" in row:
                mapping = {"direct_supported": ("direct_fact", "supported"),
                           "inference_supported": ("scope_inference", "supported"),
                           "partial": ("direct_fact", "partial"),
                           "uncertain": ("direct_fact", "uncertain"),
                           "unsupported": ("unsupported", "unsupported"),
                           "nonfactual": ("nonfactual", "nonfactual"),
                           "current_input": ("current_input", "current_input")}
                decision = row.pop("decision")
                if not isinstance(decision, str) or decision not in mapping:
                    raise ValueError(f"claim_checks[{index}].decision: invalid decision")
                if any(k in row for k in ("kind", "verdict", "memory_ids", "evidence_quotes")):
                    raise ValueError(f"claim_checks[{index}]: do not repeat derived decision fields")
                row["kind"], row["verdict"] = mapping[decision]
                quotes = self.resolve(row.get("source_refs", []), f"claim_checks[{index}].source_refs")
                row["memory_ids"] = list(dict.fromkeys(q["memory_id"] for q in quotes))
            if isinstance(row, dict) and "source_refs" in row:
                if "evidence_quotes" in row:
                    raise ValueError(f"claim_checks[{index}]: use source_refs only")
                row["evidence_quotes"] = self.resolve(row.pop("source_refs"),
                                                     f"claim_checks[{index}].source_refs")
        return data
