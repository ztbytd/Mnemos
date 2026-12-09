import type { ChatResponse } from "@/api/types";

export type Msg =
  | { role: "user"; text: string }
  | { role: "assistant"; data: ChatResponse }
  | { role: "compare"; question: string; withMem: ChatResponse; without: ChatResponse }
  | {
      role: "memory";
      eventId: string | null;
      extractionQueued: boolean;
      agentId: string;
      error?: string;
    };

export interface StoredChat {
  sessionId: string;
  messages: Msg[];
  latest: ChatResponse | null;
}

const CHAT_HISTORY_STORAGE_PREFIX = "mnemos-chat-history-v2";

type ChatStorage = Pick<Storage, "getItem" | "setItem">;

export function chatHistoryStorageKey(
  tenantId: string,
  userId: string,
  agentId: string,
): string | null {
  if (!tenantId || !userId || !agentId) return null;
  return `${CHAT_HISTORY_STORAGE_PREFIX}:${tenantId}:${userId}:${agentId}`;
}

export function readStoredChat(
  storageKey: string | null,
  storage: ChatStorage = window.sessionStorage,
): StoredChat | null {
  if (!storageKey) return null;
  try {
    const parsed = JSON.parse(storage.getItem(storageKey) ?? "null") as StoredChat | null;
    if (
      !parsed ||
      typeof parsed.sessionId !== "string" ||
      !parsed.sessionId ||
      !Array.isArray(parsed.messages)
    ) return null;
    return parsed;
  } catch {
    return null;
  }
}

export function writeStoredChat(
  storageKey: string | null,
  messages: Msg[],
  latest: ChatResponse | null,
  sessionId: string,
  storage: ChatStorage = window.sessionStorage,
): void {
  if (!storageKey) return;
  try {
    const snapshot: StoredChat = {
      sessionId,
      messages: messages.slice(-40),
      latest,
    };
    storage.setItem(storageKey, JSON.stringify(snapshot));
  } catch {
    // Storage may be disabled; in-memory chat remains usable.
  }
}
