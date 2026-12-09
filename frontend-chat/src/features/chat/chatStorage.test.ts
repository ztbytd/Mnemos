import assert from "node:assert/strict";
import test from "node:test";

import type { ChatResponse } from "@/api/types";

import {
  chatHistoryStorageKey,
  readStoredChat,
  type Msg,
  writeStoredChat,
} from "./chatStorage.ts";

function memoryStorage() {
  const values = new Map<string, string>();
  return {
    getItem(key: string) {
      return values.get(key) ?? null;
    },
    setItem(key: string, value: string) {
      values.set(key, value);
    },
  };
}

test("restores the event id needed to resume memory-status polling", () => {
  const storage = memoryStorage();
  const key = chatHistoryStorageKey("tenant-a", "user-a", "frontend-chat");
  const response = {
    reply: "done",
    write_event_id: "event-123",
    memory_status: "pending",
  } as ChatResponse;
  const messages: Msg[] = [
    { role: "user", text: "remember this" },
    { role: "assistant", data: response },
  ];

  writeStoredChat(key, messages, response, "session-1", storage);
  const restored = readStoredChat(key, storage);

  assert.equal(restored?.latest?.write_event_id, "event-123");
  assert.equal(restored?.sessionId, "session-1");
  assert.equal(restored?.latest?.memory_status, "pending");
  assert.equal(
    restored?.messages[1]?.role === "assistant"
      ? restored.messages[1].data.write_event_id
      : null,
    "event-123",
  );
});

test("isolates histories by tenant, user, and agent", () => {
  assert.notEqual(
    chatHistoryStorageKey("tenant-a", "user-a", "agent-a"),
    chatHistoryStorageKey("tenant-a", "user-b", "agent-a"),
  );
  assert.notEqual(
    chatHistoryStorageKey("tenant-a", "user-a", "agent-a"),
    chatHistoryStorageKey("tenant-b", "user-a", "agent-a"),
  );
  assert.notEqual(
    chatHistoryStorageKey("tenant-a", "user-a", "agent-a"),
    chatHistoryStorageKey("tenant-a", "user-a", "agent-b"),
  );
});

test("keeps only the latest 40 messages and ignores malformed storage", () => {
  const storage = memoryStorage();
  const key = chatHistoryStorageKey("tenant-a", "user-a", "frontend-chat");
  const messages: Msg[] = Array.from({ length: 45 }, (_, index) => ({
    role: "user",
    text: String(index),
  }));

  writeStoredChat(key, messages, null, "session-2", storage);
  const restored = readStoredChat(key, storage);

  assert.equal(restored?.messages.length, 40);
  assert.deepEqual(restored?.messages[0], { role: "user", text: "5" });

  storage.setItem(key!, "{not-json");
  assert.equal(readStoredChat(key, storage), null);
});

test("restores a memory-only event for status polling", () => {
  const storage = memoryStorage();
  const key = chatHistoryStorageKey("tenant-a", "user-a", "frontend-chat");
  const messages: Msg[] = [
    { role: "user", text: "我叫叶良辰" },
    {
      role: "memory",
      eventId: "evt-memory",
      extractionQueued: true,
      agentId: "frontend-chat",
    },
  ];

  writeStoredChat(key, messages, null, "session-3", storage);

  const restored = readStoredChat(key, storage);
  assert.deepEqual(restored?.messages[1], messages[1]);
});
