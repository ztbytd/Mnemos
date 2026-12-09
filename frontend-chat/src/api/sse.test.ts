import assert from "node:assert/strict";
import test from "node:test";

import { consumeSseStream, parseSseFrame } from "./sse.ts";

test("parses named JSON events and ignores heartbeat comments", () => {
  assert.equal(parseSseFrame(": keepalive"), null);
  assert.deepEqual(
    parseSseFrame('event: delta\r\ndata: {"text":"你"}'),
    { event: "delta", data: { text: "你" } },
  );
});

test("consumes frames split across transport chunks", async () => {
  const encoder = new TextEncoder();
  const chunks = [
    'event: meta\ndata: {"write_event_id":"evt-1"}\n\nevent: del',
    'ta\ndata: {"text":"你"}\n\nevent: delta\ndata: {"text":"好"}\n\n',
    'event: done\ndata: {"reply":"你好"}\n\n',
  ];
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
      controller.close();
    },
  });
  const received: unknown[] = [];

  await consumeSseStream(stream, (event) => received.push(event));

  assert.deepEqual(received, [
    { event: "meta", data: { write_event_id: "evt-1" } },
    { event: "delta", data: { text: "你" } },
    { event: "delta", data: { text: "好" } },
    { event: "done", data: { reply: "你好" } },
  ]);
});

test("rejects malformed JSON instead of inventing stream state", () => {
  assert.throws(
    () => parseSseFrame("event: done\ndata: {broken"),
    SyntaxError,
  );
});
