import test from "node:test";
import assert from "node:assert/strict";
import { createAttachmentQueue } from "../src/chat/useAttachmentQueue.js";
import { activeAttachmentIds, markAttachmentsExpired } from "../src/chat/chat-files.js";
import { buildChatHistory, streamChat, streamWork } from "../src/chat/chat-stream.js";

function pendingUploads() {
  const sent = [];
  const removed = [];
  let finish;
  async function upload(file) {
    sent.push(file.name);
    if (file.name === "a.txt") await new Promise((resolve) => { finish = resolve; });
    return { id: file.name };
  }
  const queue = createAttachmentQueue(() => {}, upload, (id, owner) => removed.push([id, owner]));
  const uploading = queue.addFiles([{ name: "a.txt", size: 1 }, { name: "b.txt", size: 1 }], { owner: "demo" });
  return { queue, uploading, finish, sent, removed };
}

test("removing the second queued file prevents the request", async () => {
  const { queue, uploading, finish, sent } = pendingUploads();
  queue.removePending(queue.current[1].localId);
  finish();
  await uploading;
  assert.deepEqual(sent, ["a.txt"]);
  assert.deepEqual(queue.current.map((item) => item.id), ["a.txt"]);
});

test("clearing the workspace cancels queued files and deletes a late response for the original owner", async () => {
  const { queue, uploading, finish, sent, removed } = pendingUploads();
  queue.clear();
  finish();
  await uploading;
  assert.deepEqual(sent, ["a.txt"]);
  assert.deepEqual(removed, [["a.txt", "demo"]]);
  assert.deepEqual(queue.current, []);
});

test("a file used by a sent message survives composer cleanup", async () => {
  const { queue, uploading, finish, removed } = pendingUploads();
  finish();
  await uploading;
  queue.sent();
  queue.clear();
  assert.deepEqual(removed, []);
});

for (const stream of [streamChat, streamWork]) {
  test(stream.name + " only expires missing ids from this request", async () => {
    const messages = [{ role: "user", attachments: [{ id: "old" }, { id: "fresh" }, { id: "other" }] }];
    const detail = { code: "CHAT_ATTACHMENT_EXPIRED", missing_ids: ["old", "other"] };
    await assert.rejects(stream({ attachment_ids: ["old", "fresh"] }, () => {}, null,
      async () => Response.json({ detail }, { status: 410 })), (err) => {
      assert.equal(err.code, detail.code);
      assert.deepEqual(activeAttachmentIds(markAttachmentsExpired(messages, err.missingIds)), ["fresh", "other"]);
      return true;
    });
  });
}

test("continuation carries the end of a long partial answer", () => {
  const message = { role: "assistant", status: "done", truncated: true, content: "a".repeat(64000) + "last" };
  assert.ok(buildChatHistory([message])[0].content.endsWith("last"));
});
