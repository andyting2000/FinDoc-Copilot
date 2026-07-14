import assert from "node:assert/strict";
import test from "node:test";

import { hydrateChatSession } from "./sessionHydration.js";

test("hydrateChatSession keeps PDF metadata when the document still exists", () => {
  const document = {
    document_id: "doc-1",
    filename: "statement.pdf",
  };

  const session = hydrateChatSession(
    {
      id: "session-1",
      title: "Revenue",
      document_id: "doc-1",
      documentName: "old-name.pdf",
    },
    new Map([["doc-1", document]]),
  );

  assert.equal(session.id, "session-1");
  assert.equal(session.title, "Revenue");
  assert.equal(session.document, document);
  assert.equal(session.documentName, "statement.pdf");
});

test("hydrateChatSession clears stale PDF metadata after document deletion", () => {
  const session = hydrateChatSession(
    {
      id: "session-2",
      title: "Deleted PDF chat",
      document_id: "deleted-doc",
      documentName: "deleted.pdf",
    },
    new Map(),
  );

  assert.equal(session.document, null);
  assert.equal(session.documentName, "");
});
