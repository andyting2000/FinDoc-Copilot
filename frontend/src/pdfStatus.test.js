import assert from "node:assert/strict";
import test from "node:test";

import {
  isPdfInFlight,
  isRagReadyPdf,
  pdfStatusText,
  validatePdfSelection,
} from "./pdfStatus.js";

test("queued and processing PDFs remain in flight but are not RAG-ready", () => {
  assert.equal(isPdfInFlight({ status: "queued" }), true);
  assert.equal(isPdfInFlight({ status: "processing" }), true);
  assert.equal(isRagReadyPdf({ status: "queued" }), false);
  assert.equal(isRagReadyPdf({ status: "processing" }), false);
  assert.equal(isRagReadyPdf({ status: "failed" }), false);
  assert.equal(isRagReadyPdf({ status: "indexed" }), true);
});

test("document statuses render independently", () => {
  assert.equal(pdfStatusText({ status: "queued" }), "Queued");
  assert.equal(pdfStatusText({ status: "processing" }), "Processing...");
  assert.equal(pdfStatusText({ status: "indexed" }, "3 pages"), "Indexed · 3 pages");
  assert.equal(
    pdfStatusText({ status: "failed", error_message: "Parser unavailable" }),
    "Failed: Parser unavailable",
  );
});

test("multi-file selection accepts PDFs and reports invalid files", () => {
  const selection = validatePdfSelection([
    { name: "first.pdf" },
    { name: "SECOND.PDF" },
    { name: "notes.txt" },
  ]);

  assert.deepEqual(selection.pdfFiles.map((file) => file.name), ["first.pdf", "SECOND.PDF"]);
  assert.deepEqual(selection.invalidFiles.map((file) => file.name), ["notes.txt"]);
});
