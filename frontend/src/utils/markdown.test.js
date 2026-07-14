import assert from "node:assert/strict";
import test from "node:test";

import {
  finalizeMarkdownContent,
  hasIncompleteMarkdown,
  parseInlineMarkdown,
  parseMarkdownBlocks,
} from "./markdown.js";

test("parseMarkdownBlocks recognizes headings, lists, blockquotes, and fenced code", () => {
  const blocks = parseMarkdownBlocks(`## Summary

This is **important**.

- First
- Second

> Source note

\`\`\`python
print("hello")
\`\`\``);

  assert.equal(blocks[0].type, "heading");
  assert.equal(blocks[0].level, 2);
  assert.equal(blocks[0].content, "Summary");
  assert.deepEqual(blocks[2], {
    type: "list",
    ordered: false,
    items: ["First", "Second"],
  });
  assert.deepEqual(blocks[3], {
    type: "blockquote",
    content: "Source note",
  });
  assert.equal(blocks[4].type, "code");
  assert.equal(blocks[4].content, 'print("hello")');
});

test("parseMarkdownBlocks recognizes pipe tables as structured table blocks", () => {
  const blocks = parseMarkdownBlocks(`Intro text.

| Item | Amount (MYR) | Note |
| --- | ---: | --- |
| Cash | 1,200 | Audited |
| Debt | (500) | Estimate |`);

  assert.equal(blocks[0].type, "paragraph");
  assert.equal(blocks[1].type, "table");
  assert.deepEqual(blocks[1].columns, ["Item", "Amount (MYR)", "Note"]);
  assert.deepEqual(blocks[1].rows, [
    [
      { column: "Item", value: "Cash" },
      { column: "Amount (MYR)", value: "1,200" },
      { column: "Note", value: "Audited" },
    ],
    [
      { column: "Item", value: "Debt" },
      { column: "Amount (MYR)", value: "(500)" },
      { column: "Note", value: "Estimate" },
    ],
  ]);
  assert.deepEqual(blocks[1].numericColumns, ["Amount (MYR)"]);
});

test("parseMarkdownBlocks renders multiple complete GFM tables independently", () => {
  const blocks = parseMarkdownBlocks(`### First

| Metric | 2024 |
| --- | ---: |
| Revenue | 1,200 |

### Second

| Metric | 2024 |
| --- | ---: |
| Assets | 2,400 |`);

  assert.equal(blocks.filter((block) => block.type === "table").length, 2);
  assert.equal(blocks[1].rows[0][1].value, "1,200");
  assert.equal(blocks[3].rows[0][1].value, "2,400");
});

test("table parser preserves escaped pipes and rejects malformed data rows", () => {
  const blocks = parseMarkdownBlocks(`| Metric | Note |
| --- | --- |
| Revenue \\| turnover | Audited |
| Broken |`);

  assert.equal(blocks[0].type, "table");
  assert.deepEqual(blocks[0].rows, [
    [
      { column: "Metric", value: "Revenue | turnover" },
      { column: "Note", value: "Audited" },
    ],
  ]);
});

test("full completed content reparses a streamed table fragment", () => {
  const partial = parseMarkdownBlocks("| Metric | 2024 |\n| --- | ---: |");
  const completed = parseMarkdownBlocks(finalizeMarkdownContent("| Metric | 2024 |\n| --- | ---: |\n| Revenue | 1,200 |\n"));

  assert.notEqual(partial[0].type, "table");
  assert.equal(completed[0].type, "table");
  assert.equal(completed[0].rows[0][1].value, "1,200");
});

test("completed tables pass markdown completion validation", () => {
  assert.equal(
    hasIncompleteMarkdown("| Metric | 2024 |\n| --- | ---: |\n| Revenue | 1,200 |"),
    false,
  );
});

test("partial table rows and unclosed code fences fail markdown completion validation", () => {
  assert.equal(
    hasIncompleteMarkdown("| Metric | 2024 |\n| --- | ---: |\n| Profit"),
    true,
  );
  assert.equal(hasIncompleteMarkdown("```text\npartial"), true);
});

test("parseInlineMarkdown recognizes bold, italic, inline code, and safe links", () => {
  const parts = parseInlineMarkdown("This is **bold**, *italic*, `code`, and [docs](https://example.com).");

  assert(parts.some((part) => part.type === "strong" && part.content === "bold"));
  assert(parts.some((part) => part.type === "emphasis" && part.content === "italic"));
  assert(parts.some((part) => part.type === "inlineCode" && part.content === "code"));
  assert(parts.some((part) => part.type === "link" && part.href === "https://example.com"));
});

test("parseInlineMarkdown leaves unsafe links as text", () => {
  const parts = parseInlineMarkdown("[bad](javascript:alert(1))");

  assert.equal(parts.some((part) => part.type === "link"), false);
  assert.equal(parts.map((part) => part.content).join(""), "[bad](javascript:alert(1))");
});
