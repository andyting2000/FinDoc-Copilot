import assert from "node:assert/strict";
import test from "node:test";

import {
  CHAT_SUGGESTION_MODES,
  CHAT_SUGGESTION_STATES,
  chatSuggestionState,
  countIndexedPdfs,
  submitSuggestion,
  suggestionModeForIndexedCount,
} from "./chatSuggestions.js";

function documentWithStatus(status, suffix = status) {
  return { document_id: `document-${suffix}`, status };
}

test("suggestion mode uses zero, one, and two-or-more indexed PDFs", () => {
  assert.equal(suggestionModeForIndexedCount(0), CHAT_SUGGESTION_MODES.NO_PDF);
  assert.equal(suggestionModeForIndexedCount(1), CHAT_SUGGESTION_MODES.SINGLE_PDF);
  assert.equal(suggestionModeForIndexedCount(2), CHAT_SUGGESTION_MODES.MULTI_PDF);
  assert.equal(suggestionModeForIndexedCount(3), CHAT_SUGGESTION_MODES.MULTI_PDF);
});

test("only indexed documents affect the suggestion count", () => {
  assert.equal(countIndexedPdfs([documentWithStatus("queued")]), 0);
  assert.equal(countIndexedPdfs([documentWithStatus("processing")]), 0);
  assert.equal(countIndexedPdfs([documentWithStatus("failed")]), 0);
  assert.equal(countIndexedPdfs([documentWithStatus("indexed")]), 1);
  assert.equal(
    countIndexedPdfs([
      documentWithStatus("indexed", "indexed-one"),
      documentWithStatus("processing", "processing-one"),
      documentWithStatus("processing", "processing-two"),
    ]),
    1,
  );
  assert.equal(
    countIndexedPdfs([
      documentWithStatus("indexed", "indexed-one"),
      documentWithStatus("indexed", "indexed-two"),
      documentWithStatus("queued", "queued-one"),
      documentWithStatus("queued", "queued-two"),
      documentWithStatus("queued", "queued-three"),
    ]),
    2,
  );
});

test("approved zero-PDF suggestions and subtitle are configured", () => {
  const state = chatSuggestionState(0);
  assert.equal(
    state.subtitle,
    "Ask a financial question, or upload a PDF for document-based analysis.",
  );
  assert.deepEqual(state.suggestions, [
    {
      label: "How should I analyse an annual report?",
      prompt: "Which sections of an annual report should I review first, and what should I look for in each section?",
    },
    {
      label: "Which financial ratios matter most?",
      prompt: "Which financial ratios are most useful for assessing liquidity, leverage, profitability and operating efficiency?",
    },
    {
      label: "How can I spot financial red flags?",
      prompt: "What financial warning signs should I look for in a company's annual report before making a decision?",
    },
  ]);
});

test("approved single-PDF suggestions and subtitle are configured", () => {
  const state = chatSuggestionState(1);
  assert.equal(
    state.subtitle,
    "Ask about figures, trends, liabilities and financial notes in your uploaded PDF.",
  );
  assert.deepEqual(state.suggestions, [
    {
      label: "Compare 2024 and 2023 performance",
      prompt: "Compare the company's 2024 and 2023 financial performance using revenue, profit or loss before tax, total assets and major liabilities. Highlight the most important changes.",
    },
    {
      label: "How should I interpret year-over-year changes?",
      prompt: "How should increases and decreases be interpreted when comparing financial statement figures year over year?",
    },
    {
      label: "Analyse the company\u2019s liabilities",
      prompt: "What are the company's main liabilities in 2024, and how did the major liability items change compared with 2023?",
    },
  ]);
});

test("approved multi-PDF suggestions and subtitle are configured", () => {
  const state = chatSuggestionState(2);
  assert.equal(state, CHAT_SUGGESTION_STATES[CHAT_SUGGESTION_MODES.MULTI_PDF]);
  assert.equal(
    state.subtitle,
    "Compare figures, performance and risks across your uploaded financial documents.",
  );
  assert.deepEqual(state.suggestions, [
    {
      label: "Compare the uploaded companies",
      prompt: "Compare the uploaded companies using revenue, profit or loss before tax, total assets and major liabilities. Clearly separate the results by company and reporting period.",
    },
    {
      label: "How should I compare companies fairly?",
      prompt: "What should I check before comparing year-over-year financial changes across companies with different sizes, currencies or reporting units?",
    },
    {
      label: "Compare financial strengths and risks",
      prompt: "Compare the uploaded companies' financial strengths and risks using liquidity, profitability, asset position and major liabilities. Distinguish clearly between document facts and interpretation.",
    },
  ]);
});

test("suggestion click submits the configured full prompt exactly once", () => {
  const suggestion = chatSuggestionState(2).suggestions[0];
  const submitted = [];

  assert.equal(submitSuggestion(suggestion, (prompt) => submitted.push(prompt)), true);
  assert.deepEqual(submitted, [suggestion.prompt]);
  assert.notEqual(suggestion.label, suggestion.prompt);
});
