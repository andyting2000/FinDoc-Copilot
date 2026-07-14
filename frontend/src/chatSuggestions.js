import { isRagReadyPdf } from "./pdfStatus.js";

export const CHAT_SUGGESTION_MODES = {
  NO_PDF: "noPdf",
  SINGLE_PDF: "singlePdf",
  MULTI_PDF: "multiPdf",
};

export const CHAT_SUGGESTION_STATES = {
  [CHAT_SUGGESTION_MODES.NO_PDF]: {
    subtitle: "Ask a financial question, or upload a PDF for document-based analysis.",
    suggestions: [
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
    ],
  },
  [CHAT_SUGGESTION_MODES.SINGLE_PDF]: {
    subtitle: "Ask about figures, trends, liabilities and financial notes in your uploaded PDF.",
    suggestions: [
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
    ],
  },
  [CHAT_SUGGESTION_MODES.MULTI_PDF]: {
    subtitle: "Compare figures, performance and risks across your uploaded financial documents.",
    suggestions: [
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
    ],
  },
};

export function countIndexedPdfs(documents) {
  return (documents || []).filter(isRagReadyPdf).length;
}

export function suggestionModeForIndexedCount(indexedPdfCount) {
  if (indexedPdfCount === 1) return CHAT_SUGGESTION_MODES.SINGLE_PDF;
  if (indexedPdfCount >= 2) return CHAT_SUGGESTION_MODES.MULTI_PDF;
  return CHAT_SUGGESTION_MODES.NO_PDF;
}

export function chatSuggestionState(indexedPdfCount) {
  return CHAT_SUGGESTION_STATES[suggestionModeForIndexedCount(indexedPdfCount)];
}

export function submitSuggestion(suggestion, submitPrompt) {
  if (!suggestion?.prompt || typeof submitPrompt !== "function") return false;
  submitPrompt(suggestion.prompt);
  return true;
}
