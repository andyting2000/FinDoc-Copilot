const INLINE_TOKEN_RE = /(\*\*[^*]+\*\*|\*[^*\n]+\*|`[^`\n]+`|\[[^\]\n]+\]\([^) \n]+\))/g;

export function parseMarkdownBlocks(content) {
  const lines = normalizeMarkdown(content).split("\n");
  const blocks = [];
  let index = 0;

  while (index < lines.length) {
    const line = lines[index];

    if (!line.trim()) {
      index += 1;
      continue;
    }

    if (line.startsWith("```")) {
      const language = line.slice(3).trim();
      const codeLines = [];
      index += 1;
      while (index < lines.length && !lines[index].startsWith("```")) {
        codeLines.push(lines[index]);
        index += 1;
      }
      if (index < lines.length) index += 1;
      blocks.push({ type: "code", language, content: codeLines.join("\n") });
      continue;
    }

    if (isMarkdownTableStart(lines, index)) {
      const tableLines = [lines[index]];
      index += 2;
      while (index < lines.length && isMarkdownTableRow(lines[index])) {
        tableLines.push(lines[index]);
        index += 1;
      }
      blocks.push(parseMarkdownTable(tableLines));
      continue;
    }

    const heading = line.match(/^(#{1,3})\s+(.+)$/);
    if (heading) {
      blocks.push({
        type: "heading",
        level: heading[1].length,
        content: heading[2].trim(),
      });
      index += 1;
      continue;
    }

    if (/^>\s?/.test(line)) {
      const quoteLines = [];
      while (index < lines.length && /^>\s?/.test(lines[index])) {
        quoteLines.push(lines[index].replace(/^>\s?/, ""));
        index += 1;
      }
      blocks.push({ type: "blockquote", content: quoteLines.join("\n") });
      continue;
    }

    if (/^\s*[-*]\s+/.test(line)) {
      const items = [];
      while (index < lines.length && /^\s*[-*]\s+/.test(lines[index])) {
        items.push(lines[index].replace(/^\s*[-*]\s+/, "").trim());
        index += 1;
      }
      blocks.push({ type: "list", ordered: false, items });
      continue;
    }

    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (index < lines.length && /^\s*\d+\.\s+/.test(lines[index])) {
        items.push(lines[index].replace(/^\s*\d+\.\s+/, "").trim());
        index += 1;
      }
      blocks.push({ type: "list", ordered: true, items });
      continue;
    }

    const paragraphLines = [line];
    index += 1;
    while (
      index < lines.length &&
      lines[index].trim() &&
      !lines[index].startsWith("```") &&
      !/^(#{1,3})\s+/.test(lines[index]) &&
      !/^>\s?/.test(lines[index]) &&
      !/^\s*[-*]\s+/.test(lines[index]) &&
      !/^\s*\d+\.\s+/.test(lines[index]) &&
      !isMarkdownTableStart(lines, index)
    ) {
      paragraphLines.push(lines[index]);
      index += 1;
    }
    blocks.push({ type: "paragraph", content: paragraphLines.join("\n") });
  }

  return blocks;
}

export function finalizeMarkdownContent(content) {
  return normalizeMarkdown(content);
}

export function hasIncompleteMarkdown(content) {
  const lines = normalizeMarkdown(content).split("\n");
  const fenceCount = lines.filter((line) => line.trimStart().startsWith("```")).length;
  if (fenceCount % 2 !== 0) return true;

  if (lines.some((line) => {
    const trimmed = line.trim();
    return trimmed.startsWith("|") && !trimmed.endsWith("|");
  })) {
    return true;
  }

  for (let index = 0; index < lines.length - 1; index += 1) {
    if (!isMarkdownTableRow(lines[index])) continue;
    const separators = splitTableRow(lines[index + 1]);
    if (!separators.length || !separators.every((cell) => /^:?-{3,}:?$/.test(cell))) {
      continue;
    }
    const columns = splitTableRow(lines[index]);
    if (
      index + 2 >= lines.length ||
      !isMarkdownTableRow(lines[index + 2]) ||
      splitTableRow(lines[index + 2]).length !== columns.length
    ) {
      return true;
    }
  }
  return false;
}

export function isNumericLike(value) {
  return /^[(+-]?[$€£A-Z]{0,4}\s?[\d,]+(?:\.\d+)?%?\)?$/i.test(String(value).trim());
}

export function parseInlineMarkdown(content) {
  const parts = [];
  let lastIndex = 0;
  for (const match of content.matchAll(INLINE_TOKEN_RE)) {
    if (match.index > lastIndex) {
      parts.push({ type: "text", content: content.slice(lastIndex, match.index) });
    }

    const token = match[0];
    if (token.startsWith("**")) {
      parts.push({ type: "strong", content: token.slice(2, -2) });
    } else if (token.startsWith("*")) {
      parts.push({ type: "emphasis", content: token.slice(1, -1) });
    } else if (token.startsWith("`")) {
      parts.push({ type: "inlineCode", content: token.slice(1, -1) });
    } else {
      const link = token.match(/^\[([^\]\n]+)\]\(([^) \n]+)\)$/);
      if (link && isSafeLink(link[2])) {
        parts.push({ type: "link", content: link[1], href: link[2] });
      } else {
        parts.push({ type: "text", content: token });
      }
    }
    lastIndex = match.index + token.length;
  }

  if (lastIndex < content.length) {
    parts.push({ type: "text", content: content.slice(lastIndex) });
  }

  return parts.length ? parts : [{ type: "text", content }];
}

function normalizeMarkdown(content) {
  return (content || "").replace(/\r\n/g, "\n").replace(/\r/g, "\n").trim();
}

function isSafeLink(href) {
  return /^(https?:|mailto:)/i.test(href);
}

function isMarkdownTableStart(lines, index) {
  if (!isMarkdownTableRow(lines[index]) || index + 1 >= lines.length) return false;
  const columns = splitTableRow(lines[index]);
  const separators = splitTableRow(lines[index + 1]);
  return (
    columns.length > 0 &&
    columns.length === separators.length &&
    separators.every((cell) => /^:?-{3,}:?$/.test(cell)) &&
    index + 2 < lines.length &&
    isMarkdownTableRow(lines[index + 2]) &&
    splitTableRow(lines[index + 2]).length === columns.length
  );
}

function isMarkdownTableRow(line) {
  return /^\s*\|.+\|\s*$/.test(line);
}

function parseMarkdownTable(lines) {
  const rows = lines.map(splitTableRow);
  const columns = rows[0] || [];
  const dataRows = rows.slice(1).filter((row) => row.length === columns.length);

  return {
    type: "table",
    columns,
    rows: dataRows.map((values) =>
      columns.map((column, index) => ({
        column,
        value: values[index] || "",
      })),
    ),
    numericColumns: columns.filter((_column, columnIndex) =>
      dataRows.length > 0 &&
      dataRows.every((row) => {
        const value = row[columnIndex] || "";
        return !value || isNumericLike(value);
      }),
    ),
  };
}

function splitTableRow(line) {
  const text = line.trim().replace(/^\|/, "").replace(/\|$/, "");
  const cells = [];
  let cell = "";
  for (let index = 0; index < text.length; index += 1) {
    const character = text[index];
    if (character === "\\" && text[index + 1] === "|") {
      cell += "|";
      index += 1;
      continue;
    }
    if (character === "|") {
      cells.push(cell.trim());
      cell = "";
      continue;
    }
    cell += character;
  }
  cells.push(cell.trim());
  return cells;
}
