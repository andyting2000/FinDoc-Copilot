import {
    finalizeMarkdownContent,
    isNumericLike,
    parseInlineMarkdown,
    parseMarkdownBlocks,
} from "../utils/markdown";

/**
 * Renders a chat message.
 * - Valid JSON: green code block
 * - Assistant markdown: constrained React-rendered markdown
 * - Plain text: normal text with line breaks preserved
 */
export default function MessageContent({ content, renderMarkdown = false, isStreaming = false }) {
    const parsed = tryParseJSON(content.trim());

    if (parsed) {
        const structuredTable = normalizeStructuredTable(parsed);
        if (structuredTable) {
            return <StructuredTableMessage table={structuredTable} />;
        }

        return (
            <pre className="m-0 overflow-x-auto rounded-lg bg-gray-900 p-3 text-xs leading-relaxed text-green-400">
                {JSON.stringify(parsed, null, 2)}
            </pre>
        );
    }

    if (renderMarkdown) {
        return <MarkdownContent key={isStreaming ? "streaming" : "complete"} content={content} isStreaming={isStreaming} />;
    }

    return <span className="whitespace-pre-wrap">{content}</span>;
}

function MarkdownContent({ content, isStreaming = false }) {
    const blocks = parseMarkdownBlocks(
        isStreaming ? content : finalizeMarkdownContent(content)
    );

    return (
        <div className="space-y-3 whitespace-normal">
            {blocks.map((block, index) => renderBlock(block, index))}
        </div>
    );
}

function renderBlock(block, index) {
    if (block.type === "heading") {
        const className = "font-semibold leading-snug text-gray-950 dark:text-white";
        if (block.level === 1) {
            return <h1 key={index} className={`${className} text-lg`}>{renderInline(block.content)}</h1>;
        }
        if (block.level === 2) {
            return <h2 key={index} className={`${className} text-base`}>{renderInline(block.content)}</h2>;
        }
        return <h3 key={index} className={`${className} text-sm`}>{renderInline(block.content)}</h3>;
    }

    if (block.type === "code") {
        return (
            <pre
                key={index}
                className="overflow-x-auto rounded-lg bg-gray-900 p-3 text-xs leading-relaxed text-gray-100"
            >
                <code>{block.content}</code>
            </pre>
        );
    }

    if (block.type === "blockquote") {
        return (
            <blockquote
                key={index}
                className="border-l-4 border-teal-300 pl-3 text-gray-600 dark:border-teal-700 dark:text-gray-300"
            >
                {renderInline(block.content)}
            </blockquote>
        );
    }

    if (block.type === "list") {
        const ListTag = block.ordered ? "ol" : "ul";
        return (
            <ListTag
                key={index}
                className={`${block.ordered ? "list-decimal" : "list-disc"} space-y-1 pl-5`}
            >
                {block.items.map((item, itemIndex) => (
                    <li key={itemIndex}>{renderInline(item)}</li>
                ))}
            </ListTag>
        );
    }

    if (block.type === "table") {
        return (
            <FinancialTable
                key={index}
                columns={block.columns}
                rows={block.rows.map((row) =>
                    Object.fromEntries(row.map((cell) => [cell.column, cell.value]))
                )}
                numericColumns={block.numericColumns}
            />
        );
    }

    return (
        <p key={index} className="whitespace-pre-wrap">
            {renderInline(block.content)}
        </p>
    );
}

function StructuredTableMessage({ table }) {
    return (
        <div className="space-y-3">
            {table.title && (
                <h2 className="text-base font-semibold leading-snug text-gray-950 dark:text-white">
                    {table.title}
                </h2>
            )}
            {table.intro && (
                <MarkdownContent content={table.intro} />
            )}
            <FinancialTable
                columns={table.columns}
                rows={table.rows}
                numericColumns={table.numericColumns}
                caption={table.title}
            />
            {table.notes.length > 0 && (
                <div className="space-y-1 text-xs text-gray-600 dark:text-gray-300">
                    {table.notes.map((note, index) => (
                        <p key={index}>{note}</p>
                    ))}
                </div>
            )}
        </div>
    );
}

function FinancialTable({ columns, rows, numericColumns = [], caption = "" }) {
    return (
        <div className="overflow-x-auto rounded-lg border border-gray-200 dark:border-gray-700">
            <table className="min-w-full border-collapse text-left text-xs" aria-label={caption || "Financial table"}>
                {caption && <caption className="sr-only">{caption}</caption>}
                <thead className="bg-gray-50 text-gray-600 dark:bg-gray-900 dark:text-gray-300">
                    <tr>
                        {columns.map((column) => {
                            const numeric = numericColumns.includes(column);
                            return (
                                <th
                                    key={column}
                                    scope="col"
                                    className={`border-b border-gray-200 px-3 py-2 font-semibold dark:border-gray-700 ${numeric ? "text-right" : "text-left"}`}
                                >
                                    {renderInline(String(column))}
                                </th>
                            );
                        })}
                    </tr>
                </thead>
                <tbody className="divide-y divide-gray-100 bg-white dark:divide-gray-800 dark:bg-gray-800">
                    {rows.map((row, rowIndex) => (
                        <tr key={rowIndex}>
                            {columns.map((column) => {
                                const value = valueForColumn(row, column);
                                const numeric = numericColumns.includes(column);
                                return (
                                    <td
                                        key={column}
                                        className={`px-3 py-2 align-top text-gray-800 dark:text-gray-100 ${numeric ? "text-right tabular-nums" : "text-left"}`}
                                    >
                                        {renderInline(String(value))}
                                    </td>
                                );
                            })}
                        </tr>
                    ))}
                </tbody>
            </table>
        </div>
    );
}

function normalizeStructuredTable(parsed) {
    const source = Array.isArray(parsed) ? { rows: parsed } : parsed;
    if (!source || typeof source !== "object") return null;

    const rawRows = Array.isArray(source.rows)
        ? source.rows
        : Array.isArray(source.data)
            ? source.data
            : null;
    if (!rawRows || rawRows.length === 0) return null;

    const columns = normalizeColumns(source.columns, rawRows);
    if (columns.length === 0) return null;

    const rows = rawRows.map((row) => normalizeRow(row, columns));
    const numericColumns = normalizeNumericColumns(source, columns, rows);
    return {
        title: stringOrEmpty(source.title || source.heading),
        intro: stringOrEmpty(source.intro || source.summary || source.prose),
        columns,
        rows,
        numericColumns,
        notes: normalizeNotes(source.notes || source.note),
    };
}

function normalizeColumns(rawColumns, rows) {
    if (Array.isArray(rawColumns) && rawColumns.length > 0) {
        return rawColumns
            .map((column) => {
                if (typeof column === "string") return column;
                if (column && typeof column === "object") return column.label || column.key || column.name || "";
                return "";
            })
            .filter(Boolean);
    }

    const firstRow = rows[0];
    if (firstRow && typeof firstRow === "object" && !Array.isArray(firstRow)) {
        return Object.keys(firstRow);
    }
    return [];
}

function normalizeRow(row, columns) {
    if (Array.isArray(row)) {
        return Object.fromEntries(columns.map((column, index) => [column, row[index] ?? ""]));
    }
    if (row && typeof row === "object") {
        return Object.fromEntries(columns.map((column) => [column, row[column] ?? ""]));
    }
    return Object.fromEntries(columns.map((column, index) => [column, index === 0 ? row : ""]));
}

function normalizeNumericColumns(source, columns, rows) {
    const explicit = source.numeric_columns || source.numericColumns;
    if (Array.isArray(explicit)) {
        return explicit.filter((column) => columns.includes(column));
    }
    return columns.filter((column) =>
        rows.length > 0 &&
        rows.every((row) => {
            const value = valueForColumn(row, column);
            return value === "" || value === null || value === undefined || isNumericLike(value);
        }),
    );
}

function normalizeNotes(notes) {
    if (!notes) return [];
    if (Array.isArray(notes)) return notes.map(String).filter(Boolean);
    return [String(notes)];
}

function valueForColumn(row, column) {
    return row[column] ?? "";
}

function stringOrEmpty(value) {
    return typeof value === "string" ? value : "";
}

function renderInline(content) {
    return parseInlineMarkdown(content).map((part, index) => {
        if (part.type === "strong") {
            return <strong key={index} className="font-semibold">{part.content}</strong>;
        }
        if (part.type === "emphasis") {
            return <em key={index}>{part.content}</em>;
        }
        if (part.type === "inlineCode") {
            return (
                <code
                    key={index}
                    className="rounded bg-gray-100 px-1 py-0.5 text-[0.85em] text-gray-900 dark:bg-gray-700 dark:text-gray-100"
                >
                    {part.content}
                </code>
            );
        }
        if (part.type === "link") {
            return (
                <a
                    key={index}
                    href={part.href}
                    target="_blank"
                    rel="noreferrer"
                    className="text-teal-700 underline underline-offset-2 dark:text-teal-300"
                >
                    {part.content}
                </a>
            );
        }
        return part.content;
    });
}

function tryParseJSON(text) {
    if (!text.startsWith("{") && !text.startsWith("[")) return null;
    try {
        return JSON.parse(text);
    } catch {
        return null;
    }
}
