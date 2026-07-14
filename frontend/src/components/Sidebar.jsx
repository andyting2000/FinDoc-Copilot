import { pdfStatusText } from "../pdfStatus";

export default function Sidebar({
    collapsed,
    uploadedPdfs,
    chatSessions,
    activeSessionId,
    onToggle,
    onSelectSession,
    onNewChat,
    onDeletePdf,
    onDeleteSession,
}) {
    function formatPageCount(totalPages) {
        if (totalPages === null || totalPages === undefined) {
            return "Pages unavailable";
        }

        const pageCount = Number(totalPages);
        if (!Number.isFinite(pageCount)) {
            return "Pages unavailable";
        }

        return `${pageCount} ${pageCount === 1 ? "page" : "pages"}`;
    }

    function TrashIcon() {
        return (
            <svg xmlns="http://www.w3.org/2000/svg" width="14" height="14"
                viewBox="0 0 24 24" fill="none" stroke="currentColor"
                strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"
                aria-hidden="true">
                <path d="M3 6h18" />
                <path d="M8 6V4h8v2" />
                <path d="M19 6l-1 14H6L5 6" />
                <path d="M10 11v5" />
                <path d="M14 11v5" />
            </svg>
        );
    }

    function ProcessingSpinner({ label, title }) {
        return (
            <span
                className="flex h-5 w-5 shrink-0 items-center justify-center"
                role="status"
                aria-label={label}
                title={title}
            >
                <span className="block h-3.5 w-3.5 animate-spin rounded-full border-2 border-teal-500 border-t-transparent dark:border-teal-400 dark:border-t-transparent" />
            </span>
        );
    }

    return (
        <aside
            className={`
                flex h-full shrink-0 flex-col border-r border-gray-200 bg-white transition-all duration-200 dark:border-gray-800 dark:bg-gray-900
                ${collapsed ? "w-14" : "w-64"}
            `}
        >
            <div className="flex h-12 items-center justify-between border-b border-gray-200 px-3 dark:border-gray-800">
                {!collapsed && (
                    <span className="text-sm font-semibold text-gray-800 dark:text-gray-100">
                        Workspace
                    </span>
                )}
                <button
                    type="button"
                    onClick={onToggle}
                    className="rounded-lg p-2 text-gray-500 transition-colors hover:bg-gray-100 hover:text-gray-800 dark:text-gray-400 dark:hover:bg-gray-800 dark:hover:text-gray-100"
                    aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
                    title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
                >
                    <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16"
                        viewBox="0 0 24 24" fill="none" stroke="currentColor"
                        strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                        {collapsed ? (
                            <>
                                <polyline points="9 18 15 12 9 6" />
                                <line x1="5" y1="4" x2="5" y2="20" />
                            </>
                        ) : (
                            <>
                                <polyline points="15 18 9 12 15 6" />
                                <line x1="19" y1="4" x2="19" y2="20" />
                            </>
                        )}
                    </svg>
                </button>
            </div>

            {!collapsed && (
                <div className="flex min-h-0 flex-1 flex-col gap-5 overflow-y-auto p-3">
                    <section>
                        <div className="mb-2 flex items-center justify-between">
                            <h2 className="text-xs font-semibold uppercase tracking-wide text-gray-400 dark:text-gray-500">
                                PDFs
                            </h2>
                        </div>
                        <div className="space-y-1">
                            {uploadedPdfs.length === 0 ? (
                                <p className="px-2 text-xs text-gray-400 dark:text-gray-500">
                                    Uploaded PDFs appear here.
                                </p>
                            ) : (
                                uploadedPdfs.map((pdf) => {
                                    const isQueued = pdf.status === "queued";
                                    const isProcessing = pdf.status === "processing";
                                    const subtitle = pdfStatusText(
                                        pdf,
                                        formatPageCount(pdf.total_pages),
                                    );

                                    return (
                                    <div
                                        key={pdf.document_id}
                                        className={`flex w-full items-center gap-2 rounded-lg px-2 py-2 text-xs ${
                                            isQueued || isProcessing
                                                ? "bg-gray-50 text-gray-500 dark:bg-gray-800/60 dark:text-gray-400"
                                                : "text-gray-600 dark:text-gray-300"
                                        }`}
                                    >
                                        <div className="min-w-0 flex-1">
                                            <span className="block truncate font-medium">{pdf.filename}</span>
                                            <span className="block truncate text-gray-400 dark:text-gray-500">
                                                {subtitle}
                                            </span>
                                        </div>
                                        {isProcessing && (
                                            <ProcessingSpinner
                                                label={`${pdf.filename} is processing`}
                                                title="Processing PDF"
                                            />
                                        )}
                                        {!pdf.isPending && (
                                            <button
                                                type="button"
                                                onClick={() => onDeletePdf(pdf)}
                                                className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg text-gray-400 transition-colors hover:bg-red-50 hover:text-red-600 dark:text-gray-500 dark:hover:bg-red-900/20 dark:hover:text-red-400"
                                                aria-label={`Delete PDF ${pdf.filename}`}
                                                title="Delete PDF"
                                            >
                                                <TrashIcon />
                                            </button>
                                        )}
                                    </div>
                                    );
                                })
                            )}
                        </div>
                    </section>

                    <section className="min-h-0 flex-1">
                        <div className="mb-2 flex items-center justify-between">
                            <h2 className="text-xs font-semibold uppercase tracking-wide text-gray-400 dark:text-gray-500">
                                Chat History
                            </h2>
                            <button
                                type="button"
                                onClick={onNewChat}
                                className="rounded-lg px-2 py-1 text-xs text-teal-600 transition-colors hover:bg-teal-50 dark:text-teal-400 dark:hover:bg-teal-900/30"
                            >
                                New
                            </button>
                        </div>
                        <div className="space-y-1">
                            {chatSessions.length === 0 ? (
                                <p className="px-2 text-xs text-gray-400 dark:text-gray-500">
                                    Chats appear here.
                                </p>
                            ) : (
                                chatSessions.map((session) => {
                                    const isGenerating = session.status === "generating";
                                    const isInterrupted = session.status === "interrupted";
                                    const subtitle = isGenerating
                                        ? "Waiting for AI response..."
                                        : isInterrupted
                                            ? "Response interrupted"
                                            : session.documentName || "General chat";

                                    return (
                                        <div
                                            key={session.id}
                                            className={`
                                            flex w-full items-center gap-2 rounded-lg text-xs transition-colors
                                            ${session.id === activeSessionId
                                                    ? "bg-gray-100 text-gray-900 dark:bg-gray-800 dark:text-gray-100"
                                                    : "text-gray-600 hover:bg-gray-100 dark:text-gray-300 dark:hover:bg-gray-800"
                                                }
                                        `}
                                        >
                                            <button
                                                type="button"
                                                onClick={() => onSelectSession(session)}
                                                className="min-w-0 flex-1 rounded-lg px-2 py-2 text-left"
                                                aria-label={`Open chat ${session.title}`}
                                            >
                                                <span className="block truncate font-medium">{session.title}</span>
                                                <span className="block truncate text-gray-400 dark:text-gray-500">
                                                    {subtitle}
                                                </span>
                                            </button>
                                            {isGenerating && (
                                                <ProcessingSpinner
                                                    label={`${session.title} is waiting for an AI response`}
                                                    title="Waiting for AI response"
                                                />
                                            )}
                                            <button
                                                type="button"
                                                onClick={() => onDeleteSession(session)}
                                                className="mr-1 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg text-gray-400 transition-colors hover:bg-red-50 hover:text-red-600 dark:text-gray-500 dark:hover:bg-red-900/20 dark:hover:text-red-400"
                                                aria-label={`Delete chat ${session.title}`}
                                                title="Delete chat"
                                            >
                                                <TrashIcon />
                                            </button>
                                        </div>
                                    );
                                })
                            )}
                        </div>
                    </section>
                </div>
            )}
        </aside>
    );
}
