import { useState, useRef, useEffect } from "react";
import { uploadPDF } from "../api/client";
import { chatSuggestionState, submitSuggestion } from "../chatSuggestions";
import { useStream } from "../hooks/useStream";
import { validatePdfSelection } from "../pdfStatus";
import MessageContent from "./MessageContent";

function MessageAvatar({ role }) {
    const isUser = role === "user";

    if (!isUser) {
        return (
            <span
                className="mt-1 flex h-7 w-7 shrink-0 items-center justify-center text-gray-900 dark:text-gray-100"
                aria-label="Assistant"
                title="ChatGPT"
            >
                <svg
                    viewBox="0 0 16 16"
                    aria-hidden="true"
                    className="h-5 w-5"
                    fill="currentColor"
                >
                    <path d="M14.949 6.547a3.94 3.94 0 0 0-.348-3.273 4.11 4.11 0 0 0-4.4-1.934A4.1 4.1 0 0 0 8.423.2 4.15 4.15 0 0 0 6.305.086a4.1 4.1 0 0 0-1.891.948 4.04 4.04 0 0 0-1.158 1.753 4.1 4.1 0 0 0-1.563.679A4 4 0 0 0 .554 4.72a3.99 3.99 0 0 0 .502 4.731 3.94 3.94 0 0 0 .346 3.274 4.11 4.11 0 0 0 4.402 1.933c.382.425.852.764 1.377.995.526.231 1.095.35 1.67.346 1.78.002 3.358-1.132 3.901-2.804a4.1 4.1 0 0 0 1.563-.68 4 4 0 0 0 1.14-1.253 3.99 3.99 0 0 0-.506-4.716m-6.097 8.406a3.05 3.05 0 0 1-1.945-.694l.096-.054 3.23-1.838a.53.53 0 0 0 .265-.455v-4.49l1.366.778q.02.011.025.035v3.722c-.003 1.653-1.361 2.992-3.037 2.996m-6.53-2.75a2.95 2.95 0 0 1-.36-2.01l.095.057L5.29 12.09a.53.53 0 0 0 .527 0l3.949-2.246v1.555a.05.05 0 0 1-.022.041L6.473 13.3c-1.454.826-3.311.335-4.15-1.098m-.85-6.94A3.02 3.02 0 0 1 3.07 3.949v3.785a.51.51 0 0 0 .262.451l3.93 2.237-1.366.779a.05.05 0 0 1-.048 0L2.585 9.342a2.98 2.98 0 0 1-1.113-4.094zm11.216 2.571L8.747 5.576l1.362-.776a.05.05 0 0 1 .048 0l3.265 1.86a3 3 0 0 1 1.173 1.207 2.96 2.96 0 0 1-.27 3.2 3.05 3.05 0 0 1-1.36.997V8.279a.52.52 0 0 0-.276-.445m1.36-2.015-.097-.057-3.226-1.855a.53.53 0 0 0-.53 0L6.249 6.153V4.598a.04.04 0 0 1 .019-.04L9.533 2.7a3.07 3.07 0 0 1 3.257.139c.474.325.843.778 1.066 1.303.223.526.289 1.103.191 1.664zM5.503 8.575 4.139 7.8a.05.05 0 0 1-.026-.037V4.049c0-.57.166-1.127.476-1.607s.752-.864 1.275-1.105a3.08 3.08 0 0 1 3.234.41l-.096.054-3.23 1.838a.53.53 0 0 0-.265.455zm.742-1.577 1.758-1 1.762 1v2l-1.755 1-1.762-1z" />
                </svg>
            </span>
        );
    }

    return (
        <span
            className="mt-2 w-7 shrink-0 text-center text-xl leading-none"
            role="img"
            aria-label="User"
        >
            👤
        </span>
    );
}

function GeneratingIndicator() {
    return (
        <div className="flex items-center gap-2 text-gray-500 dark:text-gray-400">
            <span className="block h-4 w-4 animate-spin rounded-full border-2 border-teal-500 border-t-transparent" />
            <span>Generating response...</span>
        </div>
    );
}

function StreamStatus({ message }) {
    if (!message) return null;

    return (
        <div className="mb-2 flex items-center gap-2 text-xs text-gray-500 dark:text-gray-400">
            <span className="block h-2 w-2 rounded-full bg-teal-500" />
            <span>{message}</span>
        </div>
    );
}

function StreamErrorNotice({ message }) {
    if (!message) return null;

    return (
        <div className="mt-3 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-700 dark:border-amber-800 dark:bg-amber-900/20 dark:text-amber-300">
            Stream interrupted: {message}
        </div>
    );
}

const INTERRUPTED_MESSAGE = "Response interrupted. Please ask again.";

export default function ChatPage({
    uploadResult,
    indexedPdfCount = 0,
    token,
    sessionId,
    sessionStatus,
    historyRefreshKey,
    onUploadStart,
    onUploadSuccess,
    onUploadFailure,
    onMessageSent,
    onStreamSettled,
}) {
    const { messages, isStreaming, sendMessage } = useStream(sessionId, token, {
        historyRefreshKey,
        onStreamDone: (settledSessionId) => onStreamSettled(settledSessionId, "idle"),
        onStreamError: (settledSessionId) => onStreamSettled(settledSessionId, "interrupted"),
    });
    const [input, setInput] = useState("");
    const [isUploading, setIsUploading] = useState(false);
    const [uploadError, setUploadError] = useState("");
    const bottomRef = useRef(null);
    const fileInputRef = useRef(null);

    const hasUserDocuments = indexedPdfCount > 0;
    const suggestionState = chatSuggestionState(indexedPdfCount);
    const hasGeneratingMessage = messages.some(
        (message) => message.role === "assistant" && message.isGenerating
    );
    const hasAssistantInterruptedMessage = messages.some(
        (message) =>
            message.role === "assistant" &&
            typeof message.content === "string" &&
            message.content.includes(INTERRUPTED_MESSAGE)
    );
    const shouldShowSessionGenerating = sessionStatus === "generating" && !hasGeneratingMessage;
    const shouldShowSessionInterrupted =
        sessionStatus === "interrupted" && !hasAssistantInterruptedMessage;
    const visibleMessages = [
        ...messages,
        ...(shouldShowSessionGenerating
            ? [{
                role: "assistant",
                content: "",
                id: `${sessionId}-session-generating`,
                isGenerating: true,
                streamStatus: "",
            }]
            : []),
        ...(shouldShowSessionInterrupted
            ? [{
                role: "assistant",
                content: INTERRUPTED_MESSAGE,
                id: `${sessionId}-session-interrupted`,
                isError: true,
            }]
            : []),
    ];
    const isSessionBusy = isStreaming || sessionStatus === "generating";

    useEffect(() => {
        bottomRef.current?.scrollIntoView({ behavior: "smooth" });
    }, [messages, shouldShowSessionGenerating, shouldShowSessionInterrupted]);

    function sendQuestion(question) {
        if (!question || isSessionBusy) return;
        setUploadError("");
        onMessageSent(question, sessionId);
        sendMessage(question, "", "", hasUserDocuments);
    }

    function handleSend() {
        const q = input.trim();
        if (!q || isSessionBusy) return;

        setInput("");
        sendQuestion(q);
    }

    function handleKeyDown(e) {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            handleSend();
        }
    }

    async function handleFiles(fileList) {
        const { pdfFiles, invalidFiles } = validatePdfSelection(fileList);
        if (pdfFiles.length === 0) {
            if (invalidFiles.length > 0) setUploadError("Please choose PDF files.");
            return;
        }

        setUploadError(
            invalidFiles.length > 0
                ? `${invalidFiles.length} non-PDF file${invalidFiles.length === 1 ? " was" : "s were"} skipped.`
                : "",
        );
        setIsUploading(true);
        const pendingUploads = pdfFiles.map((file) => ({
            file,
            pendingDocumentId: onUploadStart(file),
        }));
        const errors = [];

        for (const { file, pendingDocumentId } of pendingUploads) {
            try {
                const result = await uploadPDF(file, token);
                onUploadSuccess(result, pendingDocumentId);
            } catch (err) {
                onUploadFailure(pendingDocumentId);
                errors.push(`${file.name}: ${err.message}`);
            }
        }

        if (errors.length > 0) setUploadError(errors.join(" "));
        setIsUploading(false);
        if (fileInputRef.current) fileInputRef.current.value = "";
    }

    const composerPlaceholder = hasUserDocuments
        ? "Ask a question about your PDFs... (Enter to send)"
        : "Ask anything, or attach a PDF for document questions...";
    return (
        <div className="flex h-full min-h-0 flex-col">
            <div className="app-scrollbar min-h-0 flex-1 space-y-4 overflow-y-auto px-5 py-4">
                {visibleMessages.length === 0 && (
                    <div className="flex h-full flex-col items-center justify-center gap-3 text-center text-gray-400 dark:text-gray-600">
                        <MessageAvatar role="assistant" />
                        <div>
                            <p className="text-lg text-gray-500 dark:text-gray-400">
                                Chat is ready
                            </p>
                            <p className="mt-1 text-sm">
                                {suggestionState.subtitle}
                            </p>
                        </div>
                        <div className="mt-2 flex flex-wrap justify-center gap-2">
                            {suggestionState.suggestions.map((suggestion) => (
                                <button
                                    type="button"
                                    key={suggestion.label}
                                    onClick={() => submitSuggestion(suggestion, sendQuestion)}
                                    className="rounded-lg border border-gray-200 px-3 py-1.5 text-xs text-gray-500 transition-colors duration-150 hover:border-teal-400 hover:text-teal-600 dark:border-gray-700 dark:text-gray-400 dark:hover:border-teal-600 dark:hover:text-teal-400"
                                >
                                    {suggestion.label}
                                </button>
                            ))}
                        </div>
                    </div>
                )}

                {visibleMessages.map((msg) => {
                    const isUser = msg.role === "user";

                    return (
                        <div
                            key={msg.id}
                            className={`flex items-start gap-3 ${isUser ? "justify-end" : "justify-start"}`}
                        >
                            {!isUser && <MessageAvatar role="assistant" />}
                            <div className={`
                                max-w-[82%] break-words rounded-lg px-4 py-3 text-sm leading-relaxed xl:max-w-[900px]
                                ${isUser
                                    ? "bg-teal-600 text-white"
                                    : msg.isError
                                        ? "border border-red-200 bg-red-50 text-red-600 dark:border-red-800 dark:bg-red-900/20 dark:text-red-400"
                                        : "border border-gray-200 bg-white text-gray-800 shadow-sm dark:border-gray-700 dark:bg-gray-800 dark:text-gray-100"
                                }
                            `}>
                                {msg.isGenerating ? (
                                    <>
                                        <GeneratingIndicator />
                                        <StreamStatus message={msg.streamStatus} />
                                    </>
                                ) : (
                                    <div className={msg.justCompleted ? "message-fade-in" : ""}>
                                        {msg.isStreamingResponse && (
                                            <StreamStatus message={msg.streamStatus || "Streaming response..."} />
                                        )}
                                        <MessageContent
                                            content={msg.content}
                                            renderMarkdown={!isUser}
                                            isStreaming={Boolean(msg.isGenerating)}
                                        />
                                        <StreamErrorNotice message={msg.streamError} />
                                    </div>
                                )}
                            </div>
                            {isUser && <MessageAvatar role="user" />}
                        </div>
                    );
                })}
                <div ref={bottomRef} />
            </div>

            <div className="border-t border-gray-200 bg-white px-5 pb-4 pt-2 dark:border-gray-700 dark:bg-gray-900">
                {(uploadError || isUploading || uploadResult) && (
                    <div className={`mb-2 text-xs ${uploadError ? "text-red-600 dark:text-red-400" : "text-gray-500 dark:text-gray-400"}`}>
                        {uploadError ||
                            (isUploading
                                ? "Registering PDFs for background indexing..."
                                : uploadResult.status === "queued"
                                    ? `${uploadResult.filename} is queued for background indexing.`
                                    : uploadResult.status === "processing"
                                        ? `${uploadResult.filename} is processing in the background.`
                                        : uploadResult.status === "failed"
                                            ? `${uploadResult.filename} indexing failed.`
                                            : `${uploadResult.filename} is available across your chats.`)}
                    </div>
                )}
                <div className="flex items-end gap-2">
                    <input
                        ref={fileInputRef}
                        type="file"
                        accept=".pdf"
                        multiple
                        className="hidden"
                        onChange={(e) => handleFiles(e.target.files)}
                    />
                    <button
                        type="button"
                        onClick={() => fileInputRef.current?.click()}
                        disabled={isUploading}
                        className="flex h-11 w-11 shrink-0 items-center justify-center rounded-lg border border-gray-300 bg-white text-gray-500 transition-colors hover:border-teal-400 hover:text-teal-600 disabled:cursor-not-allowed disabled:opacity-50 dark:border-gray-600 dark:bg-gray-800 dark:text-gray-400 dark:hover:border-teal-600 dark:hover:text-teal-400"
                        aria-label="Upload PDF"
                        title="Upload PDF"
                    >
                        {isUploading ? (
                            <span className="block h-[18px] w-[18px] animate-spin rounded-full border-2 border-teal-500 border-t-transparent" />
                        ) : (
                            <svg xmlns="http://www.w3.org/2000/svg" width="18" height="18"
                                viewBox="0 0 24 24" fill="none" stroke="currentColor"
                                strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                                <path d="M21.44 11.05 12.25 20.24a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48" />
                            </svg>
                        )}
                    </button>
                    <textarea
                        value={input}
                        onChange={(e) => setInput(e.target.value)}
                        onKeyDown={handleKeyDown}
                        placeholder={composerPlaceholder}
                        rows={1}
                        className="h-11 min-h-11 flex-1 resize-none rounded-lg border border-gray-300 bg-gray-50 px-4 py-2.5 text-sm text-gray-800 placeholder-gray-400 focus:outline-none focus:ring-2 focus:ring-teal-500 disabled:cursor-not-allowed disabled:opacity-70 dark:border-gray-600 dark:bg-gray-800 dark:text-gray-100 dark:placeholder-gray-500"
                    />
                    <button
                        type="button"
                        onClick={handleSend}
                        disabled={!input.trim() || isSessionBusy}
                        className="flex h-11 w-11 shrink-0 items-center justify-center rounded-lg bg-teal-600 text-white transition-colors duration-150 hover:bg-teal-700 disabled:cursor-not-allowed disabled:opacity-40"
                        aria-label="Send message"
                    >
                        <svg xmlns="http://www.w3.org/2000/svg" width="18" height="18"
                            viewBox="0 0 24 24" fill="none" stroke="currentColor"
                            strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                            <line x1="22" y1="2" x2="11" y2="13" />
                            <polygon points="22 2 15 22 11 13 2 9 22 2" />
                        </svg>
                    </button>
                </div>
            </div>
        </div>
    );
}
