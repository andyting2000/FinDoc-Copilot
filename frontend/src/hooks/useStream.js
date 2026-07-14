import { useState, useCallback, useEffect } from "react";
import { getChatHistory, streamChat } from "../api/client";
import { finalizeMarkdownContent } from "../utils/markdown";

function normalizeAssistantContent(content) {
    return finalizeMarkdownContent(content);
}

function appendChunk(content, chunk) {
    return `${content || ""}${chunk || ""}`;
}

const INTERRUPTED_MESSAGE = "Response interrupted. Please ask again.";

export function useStream(
    sessionId,
    token,
    {
        historyRefreshKey = 0,
        onStreamDone = () => { },
        onStreamError = () => { },
    } = {}
) {
    const [messages, setMessages] = useState([]);
    const [isStreaming, setIsStreaming] = useState(false);

    useEffect(() => {
        if (!sessionId || !token) return;

        let cancelled = false;
        getChatHistory(sessionId, token)
            .then((history) => {
                if (cancelled) return;
                const restoredMessages = history.messages.map((msg, index) => ({
                    ...msg,
                    content: msg.role === "assistant"
                        ? normalizeAssistantContent(msg.content)
                        : msg.content,
                    id: `${sessionId}-${index}`,
                }));
                setMessages((current) =>
                    historyRefreshKey > 0 || current.length === 0
                        ? restoredMessages
                        : current
                );
            })
            .catch(() => {
                if (!cancelled) setMessages([]);
            });

        return () => {
            cancelled = true;
        };
    }, [sessionId, token, historyRefreshKey]);

    const sendMessage = useCallback(async (question, filename, documentId, useUserDocuments = false) => {
        if (isStreaming) return;

        const userMsg = { role: "user", content: question, id: Date.now() };
        setMessages(prev => [...prev, userMsg]);

        const assistantId = Date.now() + 1;
        setMessages(prev => [
            ...prev,
            {
                role: "assistant",
                content: "",
                id: assistantId,
                isGenerating: true,
                streamStatus: "Preparing response...",
            }
        ]);
        setIsStreaming(true);

        await streamChat(
            question,
            filename,
            documentId,
            useUserDocuments,
            sessionId,
            token,
            5,
            (chunk) => {
                setMessages(prev =>
                    prev.map(msg =>
                        msg.id === assistantId
                            ? {
                                ...msg,
                                content: appendChunk(msg.content, chunk),
                                isGenerating: true,
                                isStreamingResponse: false,
                                streamError: "",
                            }
                            : msg
                    )
                );
            },
            (details = {}) => {
                setMessages(prev =>
                    prev.map(msg =>
                        msg.id === assistantId
                            ? {
                                ...msg,
                                content: normalizeAssistantContent(
                                    typeof details.content === "string"
                                        ? details.content
                                        : msg.content
                                ),
                                isGenerating: false,
                                isStreamingResponse: false,
                                streamStatus: "",
                                justCompleted: true,
                            }
                            : msg
                    )
                );
                setIsStreaming(false);
                onStreamDone(sessionId);
            },
            (error, details = {}) => {
                setMessages(prev =>
                    prev.map(msg =>
                        msg.id === assistantId
                            ? (typeof details.content === "string"
                                ? details.content
                                : msg.content)
                                ? {
                                    ...msg,
                                    content: normalizeAssistantContent(
                                        typeof details.content === "string"
                                            ? details.content
                                            : msg.content
                                    ),
                                    streamError: error,
                                    isGenerating: false,
                                    isStreamingResponse: false,
                                    streamStatus: "",
                                    justCompleted: false,
                                }
                                : {
                                    ...msg,
                                    content: INTERRUPTED_MESSAGE,
                                    streamError: error,
                                    isError: true,
                                    isGenerating: false,
                                    isStreamingResponse: false,
                                    streamStatus: "",
                                    justCompleted: false,
                                }
                            : msg
                    )
                );
                setIsStreaming(false);
                onStreamError(sessionId, error);
            },
            (status) => {
                setMessages(prev =>
                    prev.map(msg =>
                        msg.id === assistantId
                            ? {
                                ...msg,
                                streamStatus: status,
                            }
                            : msg
                    )
                );
            }
        );
    }, [isStreaming, onStreamDone, onStreamError, sessionId, token]);

    const clearMessages = useCallback(() => setMessages([]), []);

    return { messages, isStreaming, sendMessage, clearMessages };
}
