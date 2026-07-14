import { hasIncompleteMarkdown } from "../utils/markdown.js";

const BASE_URL = import.meta.env?.VITE_API_URL || "http://localhost:8000";
export const STREAM_TIMEOUT_MS = 90000;

function authHeaders(token) {
    return token ? { Authorization: `Bearer ${token}` } : {};
}

async function readError(response, fallback) {
    try {
        const err = await response.json();
        if (typeof err.detail === "string") return err.detail;
        if (Array.isArray(err.detail)) {
            return err.detail
                .map((item) => item.msg || item.message || String(item))
                .join(" ");
        }
        return fallback;
    } catch {
        return fallback;
    }
}

export async function login(email, password) {
    const response = await fetch(`${BASE_URL}/api/auth/login`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email, password }),
    });

    if (!response.ok) {
        throw new Error(await readError(response, "Login failed"));
    }

    return response.json();
}

export async function getCurrentUser(token) {
    const response = await fetch(`${BASE_URL}/api/auth/me`, {
        headers: authHeaders(token),
    });

    if (!response.ok) {
        throw new Error(await readError(response, "Session expired"));
    }

    return response.json();
}

export async function logout(token) {
    const response = await fetch(`${BASE_URL}/api/auth/logout`, {
        method: "POST",
        headers: authHeaders(token),
    });

    if (!response.ok && response.status !== 401) {
        throw new Error(await readError(response, "Logout failed"));
    }
}

export async function changePassword(currentPassword, newPassword, confirmNewPassword, token) {
    const response = await fetch(`${BASE_URL}/api/auth/change-password`, {
        method: "POST",
        headers: {
            "Content-Type": "application/json",
            ...authHeaders(token),
        },
        body: JSON.stringify({
            current_password: currentPassword,
            new_password: newPassword,
            confirm_new_password: confirmNewPassword,
        }),
    });

    if (!response.ok) {
        throw new Error(await readError(response, "Password change failed"));
    }

    return response.json();
}

export async function deleteAccount(currentPassword, confirmationPhrase, token) {
    const response = await fetch(`${BASE_URL}/api/auth/delete-account`, {
        method: "POST",
        headers: {
            "Content-Type": "application/json",
            ...authHeaders(token),
        },
        body: JSON.stringify({
            current_password: currentPassword,
            confirmation_phrase: confirmationPhrase,
        }),
    });

    if (!response.ok) {
        throw new Error(await readError(response, "Account deletion failed"));
    }

    return response.json();
}

export async function uploadPDF(file, token) {
    const formData = new FormData();
    formData.append("file", file);

    const response = await fetch(`${BASE_URL}/api/pdfs/upload`, {
        method: "POST",
        headers: authHeaders(token),
        body: formData,
    });

    if (!response.ok) {
        throw new Error(await readError(response, "Upload failed"));
    }

    return response.json(); // now includes session_id
}

export async function listPDFs(token) {
    const response = await fetch(`${BASE_URL}/api/pdfs`, {
        headers: authHeaders(token),
    });

    if (!response.ok) {
        throw new Error(await readError(response, "Failed to load PDFs"));
    }

    return response.json();
}

export async function deletePDF(documentId, token) {
    const response = await fetch(`${BASE_URL}/api/pdfs/${documentId}`, {
        method: "DELETE",
        headers: authHeaders(token),
    });

    if (!response.ok) {
        throw new Error(await readError(response, "Failed to delete PDF"));
    }

    return response.json();
}

export async function streamChat(
    question, filename, documentId, useUserDocuments, sessionId, token, topK = 5,
    onToken, onDone, onError, onStatus = () => { }, options = {}
) {
    const fetchImpl = options.fetchImpl || fetch;
    const timeoutMs = options.timeoutMs ?? STREAM_TIMEOUT_MS;
    const controller = new AbortController();
    let timedOut = false;
    let timeoutId;
    const resetInactivityTimeout = () => {
        clearTimeout(timeoutId);
        timeoutId = setTimeout(() => {
            timedOut = true;
            controller.abort();
        }, timeoutMs);
    };
    resetInactivityTimeout();

    let receivedContent = "";

    const handleStreamEvent = createStreamEventHandler({
        onToken: (content) => {
            receivedContent += content || "";
            onToken(content);
        },
        onDone,
        onError,
        onStatus,
    });

    try {
        const response = await fetchImpl(`${BASE_URL}/api/chat/stream`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
                ...authHeaders(token),
            },
            signal: controller.signal,
            body: JSON.stringify({
                question,
                filename,
                document_id: documentId,
                use_user_documents: useUserDocuments,
                top_k: topK,
                session_id: sessionId,
            }),
        });

        if (!response.ok) {
            throw new Error(await readError(response, "Chat failed"));
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let completed = false;

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            resetInactivityTimeout();

            buffer += decoder.decode(value, { stream: true });
            const events = buffer.split(/\r?\n\r?\n/);
            buffer = events.pop() ?? "";

            for (const eventText of events) {
                if (handleStreamEvent(eventText)) {
                    completed = true;
                }
            }
            if (completed) return;
        }

        buffer += decoder.decode();
        if (buffer.trim() && handleStreamEvent(buffer)) return;
        onError(
            "Chat stream ended before the server confirmed completion.",
            {
                partial: Boolean(receivedContent),
                content: receivedContent,
                completionStatus: "interrupted",
            },
        );
    } catch (err) {
        onError(streamErrorMessage(err, timedOut), {
            partial: Boolean(receivedContent),
            content: receivedContent,
            completionStatus: "interrupted",
        });
    } finally {
        clearTimeout(timeoutId);
    }
}

export function createStreamEventHandler({ onToken, onDone, onError, onStatus = () => { } }) {
    let accumulatedContent = "";

    const complete = (details = {}) => {
        const content = typeof details.content === "string"
            ? details.content
            : accumulatedContent;
        if (hasIncompleteMarkdown(content)) {
            onError(
                "The response ended before its Markdown content was complete.",
                {
                    partial: Boolean(content),
                    content,
                    completionStatus: "interrupted",
                },
            );
            return true;
        }
        onDone({
            reason: "done",
            ...details,
            content,
            finalReceivedCharacterCount: content.length,
        });
        return true;
    };

    return (eventText) => {
        const data = eventText
            .split(/\r?\n/)
            .filter((line) => line.startsWith("data:"))
            .map((line) => line.slice(5).trimStart())
            .join("\n");

        if (!data) return false;
        if (data === "[DONE]") {
            return complete();
        }
        if (data.startsWith("[ERROR]")) {
            onError(data.replace("[ERROR]", "").trim(), { partial: false });
            return true;
        }

        try {
            const payload = JSON.parse(data);
            if (payload.type === "token") {
                const content = payload.content ?? "";
                accumulatedContent += content;
                onToken(content);
                return false;
            }
            if (payload.type === "status") {
                onStatus(payload.message || "");
                return false;
            }
            if (payload.type === "error") {
                onError(payload.message || "Chat failed", {
                    partial: Boolean(payload.partial),
                    content: typeof payload.content === "string"
                        ? payload.content
                        : accumulatedContent,
                    completionStatus: payload.completion_status || "interrupted",
                    finishReason: payload.finish_reason || "error",
                    persistedContentLength: payload.persisted_content_length,
                });
                return true;
            }
            if (payload.type === "done") {
                return complete({
                    completionStatus: payload.completion_status || "completed",
                    content: payload.content,
                    contentLength: payload.content_length,
                    persistedContentLength: payload.persisted_content_length,
                    persisted_content_length: payload.persisted_content_length,
                });
            }
        } catch {
            onToken(data);
            return false;
        }

        return false;
    };
}

export function streamErrorMessage(error, timedOut = false) {
    if (timedOut) {
        return "Chat stream timed out. Please try again.";
    }
    if (error?.name === "AbortError") {
        return "Chat stream was disconnected before completion.";
    }
    return error?.message || "Chat failed";
}

export async function clearHistory(sessionId, token) {
    const response = await fetch(`${BASE_URL}/api/chat/history/clear`, {
        method: "POST",
        headers: {
            "Content-Type": "application/json",
            ...authHeaders(token),
        },
        body: JSON.stringify({ session_id: sessionId }),
    });

    if (!response.ok) throw new Error(await readError(response, "Failed to clear history"));
    return response.json();
}

export async function getChatHistory(sessionId, token) {
    const response = await fetch(`${BASE_URL}/api/chat/history/${sessionId}`, {
        headers: authHeaders(token),
    });

    if (!response.ok) {
        throw new Error(await readError(response, "Failed to load chat history"));
    }

    return response.json();
}

export async function listChatSessions(token) {
    const response = await fetch(`${BASE_URL}/api/chat/sessions`, {
        headers: authHeaders(token),
    });

    if (!response.ok) {
        throw new Error(await readError(response, "Failed to load chat sessions"));
    }

    return response.json();
}

export async function deleteChatSession(sessionId, token) {
    const response = await fetch(`${BASE_URL}/api/chat/sessions/${sessionId}`, {
        method: "DELETE",
        headers: authHeaders(token),
    });

    if (!response.ok) {
        throw new Error(await readError(response, "Failed to delete chat"));
    }

    return response.json();
}

export async function listAdminUsers(token) {
    const response = await fetch(`${BASE_URL}/api/admin/users`, {
        headers: authHeaders(token),
    });

    if (!response.ok) {
        throw new Error(await readError(response, "Failed to load users"));
    }

    return response.json();
}

export async function createAdminUser(email, password, confirmPassword, token) {
    const response = await fetch(`${BASE_URL}/api/admin/users`, {
        method: "POST",
        headers: {
            "Content-Type": "application/json",
            ...authHeaders(token),
        },
        body: JSON.stringify({
            email,
            password,
            confirm_password: confirmPassword,
        }),
    });

    if (!response.ok) {
        throw new Error(await readError(response, "Failed to create user"));
    }

    return response.json();
}

export async function resetAdminUserPassword(userId, newPassword, confirmPassword, token) {
    const response = await fetch(`${BASE_URL}/api/admin/users/${userId}/password`, {
        method: "POST",
        headers: {
            "Content-Type": "application/json",
            ...authHeaders(token),
        },
        body: JSON.stringify({
            new_password: newPassword,
            confirm_password: confirmPassword,
        }),
    });

    if (!response.ok) {
        throw new Error(await readError(response, "Failed to reset password"));
    }

    return response.json();
}

export async function deleteAdminUser(userId, token) {
    const response = await fetch(`${BASE_URL}/api/admin/users/${userId}`, {
        method: "DELETE",
        headers: authHeaders(token),
    });

    if (!response.ok) {
        throw new Error(await readError(response, "Failed to delete user"));
    }

    return response.json();
}

export async function clearAdminUserPdfs(userId, token) {
    const response = await fetch(`${BASE_URL}/api/admin/users/${userId}/pdfs`, {
        method: "DELETE",
        headers: authHeaders(token),
    });

    if (!response.ok) {
        throw new Error(await readError(response, "Failed to clear uploaded PDFs"));
    }

    return response.json();
}

export async function clearAdminUserChatSessions(userId, token) {
    const response = await fetch(`${BASE_URL}/api/admin/users/${userId}/chat-sessions`, {
        method: "DELETE",
        headers: authHeaders(token),
    });

    if (!response.ok) {
        throw new Error(await readError(response, "Failed to clear chat sessions"));
    }

    return response.json();
}
