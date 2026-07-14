import { useState, useEffect, useRef } from "react";
import {
  deleteChatSession,
  deletePDF,
  getCurrentUser,
  listChatSessions,
  listPDFs,
  logout as logoutRequest,
} from "./api/client";
import ThemeToggle from "./components/ThemeToggle";
import LoginPage from "./components/LoginPage";
import ChatPage from "./components/ChatPage";
import Sidebar from "./components/Sidebar";
import AdminUserManagement from "./components/AdminUserManagement";
import { accountSummary, isAdminAccount } from "./accountIdentity";
import { countIndexedPdfs } from "./chatSuggestions";
import { isPdfInFlight } from "./pdfStatus";
import { hydrateChatSession } from "./sessionHydration";

const AUTH_STORAGE_KEY = "findoc_auth";
const ACTIVE_SESSION_STORAGE_KEY = "findoc_active_session_id";
const HEADER_ACTION_BASE =
  "inline-flex h-9 items-center justify-center rounded-lg border border-gray-200 bg-white px-2 text-xs font-medium leading-none text-gray-700 transition-colors hover:border-gray-300 hover:bg-gray-50 hover:text-gray-950 focus:outline-none focus:ring-2 focus:ring-teal-500 sm:px-3 dark:border-gray-700 dark:bg-gray-900 dark:text-gray-200 dark:hover:border-gray-600 dark:hover:bg-gray-800 dark:hover:text-white";
const HEADER_ACTION_NEUTRAL =
  HEADER_ACTION_BASE;

function DeleteConfirmationDialog({
  pendingDelete,
  error,
  isDeleting,
  onCancel,
  onConfirm,
}) {
  const cancelButtonRef = useRef(null);

  useEffect(() => {
    cancelButtonRef.current?.focus();

    function handleKeyDown(event) {
      if (event.key === "Escape") {
        onCancel();
      }
    }

    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, [onCancel]);

  if (!pendingDelete) return null;

  const isPdfDelete = pendingDelete.type === "pdf";
  const titleId = isPdfDelete ? "delete-pdf-title" : "delete-chat-title";
  const title = isPdfDelete ? "Delete PDF?" : "Delete chat session?";
  const body = isPdfDelete
    ? "This uploaded PDF will be removed from the database, including its stored document record and related indexed data. This action cannot be undone."
    : "This will permanently delete the entire chat session, including all messages in this conversation. This action cannot be undone.";
  const detailLabel = isPdfDelete ? "File" : "Chat";
  const detailText = isPdfDelete
    ? pendingDelete.item.filename
    : pendingDelete.item.title;
  const confirmText = isPdfDelete ? "Delete PDF" : "Delete Chat";

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/45 px-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby={titleId}
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) {
          onCancel();
        }
      }}
    >
      <div
        className="w-full max-w-md rounded-lg border border-red-200 bg-white p-5 shadow-xl
                   dark:border-red-900 dark:bg-gray-900"
      >
        <h2
          id={titleId}
          className="text-lg font-semibold text-gray-950 dark:text-white"
        >
          {title}
        </h2>
        <p className="mt-2 text-sm text-gray-600 dark:text-gray-300">
          {body}
        </p>
        {detailText && (
          <p className="mt-3 truncate rounded-lg border border-gray-200 bg-gray-50 px-3 py-2 text-sm text-gray-700 dark:border-gray-800 dark:bg-gray-950 dark:text-gray-300">
            <span className="font-medium">{detailLabel}:</span> {detailText}
          </p>
        )}

        {error && (
          <div className="mt-3 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm
                          text-red-700 dark:border-red-800 dark:bg-red-950/30 dark:text-red-300">
            {error}
          </div>
        )}

        <div className="mt-5 flex justify-end gap-2">
          <button
            type="button"
            ref={cancelButtonRef}
            onClick={onCancel}
            disabled={isDeleting}
            className="rounded-lg px-4 py-2 text-sm font-medium text-gray-600 transition-colors
                       hover:bg-gray-100 disabled:cursor-not-allowed disabled:opacity-60
                       dark:text-gray-300 dark:hover:bg-gray-800"
          >
            Cancel
          </button>
          <button
            type="button"
            onClick={onConfirm}
            disabled={isDeleting}
            className="rounded-lg bg-red-600 px-4 py-2 text-sm font-semibold text-white
                       transition-colors hover:bg-red-700 disabled:cursor-not-allowed
                       disabled:opacity-60"
          >
            {isDeleting ? "Deleting..." : confirmText}
          </button>
        </div>
      </div>
    </div>
  );
}

function createSessionId() {
  if (crypto.randomUUID) {
    return crypto.randomUUID();
  }
  return `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function createPendingPdf(file) {
  return {
    document_id: `pending-${Date.now()}-${Math.random().toString(16).slice(2)}`,
    filename: file.name,
    total_pages: null,
    status: "queued",
    isPending: true,
  };
}

function createChatSession(id, title = "New chat", document = null, status = "idle") {
  return {
    id,
    title,
    document,
    documentName: document?.filename || "",
    status,
  };
}

function loadStoredAuth() {
  try {
    return JSON.parse(localStorage.getItem(AUTH_STORAGE_KEY));
  } catch {
    return null;
  }
}

function loadStoredSessionId() {
  return localStorage.getItem(ACTIVE_SESSION_STORAGE_KEY) || "";
}

function HeaderSignOutButton({ onClick }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={`${HEADER_ACTION_NEUTRAL} gap-2`}
      aria-label="Sign Out"
    >
      <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16"
        viewBox="0 0 24 24" fill="none" stroke="currentColor"
        strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"
        aria-hidden="true">
        <path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4" />
        <polyline points="16 17 21 12 16 7" />
        <line x1="21" y1="12" x2="9" y2="12" />
      </svg>
      <span className="hidden sm:inline">Sign Out</span>
    </button>
  );
}

function HeaderAccountSummary({ user }) {
  const summary = accountSummary(user);
  if (!summary.email) return null;

  return (
    <div
      className="flex min-w-0 max-w-[9rem] items-center gap-1.5 sm:max-w-[18rem] sm:gap-2"
      aria-label={`Signed in as ${summary.email}, ${summary.role}`}
    >
      <span
        className="min-w-0 truncate text-xs font-medium text-gray-700 dark:text-gray-200"
        title={summary.email}
      >
        {summary.email}
      </span>
      <span className="shrink-0 rounded-full bg-gray-100 px-2 py-1 text-[11px] font-semibold leading-none text-gray-600 dark:bg-gray-800 dark:text-gray-300">
        {summary.role}
      </span>
    </div>
  );
}

export default function App() {
  const [isDark, setIsDark] = useState(
    () => window.matchMedia("(prefers-color-scheme: dark)").matches
  );
  const [auth, setAuth] = useState(loadStoredAuth);
  const [isCheckingAuth, setIsCheckingAuth] = useState(
    () => Boolean(loadStoredAuth()?.access_token)
  );
  const [uploadResult, setUploadResult] = useState(null);
  const [chatSessionId, setChatSessionId] = useState(createSessionId);
  const [uploadedPdfs, setUploadedPdfs] = useState([]);
  const [chatSessions, setChatSessions] = useState([]);
  const [sessionRefreshVersions, setSessionRefreshVersions] = useState({});
  const [isSidebarCollapsed, setIsSidebarCollapsed] = useState(false);
  const [pendingDelete, setPendingDelete] = useState(null);
  const [deleteModalError, setDeleteModalError] = useState("");
  const [isDeletingResource, setIsDeletingResource] = useState(false);

  useEffect(() => {
    if (isDark) {
      document.documentElement.classList.add("dark");
    } else {
      document.documentElement.classList.remove("dark");
    }
  }, [isDark]);

  useEffect(() => {
    const stored = loadStoredAuth();
    if (!stored?.access_token) {
      return;
    }

    let cancelled = false;
    getCurrentUser(stored.access_token)
      .then(async (status) => {
        if (cancelled) return;
        const nextAuth = { access_token: stored.access_token, user: status.user };
        if (isAdminAccount(status.user)) {
          localStorage.setItem(AUTH_STORAGE_KEY, JSON.stringify(nextAuth));
          localStorage.removeItem(ACTIVE_SESSION_STORAGE_KEY);
          window.location.hash = "#/admin/users";
          setAuth(nextAuth);
          setUploadedPdfs([]);
          setUploadResult(null);
          setChatSessionId(createSessionId());
          setChatSessions([]);
          return;
        }

        const [pdfResult, chatResult] = await Promise.allSettled([
          listPDFs(stored.access_token),
          listChatSessions(stored.access_token),
        ]);
        if (cancelled) return;

        const documents = pdfResult.status === "fulfilled"
          ? pdfResult.value.documents || []
          : [];
        const documentsById = new Map(
          documents.map((document) => [document.document_id, document])
        );
        const restoredSessions = chatResult.status === "fulfilled"
          ? (chatResult.value.sessions || []).map((session) =>
            hydrateChatSession(session, documentsById)
          )
          : [];
        const storedSessionId = loadStoredSessionId();
        const restoredActiveSession = restoredSessions.find(
          (session) => session.id === storedSessionId
        );
        const nextSessionId = restoredActiveSession?.id || restoredSessions[0]?.id || createSessionId();
        const nextSessions = restoredSessions.length > 0
          ? restoredSessions
          : [createChatSession(nextSessionId)];

        localStorage.setItem(AUTH_STORAGE_KEY, JSON.stringify(nextAuth));
        localStorage.setItem(ACTIVE_SESSION_STORAGE_KEY, nextSessionId);
        setAuth(nextAuth);
        setUploadedPdfs(documents);
        setUploadResult(null);
        setChatSessionId(nextSessionId);
        setChatSessions(nextSessions);
      })
      .catch(() => {
        localStorage.removeItem(AUTH_STORAGE_KEY);
        localStorage.removeItem(ACTIVE_SESSION_STORAGE_KEY);
        if (!cancelled) setAuth(null);
      })
      .finally(() => {
        if (!cancelled) setIsCheckingAuth(false);
      });

    return () => {
      cancelled = true;
    };
  }, []);

  async function handleLogin(result) {
    const nextAuth = { access_token: result.access_token, user: result.user };
    if (isAdminAccount(result.user)) {
      localStorage.setItem(AUTH_STORAGE_KEY, JSON.stringify(nextAuth));
      localStorage.removeItem(ACTIVE_SESSION_STORAGE_KEY);
      window.location.hash = "#/admin/users";
      setAuth(nextAuth);
      setUploadResult(null);
      setUploadedPdfs([]);
      setChatSessionId(createSessionId());
      setChatSessions([]);
      return;
    }

    if (window.location.hash === "#/admin/users") {
      window.location.hash = "";
    }

    const [pdfResult, chatResult] = await Promise.allSettled([
      listPDFs(result.access_token),
      listChatSessions(result.access_token),
    ]);
    const documents = pdfResult.status === "fulfilled"
      ? pdfResult.value.documents || []
      : [];
    const documentsById = new Map(
      documents.map((document) => [document.document_id, document])
    );
    const restoredSessions = chatResult.status === "fulfilled"
      ? (chatResult.value.sessions || []).map((session) =>
        hydrateChatSession(session, documentsById)
      )
      : [];
    const storedSessionId = loadStoredSessionId();
    const restoredActiveSession = restoredSessions.find(
      (session) => session.id === storedSessionId
    );
    const nextSessionId = restoredActiveSession?.id || restoredSessions[0]?.id || createSessionId();
    const nextSessions = restoredSessions.length > 0
      ? restoredSessions
      : [createChatSession(nextSessionId)];

    localStorage.setItem(AUTH_STORAGE_KEY, JSON.stringify(nextAuth));
    localStorage.setItem(ACTIVE_SESSION_STORAGE_KEY, nextSessionId);
    setAuth(nextAuth);
    setUploadResult(null);
    setUploadedPdfs(documents);
    setChatSessionId(nextSessionId);
    setChatSessions(nextSessions);
  }

  function handleUploadStart(file) {
    const pendingPdf = createPendingPdf(file);
    setUploadedPdfs((items) => [pendingPdf, ...items]);
    return pendingPdf.document_id;
  }

  function handleUploadSuccess(result, pendingDocumentId) {
    setUploadResult(result);
    setUploadedPdfs((items) => [
      result,
      ...items.filter(
        (item) =>
          item.document_id !== pendingDocumentId &&
          item.document_id !== result.document_id
      ),
    ]);
  }

  function handleUploadFailure(pendingDocumentId) {
    setUploadedPdfs((items) =>
      items.filter((item) => item.document_id !== pendingDocumentId)
    );
  }

  const token = auth?.access_token || "";
  const hasPendingIndexingPdfs = uploadedPdfs.some(
    (pdf) => isPdfInFlight(pdf) && !pdf.isPending
  );

  useEffect(() => {
    if (!token || !hasPendingIndexingPdfs) return undefined;

    let cancelled = false;

    async function refreshProcessingPdfs() {
      try {
        const result = await listPDFs(token);
        if (cancelled) return;
        const documents = result.documents || [];
        setUploadedPdfs((items) => [
          ...items.filter((item) => item.isPending),
          ...documents,
        ]);
        setUploadResult((current) => {
          if (!current) return current;
          return documents.find(
            (document) => document.document_id === current.document_id
          ) || current;
        });
      } catch {
        // Keep the current rows visible and retry on the next interval.
      }
    }

    refreshProcessingPdfs();
    const intervalId = window.setInterval(refreshProcessingPdfs, 2000);
    return () => {
      cancelled = true;
      window.clearInterval(intervalId);
    };
  }, [token, hasPendingIndexingPdfs]);

  function handleNewSession() {
    const nextSessionId = createSessionId();
    setUploadResult(null);
    setChatSessionId(nextSessionId);
    localStorage.setItem(ACTIVE_SESSION_STORAGE_KEY, nextSessionId);
    setChatSessions((sessions) => [
      createChatSession(nextSessionId),
      ...sessions,
    ]);
  }

  function handleSelectSession(session) {
    setChatSessionId(session.id);
    localStorage.setItem(ACTIVE_SESSION_STORAGE_KEY, session.id);
    setUploadResult(null);
  }

  function handleDeletePdf(pdf) {
    if (!auth?.access_token) return;
    setDeleteModalError("");
    setPendingDelete({ type: "pdf", item: pdf });
  }

  async function deletePdfAfterConfirmation(pdf) {
    await deletePDF(pdf.document_id, auth.access_token);
    setUploadedPdfs((items) =>
      items.filter((item) => item.document_id !== pdf.document_id)
    );
    setChatSessions((sessions) =>
      sessions.map((session) =>
        session.document?.document_id === pdf.document_id
          ? { ...session, document: null, documentName: "" }
          : session
      )
    );
    setUploadResult((current) =>
      current?.document_id === pdf.document_id ? null : current
    );
  }

  function handleDeleteSession(session) {
    if (!auth?.access_token) return;
    setDeleteModalError("");
    setPendingDelete({ type: "chat", item: session });
  }

  async function deleteSessionAfterConfirmation(session) {
    await deleteChatSession(session.id, auth.access_token);
    const remainingSessions = chatSessions.filter((item) => item.id !== session.id);

    if (session.id === chatSessionId) {
      const nextActiveSession = remainingSessions[0] || createChatSession(createSessionId());
      setChatSessions(remainingSessions.length > 0 ? remainingSessions : [nextActiveSession]);
      setChatSessionId(nextActiveSession.id);
      localStorage.setItem(ACTIVE_SESSION_STORAGE_KEY, nextActiveSession.id);
      setUploadResult(null);
    } else {
      setChatSessions(remainingSessions);
    }
  }

  function closeDeleteConfirmation() {
    if (isDeletingResource) return;
    setPendingDelete(null);
    setDeleteModalError("");
  }

  async function confirmPendingDelete() {
    if (!auth?.access_token || !pendingDelete) return;

    setDeleteModalError("");
    setIsDeletingResource(true);
    try {
      if (pendingDelete.type === "pdf") {
        await deletePdfAfterConfirmation(pendingDelete.item);
      } else {
        await deleteSessionAfterConfirmation(pendingDelete.item);
      }
      setPendingDelete(null);
    } catch (err) {
      setDeleteModalError(err.message);
    } finally {
      setIsDeletingResource(false);
    }
  }

  function handleMessageSent(question, sessionId = chatSessionId) {
    const title = question.slice(0, 48) || "New chat";
    setChatSessions((sessions) => {
      let found = false;
      const updated = sessions.map((session) => {
        if (session.id !== sessionId) return session;
        found = true;
        return {
          ...session,
          title: session.title === "New chat" ? title : session.title,
          status: "generating",
        };
      });
      return found
        ? updated
        : [createChatSession(sessionId, title, null, "generating"), ...sessions];
    });
  }

  function handleStreamSettled(sessionId, status) {
    setChatSessions((sessions) =>
      sessions.map((session) =>
        session.id === sessionId ? { ...session, status } : session
      )
    );
    setSessionRefreshVersions((versions) => ({
      ...versions,
      [sessionId]: (versions[sessionId] || 0) + 1,
    }));
  }

  function clearAuthenticatedState() {
    localStorage.removeItem(AUTH_STORAGE_KEY);
    localStorage.removeItem(ACTIVE_SESSION_STORAGE_KEY);
    setAuth(null);
    setUploadResult(null);
    setUploadedPdfs([]);
    setChatSessions([]);
    setSessionRefreshVersions({});
    setChatSessionId(createSessionId());
    setPendingDelete(null);
    setDeleteModalError("");
    setIsDeletingResource(false);
  }

  async function handleLogout() {
    const token = auth?.access_token;
    if (token) {
      try {
        await logoutRequest(token);
      } catch {
        // Local logout should still clear stale client state.
      }
    }
    clearAuthenticatedState();
  }

  const isAdmin = isAdminAccount(auth?.user);
  const activeChatSession = chatSessions.find((session) => session.id === chatSessionId);
  const indexedPdfCount = countIndexedPdfs(uploadedPdfs);

  return (
    <div className="min-h-screen bg-gray-50 dark:bg-gray-950 transition-colors duration-200">
      <header className="sticky top-0 z-10 bg-white dark:bg-gray-900
                         border-b border-gray-200 dark:border-gray-800
                         shadow-sm">
        <div className="flex h-14 w-full items-center justify-between px-4">
          <div className="flex shrink-0 items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-teal-600 flex items-center justify-center">
              <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16"
                viewBox="0 0 24 24" fill="none" stroke="white"
                strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
                <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                <polyline points="14 2 14 8 20 8" />
                <line x1="16" y1="13" x2="8" y2="13" />
                <line x1="16" y1="17" x2="8" y2="17" />
              </svg>
            </div>
            <span className="hidden text-base font-semibold text-gray-900 sm:inline dark:text-white">
              FinDoc <span className="text-teal-600 dark:text-teal-400">Copilot</span>
            </span>
          </div>

          <div className="flex min-w-0 flex-1 items-center justify-end gap-2">
            {auth && (
              <>
                <HeaderAccountSummary user={auth.user} />
                <HeaderSignOutButton onClick={handleLogout} />
                <ThemeToggle isDark={isDark} onToggle={() => setIsDark(d => !d)} />
              </>
            )}
            {!auth && <ThemeToggle isDark={isDark} onToggle={() => setIsDark(d => !d)} />}
          </div>
        </div>
      </header>

      <main className="flex h-[calc(100vh-56px)] w-full overflow-hidden">
        {isCheckingAuth ? (
          <div className="flex h-full w-full items-center justify-center text-sm text-gray-500 dark:text-gray-400">
            Checking session...
          </div>
        ) : !auth ? (
          <LoginPage onLogin={handleLogin} />
        ) : isAdmin ? (
          <AdminUserManagement token={token} />
        ) : (
          <>
            <Sidebar
              collapsed={isSidebarCollapsed}
              uploadedPdfs={uploadedPdfs}
              chatSessions={chatSessions}
              activeSessionId={chatSessionId}
              onToggle={() => setIsSidebarCollapsed((value) => !value)}
              onSelectSession={handleSelectSession}
              onNewChat={handleNewSession}
              onDeletePdf={handleDeletePdf}
              onDeleteSession={handleDeleteSession}
            />
            <div className="min-w-0 flex-1">
              <ChatPage
                key={chatSessionId}
                uploadResult={uploadResult}
                indexedPdfCount={indexedPdfCount}
                token={token}
                sessionId={chatSessionId}
                sessionStatus={activeChatSession?.status || "idle"}
                historyRefreshKey={sessionRefreshVersions[chatSessionId] || 0}
                onUploadStart={handleUploadStart}
                onUploadSuccess={handleUploadSuccess}
                onUploadFailure={handleUploadFailure}
                onMessageSent={handleMessageSent}
                onStreamSettled={handleStreamSettled}
              />
            </div>
          </>
        )}
      </main>
      {pendingDelete && (
        <DeleteConfirmationDialog
          pendingDelete={pendingDelete}
          error={deleteModalError}
          isDeleting={isDeletingResource}
          onCancel={closeDeleteConfirmation}
          onConfirm={confirmPendingDelete}
        />
      )}
    </div>
  );
}
