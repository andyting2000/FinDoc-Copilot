import { useEffect, useRef, useState } from "react";
import {
    clearAdminUserChatSessions,
    clearAdminUserPdfs,
    createAdminUser,
    deleteAdminUser,
    listAdminUsers,
    resetAdminUserPassword,
} from "../api/client";

const DANGER_BUTTON =
    "rounded-lg bg-red-600 px-3 py-2 text-sm font-semibold text-white transition-colors hover:bg-red-700 disabled:cursor-not-allowed disabled:opacity-60";
const SECONDARY_BUTTON =
    "rounded-lg border border-gray-300 px-3 py-2 text-sm font-medium text-gray-700 transition-colors hover:bg-gray-100 disabled:cursor-not-allowed disabled:opacity-60 dark:border-gray-700 dark:text-gray-200 dark:hover:bg-gray-800";
const PRIMARY_BUTTON =
    "rounded-lg bg-teal-600 px-3 py-2 text-sm font-semibold text-white transition-colors hover:bg-teal-700 disabled:cursor-not-allowed disabled:opacity-60";
const FIELD_CLASS =
    "mt-1 w-full rounded-lg border border-gray-300 bg-white px-3 py-2 text-sm text-gray-900 shadow-sm outline-none focus:ring-2 focus:ring-teal-500 dark:border-gray-700 dark:bg-gray-950 dark:text-white";
const MENU_ITEM =
    "flex w-full rounded-lg px-3 py-2 text-left text-sm font-medium transition-colors focus:outline-none focus:ring-2 focus:ring-teal-500";
const MENU_ITEM_NEUTRAL =
    `${MENU_ITEM} text-gray-700 hover:bg-gray-100 dark:text-gray-200 dark:hover:bg-gray-800`;
const MENU_ITEM_CAUTION =
    `${MENU_ITEM} text-amber-700 hover:bg-amber-50 focus:ring-amber-500 dark:text-amber-300 dark:hover:bg-amber-950/40`;
const MENU_ITEM_DANGER =
    `${MENU_ITEM} text-red-600 hover:bg-red-50 focus:ring-red-500 dark:text-red-400 dark:hover:bg-red-950/40`;

function CreateUserDialog({
    error,
    form,
    isCreating,
    onCancel,
    onChange,
    onSubmit,
}) {
    const canCreate = form.email.trim() && form.password && form.confirmPassword && !isCreating;

    return (
        <div
            className="fixed inset-0 z-50 flex items-center justify-center bg-black/45 px-4"
            role="dialog"
            aria-modal="true"
            aria-labelledby="create-user-title"
            onMouseDown={(event) => {
                if (event.target === event.currentTarget) onCancel();
            }}
        >
            <form
                onSubmit={onSubmit}
                className="w-full max-w-md rounded-lg border border-gray-200 bg-white p-5 shadow-xl dark:border-gray-800 dark:bg-gray-900"
            >
                <h2 id="create-user-title" className="text-lg font-semibold text-gray-950 dark:text-white">
                    Create User
                </h2>
                <p className="mt-2 text-sm text-gray-600 dark:text-gray-300">
                    Create a normal user account with email and password credentials.
                </p>
                <label className="mt-4 block">
                    <span className="text-sm font-medium text-gray-700 dark:text-gray-300">Email</span>
                    <input
                        value={form.email}
                        onChange={(event) => onChange("email", event.target.value)}
                        type="email"
                        className={FIELD_CLASS}
                        autoComplete="off"
                    />
                </label>
                <label className="mt-3 block">
                    <span className="text-sm font-medium text-gray-700 dark:text-gray-300">Password</span>
                    <input
                        value={form.password}
                        onChange={(event) => onChange("password", event.target.value)}
                        type="password"
                        className={FIELD_CLASS}
                        autoComplete="new-password"
                    />
                </label>
                <label className="mt-3 block">
                    <span className="text-sm font-medium text-gray-700 dark:text-gray-300">Confirm password</span>
                    <input
                        value={form.confirmPassword}
                        onChange={(event) => onChange("confirmPassword", event.target.value)}
                        type="password"
                        className={FIELD_CLASS}
                        autoComplete="new-password"
                    />
                </label>
                {error && (
                    <div className="mt-3 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700 dark:border-red-800 dark:bg-red-950/30 dark:text-red-300">
                        {error}
                    </div>
                )}
                <div className="mt-5 flex justify-end gap-2">
                    <button type="button" onClick={onCancel} disabled={isCreating} className={SECONDARY_BUTTON}>
                        Cancel
                    </button>
                    <button type="submit" disabled={!canCreate} className={PRIMARY_BUTTON}>
                        {isCreating ? "Creating..." : "Create User"}
                    </button>
                </div>
            </form>
        </div>
    );
}

function ResetPasswordDialog({
    error,
    form,
    isResetting,
    onCancel,
    onChange,
    onSubmit,
    user,
}) {
    if (!user) return null;

    const canReset = form.password && form.confirmPassword && !isResetting;

    return (
        <div
            className="fixed inset-0 z-50 flex items-center justify-center bg-black/45 px-4"
            role="dialog"
            aria-modal="true"
            aria-labelledby="reset-password-title"
            onMouseDown={(event) => {
                if (event.target === event.currentTarget) onCancel();
            }}
        >
            <form
                onSubmit={onSubmit}
                className="w-full max-w-md rounded-lg border border-gray-200 bg-white p-5 shadow-xl dark:border-gray-800 dark:bg-gray-900"
            >
                <h2 id="reset-password-title" className="text-lg font-semibold text-gray-950 dark:text-white">
                    Reset Password for {user.email}
                </h2>
                <p className="mt-2 text-sm text-gray-600 dark:text-gray-300">
                    Set a new password for this user. The current password is not required.
                </p>
                <label className="mt-4 block">
                    <span className="text-sm font-medium text-gray-700 dark:text-gray-300">New password</span>
                    <input
                        value={form.password}
                        onChange={(event) => onChange("password", event.target.value)}
                        type="password"
                        className={FIELD_CLASS}
                        autoComplete="new-password"
                    />
                </label>
                <label className="mt-3 block">
                    <span className="text-sm font-medium text-gray-700 dark:text-gray-300">Confirm password</span>
                    <input
                        value={form.confirmPassword}
                        onChange={(event) => onChange("confirmPassword", event.target.value)}
                        type="password"
                        className={FIELD_CLASS}
                        autoComplete="new-password"
                    />
                </label>
                {error && (
                    <div className="mt-3 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700 dark:border-red-800 dark:bg-red-950/30 dark:text-red-300">
                        {error}
                    </div>
                )}
                <div className="mt-5 flex justify-end gap-2">
                    <button type="button" onClick={onCancel} disabled={isResetting} className={SECONDARY_BUTTON}>
                        Cancel
                    </button>
                    <button type="submit" disabled={!canReset} className={PRIMARY_BUTTON}>
                        {isResetting ? "Resetting..." : "Reset Password"}
                    </button>
                </div>
            </form>
        </div>
    );
}

function ConfirmationDialog({
    confirmation,
    confirmationText,
    error,
    isConfirming,
    onCancel,
    onConfirm,
    onTextChange,
}) {
    if (!confirmation) return null;

    const canConfirm = confirmationText === confirmation.requiredPhrase && !isConfirming;

    return (
        <div
            className="fixed inset-0 z-50 flex items-center justify-center bg-black/45 px-4"
            role="dialog"
            aria-modal="true"
            aria-labelledby="admin-confirmation-title"
            onMouseDown={(event) => {
                if (event.target === event.currentTarget) onCancel();
            }}
        >
            <div className="w-full max-w-md rounded-lg border border-red-200 bg-white p-5 shadow-xl dark:border-red-900 dark:bg-gray-900">
                <h2 id="admin-confirmation-title" className="text-lg font-semibold text-gray-950 dark:text-white">
                    {confirmation.title}
                </h2>
                <p className="mt-2 text-sm text-gray-600 dark:text-gray-300">
                    {confirmation.body}
                </p>
                <p className="mt-3 rounded-lg border border-gray-200 bg-gray-50 px-3 py-2 text-sm text-gray-700 dark:border-gray-800 dark:bg-gray-950 dark:text-gray-300">
                    {confirmation.user.email}
                </p>
                <label className="mt-4 block">
                    <span className="text-sm font-medium text-gray-700 dark:text-gray-300">
                        Type {confirmation.requiredPhrase} to confirm
                    </span>
                    <input
                        value={confirmationText}
                        onChange={(event) => onTextChange(event.target.value)}
                        className="mt-1 w-full rounded-lg border border-gray-300 bg-white px-3 py-2 text-gray-900 shadow-sm outline-none focus:ring-2 focus:ring-red-500 dark:border-gray-700 dark:bg-gray-950 dark:text-white"
                        autoComplete="off"
                    />
                </label>
                {error && (
                    <div className="mt-3 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700 dark:border-red-800 dark:bg-red-950/30 dark:text-red-300">
                        {error}
                    </div>
                )}
                <div className="mt-5 flex justify-end gap-2">
                    <button type="button" onClick={onCancel} disabled={isConfirming} className={SECONDARY_BUTTON}>
                        Cancel
                    </button>
                    <button type="button" onClick={onConfirm} disabled={!canConfirm} className={DANGER_BUTTON}>
                        {isConfirming ? "Working..." : confirmation.actionLabel}
                    </button>
                </div>
            </div>
        </div>
    );
}

const emptyCreateForm = { email: "", password: "", confirmPassword: "" };
const emptyResetForm = { password: "", confirmPassword: "" };

export default function AdminUserManagement({ token }) {
    const [users, setUsers] = useState([]);
    const [openMenuUserId, setOpenMenuUserId] = useState("");
    const [isCreateOpen, setIsCreateOpen] = useState(false);
    const [createForm, setCreateForm] = useState(emptyCreateForm);
    const [createError, setCreateError] = useState("");
    const [resetUser, setResetUser] = useState(null);
    const [resetForm, setResetForm] = useState(emptyResetForm);
    const [resetError, setResetError] = useState("");
    const [notice, setNotice] = useState("");
    const [error, setError] = useState("");
    const [isLoading, setIsLoading] = useState(false);
    const [isCreating, setIsCreating] = useState(false);
    const [isResetting, setIsResetting] = useState(false);
    const [confirmation, setConfirmation] = useState(null);
    const [confirmationText, setConfirmationText] = useState("");
    const [confirmationError, setConfirmationError] = useState("");
    const [isConfirming, setIsConfirming] = useState(false);
    const actionMenuRef = useRef(null);

    useEffect(() => {
        loadUsers();
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [token]);

    useEffect(() => {
        if (!openMenuUserId) return;

        function handlePointerDown(event) {
            if (!actionMenuRef.current?.contains(event.target)) {
                setOpenMenuUserId("");
            }
        }

        function handleKeyDown(event) {
            if (event.key === "Escape") {
                setOpenMenuUserId("");
            }
        }

        document.addEventListener("mousedown", handlePointerDown);
        document.addEventListener("keydown", handleKeyDown);

        return () => {
            document.removeEventListener("mousedown", handlePointerDown);
            document.removeEventListener("keydown", handleKeyDown);
        };
    }, [openMenuUserId]);

    async function loadUsers() {
        if (!token) return;
        setIsLoading(true);
        setError("");
        try {
            const result = await listAdminUsers(token);
            setUsers(result.users || []);
        } catch (err) {
            setError(err.message);
        } finally {
            setIsLoading(false);
        }
    }

    function openCreateUser() {
        setCreateForm(emptyCreateForm);
        setCreateError("");
        setNotice("");
        setError("");
        setIsCreateOpen(true);
    }

    function closeCreateUser() {
        if (isCreating) return;
        setIsCreateOpen(false);
        setCreateForm(emptyCreateForm);
        setCreateError("");
    }

    async function handleCreateUser(event) {
        event.preventDefault();
        setIsCreating(true);
        setCreateError("");
        setError("");
        setNotice("");
        try {
            await createAdminUser(
                createForm.email,
                createForm.password,
                createForm.confirmPassword,
                token,
            );
            setIsCreateOpen(false);
            setCreateForm(emptyCreateForm);
            setNotice("User created.");
            await loadUsers();
        } catch (err) {
            setCreateError(err.message);
        } finally {
            setIsCreating(false);
        }
    }

    function openResetPassword(user) {
        setOpenMenuUserId("");
        setResetUser(user);
        setResetForm(emptyResetForm);
        setResetError("");
        setNotice("");
        setError("");
    }

    function closeResetPassword() {
        if (isResetting) return;
        setResetUser(null);
        setResetForm(emptyResetForm);
        setResetError("");
    }

    async function handleResetPassword(event) {
        event.preventDefault();
        if (!resetUser) return;

        setIsResetting(true);
        setResetError("");
        setError("");
        setNotice("");
        try {
            await resetAdminUserPassword(
                resetUser.user_id,
                resetForm.password,
                resetForm.confirmPassword,
                token,
            );
            setResetUser(null);
            setResetForm(emptyResetForm);
            setNotice("Password reset.");
        } catch (err) {
            setResetError(err.message);
        } finally {
            setIsResetting(false);
        }
    }

    function openConfirmation(type, user) {
        const configs = {
            delete: {
                title: "Delete Account?",
                body: "This will remove this normal user account and related user data, including uploaded PDFs, vectors, extraction snapshots, chat sessions, and memory.",
                requiredPhrase: "DELETE",
                actionLabel: "Delete Account",
            },
            pdfs: {
                title: "Clear Uploaded PDFs?",
                body: "This will clear only this selected user's uploaded PDF metadata, vectors, and extraction snapshots.",
                requiredPhrase: "CLEAR PDFS",
                actionLabel: "Clear Uploaded PDFs",
            },
            chats: {
                title: "Clear Chat Sessions?",
                body: "This will clear only this selected user's chat sessions and message history.",
                requiredPhrase: "CLEAR CHATS",
                actionLabel: "Clear Chat Sessions",
            },
        };

        setOpenMenuUserId("");
        setConfirmation({ type, user, ...configs[type] });
        setConfirmationText("");
        setConfirmationError("");
        setNotice("");
        setError("");
    }

    function closeConfirmation() {
        if (isConfirming) return;
        setConfirmation(null);
        setConfirmationText("");
        setConfirmationError("");
    }

    async function confirmAction() {
        if (!confirmation) return;

        setIsConfirming(true);
        setConfirmationError("");
        setError("");
        setNotice("");
        try {
            if (confirmation.type === "delete") {
                await deleteAdminUser(confirmation.user.user_id, token);
                setNotice("User deleted.");
                await loadUsers();
            } else if (confirmation.type === "pdfs") {
                await clearAdminUserPdfs(confirmation.user.user_id, token);
                setNotice("Uploaded PDFs cleared.");
                await loadUsers();
            } else {
                await clearAdminUserChatSessions(confirmation.user.user_id, token);
                setNotice("Chat sessions cleared.");
                await loadUsers();
            }
            setConfirmation(null);
            setConfirmationText("");
        } catch (err) {
            setConfirmationError(err.message);
        } finally {
            setIsConfirming(false);
        }
    }

    return (
        <div className="app-scrollbar h-full w-full overflow-y-auto px-5 py-5">
            <div className="mx-auto flex max-w-6xl flex-col gap-5">
                <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
                    <div>
                        <h1 className="text-xl font-semibold text-gray-950 dark:text-white">
                            User Management
                        </h1>
                        <p className="mt-1 text-sm text-gray-500 dark:text-gray-400">
                            Create and manage normal user accounts.
                        </p>
                    </div>
                    <div className="flex flex-wrap gap-2">
                        <button type="button" onClick={loadUsers} disabled={isLoading} className={SECONDARY_BUTTON}>
                            {isLoading ? "Refreshing..." : "Refresh"}
                        </button>
                        <button type="button" onClick={openCreateUser} className={PRIMARY_BUTTON}>
                            Create User
                        </button>
                    </div>
                </div>

                {(notice || error) && (
                    <div
                        className={`rounded-lg border px-3 py-2 text-sm ${error
                            ? "border-red-200 bg-red-50 text-red-700 dark:border-red-800 dark:bg-red-950/30 dark:text-red-300"
                            : "border-teal-200 bg-teal-50 text-teal-800 dark:border-teal-800 dark:bg-teal-950/30 dark:text-teal-300"
                            }`}
                        role="status"
                    >
                        {error || notice}
                    </div>
                )}

                <section className="min-w-0">
                    <div className="mb-3 flex items-center justify-between">
                        <h2 className="text-sm font-semibold uppercase text-gray-500 dark:text-gray-400">
                            Users
                        </h2>
                        <span className="text-xs text-gray-500 dark:text-gray-400">
                            {isLoading ? "Loading users..." : `${users.length} users`}
                        </span>
                    </div>
                    <div className="overflow-visible rounded-lg border border-gray-200 bg-white dark:border-gray-800 dark:bg-gray-900">
                        <table className="w-full table-fixed border-separate border-spacing-0 text-left text-sm">
                            <thead className="bg-gray-50 text-xs uppercase text-gray-500 dark:bg-gray-950 dark:text-gray-400">
                                <tr>
                                    <th className="w-[38%] rounded-tl-lg border-b border-gray-200 px-4 py-3 dark:border-gray-800">Email</th>
                                    <th className="w-[19%] border-b border-gray-200 px-4 py-3 dark:border-gray-800">Created</th>
                                    <th className="w-[15%] border-b border-gray-200 px-4 py-3 dark:border-gray-800">Uploaded PDFs</th>
                                    <th className="w-[16%] border-b border-gray-200 px-4 py-3 dark:border-gray-800">Chat Sessions</th>
                                    <th className="w-[12%] rounded-tr-lg border-b border-gray-200 px-4 py-3 dark:border-gray-800">Type</th>
                                </tr>
                            </thead>
                            <tbody className="divide-y divide-gray-200 dark:divide-gray-800">
                                {isLoading && users.length === 0 ? (
                                    <tr>
                                        <td colSpan="5" className="px-4 py-10 text-center text-gray-500 dark:text-gray-400">
                                            Loading users...
                                        </td>
                                    </tr>
                                ) : users.length === 0 ? (
                                    <tr>
                                        <td colSpan="5" className="px-4 py-10 text-center text-gray-500 dark:text-gray-400">
                                            No normal users found.
                                        </td>
                                    </tr>
                                ) : (
                                    users.map((user) => (
                                        <tr key={user.user_id}>
                                            <td className="px-4 py-3">
                                                <div className="flex min-w-0 items-center gap-2">
                                                    <span className="min-w-0 truncate font-medium text-gray-900 dark:text-white">
                                                        {user.email}
                                                    </span>
                                                    <div
                                                        className="relative inline-flex shrink-0"
                                                        ref={openMenuUserId === user.user_id ? actionMenuRef : null}
                                                    >
                                                        <button
                                                            type="button"
                                                            onClick={() => setOpenMenuUserId((current) =>
                                                                current === user.user_id ? "" : user.user_id
                                                            )}
                                                            className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-gray-200 text-gray-500 transition-colors hover:bg-gray-100 hover:text-gray-900 focus:outline-none focus:ring-2 focus:ring-teal-500 dark:border-gray-700 dark:text-gray-300 dark:hover:bg-gray-800 dark:hover:text-white"
                                                            aria-haspopup="menu"
                                                            aria-expanded={openMenuUserId === user.user_id}
                                                            aria-label={`Actions for ${user.email}`}
                                                        >
                                                            <span aria-hidden="true">...</span>
                                                        </button>
                                                        {openMenuUserId === user.user_id && (
                                                            <div
                                                                className="absolute right-0 top-full z-30 mt-2 w-56 rounded-xl border border-gray-200 bg-white p-1.5 shadow-lg dark:border-gray-700 dark:bg-gray-900"
                                                                role="menu"
                                                                aria-label={`Actions for ${user.email}`}
                                                            >
                                                                <button
                                                                    type="button"
                                                                    onClick={() => openResetPassword(user)}
                                                                    className={MENU_ITEM_NEUTRAL}
                                                                    role="menuitem"
                                                                >
                                                                    Reset Password
                                                                </button>
                                                                <button
                                                                    type="button"
                                                                    onClick={() => openConfirmation("delete", user)}
                                                                    className={MENU_ITEM_DANGER}
                                                                    role="menuitem"
                                                                >
                                                                    Delete Account
                                                                </button>
                                                                <button
                                                                    type="button"
                                                                    onClick={() => openConfirmation("pdfs", user)}
                                                                    className={MENU_ITEM_CAUTION}
                                                                    role="menuitem"
                                                                >
                                                                    Clear Uploaded PDFs
                                                                </button>
                                                                <button
                                                                    type="button"
                                                                    onClick={() => openConfirmation("chats", user)}
                                                                    className={MENU_ITEM_CAUTION}
                                                                    role="menuitem"
                                                                >
                                                                    Clear Chat Sessions
                                                                </button>
                                                            </div>
                                                        )}
                                                    </div>
                                                </div>
                                            </td>
                                            <td className="truncate px-4 py-3 text-gray-500 dark:text-gray-400">
                                                {formatDate(user.created_at)}
                                            </td>
                                            <td className="px-4 py-3 tabular-nums text-gray-500 dark:text-gray-400">
                                                {formatCount(user.uploaded_pdf_count)}
                                            </td>
                                            <td className="px-4 py-3 tabular-nums text-gray-500 dark:text-gray-400">
                                                {formatCount(user.chat_session_count)}
                                            </td>
                                            <td className="px-4 py-3 text-gray-500 dark:text-gray-400">
                                                {user.account_type === "admin" ? "Admin" : "User"}
                                            </td>
                                        </tr>
                                    ))
                                )}
                            </tbody>
                        </table>
                    </div>
                </section>
            </div>

            {isCreateOpen && (
                <CreateUserDialog
                    error={createError}
                    form={createForm}
                    isCreating={isCreating}
                    onCancel={closeCreateUser}
                    onChange={(field, value) => setCreateForm((current) => ({ ...current, [field]: value }))}
                    onSubmit={handleCreateUser}
                />
            )}
            {resetUser && (
                <ResetPasswordDialog
                    error={resetError}
                    form={resetForm}
                    isResetting={isResetting}
                    onCancel={closeResetPassword}
                    onChange={(field, value) => setResetForm((current) => ({ ...current, [field]: value }))}
                    onSubmit={handleResetPassword}
                    user={resetUser}
                />
            )}
            <ConfirmationDialog
                confirmation={confirmation}
                confirmationText={confirmationText}
                error={confirmationError}
                isConfirming={isConfirming}
                onCancel={closeConfirmation}
                onConfirm={confirmAction}
                onTextChange={setConfirmationText}
            />
        </div>
    );
}

function formatDate(value) {
    if (!value) return "";
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return "";
    return date.toLocaleDateString(undefined, {
        year: "numeric",
        month: "short",
        day: "numeric",
    });
}

function formatCount(value) {
    return Number.isInteger(value) && value >= 0 ? String(value) : "-";
}
