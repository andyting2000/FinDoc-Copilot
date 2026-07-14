import { useState } from "react";
import { login } from "../api/client";

export default function LoginPage({ onLogin }) {
    const [email, setEmail] = useState("");
    const [password, setPassword] = useState("");
    const [error, setError] = useState("");
    const [isSubmitting, setIsSubmitting] = useState(false);

    async function handleSubmit(event) {
        event.preventDefault();
        setError("");
        setIsSubmitting(true);

        try {
            const result = await login(email.trim(), password);
            await onLogin(result);
        } catch (err) {
            setError(err.message);
        } finally {
            setIsSubmitting(false);
        }
    }

    return (
        <section className="flex h-full w-full items-center justify-center px-4">
            <form
                onSubmit={handleSubmit}
                className="w-full max-w-sm space-y-4"
            >
                <div>
                    <h1 className="text-2xl font-bold text-gray-900 dark:text-white">
                        Sign in
                    </h1>
                    <p className="mt-1 text-sm text-gray-500 dark:text-gray-400">
                        Use your FinDoc Copilot account to continue.
                    </p>
                </div>

                <label className="block">
                    <span className="text-sm font-medium text-gray-700 dark:text-gray-300">
                        Email
                    </span>
                    <input
                        value={email}
                        onChange={(event) => setEmail(event.target.value)}
                        type="email"
                        autoComplete="email"
                        className="mt-1 w-full rounded-lg border border-gray-300 bg-white px-3 py-2
                       text-gray-900 shadow-sm outline-none focus:ring-2 focus:ring-teal-500
                       dark:border-gray-700 dark:bg-gray-900 dark:text-white"
                        required
                    />
                </label>

                <label className="block">
                    <span className="text-sm font-medium text-gray-700 dark:text-gray-300">
                        Password
                    </span>
                    <input
                        value={password}
                        onChange={(event) => setPassword(event.target.value)}
                        type="password"
                        autoComplete="current-password"
                        className="mt-1 w-full rounded-lg border border-gray-300 bg-white px-3 py-2
                       text-gray-900 shadow-sm outline-none focus:ring-2 focus:ring-teal-500
                       dark:border-gray-700 dark:bg-gray-900 dark:text-white"
                        required
                    />
                </label>

                {error && (
                    <div className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm
                         text-red-700 dark:border-red-800 dark:bg-red-900/20 dark:text-red-400">
                        {error}
                    </div>
                )}

                <button
                    type="submit"
                    disabled={isSubmitting}
                    className="w-full rounded-lg bg-teal-600 px-4 py-2 font-medium text-white
                     transition-colors hover:bg-teal-700 disabled:cursor-not-allowed
                     disabled:opacity-60"
                >
                    {isSubmitting ? "Signing in..." : "Sign in"}
                </button>
            </form>
        </section>
    );
}
