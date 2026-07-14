import assert from "node:assert/strict";
import test from "node:test";

import {
    createStreamEventHandler,
    streamChat,
    streamErrorMessage,
} from "./client.js";

test("stream event handler applies status, incremental token, and done events", () => {
    const events = [];
    const handle = createStreamEventHandler({
        onToken: (content) => events.push(["token", content]),
        onDone: () => events.push(["done"]),
        onError: (message) => events.push(["error", message]),
        onStatus: (message) => events.push(["status", message]),
    });

    assert.equal(handle('data: {"type":"status","message":"Generating response..."}'), false);
    assert.equal(handle('data: {"type":"token","content":"Hello"}'), false);
    assert.equal(handle('data: {"type":"token","content":" world"}'), false);
    assert.equal(handle('data: {"type":"done"}'), true);

    assert.deepEqual(events, [
        ["status", "Generating response..."],
        ["token", "Hello"],
        ["token", " world"],
        ["done"],
    ]);
});

test("stream event handler replaces temporary chunks with final persisted content", () => {
    const tokens = [];
    const completed = [];
    const handle = createStreamEventHandler({
        onToken: (content) => tokens.push(content),
        onDone: (details) => completed.push(details),
        onError: () => {},
    });

    assert.equal(handle('data: {"type":"token","content":"Temporary"}'), false);
    assert.equal(
        handle('data: {"type":"done","completion_status":"completed","content":"Persisted final","persisted_content_length":15}'),
        true,
    );

    assert.deepEqual(tokens, ["Temporary"]);
    assert.equal(completed[0].content, "Persisted final");
    assert.equal(completed[0].persisted_content_length, 15);
});

test("stream event handler reports partial error events", () => {
    const errors = [];
    const handle = createStreamEventHandler({
        onToken: () => {},
        onDone: () => {},
        onError: (message, details) => errors.push([message, details]),
    });

    assert.equal(handle('data: {"type":"error","message":"provider failed","partial":true}'), true);

    assert.equal(errors[0][0], "provider failed");
    assert.equal(errors[0][1].partial, true);
    assert.equal(errors[0][1].completionStatus, "interrupted");
});

test("streamChat turns timeout aborts into a clear error", async () => {
    const errors = [];

    function fakeFetch(_url, options) {
        return new Promise((_resolve, reject) => {
            options.signal.addEventListener("abort", () => {
                const error = new Error("aborted");
                error.name = "AbortError";
                reject(error);
            });
        });
    }

    await streamChat(
        "Hello",
        "",
        "",
        false,
        "session-1",
        "token",
        5,
        () => {},
        () => {},
        (message) => errors.push(message),
        () => {},
        { fetchImpl: fakeFetch, timeoutMs: 1 },
    );

    assert.deepEqual(errors, ["Chat stream timed out. Please try again."]);
});

test("streamChat treats premature EOF as an interrupted response", async () => {
    const errors = [];
    const done = [];

    async function fakeFetch() {
        return new Response('data: {"type":"token","content":"Partial"}\n\n', {
            status: 200,
            headers: { "Content-Type": "text/event-stream" },
        });
    }

    await streamChat(
        "Hello",
        "",
        "",
        false,
        "session-eof",
        "token",
        5,
        () => {},
        (details) => done.push(details),
        (message, details) => errors.push([message, details]),
        () => {},
        { fetchImpl: fakeFetch, timeoutMs: 1000 },
    );

    assert.deepEqual(done, []);
    assert.equal(errors[0][0], "Chat stream ended before the server confirmed completion.");
    assert.equal(errors[0][1].partial, true);
});

test("streamChat resets its inactivity timeout while chunks keep arriving", async () => {
    const encoder = new TextEncoder();
    const done = [];
    const errors = [];

    async function fakeFetch() {
        const body = new ReadableStream({
            start(controller) {
                const chunks = [
                    'data: {"type":"token","content":"A"}\n\n',
                    'data: {"type":"token","content":"B"}\n\n',
                    'data: {"type":"done","completion_status":"completed","content":"AB","persisted_content_length":2}\n\n',
                ];
                chunks.forEach((chunk, index) => {
                    setTimeout(() => {
                        controller.enqueue(encoder.encode(chunk));
                        if (index === chunks.length - 1) controller.close();
                    }, 12 * (index + 1));
                });
            },
        });
        return new Response(body, {
            status: 200,
            headers: { "Content-Type": "text/event-stream" },
        });
    }

    await streamChat(
        "Hello",
        "",
        "",
        false,
        "session-active",
        "token",
        5,
        () => {},
        (details) => done.push(details),
        (message) => errors.push(message),
        () => {},
        { fetchImpl: fakeFetch, timeoutMs: 20 },
    );

    assert.equal(errors.length, 0);
    assert.equal(done[0].content, "AB");
});

test("stream event handler rejects a completed payload with an incomplete markdown table", () => {
    const completed = [];
    const errors = [];
    const handle = createStreamEventHandler({
        onToken: () => {},
        onDone: (details) => completed.push(details),
        onError: (message, details) => errors.push([message, details]),
    });

    assert.equal(
        handle('data: {"type":"done","completion_status":"completed","content":"| Metric | 2024 |\\n| --- | ---: |\\n| Profit"}'),
        true,
    );

    assert.deepEqual(completed, []);
    assert.equal(errors[0][0], "The response ended before its Markdown content was complete.");
    assert.equal(errors[0][1].partial, true);
});

test("a retry starts with fresh stream content instead of duplicating the prior partial", () => {
    const firstErrors = [];
    const first = createStreamEventHandler({
        onToken: () => {},
        onDone: () => {},
        onError: (_message, details) => firstErrors.push(details),
    });
    first('data: {"type":"token","content":"Old partial"}');
    first('data: {"type":"error","message":"interrupted","partial":true}');

    const completed = [];
    const second = createStreamEventHandler({
        onToken: () => {},
        onDone: (details) => completed.push(details),
        onError: () => {},
    });
    second('data: {"type":"token","content":"Fresh answer"}');
    second('data: {"type":"done","completion_status":"completed","content":"Fresh answer"}');

    assert.equal(firstErrors[0].content, "Old partial");
    assert.equal(completed[0].content, "Fresh answer");
    assert.equal(completed[0].content.includes("Old partial"), false);
});

test("streamChat sends the backend document-scope contract exactly", async () => {
    const requests = [];

    async function fakeFetch(url, options) {
        requests.push({ url, options });
        return new Response('data: {"type":"done"}\n\n', {
            status: 200,
            headers: { "Content-Type": "text/event-stream" },
        });
    }

    await streamChat(
        "What was Shield Plus revenue in 2024?",
        "Shield-Plus.pdf",
        "shield-doc",
        true,
        "session-1",
        "token",
        5,
        () => {},
        () => {},
        () => {},
        () => {},
        { fetchImpl: fakeFetch, timeoutMs: 1000 },
    );

    assert.equal(requests.length, 1);
    assert.equal(requests[0].url.endsWith("/api/chat/stream"), true);
    assert.deepEqual(JSON.parse(requests[0].options.body), {
        question: "What was Shield Plus revenue in 2024?",
        filename: "Shield-Plus.pdf",
        document_id: "shield-doc",
        use_user_documents: true,
        top_k: 5,
        session_id: "session-1",
    });
});

test("streamErrorMessage distinguishes disconnects from timeouts", () => {
    const error = new Error("aborted");
    error.name = "AbortError";

    assert.equal(
        streamErrorMessage(error, false),
        "Chat stream was disconnected before completion.",
    );
    assert.equal(
        streamErrorMessage(error, true),
        "Chat stream timed out. Please try again.",
    );
});
