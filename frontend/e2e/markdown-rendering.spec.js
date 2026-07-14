import { expect, test } from "@playwright/test";

function sse(events) {
  return events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join("") + "data: [DONE]\n\n";
}

async function installMarkdownRoutes(page, answer) {
  const state = {
    sessionId: "markdown-session",
    messages: [],
    pendingStream: null,
  };

  await page.route("http://localhost:8000/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const method = request.method();
    const path = url.pathname;

    if (path === "/api/auth/me" && method === "GET") {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          user: {
            email: "markdown-user@example.com",
            user_id: "user-markdown",
            is_admin: false,
            account_type: "user",
          },
        }),
      });
      return;
    }

    if (path === "/api/pdfs" && method === "GET") {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ documents: [] }),
      });
      return;
    }

    if (path === "/api/chat/sessions" && method === "GET") {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          sessions: [{ id: state.sessionId, title: "Markdown", documentName: "" }],
        }),
      });
      return;
    }

    if (path === `/api/chat/history/${state.sessionId}` && method === "GET") {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          session_id: state.sessionId,
          message_count: state.messages.length,
          messages: state.messages,
        }),
      });
      return;
    }

    if (path === "/api/chat/stream" && method === "POST") {
      const body = request.postDataJSON();
      state.pendingStream = {
        answer,
        question: body.question,
        fulfill: async () => {
          state.messages = [
            { role: "user", content: body.question },
            { role: "assistant", content: answer },
          ];
          await route.fulfill({
            status: 200,
            contentType: "text/event-stream",
            body: sse([
              { type: "status", message: "Generating response..." },
              { type: "token", content: answer },
              { type: "done" },
            ]),
          });
        },
      };
      return;
    }

    await route.fulfill({
      status: 404,
      contentType: "application/json",
      body: JSON.stringify({ detail: `Unhandled route: ${method} ${path}` }),
    });
  });

  return state;
}

test("assistant markdown renders after completion and remains rendered after refresh", async ({ page }) => {
  const answer = `## Summary

This is **important**.

- Revenue increased
- Cash improved

\`\`\`text
MYR 100
\`\`\``;
  const state = await installMarkdownRoutes(page, answer);
  await page.addInitScript(({ sessionId }) => {
    window.localStorage.setItem(
      "findoc_auth",
      JSON.stringify({
        access_token: "markdown-token",
        user: {
          email: "markdown-user@example.com",
          user_id: "user-markdown",
          is_admin: false,
          account_type: "user",
        },
      }),
    );
    window.localStorage.setItem("findoc_active_session_id", sessionId);
  }, { sessionId: state.sessionId });

  await page.goto("/");
  await expect(page.getByText("Chat is ready")).toBeVisible();

  await page.getByPlaceholder("Ask anything, or attach a PDF for document questions...").fill("Format markdown");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(page.getByText("Generating response...")).toBeVisible();
  await expect(page.getByText("## Summary")).toHaveCount(0);

  await expect.poll(() => Boolean(state.pendingStream)).toBe(true);
  await state.pendingStream.fulfill();

  await expect(page.getByRole("heading", { name: "Summary" })).toBeVisible();
  await expect(page.locator("strong", { hasText: "important" })).toBeVisible();
  await expect(page.getByRole("listitem").filter({ hasText: "Revenue increased" })).toBeVisible();
  await expect(page.locator("pre code", { hasText: "MYR 100" })).toBeVisible();
  await expect(page.getByText("## Summary")).toHaveCount(0);

  await page.reload();
  await expect(page.getByRole("heading", { name: "Summary" })).toBeVisible();
  await expect(page.locator("strong", { hasText: "important" })).toBeVisible();
});

test("assistant financial tables render as semantic tables", async ({ page }) => {
  const answer = `Based on the available document context:

| **Item** | Amount (MYR) | Note |
| --- | ---: | --- |
| **Cash** | 1,200 | Audited |
| Debt | (500) | Uses \`estimate\` |`;
  const state = await installMarkdownRoutes(page, answer);
  await page.addInitScript(({ sessionId }) => {
    window.localStorage.setItem(
      "findoc_auth",
      JSON.stringify({
        access_token: "markdown-token",
        user: {
          email: "markdown-user@example.com",
          user_id: "user-markdown",
          is_admin: false,
          account_type: "user",
        },
      }),
    );
    window.localStorage.setItem("findoc_active_session_id", sessionId);
  }, { sessionId: state.sessionId });

  await page.goto("/");
  await page.getByPlaceholder("Ask anything, or attach a PDF for document questions...").fill("Show table");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(page.getByText("Generating response...")).toBeVisible();
  await expect(page.getByText("| Item | Amount (MYR) | Note |")).toHaveCount(0);

  await expect.poll(() => Boolean(state.pendingStream)).toBe(true);
  await state.pendingStream.fulfill();

  const table = page.getByRole("table", { name: "Financial table" });
  await expect(table).toBeVisible();
  await expect(table.getByRole("columnheader", { name: "Item" })).toBeVisible();
  await expect(table.getByRole("columnheader", { name: "Amount (MYR)" })).toBeVisible();
  await expect(table.getByRole("cell", { name: "1,200" })).toBeVisible();
  await expect(table.locator("th strong", { hasText: "Item" })).toBeVisible();
  await expect(table.locator("td strong", { hasText: "Cash" })).toBeVisible();
  await expect(table.locator("td code", { hasText: "estimate" })).toBeVisible();
  await expect(table.getByRole("cell", { name: "Debt" })).toBeVisible();
  await expect(page.getByText("| Item | Amount (MYR) | Note |")).toHaveCount(0);
});

test("assistant structured table JSON renders prose and table", async ({ page }) => {
  const answer = JSON.stringify({
    title: "Liabilities",
    intro: "Based on the retrieved sections.",
    columns: ["**Item**", "Amount (MYR)", "Note"],
    rows: [
      { "**Item**": "**Trade payables**", "Amount (MYR)": "1,200", Note: "From `note 8`" },
      { "**Item**": "Borrowings", "Amount (MYR)": "500", Note: "Partial evidence" },
    ],
    notes: ["Currency: MYR. Unit: thousands."],
    numeric_columns: ["Amount (MYR)"],
  });
  const state = await installMarkdownRoutes(page, answer);
  await page.addInitScript(({ sessionId }) => {
    window.localStorage.setItem(
      "findoc_auth",
      JSON.stringify({
        access_token: "markdown-token",
        user: {
          email: "markdown-user@example.com",
          user_id: "user-markdown",
          is_admin: false,
          account_type: "user",
        },
      }),
    );
    window.localStorage.setItem("findoc_active_session_id", sessionId);
  }, { sessionId: state.sessionId });

  await page.goto("/");
  await page.getByPlaceholder("Ask anything, or attach a PDF for document questions...").fill("Show structured table");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect.poll(() => Boolean(state.pendingStream)).toBe(true);
  await state.pendingStream.fulfill();

  await expect(page.getByRole("heading", { name: "Liabilities" })).toBeVisible();
  await expect(page.getByText("Based on the retrieved sections.")).toBeVisible();
  const table = page.getByRole("table", { name: "Liabilities" });
  await expect(table).toBeVisible();
  await expect(table.locator("th strong", { hasText: "Item" })).toBeVisible();
  await expect(table.locator("td strong", { hasText: "Trade payables" })).toBeVisible();
  await expect(table.locator("td code", { hasText: "note 8" })).toBeVisible();
  await expect(table.getByRole("cell", { name: "Borrowings" })).toBeVisible();
  await expect(page.getByText("Currency: MYR. Unit: thousands.")).toBeVisible();
  await expect(page.getByRole("button", { name: "Download as Excel" })).toHaveCount(0);
  await expect(page.getByText('"rows"')).toHaveCount(0);
});
