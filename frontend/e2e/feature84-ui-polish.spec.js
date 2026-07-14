import { expect, test } from "@playwright/test";

function sse(events) {
  return events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join("") + "data: [DONE]\n\n";
}

async function installUiRoutes(page, { user, documents = [] }) {
  const state = {
    user,
    documents,
    submittedQuestions: [],
    historyRequestCount: 0,
    historyMessages: [],
  };

  await page.route("http://localhost:8000/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    const method = request.method();

    if (path === "/api/auth/me" && method === "GET") {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ authenticated: true, user: state.user }),
      });
      return;
    }
    if (path === "/api/pdfs" && method === "GET") {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ documents: state.documents }),
      });
      return;
    }
    if (path === "/api/chat/sessions" && method === "GET") {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ sessions: [] }),
      });
      return;
    }
    if (path.startsWith("/api/chat/history/") && method === "GET") {
      state.historyRequestCount += 1;
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ messages: state.historyMessages }),
      });
      return;
    }
    if (path === "/api/chat/stream" && method === "POST") {
      const question = request.postDataJSON().question;
      state.submittedQuestions.push(question);
      state.historyMessages = [
        { role: "user", content: question },
        { role: "assistant", content: "Test response." },
      ];
      await route.fulfill({
        status: 200,
        contentType: "text/event-stream",
        body: sse([
          { type: "token", content: "Test response." },
          { type: "done" },
        ]),
      });
      return;
    }
    if (path === "/api/admin/users" && method === "GET") {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ users: [] }),
      });
      return;
    }
    if (path === "/api/auth/logout" && method === "POST") {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ message: "Logged out." }),
      });
      return;
    }

    await route.fulfill({
      status: 404,
      contentType: "application/json",
      body: JSON.stringify({ detail: `Unhandled UI route: ${method} ${path}` }),
    });
  });

  await page.addInitScript(({ authUser }) => {
    localStorage.setItem(
      "findoc_auth",
      JSON.stringify({ access_token: "ui-test-token", user: authUser }),
    );
  }, { authUser: user });

  return state;
}

function documentWithStatus(status, index) {
  return {
    document_id: `document-${status}-${index}`,
    filename: `${status}-${index}.pdf`,
    content_hash: `${status}-hash-${index}`,
    total_pages: status === "indexed" ? 3 : 0,
    chunks_stored: status === "indexed" ? 8 : 0,
    status,
    error_message: status === "failed" ? "Controlled failure" : null,
    created_at: "2026-07-10T00:00:00Z",
    updated_at: "2026-07-10T00:00:00Z",
  };
}

test("indexed PDF count selects approved suggestions and submits the full prompt", async ({ page }) => {
  const user = {
    user_id: "internal-user-id-not-for-display",
    email: "finance.user@example.com",
    is_admin: false,
    account_type: "user",
  };
  const state = await installUiRoutes(page, { user });
  await page.goto("/");
  await expect.poll(() => state.historyRequestCount).toBeGreaterThan(0);

  await expect(page.getByText("Ask a financial question, or upload a PDF for document-based analysis.")).toBeVisible();
  await expect(page.getByRole("button", { name: "How should I analyse an annual report?" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Which financial ratios matter most?" })).toBeVisible();
  await expect(page.getByRole("button", { name: "How can I spot financial red flags?" })).toBeVisible();

  state.documents = [
    documentWithStatus("indexed", 1),
    documentWithStatus("queued", 1),
    documentWithStatus("processing", 1),
    documentWithStatus("failed", 1),
  ];
  const historyCountBeforeSingle = state.historyRequestCount;
  await page.reload();
  await expect.poll(() => state.historyRequestCount).toBeGreaterThan(historyCountBeforeSingle);
  await expect(page.getByText("Ask about figures, trends, liabilities and financial notes in your uploaded PDF.")).toBeVisible();
  await expect(page.getByRole("button", { name: "Compare 2024 and 2023 performance" })).toBeVisible();
  await expect(page.getByRole("button", { name: "What changed most financially?" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Analyse the company\u2019s liabilities" })).toBeVisible();

  state.documents = [
    documentWithStatus("indexed", 1),
    documentWithStatus("indexed", 2),
    documentWithStatus("queued", 1),
    documentWithStatus("queued", 2),
    documentWithStatus("queued", 3),
  ];
  const historyCountBeforeMulti = state.historyRequestCount;
  await page.reload();
  await expect.poll(() => state.historyRequestCount).toBeGreaterThan(historyCountBeforeMulti);
  await expect(page.getByText("Compare figures, performance and risks across your uploaded financial documents.")).toBeVisible();
  const compareCompanies = page.getByRole("button", { name: "Compare the uploaded companies" });
  await expect(compareCompanies).toBeVisible();
  await expect(page.getByRole("button", { name: "Which company changed the most?" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Compare financial strengths and risks" })).toBeVisible();

  await compareCompanies.click();
  const fullPrompt = "Compare the uploaded companies using revenue, profit or loss before tax, total assets and major liabilities. Clearly separate the results by company and reporting period.";
  await expect.poll(() => state.submittedQuestions).toEqual([fullPrompt]);
  await expect(page.getByText(fullPrompt, { exact: true })).toBeVisible();
  await expect(page.getByText("Test response.", { exact: true })).toBeVisible();
});

test("normal account summary remains usable at a narrow viewport", async ({ page }) => {
  const user = {
    user_id: "internal-user-id-not-for-display",
    email: "a.long.finance.account@example.com",
    is_admin: false,
    account_type: "user",
  };
  await installUiRoutes(page, { user });
  await page.setViewportSize({ width: 360, height: 800 });
  await page.goto("/");

  const summary = page.getByLabel(`Signed in as ${user.email}, User`);
  const signOut = page.getByRole("button", { name: "Sign Out" });
  await expect(summary).toBeVisible();
  await expect(summary.getByText("User", { exact: true })).toBeVisible();
  await expect(summary.locator(`[title="${user.email}"]`)).toHaveClass(/truncate/);
  await expect(signOut).toBeVisible();
  await expect(page.getByText(user.user_id, { exact: true })).toHaveCount(0);

  const summaryBox = await summary.boundingBox();
  const signOutBox = await signOut.boundingBox();
  expect(summaryBox.x + summaryBox.width).toBeLessThanOrEqual(signOutBox.x + 1);
});

test("admin account summary derives Admin from authenticated role data", async ({ page }) => {
  const admin = {
    user_id: "internal-admin-id-not-for-display",
    email: "admin@company.com",
    is_admin: true,
    account_type: "admin",
  };
  await installUiRoutes(page, { user: admin });
  await page.goto("/");

  const summary = page.getByLabel(`Signed in as ${admin.email}, Admin`);
  await expect(summary).toBeVisible();
  await expect(summary.getByText(admin.email, { exact: true })).toBeVisible();
  await expect(summary.getByText("Admin", { exact: true })).toBeVisible();
  await expect(page.getByText(admin.user_id, { exact: true })).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Sign Out" })).toBeVisible();
});
