import { expect, test } from "@playwright/test";
import { Buffer } from "node:buffer";

function sse(events) {
  return events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join("") + "data: [DONE]\n\n";
}

function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function installApiSmokeRoutes(page) {
  const state = {
    token: "e2e-token",
    currentUser: {
      email: "",
      user_id: "user-e2e",
      is_admin: false,
      account_type: "user",
    },
    normalUsers: [
      {
        user_id: "user-e2e",
        email: "normal@example.com",
        is_admin: false,
        account_type: "user",
        created_at: "2026-05-25T00:00:00Z",
        uploaded_pdf_count: 2,
        chat_session_count: 3,
        can_delete: true,
        can_reset_password: true,
      },
    ],
    documents: [],
    sessions: new Map(),
    pdfDeleteCalls: 0,
    chatDeleteCalls: 0,
    adminPdfClearCalls: 0,
    adminChatClearCalls: 0,
    failNextPdfUpload: false,
    failNextPdfIndexing: false,
    processingPdfListCalls: 0,
  };

  await page.route("http://localhost:8000/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const method = request.method();
    const path = url.pathname;

    if (path === "/api/auth/login" && method === "POST") {
      const body = request.postDataJSON();
      state.currentUser = body.email === "admin@app.my"
        ? {
          email: "admin@app.my",
          user_id: "admin-e2e",
          is_admin: true,
          account_type: "admin",
        }
        : {
          email: body.email,
          user_id: "user-e2e",
          is_admin: false,
          account_type: "user",
        };
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          access_token: state.token,
          token_type: "bearer",
          user: state.currentUser,
        }),
      });
      return;
    }

    if (path === "/api/auth/me" && method === "GET") {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ user: state.currentUser }),
      });
      return;
    }

    if (path === "/api/admin/users" && method === "GET") {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ users: state.normalUsers }),
      });
      return;
    }

    if (path === "/api/admin/users" && method === "POST") {
      const body = request.postDataJSON();
      state.normalUsers = [
        {
          user_id: "user-created",
          email: body.email,
          is_admin: false,
          account_type: "user",
          created_at: "2026-05-26T00:00:00Z",
          uploaded_pdf_count: 0,
          chat_session_count: 0,
          can_delete: true,
          can_reset_password: true,
        },
        ...state.normalUsers,
      ];
      await route.fulfill({
        status: 201,
        contentType: "application/json",
        body: JSON.stringify({ message: "User created.", user_id: "user-created" }),
      });
      return;
    }

    const adminPdfClearMatch = path.match(/^\/api\/admin\/users\/([^/]+)\/pdfs$/);
    if (adminPdfClearMatch && method === "DELETE") {
      const userId = adminPdfClearMatch[1];
      state.adminPdfClearCalls += 1;
      state.normalUsers = state.normalUsers.map((user) =>
        user.user_id === userId ? { ...user, uploaded_pdf_count: 0 } : user
      );
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ message: "Uploaded PDFs cleared.", user_id: userId }),
      });
      return;
    }

    const adminChatClearMatch = path.match(/^\/api\/admin\/users\/([^/]+)\/chat-sessions$/);
    if (adminChatClearMatch && method === "DELETE") {
      const userId = adminChatClearMatch[1];
      state.adminChatClearCalls += 1;
      state.normalUsers = state.normalUsers.map((user) =>
        user.user_id === userId ? { ...user, chat_session_count: 0 } : user
      );
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ message: "Chat sessions cleared.", user_id: userId }),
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

    if (path === "/api/pdfs" && method === "GET") {
      if (state.documents.some((document) => ["queued", "processing"].includes(document.status))) {
        state.processingPdfListCalls += 1;
        if (state.processingPdfListCalls === 2) {
          state.documents = state.documents.map((document) => ({
            ...document,
            status: "processing",
          }));
        } else if (state.processingPdfListCalls >= 3) {
          state.documents = state.documents.map((document) =>
            state.failNextPdfIndexing
              ? {
                ...document,
                status: "failed",
                error_message: "Mocked Azure DI background failure",
              }
              : {
                ...document,
                status: "indexed",
                total_pages: 1,
                chunks_stored: 2,
              }
          );
          state.failNextPdfIndexing = false;
        }
      }
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ documents: state.documents }),
      });
      return;
    }

    if (path === "/api/pdfs/upload" && method === "POST") {
      await delay(750);
      if (state.failNextPdfUpload) {
        state.failNextPdfUpload = false;
        await route.fulfill({
          status: 503,
          contentType: "application/json",
          body: JSON.stringify({ detail: "PDF indexing failed: mocked Azure DI failure" }),
        });
        return;
      }

      const document = {
        document_id: "doc-e2e",
        filename: "statement.pdf",
        original_filename: "statement.pdf",
        total_pages: 0,
        chunks_stored: 0,
        status: "queued",
      };
      state.documents = [document];
      state.processingPdfListCalls = 0;
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          ...document,
          duplicate: false,
          message: "PDF uploaded. Background indexing is queued.",
          session_id: "session-upload",
        }),
      });
      return;
    }

    if (path === "/api/pdfs/doc-e2e" && method === "DELETE") {
      state.pdfDeleteCalls += 1;
      state.documents = [];
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ message: "PDF deleted.", document_id: "doc-e2e" }),
      });
      return;
    }

    if (path === "/api/chat/sessions" && method === "GET") {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ sessions: Array.from(state.sessions.values()) }),
      });
      return;
    }

    if (path.startsWith("/api/chat/sessions/") && method === "DELETE") {
      const sessionId = path.split("/").pop();
      state.chatDeleteCalls += 1;
      state.sessions.delete(sessionId);
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ message: "Chat deleted.", session_id: sessionId }),
      });
      return;
    }

    if (path.startsWith("/api/chat/history/") && method === "GET") {
      const sessionId = path.split("/").pop();
      const session = state.sessions.get(sessionId);
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          session_id: sessionId,
          message_count: session?.messages.length || 0,
          messages: session?.messages || [],
        }),
      });
      return;
    }

    if (path === "/api/chat/stream" && method === "POST") {
      const body = request.postDataJSON();
      const answer = body.use_user_documents
        ? "From the retrieved sections, total assets were $42 million."
        : body.question === "Slow in-flight chat"
          ? "Delayed response complete."
          : "EBITDA is earnings before interest, taxes, depreciation, and amortization.";
      const session = state.sessions.get(body.session_id) || {
        id: body.session_id,
        title: body.question.slice(0, 48),
        document_id: body.document_id || "",
        documentName: body.filename || "",
        updated_at: new Date().toISOString(),
        status: "idle",
        messages: [],
      };
      session.title = session.title === "New chat" ? body.question.slice(0, 48) : session.title;
      session.status = "generating";
      session.updated_at = new Date().toISOString();
      session.messages = [
        ...session.messages,
        { role: "user", content: body.question },
      ];
      state.sessions.set(body.session_id, session);

      if (body.question === "Slow in-flight chat") {
        await delay(2000);
      }

      session.status = "idle";
      session.updated_at = new Date().toISOString();
      session.messages = [
        ...session.messages,
        { role: "assistant", content: answer },
      ];
      state.sessions.set(body.session_id, session);

      await route.fulfill({
        status: 200,
        contentType: "text/event-stream",
        body: sse([
          { type: "status", message: "Generating response..." },
          { type: "token", content: answer },
          { type: "done" },
        ]),
      });
      return;
    }

    await route.fulfill({
      status: 404,
      contentType: "application/json",
      body: JSON.stringify({ detail: `Unhandled smoke route: ${method} ${path}` }),
    });
  });

  return state;
}

test("authenticated browser smoke covers auth, chat, PDF, persistence, and PDF deletion", async ({ page }) => {
  const apiState = await installApiSmokeRoutes(page);
  await page.goto("/");

  await expect(page.getByRole("button", { name: /Create account/i })).toHaveCount(0);
  await expect(page.getByLabel("Email")).toBeVisible();
  await page.getByLabel("Email").fill(`e2e-${Date.now()}@example.com`);
  await page.getByLabel("Password", { exact: true }).fill("SmokePass123");
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByText("Chat is ready")).toBeVisible();
  const userSignOutButton = page.getByRole("button", { name: "Sign Out" });
  const themeButton = page.getByRole("button", { name: /Switch to (light|dark) mode/ });
  await expect(userSignOutButton).toBeVisible();
  await expect(page.getByRole("button", { name: "Account" })).toHaveCount(0);
  await expect(themeButton).toBeVisible();
  const signOutBox = await userSignOutButton.boundingBox();
  const themeBox = await themeButton.boundingBox();
  expect(signOutBox.x).toBeLessThan(themeBox.x);

  const html = page.locator("html");
  const chatScrollbar = page.locator(".app-scrollbar");
  await expect(chatScrollbar).toBeVisible();
  const initialScrollbarColor = await chatScrollbar.evaluate(
    (element) => getComputedStyle(element).scrollbarColor
  );
  const wasDark = await html.evaluate((element) => element.classList.contains("dark"));
  await themeButton.click();
  await expect
    .poll(() => html.evaluate((element) => element.classList.contains("dark")))
    .toBe(!wasDark);
  await expect
    .poll(() => chatScrollbar.evaluate((element) => getComputedStyle(element).scrollbarColor))
    .not.toBe(initialScrollbarColor);

  await expect(page.getByRole("menuitem", { name: "Change Password" })).toHaveCount(0);
  await expect(page.getByRole("menuitem", { name: "Delete Account" })).toHaveCount(0);
  await expect(page.getByRole("menuitem", { name: "User Management" })).toHaveCount(0);
  await expect(page.getByRole("menuitem", { name: "Sign Out" })).toHaveCount(0);

  await page.getByPlaceholder("Ask anything, or attach a PDF for document questions...").fill("Slow in-flight chat");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(page.getByText("Generating response...")).toBeVisible();
  const slowSpinner = page.getByRole("status", { name: "Slow in-flight chat is waiting for an AI response" });
  await expect(slowSpinner).toBeVisible();
  await page.getByRole("button", { name: "New" }).click();
  await expect(page.getByText("Chat is ready")).toBeVisible();
  await expect(page.getByText("Slow in-flight chat", { exact: true })).toBeVisible();
  await expect(slowSpinner).toBeVisible();
  await page.getByRole("button", { name: "Open chat Slow in-flight chat" }).click();
  await expect(
    page.locator(".whitespace-pre-wrap").filter({ hasText: "Slow in-flight chat" })
  ).toBeVisible();
  await expect(page.getByText("Generating response...")).toBeVisible();
  await expect(page.getByText("Generating response...")).toHaveCount(1);
  await expect(page.getByText("Delayed response complete.")).toBeVisible();
  await expect(page.getByText("Generating response...")).toHaveCount(0);
  await expect(slowSpinner).toHaveCount(0);
  await page.reload();
  await expect(page.getByRole("button", { name: "Sign Out" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Open chat Slow in-flight chat" })).toBeVisible();
  await expect(page.getByText("Delayed response complete.")).toBeVisible();

  await page.getByRole("button", { name: "New" }).click();
  await expect(page.getByText("Chat is ready")).toBeVisible();
  await page.getByPlaceholder("Ask anything, or attach a PDF for document questions...").fill("Temporary chat to delete");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(page.getByText("EBITDA is earnings before interest")).toBeVisible();
  const temporaryChatDelete = page.getByRole("button", { name: "Delete chat Temporary chat to delete" });
  await expect(temporaryChatDelete).toBeVisible();
  await temporaryChatDelete.click();
  await expect(page.getByRole("heading", { name: "Delete chat session?" })).toBeVisible();
  expect(apiState.chatDeleteCalls).toBe(0);
  await expect(temporaryChatDelete).toBeVisible();
  await page.getByRole("button", { name: "Cancel" }).click();
  await expect(page.getByRole("heading", { name: "Delete chat session?" })).toHaveCount(0);
  await expect(temporaryChatDelete).toBeVisible();
  expect(apiState.chatDeleteCalls).toBe(0);

  await temporaryChatDelete.click();
  await expect(page.getByRole("heading", { name: "Delete chat session?" })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("heading", { name: "Delete chat session?" })).toHaveCount(0);
  await expect(temporaryChatDelete).toBeVisible();
  expect(apiState.chatDeleteCalls).toBe(0);

  await temporaryChatDelete.click();
  await page.getByRole("button", { name: "Delete Chat", exact: true }).click();
  await expect(temporaryChatDelete).toHaveCount(0);
  expect(apiState.chatDeleteCalls).toBe(1);

  await page.getByPlaceholder("Ask anything, or attach a PDF for document questions...").fill("What is EBITDA?");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(page.getByText("EBITDA is earnings before interest")).toBeVisible();
  await expect(page.getByText("I don't have enough evidence")).toHaveCount(0);

  await page.locator('input[type="file"]').setInputFiles({
    name: "statement.pdf",
    mimeType: "application/pdf",
    buffer: Buffer.from("%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF"),
  });
  await expect(page.getByText("statement.pdf", { exact: true })).toBeVisible();
  await expect(page.getByText("Queued", { exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Delete PDF statement.pdf" })).toHaveCount(0);
  await expect(
    page.getByPlaceholder("Ask anything, or attach a PDF for document questions...")
  ).toBeVisible();
  await expect(
    page.getByPlaceholder("Ask a question about your PDFs... (Enter to send)")
  ).toHaveCount(0);
  await expect(page.getByText("statement.pdf is queued for background indexing.")).toBeVisible();
  await expect(page.getByText("statement.pdf", { exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Delete PDF statement.pdf" })).toBeVisible();
  await expect(page.getByText("Processing...", { exact: true })).toBeVisible();
  await expect(page.getByRole("status", { name: "statement.pdf is processing" })).toBeVisible();
  await expect(
    page.getByPlaceholder("Ask anything, or attach a PDF for document questions...")
  ).toBeEnabled();
  await expect(page.getByRole("button", { name: "Upload PDF" })).toBeEnabled();
  await expect(
    page.getByPlaceholder("Ask anything, or attach a PDF for document questions...")
  ).toBeVisible();
  await expect(page.getByText("statement.pdf is available across your chats.")).toBeVisible();
  await expect(page.getByText("Processing...", { exact: true })).toHaveCount(0);
  await expect(page.getByRole("status", { name: "statement.pdf is processing" })).toHaveCount(0);
  await expect(page.getByText("Indexed · 1 page", { exact: true })).toBeVisible();
  await expect(page.getByText(/chunks/)).toHaveCount(0);

  await page.getByPlaceholder("Ask a question about your PDFs... (Enter to send)").fill("What are the total assets?");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(page.getByText("From the retrieved sections, total assets were $42 million.")).toBeVisible();

  await page.reload();
  await expect(page.getByRole("button", { name: "Sign Out" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Account" })).toHaveCount(0);
  await expect(page.getByText("statement.pdf", { exact: true })).toBeVisible();
  await expect(page.getByText("EBITDA is earnings before interest")).toBeVisible();

  const pdfDeleteButton = page.getByRole("button", { name: "Delete PDF statement.pdf" });
  await pdfDeleteButton.click();
  await expect(page.getByRole("heading", { name: "Delete PDF?" })).toBeVisible();
  expect(apiState.pdfDeleteCalls).toBe(0);
  await expect(page.getByText("statement.pdf", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Cancel" }).click();
  await expect(page.getByRole("heading", { name: "Delete PDF?" })).toHaveCount(0);
  await expect(page.getByText("statement.pdf", { exact: true })).toBeVisible();
  expect(apiState.pdfDeleteCalls).toBe(0);

  await pdfDeleteButton.click();
  await expect(page.getByRole("heading", { name: "Delete PDF?" })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("heading", { name: "Delete PDF?" })).toHaveCount(0);
  await expect(page.getByText("statement.pdf", { exact: true })).toBeVisible();
  expect(apiState.pdfDeleteCalls).toBe(0);

  await pdfDeleteButton.click();
  await page.getByRole("button", { name: "Delete PDF", exact: true }).click();
  await expect(page.getByText("statement.pdf", { exact: true })).toHaveCount(0);
  expect(apiState.pdfDeleteCalls).toBe(1);

  await page.getByRole("button", { name: "Sign Out" }).click();
  await expect(page.getByRole("heading", { name: "Sign in" })).toBeVisible();

  await page.getByLabel("Email").fill("admin@app.my");
  await page.getByLabel("Password", { exact: true }).fill("p@ssw0rd");
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("heading", { name: "User Management" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Sign Out" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Account" })).toHaveCount(0);
  const adminScrollbar = page.locator(".app-scrollbar");
  await expect(adminScrollbar).toBeVisible();
  const initialAdminScrollbarColor = await adminScrollbar.evaluate(
    (element) => getComputedStyle(element).scrollbarColor
  );
  const adminWasDark = await html.evaluate((element) => element.classList.contains("dark"));
  await page.getByRole("button", { name: /Switch to (light|dark) mode/ }).click();
  await expect
    .poll(() => html.evaluate((element) => element.classList.contains("dark")))
    .toBe(!adminWasDark);
  await expect
    .poll(() => adminScrollbar.evaluate((element) => getComputedStyle(element).scrollbarColor))
    .not.toBe(initialAdminScrollbarColor);
  await expect(page.getByRole("columnheader", { name: "Email" })).toBeVisible();
  await expect(page.getByRole("columnheader", { name: "Created" })).toBeVisible();
  await expect(page.getByRole("columnheader", { name: "Uploaded PDFs" })).toBeVisible();
  await expect(page.getByRole("columnheader", { name: "Chat Sessions" })).toBeVisible();
  await expect(page.getByRole("columnheader", { name: "Type" })).toBeVisible();
  await expect(page.getByRole("columnheader", { name: "Select" })).toHaveCount(0);
  await expect(page.getByRole("columnheader", { name: "Password" })).toHaveCount(0);
  await expect(page.getByRole("heading", { name: "Create User" })).toHaveCount(0);
  await expect(page.getByRole("cell", { name: "normal@example.com" })).toBeVisible();
  const normalUserRow = page.getByRole("row", { name: /normal@example.com/ });
  await expect(normalUserRow.getByRole("cell", { name: "2", exact: true })).toBeVisible();
  await expect(normalUserRow.getByRole("cell", { name: "3", exact: true })).toBeVisible();
  await expect(page.getByText(/password_hash|pbkdf2|AUTH_ADMIN_PASSWORD|token|secret/i)).toHaveCount(0);
  await page.getByRole("button", { name: "Create User" }).click();
  await expect(page.getByRole("heading", { name: "Create User" })).toBeVisible();
  const createDialog = page.getByRole("dialog", { name: "Create User" });
  await createDialog.getByLabel("Email").fill("created@example.com");
  await createDialog.getByLabel("Password", { exact: true }).fill("CreatedPass123");
  await createDialog.getByLabel("Confirm password").fill("CreatedPass123");
  await createDialog.getByRole("button", { name: "Create User" }).click();
  await expect(page.getByText("User created.")).toBeVisible();
  await expect(page.getByRole("cell", { name: "created@example.com" })).toBeVisible();
  const createdUserRow = page.getByRole("row", { name: /created@example.com/ });
  await expect(createdUserRow.getByRole("cell", { name: "0", exact: true })).toHaveCount(2);
  await expect(page.getByRole("heading", { name: "Create User" })).toHaveCount(0);
  const adminActionsButton = page.getByRole("button", { name: "Actions for normal@example.com" });
  await adminActionsButton.click();
  const adminActionsMenu = page.getByRole("menu", { name: "Actions for normal@example.com" });
  await expect(adminActionsMenu).toBeVisible();
  const actionsButtonBox = await adminActionsButton.boundingBox();
  const actionsMenuBox = await adminActionsMenu.boundingBox();
  expect(Math.abs(
    (actionsMenuBox.x + actionsMenuBox.width) - (actionsButtonBox.x + actionsButtonBox.width)
  )).toBeLessThan(12);
  expect(actionsMenuBox.y).toBeGreaterThanOrEqual(actionsButtonBox.y + actionsButtonBox.height - 1);
  await expect(page.getByRole("menuitem", { name: "Reset Password" })).toBeVisible();
  await expect(page.getByRole("menuitem", { name: "Delete Account" })).toBeVisible();
  await expect(page.getByRole("menuitem", { name: "Clear Uploaded PDFs" })).toBeVisible();
  await expect(page.getByRole("menuitem", { name: "Clear Chat Sessions" })).toBeVisible();
  await page.getByRole("menuitem", { name: "Reset Password" }).click();
  await expect(page.getByRole("heading", { name: "Reset Password for normal@example.com" })).toBeVisible();
  await page.getByRole("button", { name: "Cancel" }).click();
  await page.getByRole("button", { name: "Actions for normal@example.com" }).click();
  await page.getByRole("menuitem", { name: "Delete Account" }).click();
  await expect(page.getByRole("heading", { name: "Delete Account?" })).toBeVisible();
  await expect(page.getByText("Type DELETE to confirm")).toBeVisible();
  await page.getByRole("button", { name: "Cancel" }).click();
  await page.getByRole("button", { name: "Actions for normal@example.com" }).click();
  await page.getByRole("menuitem", { name: "Clear Uploaded PDFs" }).click();
  await expect(page.getByRole("heading", { name: "Clear Uploaded PDFs?" })).toBeVisible();
  await expect(page.getByText("Type CLEAR PDFS to confirm")).toBeVisible();
  await page.getByRole("button", { name: "Cancel" }).click();
  await page.getByRole("button", { name: "Actions for normal@example.com" }).click();
  await page.getByRole("menuitem", { name: "Clear Chat Sessions" }).click();
  await expect(page.getByRole("heading", { name: "Clear Chat Sessions?" })).toBeVisible();
  await expect(page.getByText("Type CLEAR CHATS to confirm")).toBeVisible();
  await page.getByRole("button", { name: "Cancel" }).click();
  await page.getByRole("button", { name: "Actions for normal@example.com" }).click();
  await page.getByRole("menuitem", { name: "Clear Uploaded PDFs" }).click();
  await page.getByLabel("Type CLEAR PDFS to confirm").fill("CLEAR PDFS");
  await page.getByRole("button", { name: "Clear Uploaded PDFs" }).click();
  await expect(page.getByText("Uploaded PDFs cleared.")).toBeVisible();
  expect(apiState.adminPdfClearCalls).toBe(1);
  await expect(normalUserRow.getByRole("cell", { name: "0", exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Actions for normal@example.com" }).click();
  await page.getByRole("menuitem", { name: "Clear Chat Sessions" }).click();
  await page.getByLabel("Type CLEAR CHATS to confirm").fill("CLEAR CHATS");
  await page.getByRole("button", { name: "Clear Chat Sessions" }).click();
  await expect(page.getByText("Chat sessions cleared.")).toBeVisible();
  expect(apiState.adminChatClearCalls).toBe(1);
  await expect(normalUserRow.getByRole("cell", { name: "0", exact: true })).toHaveCount(2);
  await expect(page.getByText("Chat is ready")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Upload PDF" })).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Send message" })).toHaveCount(0);
  await expect(page.getByText("Workspace")).toHaveCount(0);
  await expect(page.getByRole("menuitem", { name: "Change Password" })).toHaveCount(0);
  await expect(page.getByRole("menuitem", { name: "Delete Account" })).toHaveCount(0);
  await page.getByRole("button", { name: "Sign Out" }).click();
  await expect(page.getByRole("heading", { name: "Sign in" })).toBeVisible();
  await page.unroute("http://localhost:8000/api/**");
});

test("failed PDF upload removes queued placeholder and shows indexing error", async ({ page }) => {
  const apiState = await installApiSmokeRoutes(page);
  await page.goto("/");

  await page.getByLabel("Email").fill(`upload-failure-${Date.now()}@example.com`);
  await page.getByLabel("Password", { exact: true }).fill("SmokePass123");
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByText("Chat is ready")).toBeVisible();

  apiState.failNextPdfUpload = true;
  await page.locator('input[type="file"]').setInputFiles({
    name: "failed-statement.pdf",
    mimeType: "application/pdf",
    buffer: Buffer.from("%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF"),
  });

  await expect(page.getByText("failed-statement.pdf", { exact: true })).toBeVisible();
  await expect(page.getByText("Queued", { exact: true })).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Delete PDF failed-statement.pdf" })
  ).toHaveCount(0);
  await expect(
    page.getByPlaceholder("Ask anything, or attach a PDF for document questions...")
  ).toBeVisible();

  await expect(page.getByText("PDF indexing failed: mocked Azure DI failure")).toBeVisible();
  await expect(page.getByText("failed-statement.pdf", { exact: true })).toHaveCount(0);
  await expect(page.getByText("Queued", { exact: true })).toHaveCount(0);
  await expect(
    page.getByRole("status", { name: "failed-statement.pdf is processing" })
  ).toHaveCount(0);
  await expect(page.getByText("Uploaded PDFs appear here.")).toBeVisible();

  await page.unroute("http://localhost:8000/api/**");
});

test("background PDF indexing failure replaces processing row with failed status", async ({ page }) => {
  const apiState = await installApiSmokeRoutes(page);
  await page.goto("/");

  await page.getByLabel("Email").fill(`background-failure-${Date.now()}@example.com`);
  await page.getByLabel("Password", { exact: true }).fill("SmokePass123");
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByText("Chat is ready")).toBeVisible();

  apiState.failNextPdfIndexing = true;
  await page.locator('input[type="file"]').setInputFiles({
    name: "statement.pdf",
    mimeType: "application/pdf",
    buffer: Buffer.from("%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF"),
  });

  await expect(page.getByText("statement.pdf is queued for background indexing.")).toBeVisible();
  await expect(page.getByText("Processing...", { exact: true })).toBeVisible();
  await expect(
    page.getByText("Failed: Mocked Azure DI background failure", { exact: true })
  ).toBeVisible();
  await expect(page.getByText("statement.pdf indexing failed.")).toBeVisible();
  await expect(page.getByText("Processing...", { exact: true })).toHaveCount(0);
  await expect(
    page.getByRole("button", { name: "Delete PDF statement.pdf" })
  ).toBeVisible();
  await expect(
    page.getByPlaceholder("Ask anything, or attach a PDF for document questions...")
  ).toBeVisible();

  await page.unroute("http://localhost:8000/api/**");
});
