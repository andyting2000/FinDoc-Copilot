import { expect, test } from "@playwright/test";
import { Buffer } from "node:buffer";

const SMOKE_PDF_BASE64 =
  "JVBERi0xLjcKJcK1wrYKJSBXcml0dGVuIGJ5IE11UERGIDEuMjcuMgoKMSAwIG9iago8PC9UeXBlL0NhdGFsb2cvUGFnZXMgMiAwIFIvSW5mbzw8L1Byb2R1Y2VyKE11UERGIDEuMjcuMik+Pj4+CmVuZG9iagoKMiAwIG9iago8PC9UeXBlL1BhZ2VzL0NvdW50IDEvS2lkc1s0IDAgUl0+PgplbmRvYmoKCjMgMCBvYmoKPDwvRm9udDw8L2hlbHYgNSAwIFI+Pj4+CmVuZG9iagoKNCAwIG9iago8PC9UeXBlL1BhZ2UvTWVkaWFCb3hbMCAwIDU5NSA4NDJdL1JvdGF0ZSAwL1Jlc291cmNlcyAzIDAgUi9QYXJlbnQgMiAwIFIvQ29udGVudHNbNiAwIFJdPj4KZW5kb2JqCgo1IDAgb2JqCjw8L1R5cGUvRm9udC9TdWJ0eXBlL1R5cGUxL0Jhc2VGb250L0hlbHZldGljYS9FbmNvZGluZy9XaW5BbnNpRW5jb2Rpbmc+PgplbmRvYmoKCjYgMCBvYmoKPDwvTGVuZ3RoIDE3OC9GaWx0ZXIvRmxhdGVEZWNvZGU+PgpzdHJlYW0KeNp1ji3PAkEMhP3+imoSYPuxbS4hCAIGR7KOYN67vSBAYPj9zN5rMKRm0s7M0/RKh5qYMoYphCIy1Wfa3tvjTcxUZ7ruzH3wZuazq2QbfQj3IrmoT9j9dW0KNUV29hbD/lbPKdOay4bZqB4TWnDBrcAxIite4J5DwhZ3XYFUwAj7dziHhsJlAWoElHSSmJoK7hO+GjEDyE3aV0vvxocLrSxZ7h1IsuYfyVNNl/QBNrQ+3QplbmRzdHJlYW0KZW5kb2JqCgp4cmVmCjAgNwowMDAwMDAwMDAwIDY1NTM1IGYgCjAwMDAwMDAwNDIgMDAwMDAgbiAKMDAwMDAwMDEyMCAwMDAwMCBuIAowMDAwMDAwMTcyIDAwMDAwIG4gCjAwMDAwMDAyMTMgMDAwMDAgbiAKMDAwMDAwMDMyMCAwMDAwMCBuIAowMDAwMDAwNDA5IDAwMDAwIG4gCgp0cmFpbGVyCjw8L1NpemUgNy9Sb290IDEgMCBSL0lEWzwzNkMzQTgxMkMzQjkxOEMyOUFDM0IxQzI5NkMyODJDMz48NEJBOUQwN0Q5QTYxQjE2NTAyQTU2MjNDQUJEMTEzMDY+XT4+CnN0YXJ0eHJlZgo2NTYKJSVFT0YK";

test("live backend smoke covers auth, PDF, chat, refresh, delete, and logout", async ({ page, request }) => {
  const health = await request.get("http://127.0.0.1:8011/health");
  expect(health.ok()).toBe(true);
  expect((await health.json()).database.ready).toBe(true);

  const email = `live-smoke-${Date.now()}@example.com`;
  const password = "SmokePass123";

  await page.goto("/");
  await page.getByLabel("Email").fill("admin@app.my");
  await page.getByLabel("Password", { exact: true }).fill("p@ssw0rd");
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("heading", { name: "User Management" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Sign Out" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Account" })).toHaveCount(0);
  await expect(page.getByRole("columnheader", { name: "Type" })).toBeVisible();
  await expect(page.getByRole("columnheader", { name: "Select" })).toHaveCount(0);
  await expect(page.getByRole("columnheader", { name: "Password" })).toHaveCount(0);
  await expect(page.getByRole("heading", { name: "Create User" })).toHaveCount(0);
  await page.getByRole("button", { name: "Create User" }).click();
  await expect(page.getByRole("heading", { name: "Create User" })).toBeVisible();
  const createDialog = page.getByRole("dialog", { name: "Create User" });
  await createDialog.getByLabel("Email").fill(email);
  await createDialog.getByLabel("Password", { exact: true }).fill(password);
  await createDialog.getByLabel("Confirm password").fill(password);
  await createDialog.getByRole("button", { name: "Create User" }).click();
  await expect(page.getByText("User created.")).toBeVisible();
  await expect(page.getByRole("heading", { name: "Create User" })).toHaveCount(0);
  await page.getByRole("button", { name: "Sign Out" }).click();

  await page.getByLabel("Email").fill(email);
  await page.getByLabel("Password", { exact: true }).fill(password);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByText("Chat is ready")).toBeVisible();
  await expect(page.getByRole("button", { name: "Sign Out" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Account" })).toHaveCount(0);

  await page.locator('input[type="file"]').setInputFiles({
    name: "live-smoke-statement.pdf",
    mimeType: "application/pdf",
    buffer: Buffer.from(SMOKE_PDF_BASE64, "base64"),
  });
  await expect(page.getByText("live-smoke-statement.pdf is available across your chats.")).toBeVisible();
  await expect(page.getByText("live-smoke-statement.pdf", { exact: true })).toBeVisible();

  await page.getByPlaceholder("Ask a question about your PDFs... (Enter to send)").fill("What are the total assets?");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(page.getByText("From the retrieved sections, total assets were $42 million.")).toBeVisible();

  await page.reload();
  await expect(page.getByRole("button", { name: "Sign Out" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Account" })).toHaveCount(0);
  await expect(page.getByText("live-smoke-statement.pdf", { exact: true })).toBeVisible();
  await expect(page.getByText("From the retrieved sections, total assets were $42 million.")).toBeVisible();

  await page.getByRole("button", { name: "Delete PDF live-smoke-statement.pdf" }).click();
  await expect(page.getByRole("heading", { name: "Delete PDF?" })).toBeVisible();
  await page.getByRole("button", { name: "Delete PDF", exact: true }).click();
  await expect(page.getByText("live-smoke-statement.pdf", { exact: true })).toHaveCount(0);

  await page.getByRole("button", { name: "Sign Out" }).click();
  await expect(page.getByRole("heading", { name: "Sign in" })).toBeVisible();
});
