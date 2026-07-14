import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import process from "node:process";
import { createServer } from "vite";
import { fileURLToPath } from "node:url";

const frontendRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const repoRoot = path.resolve(frontendRoot, "..");
const backendUrl = "http://127.0.0.1:8011/health";
const frontendUrl = "http://localhost:5174/";

function requestJson(url) {
  return new Promise((resolve) => {
    const request = http.get(url, (response) => {
      let body = "";
      response.setEncoding("utf8");
      response.on("data", (chunk) => {
        body += chunk;
      });
      response.on("end", () => {
        try {
          resolve({
            ok: (response.statusCode || 500) < 500,
            body: body ? JSON.parse(body) : null,
          });
        } catch {
          resolve({ ok: (response.statusCode || 500) < 500, body: null });
        }
      });
    });
    request.setTimeout(1000, () => {
      request.destroy();
      resolve({ ok: false, body: null });
    });
    request.on("error", () => resolve({ ok: false, body: null }));
  });
}

async function waitFor(url, isReady) {
  const deadline = Date.now() + 120000;
  while (Date.now() < deadline) {
    const result = await requestJson(url);
    if (result.ok && isReady(result.body)) {
      return;
    }
    await new Promise((resolve) => setTimeout(resolve, 250));
  }
  throw new Error(`Timed out waiting for ${url}`);
}

async function closeProcess(child) {
  if (!child || child.exitCode !== null) {
    return;
  }
  child.kill();
  await new Promise((resolve) => {
    const timer = setTimeout(resolve, 5000);
    child.once("close", () => {
      clearTimeout(timer);
      resolve();
    });
  });
}

export default async function globalSetup() {
  const pythonPath = fs.existsSync(path.join(repoRoot, ".venv", "Scripts", "python.exe"))
    ? path.join(repoRoot, ".venv", "Scripts", "python.exe")
    : "python";
  const backend = spawn(
    pythonPath,
    ["-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8011"],
    {
      cwd: repoRoot,
      env: {
        ...process.env,
        E2E_TEST_MODE: "true",
      },
      stdio: "ignore",
    }
  );
  const worker = spawn(
    pythonPath,
    ["run_celery_worker.py"],
    {
      cwd: repoRoot,
      env: {
        ...process.env,
        E2E_TEST_MODE: "true",
      },
      stdio: "ignore",
    }
  );

  await waitFor(backendUrl, (body) => body?.database?.ready === true);

  const previousApiUrl = process.env.VITE_API_URL;
  process.env.VITE_API_URL = "http://127.0.0.1:8011";
  const frontend = await createServer({
    root: frontendRoot,
    configFile: path.join(frontendRoot, "vite.config.js"),
    logLevel: "error",
    server: {
      host: "localhost",
      port: 5174,
      strictPort: true,
    },
  });
  await frontend.listen();
  await waitFor(frontendUrl, () => true);

  return async () => {
    await frontend.close();
    if (previousApiUrl === undefined) {
      delete process.env.VITE_API_URL;
    } else {
      process.env.VITE_API_URL = previousApiUrl;
    }
    await closeProcess(backend);
    await closeProcess(worker);
  };
}
