import { createServer } from "vite";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HOST = "127.0.0.1";
const PORT = 5173;
const BASE_URL = `http://${HOST}:${PORT}/`;

function isServerAvailable() {
  return new Promise((resolve) => {
    let settled = false;
    const finish = (value) => {
      if (settled) {
        return;
      }
      settled = true;
      resolve(value);
    };
    const request = http.get(BASE_URL, (response) => {
      response.resume();
      finish((response.statusCode || 500) < 500);
    });
    request.setTimeout(1000, () => {
      request.destroy();
      finish(false);
    });
    request.on("error", () => finish(false));
  });
}

export default async function globalSetup() {
  if (await isServerAvailable()) {
    return async () => {};
  }

  const frontendRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
  const server = await createServer({
    root: frontendRoot,
    configFile: path.join(frontendRoot, "vite.config.js"),
    logLevel: "error",
    server: {
      host: HOST,
      port: PORT,
      strictPort: true,
    },
  });
  await server.listen();

  return async () => {
    await server.close();
  };
}
