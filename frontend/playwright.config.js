import { existsSync } from "node:fs";
import { chromium, defineConfig, devices } from "@playwright/test";

const systemEdgePath = "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe";
const chromiumLaunchOptions = !existsSync(chromium.executablePath()) && existsSync(systemEdgePath)
  ? { executablePath: systemEdgePath }
  : {};

export default defineConfig({
  testDir: "./e2e",
  testIgnore: /live-backed-smoke\.spec\.js/,
  globalSetup: "./e2e/global-setup.js",
  timeout: 30000,
  expect: {
    timeout: 5000,
  },
  reporter: [["list"]],
  use: {
    baseURL: "http://127.0.0.1:5173",
    trace: "retain-on-failure",
    launchOptions: chromiumLaunchOptions,
  },
  projects: [
    {
      name: "chromium",
      use: { ...devices["Desktop Chrome"] },
    },
  ],
});
