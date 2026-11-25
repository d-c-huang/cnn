import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import { findProjectPython } from "./python.mjs";

const root = fileURLToPath(new URL("../", import.meta.url));
let python;
try {
  python = findProjectPython();
} catch (error) {
  console.error(error.message);
  process.exit(1);
}

const children = [
  spawn(
    python,
    [
      "-m",
      "uvicorn",
      "backend.app:app",
      "--host",
      "127.0.0.1",
      "--port",
      "8000",
    ],
    { cwd: root, stdio: "inherit" },
  ),
  spawn(
    process.execPath,
    ["node_modules/vite/bin/vite.js", "--host", "127.0.0.1"],
    { cwd: root, stdio: "inherit" },
  ),
];
let stopping = false;
function stop(code = 0) {
  if (stopping) return;
  stopping = true;
  for (const child of children) {
    if (child.exitCode === null) child.kill("SIGTERM");
  }
  process.exitCode = code;
}
for (const child of children) {
  child.on("error", (error) => {
    console.error(error.message);
    stop(1);
  });
  child.on("exit", (code, signal) => stop(code ?? (signal ? 1 : 0)));
}
process.on("SIGINT", () => stop());
process.on("SIGTERM", () => stop());
