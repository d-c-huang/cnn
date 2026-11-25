import { spawn, spawnSync } from "node:child_process";
import { fileURLToPath, pathToFileURL } from "node:url";

const projectRoot = fileURLToPath(new URL("../", import.meta.url));
const venvPython = fileURLToPath(new URL(
  process.platform === "win32" ? "../.venv/Scripts/python.exe" : "../.venv/bin/python",
  import.meta.url,
));

export function findProjectPython() {
  const candidates = new Set([venvPython, process.env.PYTHON, "python", "python3"].filter(Boolean));
  const probe = "import sys, fastapi, uvicorn, numpy; from pydantic import model_validator; sys.exit(sys.version_info < (3, 11))";
  for (const candidate of candidates) {
    const result = spawnSync(candidate, ["-c", probe], { cwd: projectRoot, stdio: "ignore" });
    if (result.status === 0) return candidate;
  }
  throw new Error("需要 Python 3.11+ 和计算服务依赖。请按 README 在项目 .venv 中安装 requirements.txt。");
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  try {
    const child = spawn(findProjectPython(), process.argv.slice(2), { cwd: projectRoot, stdio: "inherit" });
    process.once("SIGTERM", () => child.kill("SIGTERM"));
    process.once("SIGINT", () => {
      // Windows delivers console Ctrl+C to Python directly. child.kill would terminate it immediately.
      if (process.platform !== "win32") child.kill("SIGINT");
    });
    child.on("error", error => {
      console.error(error.message);
      process.exitCode = 1;
    });
    child.on("exit", code => { process.exitCode = code ?? 1; });
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}
