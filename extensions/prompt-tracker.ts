/**
 * Prompt Tracker Extension
 *
 * Logs the complete prompt (system prompt, tools, messages, and full provider payload)
 * sent to the LLM gateway, along with the response, to timestamped log files.
 *
 * Usage:
 *   Save to ~/.pi/agent/extensions/prompt-tracker.ts and restart pi.
 *   Logs are written to ~/.pi/agent/prompt-logs/ by default.
 *
 * Commands:
 *   /prompt-tracker-log  - Open the latest log file in the editor
 *   /prompt-tracker-dir  - Open the log directory
 *   /prompt-tracker-clear - Clear all log files
 *
 * Events captured:
 *   - before_provider_request: Complete provider payload (system + tools + messages)
 *   - after_provider_response: HTTP response status and headers
 *   - message_end: Finalized assistant message with usage/cost info
 */

import { type ExtensionAPI } from "@earendil-works/pi-coding-agent";
import {
  appendFileSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { join } from "node:path";
import { homedir } from "node:os";
import { execSync } from "node:child_process";

// ─── Configuration ───────────────────────────────────────────────────────────
const LOG_DIR = join(homedir(), ".pi", "agent", "prompt-logs");
// Set to false to suppress notifications
const SHOW_NOTIFICATIONS = true;

// ─── Helper: ensure log directory exists ─────────────────────────────────────
function ensureLogDir(): void {
  if (!existsSync(LOG_DIR)) {
    mkdirSync(LOG_DIR, { recursive: true });
  }
}

// ─── Helper: get a timestamp string for filenames ────────────────────────────
function timestampForFilename(): string {
  const n = new Date();
  const pad = (v: number, len = 2) => String(v).padStart(len, "0");
  return (
    `${n.getFullYear()}-${pad(n.getMonth() + 1)}-${pad(n.getDate())}--` +
    `${pad(n.getHours())}-${pad(n.getMinutes())}-${pad(n.getSeconds())}`
  );
}

// ─── Helper: get a human-readable timestamp ──────────────────────────────────
function humanTimestamp(): string {
  return new Date().toLocaleString("en-US", {
    month: "short",
    day: "2-digit",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  });
}

// ─── Helper: format any value for readable logging ───────────────────────────
function formatValue(value: unknown, indent = 2): string {
  if (value === undefined) return "undefined";
  if (value === null) return "null";
  if (typeof value === "string") {
    // Try to parse as JSON for pretty printing
    try {
      const parsed = JSON.parse(value);
      return JSON.stringify(parsed, null, 2);
    } catch {
      return value;
    }
  }
  if (typeof value === "number" || typeof value === "boolean") {
    return String(value);
  }
  if (Array.isArray(value)) {
    if (value.length === 0) return "[]";
    return JSON.stringify(value, null, 2);
  }
  if (typeof value === "object") {
    return JSON.stringify(value, null, 2);
  }
  return String(value);
}

// ─── Helper: safe stringify with circular reference handling ─────────────────
function safeStringify(obj: unknown, fallback = "null"): string {
  try {
    const seen = new WeakSet();
    return JSON.stringify(
      obj,
      (_key, value) => {
        if (typeof value === "object" && value !== null) {
          if (seen.has(value)) return "[Circular]";
          seen.add(value);
        }
        return value;
      },
      2,
    );
  } catch {
    return fallback;
  }
}

// ─── Helper: truncate very long strings for readability ──────────────────────
function truncate(str: string, maxLen = 20000): string {
  if (str.length <= maxLen) return str;
  return str.slice(0, maxLen) + `\n\n... [truncated: ${str.length - maxLen} more chars]`;
}

// ─── Session state ──────────────────────────────────────────────────────────
let currentSessionId: string | undefined;
let currentSessionName: string | undefined;

// ─── Log file tracking ──────────────────────────────────────────────────────
let currentLogFile: string | undefined;
let requestCount = 0;

function getOrCreateLogFile(): string {
  if (!currentLogFile) {
    ensureLogDir();
    const ts = timestampForFilename();
    const sessionTag = currentSessionId ? currentSessionId.slice(0, 8) : "unknown";
    currentLogFile = join(LOG_DIR, `prompt-log_${ts}_session-${sessionTag}.md`);
    // Write header
    const header = [
      `# Prompt Tracker Log`,
      ``,
      `**Session started:** ${humanTimestamp()}`,
      currentSessionName ? `**Session name:** ${currentSessionName}` : null,
      currentSessionId ? `**Session ID:** ${currentSessionId}` : null,
      ``,
      `---`,
      ``,
    ]
      .filter(Boolean)
      .join("\n");
    writeFileSync(currentLogFile, header, "utf-8");
  }
  return currentLogFile;
}

function writeToLog(text: string): void {
  const file = getOrCreateLogFile();
  appendFileSync(file, text, "utf-8");
}

// ─── Helper: extract model info from payload ────────────────────────────────
function extractModelInfo(payload: Record<string, unknown>): string {
  // Check various provider formats
  const model =
    (payload.model as string) ??
    (payload.engine as string) ??
    (payload as Record<string, unknown>).model_id as string ??
    "unknown";
  return model;
}

// ─── Helper: extract system prompt from payload ─────────────────────────────
function extractSystemPrompt(payload: Record<string, unknown>): string {
  // Anthropic: system is a top-level field (string or content block array)
  if (payload.system) {
    if (typeof payload.system === "string") return payload.system;
    if (Array.isArray(payload.system)) {
      return payload.system
        .map((b: Record<string, unknown>) => {
          if (b.type === "text") return b.text as string;
          return safeStringify(b);
        })
        .filter(Boolean)
        .join("\n");
    }
    if (typeof payload.system === "object") {
      return safeStringify(payload.system);
    }
  }

  // OpenAI: system message in messages array
  const messages = payload.messages as Array<Record<string, unknown>> | undefined;
  if (Array.isArray(messages)) {
    const sysMsg = messages.find((m) => m.role === "system" || m.role === "developer");
    if (sysMsg) {
      if (typeof sysMsg.content === "string") return sysMsg.content;
      if (Array.isArray(sysMsg.content)) {
        return sysMsg.content
          .map((b: Record<string, unknown>) => {
            if (b.type === "text") return b.text as string;
            return safeStringify(b);
          })
          .filter(Boolean)
          .join("\n");
      }
    }
  }

  return "(not found in payload)";
}

// ─── Helper: extract tool definitions from payload ──────────────────────────
function extractTools(payload: Record<string, unknown>): string {
  const tools = payload.tools as Array<Record<string, unknown>> | undefined;
  if (!Array.isArray(tools) || tools.length === 0) {
    return "(no tools defined)";
  }

  return tools
    .map((tool, i) => {
      const name = (tool.name ?? tool.function?.name ?? `tool_${i}`) as string;
      const desc = (tool.description ?? tool.function?.description ?? "(no description)") as string;
      const inputSchema = tool.input_schema ?? tool.function?.parameters ?? {};
      return `### ${i + 1}. ${name}\n` +
        `- **Description:** ${desc}\n` +
        `- **Input schema:**\n\`\`\`json\n${safeStringify(inputSchema)}\n\`\`\``;
    })
    .join("\n\n");
}

// ─── Helper: extract messages from payload ──────────────────────────────────
function extractMessages(payload: Record<string, unknown>): string {
  const messages = payload.messages as Array<Record<string, unknown>> | undefined;
  if (!Array.isArray(messages) || messages.length === 0) {
    // Anthropic stores messages at top level
    return "(no messages array in payload)";
  }

  return messages
    .map((msg) => {
      const role = (msg.role ?? "unknown") as string;
      const content = msg.content;

      // Format content
      let contentStr: string;
      if (typeof content === "string") {
        contentStr = content;
      } else if (Array.isArray(content)) {
        contentStr = content
          .map((block: Record<string, unknown>) => {
            if (block.type === "text") return block.text as string;
            if (block.type === "image" || block.type === "image_url") {
              const src =
                (block.source?.data as string) ??
                (block.image_url?.url as string) ??
                "";
              const mediaType =
                (block.source?.media_type as string) ??
                (block.media_type as string) ??
                "unknown";
              return `[Image: ${mediaType} (${src.slice(0, 60)}...)]`;
            }
            if (block.type === "tool_use" || block.type === "tool_call") {
              const name = block.name as string;
              const input = safeStringify(block.input);
              return `[Tool Use: ${name}]\n\`\`\`json\n${input}\n\`\`\``;
            }
            if (block.type === "tool_result") {
              const toolUseId = block.tool_use_id as string;
              const blockContent = block.content as string | Array<Record<string, unknown>>;
              const text =
                typeof blockContent === "string"
                  ? blockContent
                  : Array.isArray(blockContent)
                    ? blockContent
                      .map((b: Record<string, unknown>) => (b.type === "text" ? b.text : safeStringify(b)))
                      .filter(Boolean)
                      .join("\n")
                    : safeStringify(blockContent);
              return `[Tool Result: ${toolUseId}]\n${truncate(text, 5000)}`;
            }
            if (block.type === "thinking") {
              return `[Thinking]\n${truncate(block.thinking as string, 5000)}`;
            }
            if (block.type === "redacted_thinking") {
              return `[Redacted Thinking]`;
            }
            return safeStringify(block);
          })
          .join("\n\n");
      } else {
        contentStr = safeStringify(content);
      }

      const id = msg.id ? ` (id: ${msg.id})` : "";
      return `### ${role}${id}\n${truncate(contentStr, 10000)}`;
    })
    .join("\n\n---\n\n");
}

// ─── Helper: extract usage info from payload/response ───────────────────────
function extractUsage(payload: Record<string, unknown>): string {
  const usage = payload.usage as Record<string, unknown> | undefined;
  if (!usage) return "(no usage info)";

  const parts: string[] = [];
  if (usage.input_tokens !== undefined)
    parts.push(`Input tokens: ${usage.input_tokens}`);
  if (usage.output_tokens !== undefined)
    parts.push(`Output tokens: ${usage.output_tokens}`);
  if (usage.cache_creation_input_tokens !== undefined)
    parts.push(`Cache write: ${usage.cache_creation_input_tokens}`);
  if (usage.cache_read_input_tokens !== undefined)
    parts.push(`Cache read: ${usage.cache_read_input_tokens}`);
  if (usage.prompt_tokens !== undefined)
    parts.push(`Prompt tokens: ${usage.prompt_tokens}`);
  if (usage.completion_tokens !== undefined)
    parts.push(`Completion tokens: ${usage.completion_tokens}`);
  if (usage.total_tokens !== undefined)
    parts.push(`Total tokens: ${usage.total_tokens}`);

  return parts.length > 0 ? parts.join(" | ") : safeStringify(usage);
}

export default function promptTracker(pi: ExtensionAPI) {
  // ── Track session info ──────────────────────────────────────────────────
  pi.on("session_start", async (event, _ctx) => {
    currentSessionId = _ctx.sessionManager.getLeafId();
    currentSessionName = pi.getSessionName();
    // Start a new log file per session
    currentLogFile = undefined;
    requestCount = 0;

    if (SHOW_NOTIFICATIONS) {
      _ctx.ui.notify("Prompt tracker active — logging to ~/.pi/agent/prompt-logs/", "info");
    }
  });

  pi.on("session_info_changed", async (event) => {
    currentSessionName = event.name;
  });

  // ── Log the complete provider payload (system + tools + messages) ───────
  pi.on("before_provider_request", (event, ctx) => {
    requestCount++;
    const payload = event.payload as Record<string, unknown>;
    const ts = humanTimestamp();
    const model = extractModelInfo(payload);

    const logEntry = [
      `## Request #${requestCount} — ${ts}`,
      ``,
      `**Model:** ${model}`,
      `**Provider:** ${(payload as Record<string, unknown>).provider ?? "unknown"}`,
      ``,
      `### System Prompt\n`,
      "```",
      truncate(extractSystemPrompt(payload), 50000),
      "\n```",
      ``,
      `### Tool Definitions\n`,
      extractTools(payload),
      ``,
      `### Messages (${((payload.messages as Array<unknown>) ?? []).length} total)\n`,
      extractMessages(payload),
      ``,
      `### Full Provider Payload\n`,
      "```json",
      truncate(safeStringify(payload), 100000),
      "\n```",
      ``,
      `---`,
      ``,
    ]
      .filter(Boolean)
      .join("\n");

    writeToLog(logEntry);
  });

  // ── Log response status / headers ───────────────────────────────────────
  pi.on("after_provider_response", (event, _ctx) => {
    const headers = event.headers as Record<string, string | string[] | undefined>;

    // Build a compact headers summary
    const headerLines: string[] = [];
    if (headers) {
      for (const [key, val] of Object.entries(headers)) {
        if (val !== undefined) {
          headerLines.push(`  - **${key}:** ${Array.isArray(val) ? val.join(", ") : val}`);
        }
      }
    }

    const logEntry = [
      `### Response #${requestCount} — ${humanTimestamp()}\n`,
      `**Status:** ${event.status}\n`,
      headerLines.length > 0 ? `**Headers:**\n${headerLines.join("\n")}\n` : "",
      ``,
      `---`,
      ``,
    ].join("\n");

    writeToLog(logEntry);
  });

  // ── Log assistant response messages ─────────────────────────────────────
  pi.on("message_end", async (event, _ctx) => {
    if (event.message.role !== "assistant") return;

    const msg = event.message as Record<string, unknown>;
    const usage = msg.usage as Record<string, unknown> | undefined;
    const content = msg.content;

    let contentStr: string;
    if (typeof content === "string") {
      contentStr = content;
    } else if (Array.isArray(content)) {
      contentStr = content
        .map((block: Record<string, unknown>) => {
          if (block.type === "text") return block.text as string;
          if (block.type === "thinking") return `[Thinking]\n${block.thinking as string}`;
          if (block.type === "redacted_thinking") return "[Redacted Thinking]";
          if (block.type === "tool_use" || block.type === "tool_call") {
            return `[Tool Call: ${block.name as string}]\n\`\`\`json\n${safeStringify(block.input)}\n\`\`\``;
          }
          return safeStringify(block);
        })
        .join("\n\n");
    } else if (content === null || content === undefined) {
      contentStr = "(no content — likely tool calls only)";
    } else {
      contentStr = safeStringify(content);
    }

    const logEntry = [
      `### Assistant Response #${requestCount} — ${humanTimestamp()}\n`,
      usage ? `**Usage:** ${extractUsage(msg)}\n` : "",
      usage?.cost ? `**Cost:** $${Number((usage.cost as Record<string, unknown>).total).toFixed(6)}\n` : "",
      ``,
      contentStr,
      ``,
      `---`,
      ``,
    ].join("\n");

    writeToLog(logEntry);
  });

  // ── Session shutdown: finalize log ──────────────────────────────────────
  pi.on("session_shutdown", () => {
    if (currentLogFile) {
      const footer = [
        `## Session Ended — ${humanTimestamp()}`,
        ``,
        `Total requests logged: ${requestCount}`,
        ``,
      ].join("\n");
      appendFileSync(currentLogFile, footer, "utf-8");
    }
    currentLogFile = undefined;
    requestCount = 0;
  });

  // ── Commands ────────────────────────────────────────────────────────────
  pi.registerCommand("prompt-tracker-log", {
    description: "Open the latest prompt tracker log file in the editor",
    handler: async (_args, ctx) => {
      ensureLogDir();
      const files = readdirSync(LOG_DIR)
        .filter((f) => f.endsWith(".md"))
        .sort()
        .reverse();

      if (files.length === 0) {
        ctx.ui.notify("No prompt tracker logs found.", "warning");
        return;
      }

      const latest = join(LOG_DIR, files[0]);
      try {
        // Try to open with external editor (respects $VISUAL, $EDITOR, nano, notepad)
        const editor = process.env.VISUAL || process.env.EDITOR || "nano";
        execSync(`${editor} "${latest}"`, { stdio: "inherit", cwd: ctx.cwd });
      } catch {
        // Fallback: print contents
        const content = readFileSync(latest, "utf-8");
        // Show as notification (truncated)
        ctx.ui.notify(
          `Log file: ${latest}\n${content.slice(0, 500)}...`,
          "info",
        );
      }
    },
  });

  pi.registerCommand("prompt-tracker-dir", {
    description: "Open the prompt tracker log directory",
    handler: async (_args, ctx) => {
      ensureLogDir();
      const files = readdirSync(LOG_DIR)
        .filter((f) => f.endsWith(".md"))
        .sort()
        .reverse();

      if (files.length === 0) {
        ctx.ui.notify("No logs found in " + LOG_DIR, "warning");
        return;
      }

      ctx.ui.notify(
        `Prompt logs: ${LOG_DIR}\nMost recent: ${files[0]}\nTotal: ${files.length} file(s)`,
        "info",
      );
    },
  });

  pi.registerCommand("prompt-tracker-clear", {
    description: "Clear all prompt tracker log files (with confirmation)",
    handler: async (_args, ctx) => {
      ensureLogDir();
      const files = readdirSync(LOG_DIR).filter((f) => f.endsWith(".md"));
      if (files.length === 0) {
        ctx.ui.notify("No logs to clear.", "info");
        return;
      }

      const confirmed = await ctx.ui.confirm(
        "Clear prompt logs?",
        `Delete all ${files.length} log file(s) from ${LOG_DIR}?`,
      );

      if (confirmed) {
        for (const file of files) {
          rmSync(join(LOG_DIR, file));
        }
        ctx.ui.notify(`Deleted ${files.length} log file(s).`, "info");
        currentLogFile = undefined;
      }
    },
  });
}
