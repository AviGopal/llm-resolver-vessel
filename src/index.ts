import { validateCompletionRequest, recordMalformedRequest, malformedRequestSummary } from "./request-validation";

import { coolingRefusal, markedUntil } from "./model-cooldown";
import { countOutcome } from "./call-outcome";
import { advertiseQuota, advertisementChange, completionQuota, makeLatest, makeResumeScheduler, nextResyncInMs, timedExpiries } from "./advertisement-resume";
import Anthropic from "@anthropic-ai/sdk";
import { isScaleToZeroCold, isWarmFromHealth } from "./scale-to-zero";
import OpenAI from "openai";
import {
  ActivityExecutor,
  ExecutionRuntime,
  VesselDaemon,
} from "@avigopal/ias-executor-ts";
import type { ResolverHandler } from "@avigopal/ias-executor-ts";
import { reasonOf, reasonText } from "./exhaustion-reason";
import { unwrapPointerBody } from "./pointer-body";
import { isExhaustedProviderError, isUnreachableProviderError, isFailoverError, isUnauthenticatedProviderError, isPermanentModelError, escalatedCooldownMs } from "./provider-errors.js";
import { isBlankText, reasoningPresent, emptyCompletionRefusal, isEmptyCompletion, emptyArmsOf, withEmptyArms, completionAnswered, emptyArmsToCharge } from "./empty-completion";
import { wireStopReason } from "./stop-reason";
import { selectArm, recordArmOutcome, servedArmOf, readGateParams, setProviderStanding, readFallbackOrder, fallbackWalkOrder, loadPolicy, lastPolicy, deniedBy, ECONOMY_BAND_MAX, costPerMtok, withinCostBand, llmModelPolicyHandler, llmModelPolicyWriteHandler, ensureArmsForModels, repriceSeededArm, readMaxInputTokensPerDispatch } from "./model-policy.js";
import { DispatchLedger, budgetedProviderCall, checkDispatchBudget, dispatchBudgetRefusal, dispatchKeyOf } from "./dispatch-budget.js";
import { decideLastResort } from "./last-resort.js";
import { providerStanding, gateLogLine, type StandingEntry } from "./provider-standing.js";

const PORT = parseInt(process.env.PORT ?? "8220", 10);
const VESSEL_ID = process.env.LLM_RESOLVER_VESSEL_ID ?? process.env.VESSEL_ID ?? "llm-resolver-vessel";
const DISCOVERY_ENDPOINT = process.env.DISCOVERY_VESSEL_ENDPOINT ?? "http://127.0.0.1:8100";
const API_KEY = process.env.LLM_RESOLVER_VESSEL_API_KEY ?? process.env.METABOB_API_KEY;

function cleanEnv(v: string | undefined): string | undefined {
  const t = (v ?? "").trim().replace(/^["']+|["']+$/g, "").trim();
  return t.length > 0 ? t : undefined;
}
const ANTHROPIC_API_KEY = cleanEnv(process.env.ANTHROPIC_API_KEY);
const OPENAI_API_KEY = cleanEnv(process.env.OPENAI_API_KEY);
const OPENAI_BASE_URL = cleanEnv(process.env.OPENAI_BASE_URL); // default: OpenAI; set for Ollama/Groq/etc.
const LLM_PROVIDER = (cleanEnv(process.env.LLM_PROVIDER) ?? "auto") as "anthropic" | "openai" | "auto";
const LLM_PINNED_PROVIDER = cleanEnv(process.env.LLM_PINNED_PROVIDER) ?? null;

const DEFAULT_MODEL = cleanEnv(process.env.LLM_DEFAULT_MODEL) ?? "claude-sonnet-5";
const DEFAULT_MAX_TOKENS = 4096;

const RETIRED_ANTHROPIC_MODEL_IDS = new Set(["claude-sonnet-4-20250514"]);

const OPENAI_MODEL_PREFIXES = [
  "gpt-", "o1-", "o3-", "o4-",
  "llama", "mistral", "mixtral", "gemma", "phi-",
  "qwen", "deepseek", "yi-", "command-", "nova-", "qwenvn",
  "whisper-", "tts-", "dall-e-",
];

let anthropic: Anthropic | null = null;
let openaiClient: OpenAI | null = null;

if (ANTHROPIC_API_KEY) {
  anthropic = new Anthropic({ apiKey: ANTHROPIC_API_KEY });
} else {
  console.warn("[llm-resolver-vessel] ANTHROPIC_API_KEY not set — Anthropic provider unavailable");
}

if (OPENAI_API_KEY) {
  openaiClient = new OpenAI({
    apiKey: OPENAI_API_KEY,
    ...(OPENAI_BASE_URL ? { baseURL: OPENAI_BASE_URL } : {}),
  });
  const endpoint = OPENAI_BASE_URL ?? "https://api.openai.com/v1";
  console.log(`[llm-resolver-vessel] OpenAI-compatible provider: ${endpoint}`);
} else if (!ANTHROPIC_API_KEY) {
  console.warn("[llm-resolver-vessel] Neither ANTHROPIC_API_KEY nor OPENAI_API_KEY set. All resolve calls will fail.");
}

const RUNPOD_ENDPOINT_ID = cleanEnv(process.env.RUNPOD_ENDPOINT_ID);
const RUNPOD_MODELS = RUNPOD_ENDPOINT_ID
  ? (cleanEnv(process.env.RUNPOD_MODELS) ?? "Qwen/Qwen3-Coder-Next-FP8")
      .split(",").map((m) => m.trim()).filter(Boolean)
  : [];
const RUNPOD_COST_PER_MTOK = ((): number => {
  const n = Number(cleanEnv(process.env.RUNPOD_COST_PER_MTOK) ?? "0.35");
  return Number.isFinite(n) && n >= 0 ? n : 0.35;
})();

interface OpenAiWireProvider { id: string; baseURL: string; apiKeyEnv: string; models: string[]; defaultKey?: string; routeOnly?: string[]; }
const OPENAI_WIRE_PROVIDERS: OpenAiWireProvider[] = [
  { id: "groq", baseURL: "https://api.groq.com/openai/v1", apiKeyEnv: "GROQ_API_KEY",
    models: ["llama-3.3-70b-versatile", "moonshotai/kimi-k2-instruct", "qwen/qwen3-32b"] },
  { id: "mistral", baseURL: "https://api.mistral.ai/v1", apiKeyEnv: "MISTRAL_API_KEY",
    models: ["mistral-small-latest", "codestral-latest", "mistral-large-latest"] },
  { id: "openrouter", baseURL: process.env.OPENROUTER_BASE_URL?.trim() || "https://openrouter.ai/api/v1", apiKeyEnv: "OPENROUTER_API_KEY",
    models: ["google/gemini-2.5-flash", "openai/gpt-4o-mini", "deepseek/deepseek-chat-v3-0324",
             "nvidia/nemotron-3-ultra-550b-a55b:free", "nvidia/nemotron-3-nano-30b-a3b:free",
             "cohere/north-mini-code:free",
             "google/gemini-2.5-pro", "openai/gpt-5",
             "anthropic/claude-opus-5.5", "moonshotai/kimi-k3.1-pro", "openai/gpt-6.1-sol",
             "deepseek/deepseek-v4.1-flash-1017", "anthropic/claude-haiku-5.5", "deepseek/deepseek-v4.1-flash",
             "z-ai/glm-5.3-flash", "openai/gpt-6-luna", "minimax/minimax-m3.1-flash",
             "nvidia/nemotron-3.5-lightning",
             "google/gemini-3.8-flash", "google/gemini-4-hydrogen", "google/gemini-4-carbon",
             "google/gemini-4-neon", "deepseek/deepseek-v4-pro-0813", "z-ai/glm-5.3",
             "qwen/qwen3.8-flash", "qwen/qwen4-max"],
    routeOnly: ["anthropic/claude-haiku-5.5", "deepseek/deepseek-v4.1-flash", "z-ai/glm-5.3-flash",
                "openai/gpt-6-luna", "minimax/minimax-m3.1-flash", "nvidia/nemotron-3.5-lightning",
                "google/gemini-3.8-flash", "google/gemini-4-hydrogen", "google/gemini-4-carbon",
                "google/gemini-4-neon", "deepseek/deepseek-v4-pro-0813", "z-ai/glm-5.3",
                "qwen/qwen3.8-flash", "qwen/qwen4-max"] },
  { id: "chutes", baseURL: process.env.CHUTES_BASE_URL?.trim() || "https://llm.chutes.ai/v1", apiKeyEnv: "CHUTES_API_KEY",
    models: ["zai-org/GLM-5.3", "deepseek-ai/DeepSeek-V4.1-Flash-1017", "deepseek-ai/DeepSeek-V4-Pro-0813",
             "moonshotai/Kimi-K2.6-TEE", "moonshotai/Kimi-K2.7-Code", "zai-org/GLM-5.2-TEE", "Qwen/Qwen3.8-Max-0902"] },
  { id: "google", baseURL: "https://generativelanguage.googleapis.com/v1beta/openai/", apiKeyEnv: "GOOGLE_API_KEY",
    models: ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.5-pro", "gemini-3-flash-preview"] },
  ...(RUNPOD_ENDPOINT_ID ? [{
    id: "runpod-serverless",
    baseURL: `https://api.runpod.ai/v2/${RUNPOD_ENDPOINT_ID}/openai/v1`,
    apiKeyEnv: "RUNPOD_API_KEY",
    models: RUNPOD_MODELS,
  }] : []),
];

function loadSelfHostedVllmProviders(): OpenAiWireProvider[] {
  const out: OpenAiWireProvider[] = [];
  const splitModels = (s: string): string[] => s.split(",").map((m) => m.trim()).filter(Boolean);

  const endpointsRaw = cleanEnv(process.env.VLLM_ENDPOINTS);
  if (endpointsRaw) {
    try {
      const parsed = JSON.parse(endpointsRaw) as Array<{ id?: string; baseURL?: string; models?: string[] | string; apiKeyEnv?: string }>;
      for (const [i, e] of parsed.entries()) {
        const baseURL = cleanEnv(e.baseURL);
        const models = Array.isArray(e.models) ? e.models : splitModels(e.models ?? "");
        if (!baseURL || models.length === 0) {
          console.warn(`[llm-resolver-vessel] VLLM_ENDPOINTS[${i}] missing baseURL or models — skipping`);
          continue;
        }
                out.push({ id: cleanEnv(e.id) ?? `vllm-${i}`, baseURL, models, apiKeyEnv: e.apiKeyEnv ?? "OPENAI_API_KEY", defaultKey: "EMPTY" });
      }
    } catch (err) {
      console.warn("[llm-resolver-vessel] VLLM_ENDPOINTS is not valid JSON — ignoring", err);
    }
  }

  const singleBase = cleanEnv(process.env.VLLM_BASE_URL);
  if (singleBase) {
    const models = splitModels(cleanEnv(process.env.VLLM_MODELS) ?? "");
    if (models.length === 0) {
      console.warn("[llm-resolver-vessel] VLLM_BASE_URL set but VLLM_MODELS empty — skipping single vLLM endpoint");
    } else {
            out.push({ id: cleanEnv(process.env.VLLM_ID) ?? "vllm", baseURL: singleBase, models, apiKeyEnv: "OPENAI_API_KEY", defaultKey: "EMPTY" });
    }
  }
  return out;
}

const SELF_HOSTED_VLLM_PROVIDERS = loadSelfHostedVllmProviders();
for (const p of SELF_HOSTED_VLLM_PROVIDERS) {
  OPENAI_WIRE_PROVIDERS.push(p);
  console.log(`[llm-resolver-vessel] self-hosted vLLM provider '${p.id}': ${p.baseURL} (${p.models.length} models)`);
}
const SELF_HOSTED_VLLM_MODELS = [...new Set(SELF_HOSTED_VLLM_PROVIDERS.flatMap((p) => p.models))];

const modelClientMap = new Map<string, OpenAI>();
let completionAdvertised: boolean | null = null;
const syncTurn = makeLatest();

async function syncCompletionAdvertisement(): Promise<void> {
  const shapes = ["llmModelPolicy", "llmModelPolicy_write", "llmQuotaState", "llmSpendSummary"];
  const ticket = syncTurn.begin();
  const gate = await readGateParams().catch(() => ({ creditFailures: 2, windowMs: 7_200_000 }));
  const ungated = (m: string): boolean => typeof providerStanding.gateFor !== "function" || providerStanding.gateFor(m, Date.now(), gate) === null;
  const drawable = LLM_PINNED_PROVIDER ? hasCompletionQuota()
    : await loadPolicy().then((p) => completionQuota(p.arms.map((a) => a.model), isModelWilling) && completionQuota(p.arms.filter((a) => ungated(a.model)).map((a) => a.model), isModelWilling)).catch(() => hasCompletionQuota());
  if (!syncTurn.isLatest(ticket)) return;
  const resyncIn = nextResyncInMs(drawable, Date.now(), timedExpiries([...exhaustedUntil, ...modelExhaustedUntil], heldUntilServed));
  const quota = advertiseQuota(drawable, resyncIn !== null, () => hasCompletionQuota());
  if (quota) shapes.unshift("llm_completion", "llmCompletion");
  if (resyncIn !== null) scheduleAdvertisementResume(resyncIn);
  const change = advertisementChange(completionAdvertised, quota, resyncIn);
  if (change !== null) console.warn(`[llm-resolver-vessel] ${change}`);
  completionAdvertised = quota;
  try {
    await daemon.setShapes(shapes);
  } catch (err) {
    console.warn("[llm-resolver-vessel] syncCompletionAdvertisement: setShapes failed (non-fatal)", err);
  }
}

async function llmQuotaStateHandler(_ctx: { body: unknown }): Promise<{ resolved: boolean; shape: string; body: unknown }> {
  const providers: Record<string, { present: boolean; cooldown_until_ms: number | null } & StandingEntry> = {};
  for (const p of OPENAI_WIRE_PROVIDERS) {
    const until = exhaustedUntil.get(p.baseURL) ?? null;
    providers[p.id] = {
      present: modelClientMap.has(p.models[0] ?? ""),
      cooldown_until_ms: until && until > Date.now() ? until : null,
      ...providerStanding.entry(p.id, EXHAUSTION_COOLDOWN_MS, p.models.filter(inModelCooldown)),
    };
  }
  const anthropicUntil = exhaustedUntil.get("anthropic") ?? null;
  providers["anthropic"] = {
    present: anthropic !== null,
    cooldown_until_ms: anthropicUntil && anthropicUntil > Date.now() ? anthropicUntil : null,
    ...providerStanding.entry("anthropic", EXHAUSTION_COOLDOWN_MS,
      [...modelExhaustedUntil.keys()].filter((m) => providerStanding.providerOf(m) === "anthropic" && inModelCooldown(m))),
  };
  return { resolved: true, shape: "llmQuotaState", body: { providers } };
}
let openrouterClient: OpenAI | null = null;
for (const p of OPENAI_WIRE_PROVIDERS) {
  const key = cleanEnv(process.env[p.apiKeyEnv]) ?? p.defaultKey ?? '';
  if (key === '' && !p.defaultKey) { // Skip only if no key and no defaultKey is provided
    console.warn(`[llm-resolver-vessel] Wired provider '${p.id}' SKIPPED at startup — ${p.apiKeyEnv} is empty, and no default key is configured; forfeiting ${p.models.length} model(s): ${p.models.join(', ')}`);
    continue; // Skip to next provider since empty apiKey would throw
    // and can be reported as dark via /health, but calls to it will fail fast. 
  }
  const client = new OpenAI({ apiKey: key, baseURL: p.baseURL });
  for (const m of p.models) modelClientMap.set(m, client);
  providerStanding.registerModels(p.id, p.models);
  if (p.id === "openrouter") openrouterClient = client;
  console.log(`[llm-resolver-vessel] OpenAI-wire provider '${p.id}': ${p.baseURL} (${p.models.length} models)`);
}
setProviderStanding(providerStanding);

const RETIRED_MODEL_ALIASES: Record<string, string> = {
  "claude-sonnet-4-20250514": "claude-sonnet-5",
};

function remapModel(model: string): string {
  return RETIRED_MODEL_ALIASES[model] ?? model;
}

function pickProvider(model: string, explicitProvider?: string): "anthropic" | "openai" | null {
  model = remapModel(model);
  if (explicitProvider === "anthropic") return anthropic ? "anthropic" : null;
  if (explicitProvider === "openai") return openaiClient ? "openai" : null;

  if (LLM_PROVIDER === "anthropic") return anthropic ? "anthropic" : null;
  if (LLM_PROVIDER === "openai") return openaiClient ? "openai" : null;

  const lower = model.toLowerCase();
  if (lower.startsWith("claude") || lower.startsWith("anthropic/claude")) {
    return anthropic ? "anthropic" : (openaiClient ? "openai" : null);
  }
  for (const prefix of OPENAI_MODEL_PREFIXES) {
    if (lower.startsWith(prefix)) {
      return openaiClient ? "openai" : null;
    }
  }
  if (anthropic) return "anthropic";
  if (openaiClient) return "openai";
  return null;
}

interface AnthropicToolDef {
  type?: string;
  name: string;
  description?: string;
  input_schema?: Record<string, unknown>;
  [k: string]: unknown;
}

interface LlmCompletionRequest {
  task_type?: string;
  type: "llm_completion";
  prompt: string;
  model?: string;
  provider?: "anthropic" | "openai" | "auto";
  max_tokens?: number;
  system?: string;
  images?: Array<{ media_type: string; data: string }>;
  tools?: AnthropicToolDef[];
  execution_id?: string;
  dispatch_id?: string;
  caller?: string;
}

async function anthropicCreditFallback(
  err: unknown, body: LlmCompletionRequest): Promise<Record<string, unknown> | null> {
  const message = err instanceof Error ? err.message : String(err);
  const status = (err as { status?: number } | null)?.status;
  const errType = (err as { error?: { type?: string; message?: string } } | null)?.error?.type;
  const errMsg = (err as { error?: { type?: string; message?: string } } | null)?.error?.message ?? "";
  const combined = `${message} ${errMsg}`.toLowerCase();
  const isCreditDead = combined.includes("credit balance is too low") ||
    (status === 400 && errType === "invalid_request_error" && (combined.includes("billing") || combined.includes("credit")));
  if (!isCreditDead) return null;
  const fallbackModel = (await selectArm("credit_dead_fallback", [...modelClientMap.keys()].filter(isModelWilling)))?.model;
  if (!fallbackModel) { markExhausted("anthropic", `credit balance too low, and no willing fallback: ${reasonText(reasonOf(err))}`, 30 * 60_000, true); return null; }
  const client = modelClientMap.get(fallbackModel);
  if (!client) return null;
  console.log(`[llm-resolver-vessel] anthropic credit-dead — falling back to ${fallbackModel}`);
  try {
    const maxTokens = body.max_tokens ?? DEFAULT_MAX_TOKENS;
    const messages: Array<{ role: "system" | "user"; content: string }> = [];
    if (body.system) messages.push({ role: "system", content: body.system });
    messages.push({ role: "user", content: body.prompt ?? "" });
    const budgeted = await budgetedProviderCall({
      ledger: dispatchLedger, id: dispatchKeyOf(body), estimate: estimateInputTokens(messages),
      call: () => client.chat.completions.create({
        model: fallbackModel,
        max_tokens: maxTokens,
        messages,
      }),
      inputTokensOf: (c) => c.usage?.prompt_tokens ?? 0,
    });
    const completion = budgeted.response;
    const content = completion.choices?.[0]?.message?.content ?? "";
    if (isBlankText(completion.choices?.[0]?.message?.content)) {
      return emptyCompletionRefusal({
        provider: "openai-wire", model: fallbackModel, served_model: fallbackModel, requested_model: body.model ?? DEFAULT_MODEL,
        stop_reason: completion.choices?.[0]?.finish_reason ?? null, completion_tokens: completion.usage?.completion_tokens ?? 0,
        iterations: 1, reasoning_present: reasoningPresent(completion.choices?.[0]?.message), resolver: VESSEL_ID,
        execution_id: body.execution_id, dispatch_id: body.dispatch_id,
      }, { empty_arms: [fallbackModel], usage: { input_tokens: completion.usage?.prompt_tokens ?? 0, output_tokens: completion.usage?.completion_tokens ?? 0 } });
    }
    return {
      resolved: true, shape: "llmCompletion", content,
      provider: "openai-wire", model: fallbackModel,
      fallback_from: "anthropic-credit", served_model: fallbackModel,
      usage: {
        input_tokens: completion.usage?.prompt_tokens ?? 0,
        output_tokens: completion.usage?.completion_tokens ?? 0,
        ...(typeof (completion.usage as { cost?: unknown } | undefined)?.cost === "number" ? { cost_usd: (completion.usage as unknown as { cost: number }).cost } : {}),
      },
      ...wireStopReason(completion.choices?.[0]?.finish_reason, completion.usage?.completion_tokens, maxTokens),
    };
  } catch (fallbackErr) {
    console.error("[llm-resolver-vessel] fallback error:", fallbackErr instanceof Error ? fallbackErr.message : String(fallbackErr));
    return null;
  }
}

const CACHE_EPHEMERAL = { type: "ephemeral" as const };

function cachedSystem(system: string | undefined): Record<string, unknown> {
  if (!system) return {};
  return { system: [{ type: "text", text: system, cache_control: CACHE_EPHEMERAL }] };
}

async function resolveWithAnthropicUnobserved(body: LlmCompletionRequest): Promise<Record<string, unknown>> {
  if (!anthropic) {
    return { resolved: false, shape: "llmCompletion", error: "ANTHROPIC_API_KEY not configured" };
  }
  const rawModel = body.model ?? DEFAULT_MODEL;
  const stripped = rawModel.startsWith("anthropic/") ? rawModel.slice("anthropic/".length) : rawModel;
  const model = RETIRED_ANTHROPIC_MODEL_IDS.has(stripped) ? DEFAULT_MODEL : stripped;
  const maxTokens = body.max_tokens ?? DEFAULT_MAX_TOKENS;
  const userContent: any = body.images && body.images.length > 0
    ? [
        ...body.images.map((img) => ({ type: "image", source: { type: "base64", media_type: img.media_type, data: img.data } })),
        { type: "text", text: body.prompt },
      ]
    : body.prompt;

    try {
      const budgeted = await budgetedProviderCall({
        ledger: dispatchLedger, id: dispatchKeyOf(body), estimate: estimateInputTokens(body.system, userContent),
        call: () => anthropic!.messages.create({
          model, max_tokens: maxTokens,
          ...cachedSystem(body.system),
          messages: [{ role: "user", content: userContent }],
        }),
        inputTokensOf: anthropicInputTokens,
      });
      const response = budgeted.response;
      const content = response.content
        .filter((b) => b.type === "text")
        .map((b) => (b as { type: "text"; text: string }).text)
        .join("");
      if (isBlankText(content)) {
        return emptyCompletionRefusal({
          provider: "anthropic", model, served_model: rawModel, requested_model: rawModel,
          stop_reason: response.stop_reason ?? null, completion_tokens: response.usage.output_tokens,
          iterations: 1, reasoning_present: reasoningPresent(response), resolver: VESSEL_ID,
          execution_id: body.execution_id, dispatch_id: body.dispatch_id,
        }, { usage: { input_tokens: response.usage.input_tokens, output_tokens: response.usage.output_tokens } });
      }
      return {
        resolved: true, shape: "llmCompletion", content,
        provider: "anthropic", model,
        usage: {
          input_tokens: response.usage.input_tokens,
          output_tokens: response.usage.output_tokens,
          cache_creation_input_tokens: (response.usage as { cache_creation_input_tokens?: number }).cache_creation_input_tokens ?? 0,
          cache_read_input_tokens: (response.usage as { cache_read_input_tokens?: number }).cache_read_input_tokens ?? 0,
        },
        stop_reason: response.stop_reason,
      };
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      const fallback = await anthropicCreditFallback(err, body);
      if (fallback) return fallback;
      const provider_reason = reasonOf(err);
      console.error(`[llm-resolver-vessel] anthropic error: ${reasonText(provider_reason)}`);
      return { resolved: false, shape: "llmCompletion", error: message, provider_reason };
    }
}

async function resolveWithOpenAIUnobserved(body: LlmCompletionRequest, client: OpenAI | null = openaiClient): Promise<Record<string, unknown>> {
  if (!client) {
    return { resolved: false, shape: "llmCompletion", error: "OPENAI_API_KEY not configured" };
  }

  const rawModel = body.model ?? DEFAULT_MODEL;
  const model = rawModel.startsWith("openai/") ? rawModel.slice("openai/".length) : rawModel;
  const maxTokens = body.max_tokens ?? DEFAULT_MAX_TOKENS;

  const systemMessages: OpenAI.Chat.ChatCompletionMessageParam[] = body.system
    ? [{ role: "system", content: body.system }]
    : [];

    try {
      const budgeted = await budgetedProviderCall({
        ledger: dispatchLedger, id: dispatchKeyOf(body), estimate: estimateInputTokens(systemMessages, body.prompt),
        call: () => client.chat.completions.create({
          model,
          max_tokens: maxTokens,
          messages: [...systemMessages, { role: "user", content: body.prompt }],
        }),
        inputTokensOf: (c) => c.usage?.prompt_tokens ?? 0,
      });
      const response = budgeted.response;
      const content = response.choices[0]?.message?.content ?? "";
      const finishReason = response.choices[0]?.finish_reason as string | null | undefined;
      if (isBlankText(response.choices[0]?.message?.content) || finishReason === "error") {
        return emptyCompletionRefusal({
          provider: "openai", model, served_model: rawModel, requested_model: rawModel,
          stop_reason: finishReason ?? null, completion_tokens: response.usage?.completion_tokens ?? 0,
          iterations: 1, reasoning_present: reasoningPresent(response.choices[0]?.message), resolver: VESSEL_ID,
          execution_id: body.execution_id, dispatch_id: body.dispatch_id,
        }, { usage: { input_tokens: response.usage?.prompt_tokens ?? 0, output_tokens: response.usage?.completion_tokens ?? 0 } });
      }
      return {
        resolved: true, shape: "llmCompletion", content,
        provider: "openai", model,
        usage: {
          input_tokens: response.usage?.prompt_tokens ?? 0,
          output_tokens: response.usage?.completion_tokens ?? 0,
          ...(typeof (response.usage as { cost?: unknown } | undefined)?.cost === "number" ? { cost_usd: (response.usage as unknown as { cost: number }).cost } : {}),
        },
        ...wireStopReason(response.choices[0]?.finish_reason, response.usage?.completion_tokens, maxTokens),
      };
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      const provider_reason = reasonOf(err);
      console.error(`[llm-resolver-vessel] openai error: ${reasonText(provider_reason)}`);
      return { resolved: false, shape: "llmCompletion", error: message, provider_reason };
    }
}

function wireProviderIdOf(client: OpenAI | null): string {
  if (client === null || client === openaiClient) return "openai";
  const key = providerKeyOf(client);
  return OPENAI_WIRE_PROVIDERS.find((p) => p.baseURL === key)?.id ?? key;
}

async function resolveWithOpenAI(body: LlmCompletionRequest, client: OpenAI | null = openaiClient): Promise<Record<string, unknown>> {
  const r = await resolveWithOpenAIUnobserved(body, client);
  const model = body.model ?? DEFAULT_MODEL;
  if (r.resolved === true) {
    providerStanding.recordServed(wireProviderIdOf(client), model);
    clearModelEscalation(model);
  } else providerStanding.recordFailure(wireProviderIdOf(client), model, r.error, Date.now());
  return r;
}

async function resolveWithAnthropic(body: LlmCompletionRequest): Promise<Record<string, unknown>> {
  const r = await resolveWithAnthropicUnobserved(body);
  const model = body.model ?? DEFAULT_MODEL;
  if (r.fallback_from === "anthropic-credit" && typeof r.model === "string") {
    providerStanding.recordKind("anthropic", "credit", Date.now());
    const servedBy = providerStanding.providerOf(r.model);
    if (servedBy) providerStanding.recordServed(servedBy, r.model);
    providerStanding.recordFallback(model, r.model);
  } else if (r.resolved === true) {
    providerStanding.recordServed("anthropic", model);
  } else {
    providerStanding.recordFailure("anthropic", model, r.error, Date.now());
  }
  return r;
}

const EXHAUSTION_COOLDOWN_MS =
  Number.parseInt(process.env.LLM_EXHAUSTION_COOLDOWN_MS ?? "", 10) > 0
    ? Number.parseInt(process.env.LLM_EXHAUSTION_COOLDOWN_MS ?? "", 10)
    : 10 * 60 * 1000;
const UNREACHABLE_COOLDOWN_MS =
  Number.parseInt(process.env.LLM_UNREACHABLE_COOLDOWN_MS ?? "", 10) > 0
    ? Number.parseInt(process.env.LLM_UNREACHABLE_COOLDOWN_MS ?? "", 10)
    : 30 * 1000;
const RATE_LIMIT_COOLDOWN_MS =
  Number.parseInt(process.env.LLM_RATE_LIMIT_COOLDOWN_MS ?? "", 10) > 0
    ? Number.parseInt(process.env.LLM_RATE_LIMIT_COOLDOWN_MS ?? "", 10)
    : 45 * 1000;
const PERMANENT_COOLDOWN_DOUBLING = 2;
const PERMANENT_COOLDOWN_CAP_MS = 24 * 60 * 60 * 1000;
const exhaustedUntil = new Map<string, number>();
const heldUntilServed = new Set<string>();
const holdsUntilServed = (e: unknown): boolean => !isRateLimitError(e);
const providerKeyOf = (client: OpenAI): string => String((client as { baseURL?: unknown }).baseURL ?? "openai-wire");
const inCooldown = (key: string): boolean => heldUntilServed.has(key) || (exhaustedUntil.get(key) ?? 0) > Date.now();
const markExhausted = (key: string, why: string, ms: number = EXHAUSTION_COOLDOWN_MS, held = false): void => {
  const until = Date.now() + ms;
  if (held) { heldUntilServed.add(key); scheduleProbe(key, ms); }
  if ((exhaustedUntil.get(key) ?? 0) >= until) return;
  exhaustedUntil.set(key, until);
  console.warn(`[llm-resolver-vessel] provider '${key}' marked exhausted — cooling down ${Math.round(ms / 1000)}s before retry${held ? ", then held until a probe is served" : ""} — ${why}`);
  void syncCompletionAdvertisement();
  if (!held) scheduleAdvertisementResume(ms);
};
const clearExhausted = (key: string): void => {
  const wasHeld = heldUntilServed.delete(key);
  if (exhaustedUntil.delete(key) || wasHeld) {
    console.warn(`[llm-resolver-vessel] provider '${key}' recovered — resuming preferred routing`);
    void syncCompletionAdvertisement();
  }
};
const isHardExhaustedError = (e: unknown): boolean => {
  const m = String(e ?? "").toLowerCase();
  return (
    m.includes("credit balance") ||
    m.includes("insufficient_quota") ||
    m.includes("exceeded your current quota") ||
    m.includes("usage cap") ||
    /(?:^|[^0-9])402(?:[^0-9]|$)/.test(m) ||
    m.includes("billing") ||
    m.includes("limit_rpd") ||
    m.includes("daily limit reached") ||
    m.includes("free-models-per-day")
  );
};
const isRateLimitError = (e: unknown): boolean => {
  if (isHardExhaustedError(e)) return false;
  const m = String(e ?? "").toLowerCase();
  return (
    m.includes("limit_rpm") ||
    m.includes("rate limit") ||
    m.includes("rate_limit") ||
    m.includes("too many requests") ||
    m.includes("overloaded") ||
    /(?:^|[^0-9])429(?:[^0-9]|$)/.test(m) ||
    /(?:^|[^0-9])529(?:[^0-9]|$)/.test(m)
  );
};
const UNAUTHENTICATED_COOLDOWN_MS =
  parseInt(process.env.LLM_UNAUTHENTICATED_COOLDOWN_MS ?? "900000", 10);

const cooldownMsFor = (e: unknown): number => {
  if (isHardExhaustedError(e)) return EXHAUSTION_COOLDOWN_MS;
  if (isRateLimitError(e)) return RATE_LIMIT_COOLDOWN_MS;
  if (isUnreachableProviderError(e)) return UNREACHABLE_COOLDOWN_MS;
  if (isUnauthenticatedProviderError(e)) return UNAUTHENTICATED_COOLDOWN_MS;
  return EXHAUSTION_COOLDOWN_MS;
};

const modelExhaustedUntil = new Map<string, number>();
const inModelCooldown = (m: string): boolean => heldUntilServed.has(m) || (modelExhaustedUntil.get(m) ?? 0) > Date.now();
const modelPermanentStreak = new Map<string, number>();
const modelCooldownMsFor = (model: string, e: unknown): number => {
  if (isHardExhaustedError(e) || isRateLimitError(e) || !isPermanentModelError(e)) return cooldownMsFor(e);
  const streak = (modelPermanentStreak.get(model) ?? 0) + 1;
  modelPermanentStreak.set(model, streak);
  return escalatedCooldownMs(EXHAUSTION_COOLDOWN_MS, streak, {
    doubling: PERMANENT_COOLDOWN_DOUBLING,
    capMs: PERMANENT_COOLDOWN_CAP_MS,
  });
};
const clearModelEscalation = (model: string): void => {
  modelPermanentStreak.delete(model);
};

const RUNPOD_MODEL_SET: ReadonlySet<string> = new Set(RUNPOD_MODELS);
const RUNPOD_HEALTH_URL = RUNPOD_ENDPOINT_ID ? `https://api.runpod.ai/v2/${RUNPOD_ENDPOINT_ID}/health` : null;
const RUNPOD_POLL_MS = 30_000;
let runpodWarm = false;

async function refreshRunpodWarm(): Promise<void> {
  if (!RUNPOD_HEALTH_URL) return;
  const was = runpodWarm;
  try {
    const key = cleanEnv(process.env.RUNPOD_API_KEY);
    const res = await fetch(RUNPOD_HEALTH_URL, {
      headers: key ? { Authorization: `Bearer ${key}` } : {},
      signal: AbortSignal.timeout(5_000),
    });
    if (!res.ok) throw new Error(`health ${res.status}`);
    runpodWarm = isWarmFromHealth(await res.json());
  } catch {
    runpodWarm = false;  // fail closed — see scale-to-zero.ts
  }
  if (was !== runpodWarm) {
    console.log(`[llm-resolver-vessel] runpod-serverless is now ${runpodWarm ? "WARM — arm eligible" : "COLD — arm gated"}`);
    void syncCompletionAdvertisement();
  }
}

function isRunpodCold(model: string): boolean {
  return isScaleToZeroCold(model, RUNPOD_MODEL_SET, runpodWarm);
}

if (RUNPOD_HEALTH_URL) {
  void refreshRunpodWarm();
  const t = setInterval(() => { void refreshRunpodWarm(); }, RUNPOD_POLL_MS);
  (t as unknown as { unref?: () => void }).unref?.();
}

const OPENROUTER_MODEL_SET: ReadonlySet<string> = new Set(
  OPENAI_WIRE_PROVIDERS.find((p) => p.id === "openrouter")?.models ?? [],
);

const isDenied = (model: string): boolean => deniedBy(lastPolicy(), model);

function isModelWilling(model: string): boolean {
  if (isDenied(model)) return false;
  if (isRunpodCold(model)) return false;
  const client = modelClientMap.get(model);
  if (client) return !inModelCooldown(model) && !inCooldown(providerKeyOf(client));
  if (model.startsWith("claude") || model.startsWith("anthropic/")) {
    return anthropic !== null && !inCooldown("anthropic") && !inModelCooldown(model);
  }
  if (openrouterClient && OPENROUTER_MODEL_SET.has(model)) {
    return !inCooldown(providerKeyOf(openrouterClient)) && !inModelCooldown(model);
  }
  return false;
}

const hasCompletionQuota = (): boolean => {
  const p = typeof lastPolicy === "function" ? lastPolicy() : null;
  const cf = p?.provider_gate_credit_402s, wm = p?.provider_gate_window_ms;
  const gate = {
    creditFailures: typeof cf === "number" && Number.isInteger(cf) && cf >= 1 ? cf : 2,
    windowMs: typeof wm === "number" && Number.isFinite(wm) && wm >= 1000 ? wm : 7_200_000,
  };
  const ungated = (m: string): boolean => typeof providerStanding.gateFor !== "function" || providerStanding.gateFor(m, Date.now(), gate) === null;
  if (LLM_PINNED_PROVIDER) {
    if (LLM_PINNED_PROVIDER === "anthropic") return anthropic !== null && !inCooldown("anthropic");
    if (LLM_PINNED_PROVIDER === "openai") return openaiClient !== null && !inCooldown("openai");
    const pinned = OPENAI_WIRE_PROVIDERS.find((pr) => pr.id === LLM_PINNED_PROVIDER);
    return pinned ? pinned.models.some((m) => modelClientMap.has(m) && !inModelCooldown(m) && ungated(m)) : false;
  }
  return (
    [...modelClientMap.keys()].some((m) => !inModelCooldown(m) && ungated(m)) ||
    (anthropic !== null && !inCooldown("anthropic")) ||
    (openaiClient !== null && !inCooldown("openai"))
  );
};

const scheduleAdvertisementResume = makeResumeScheduler({
  now: () => Date.now(),
  setTimer: (fn, ms) => {
    const t = setTimeout(fn, ms);
    (t as { unref?: () => void }).unref?.();
    return t;
  },
  clearTimer: (t) => clearTimeout(t as ReturnType<typeof setTimeout>),
  sync: () => void syncCompletionAdvertisement(),
});
const markModelExhausted = (m: string, why: string, ms: number = EXHAUSTION_COOLDOWN_MS, held = false): void => {
  const effectiveHeld = held && !/timed out|timeouterror|empty\/error/i.test(why);
  const { until, changed } = markedUntil(modelExhaustedUntil.get(m), Date.now(), ms);
  if (!changed) return;
  modelExhaustedUntil.set(m, until);
  console.warn(`[llm-resolver-vessel] model '${m}' marked exhausted — cooling down ${Math.round(ms / 1000)}s${effectiveHeld ? ", then held until a probe is served" : ""} — ${why}`);
  if (effectiveHeld) heldUntilServed.add(m);
  void syncCompletionAdvertisement();
  if (effectiveHeld) scheduleProbe(m, ms);
  else scheduleAdvertisementResume(ms);
};

const emptyStreakByModel = new Map<string, number>();
const noteEmptyOrError = (m: string, why: string): void => {
  const n = (emptyStreakByModel.get(m) ?? 0) + 1;
  emptyStreakByModel.set(m, n);
  if (n >= 2) {
    emptyStreakByModel.delete(m);
    const err = `consecutive ${n}x ${why}`;
    markModelExhausted(m, reasonText(err), modelCooldownMsFor(m, err), false);
  }
};
const clearEmptyStreak = (m: string): void => { emptyStreakByModel.delete(m); };
const recordPinnedOutcome = (res: Record<string, unknown>, taskType: string | undefined): void => {
  const emptyArms = Array.isArray(res._empty_arms) ? (res._empty_arms as string[]) : [];
  for (const ea of emptyArms) void chargeEmptyCompletion(ea, taskType);
};

const PROBE_BODY = { type: "llm_completion", prompt: "Reply with OK.", max_tokens: 256 } as const;
const probeTimers = new Map<string, unknown>();
const scheduleProbe = (key: string, ms: number): void => {
  if (probeTimers.has(key)) return;
  const t = setTimeout(() => { probeTimers.delete(key); void probeHeldLane(key); }, ms);
  (t as { unref?: () => void }).unref?.();
  probeTimers.set(key, t);
};
async function probeHeldLane(key: string): Promise<void> {
  if (!heldUntilServed.has(key)) return;
  const isProvider = key === "anthropic" || key === "openai";
  const until = (isProvider ? exhaustedUntil : modelExhaustedUntil).get(key) ?? 0;
  if (until > Date.now()) { scheduleProbe(key, until - Date.now()); return; }
  const client = isProvider ? null : modelClientMap.get(key) ?? openrouterClient;
  if (!isProvider && client === null) return;
  const r = key === "anthropic" ? await resolveWithAnthropic({ ...PROBE_BODY })
    : key === "openai" ? await resolveWithOpenAI({ ...PROBE_BODY })
    : await resolveWithOpenAI({ ...PROBE_BODY, model: key }, client);
  if (r.resolved === true && r.fallback_from === undefined) {
    console.warn(`[llm-resolver-vessel] probe of held lane '${key}' served — releasing it`);
    heldUntilServed.delete(key);
    if (isProvider) clearExhausted(key);
    else { modelExhaustedUntil.delete(key); void syncCompletionAdvertisement(); }
    return;
  }
  console.warn(`[llm-resolver-vessel] probe of held lane '${key}' ${r.resolved === true ? "answered only by a fallback" : "refused"}`);
  const held = holdsUntilServed(r.error);
  if (!held) heldUntilServed.delete(key);
  if (isProvider) markExhausted(key, reasonText(r.provider_reason), cooldownMsFor(r.error), held);
  else markModelExhausted(key, reasonText(r.provider_reason), modelCooldownMsFor(key, r.error), held);
}

const walkFallbackModels = async (
  body: LlmCompletionRequest,
  fromModel: string,
  empties: string[] = [],
  reason = "provider exhausted",
): Promise<Record<string, unknown> | null> => {
  const DEFAULT_FALLBACK_PREFERENCE = [
    "google/gemini-3.8-flash",
    "deepseek/deepseek-v4-pro-0813",
    "z-ai/glm-5.3",
    "qwen/qwen3.8-flash",
    "anthropic/claude-haiku-5.5",
    "openai/gpt-6-luna",
    "zai-org/GLM-5.3",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "moonshotai/Kimi-K2.6-TEE",
    "zai-org/GLM-5.2-TEE",
  ];
  const tried = new Set<string>([fromModel, ...empties]);
  const gate = await readGateParams();
  const configuredOrder = await readFallbackOrder();
  const order = fallbackWalkOrder(
    [...modelClientMap.keys()],
    configuredOrder && configuredOrder.length > 0 ? configuredOrder : DEFAULT_FALLBACK_PREFERENCE,
  );
  let currentReason = reason;
  for (const fbModel of order) {
    const client = modelClientMap.get(fbModel);
    if (!client || tried.has(fbModel) || inModelCooldown(fbModel) || isDenied(fbModel)) continue;
    const activePolicy = typeof lastPolicy === "function" ? lastPolicy() : null;
    if (typeof withinCostBand === "function" && !withinCostBand(body.model ?? fromModel, fbModel, activePolicy)) continue;
    if (!providerStanding.admit(fbModel, Date.now(), gate)) continue;
    tried.add(fbModel);
    console.warn(`[llm-resolver-vessel] ${currentReason} for '${fromModel}' — falling back to '${fbModel}'`);
    const fb = await resolveWithOpenAI({ ...body, model: fbModel }, client);
    if (fb.resolved === true) {
      clearExhausted(providerKeyOf(client));
      providerStanding.recordFallback(fromModel, fbModel);
      return withEmptyArms({ ...fb, model: fbModel, fallback_from: fromModel, served_model: fbModel }, empties);
    }
    if (isEmptyCompletion(fb)) {
      empties.push(...emptyArmsOf(fb));
      currentReason = `empty/error completion (stop_reason=${String(fb.stop_reason ?? "null")}, tokens=${String(fb.completion_tokens ?? 0)}, reasoning=${Boolean(fb.reasoning_present)})`;
      continue;
    }
    if (fb.prompt_ceiling === true) return fb; // a too-large prompt is too large for every model: stop walking
    if (fb.dispatch_budget_exhausted === true) return fb; // the dispatch's allowance is spent for every model too
    if (isFailoverError(fb.error)) markModelExhausted(fbModel, reasonText(fb.provider_reason), modelCooldownMsFor(fbModel, fb.error), holdsUntilServed(fb.error));
  }
  return null;
};

const llmCompletionHandler: ResolverHandler = async (ctx) => {
  const body = ctx.body as LlmCompletionRequest;

  const invalid = validateCompletionRequest(body);
  if (invalid) return invalid;

  const model = body.model ?? DEFAULT_MODEL;
  const empties: string[] = [];
  if (isDenied(model)) {
    const walked = await walkFallbackModels(body, model, empties);
    return walked ?? { resolved: false, shape: "llmCompletion", unserved: "llm_completion", requested_model: model,
      error: `model '${model}' is denied by the policy (denied_models) and no permitted model could serve` };
  }
  const wireClient = modelClientMap.get(model);
  if (wireClient) {
    if (inModelCooldown(model)) {
      const walked = await walkFallbackModels(body, model, empties);
      return walked ?? coolingRefusal(model, modelExhaustedUntil.get(model) ?? Date.now());
    }
    const r = await resolveWithOpenAI(body, wireClient);
    if (isEmptyCompletion(r)) {
      empties.push(...emptyArmsOf(r));
      const emptyReason = `empty/error completion (stop_reason=${String(r.stop_reason ?? "null")}, tokens=${String(r.completion_tokens ?? 0)}, reasoning=${Boolean(r.reasoning_present)})`;
      noteEmptyOrError(model, emptyReason);
      return (await walkFallbackModels(body, model, empties, emptyReason)) ?? withEmptyArms(r, empties);
    }
    if (r.resolved === true) clearEmptyStreak(model);
    if (r.resolved === true || !isFailoverError(r.error)) return withEmptyArms(r, empties);
    markModelExhausted(model, reasonText(r.provider_reason), modelCooldownMsFor(model, r.error), holdsUntilServed(r.error));
    const walked = await walkFallbackModels(body, model, empties);
    return walked ?? withEmptyArms(r, empties);
  }
  if (openrouterClient && model.includes("/") && !model.toLowerCase().startsWith("anthropic/")) {
    if (inModelCooldown(model)) {
      const walked = await walkFallbackModels(body, model, empties);
      return walked ?? coolingRefusal(model, modelExhaustedUntil.get(model) ?? Date.now());
    }
    const r = await resolveWithOpenAI(body, openrouterClient);
    if (isEmptyCompletion(r)) {
      empties.push(...emptyArmsOf(r));
      const emptyReason = `empty/error completion (stop_reason=${String(r.stop_reason ?? "null")}, tokens=${String(r.completion_tokens ?? 0)}, reasoning=${Boolean(r.reasoning_present)})`;
      noteEmptyOrError(model, emptyReason);
      return (await walkFallbackModels(body, model, empties, emptyReason)) ?? withEmptyArms(r, empties);
    }
    if (r.resolved === true) clearEmptyStreak(model);
    if (r.resolved === true || !isFailoverError(r.error)) return r;
    markModelExhausted(model, reasonText(r.provider_reason), modelCooldownMsFor(model, r.error), holdsUntilServed(r.error));
    const walked = await walkFallbackModels(body, model, empties);
    return walked ?? withEmptyArms(r, empties);
  }
  const provider = pickProvider(model, body.provider);

  if (!provider) {
    const configured: string[] = [];
    if (anthropic) configured.push("anthropic (ANTHROPIC_API_KEY)");
    if (openaiClient) configured.push("openai (OPENAI_API_KEY)");
    return {
      resolved: false, shape: "llmCompletion",
      error: configured.length === 0
        ? "No LLM provider configured. Set ANTHROPIC_API_KEY and/or OPENAI_API_KEY."
        : `No suitable provider for model '${model}'. Configured: ${configured.join(", ")}`,
    };
  }

  const primaryKey = provider;
  const primaryCoolingDown = inCooldown(primaryKey);
  let result: Record<string, unknown>;
  if (primaryCoolingDown) {
    result = { resolved: false, shape: "llmCompletion", error: `${primaryKey} cooling down after credit/quota exhaustion (auto-retries after cooldown)` };
  } else {
    result = provider === "anthropic" ? await resolveWithAnthropic(body) : await resolveWithOpenAI(body);
    if (result.resolved === true) {
      clearExhausted(primaryKey);
    } else if (isFailoverError(result.error)) {
      markExhausted(primaryKey, reasonText(result.provider_reason), cooldownMsFor(result.error), holdsUntilServed(result.error));
    }
  }
  if (isEmptyCompletion(result)) empties.push(...emptyArmsOf(result));
  if (result.resolved !== true && (primaryCoolingDown || isFailoverError(result.error) || isEmptyCompletion(result))) {
    const primaryReason = isEmptyCompletion(result)
      ? `empty/error completion (stop_reason=${String(result.stop_reason ?? "null")}, tokens=${String(result.completion_tokens ?? 0)}, reasoning=${Boolean(result.reasoning_present)})`
      : undefined;
    const walked = await walkFallbackModels(body, model, empties, primaryReason);
    if (walked) return walked;
    if (primaryCoolingDown) {
      const retry = provider === "anthropic" ? await resolveWithAnthropic(body) : await resolveWithOpenAI(body);
      if (retry.resolved === true) {
        clearExhausted(primaryKey);
        return retry;
      }
      if (isFailoverError(retry.error)) markExhausted(primaryKey, reasonText(retry.provider_reason), cooldownMsFor(retry.error), holdsUntilServed(retry.error));
      return withEmptyArms(retry, empties);
    }
  }
  return withEmptyArms(result, empties);
};

const chargeEmptyCompletion = (model: string, taskType: string | undefined): Promise<void> =>
  recordArmOutcome(model, false, taskType);

const llmCompletionWithPolicyHandler: ResolverHandler = async (ctx) => {
  const body = ctx.body as LlmCompletionRequest;
  const malformed = validateCompletionRequest(body);
  if (malformed) {
    recordMalformedRequest(body);
    return malformed;
  }

  const pinned = typeof body.model === "string" && body.model.length > 0 && body.model !== "auto";
  if (pinned) {
    const pm = body.model as string;
    const wireClient = modelClientMap.get(pm);
    const wireLive = wireClient !== undefined && !inModelCooldown(pm) && !inCooldown(providerKeyOf(wireClient)) && !isDenied(pm) && !isRunpodCold(pm);
    const prov = wireClient || (pm.includes("/") && !pm.toLowerCase().startsWith("anthropic/")) ? null : pickProvider(pm, body.provider);
    const provLive = prov !== null && !inCooldown(prov) && !inModelCooldown(pm) && !isDenied(pm);
    if (wireLive || provLive) {
      const res = await llmCompletionHandler(ctx) as Record<string, unknown>;
      recordPinnedOutcome(res, body.task_type);
      return res;
    }
    // pinned arm is dry → drop the pin and select a live arm by policy below.
  }
  const policyForWilling = await loadPolicy();
  const pinnedModel = pinned ? (body.model as string) : undefined;
  const availableModels = policyForWilling.arms
    .map((a) => a.model)
    .filter((m) => isModelWilling(m) && (pinnedModel === undefined || withinCostBand(pinnedModel, m, policyForWilling)));
  const sel = await selectArm(body.task_type, availableModels);
  if (!sel) {
    if (pinnedModel !== undefined && costPerMtok(pinnedModel, policyForWilling) <= ECONOMY_BAND_MAX) {
      return llmCompletionHandler(ctx);
    }
    const choice = decideLastResort({
      pinnedModel: typeof body.model === "string" ? body.model : undefined,
      defaultModel: DEFAULT_MODEL,
      armsChecked: availableModels.length,
      isWilling: isModelWilling,
      routableModels: [...modelClientMap.keys()],
    });
    if ("refuse" in choice) {
      console.warn(`[llm-resolver-vessel] ${choice.refuse}`);
      markExhausted("anthropic", `refused by the dispatch's choice: ${choice.refuse}`);
      markExhausted("openai", `refused by the dispatch's choice: ${choice.refuse}`);
      return { resolved: false, shape: "llmCompletion", error: choice.refuse };
    }
    const lr = await llmCompletionHandler({ ...ctx, body: { ...body, model: choice.dial } } as never);
    const lrObj = lr as Record<string, unknown>;
    if (pinnedModel !== undefined && choice.dial !== pinnedModel && lrObj?.resolved === true && lrObj.fallback_from === undefined) {
      lrObj.fallback_from = pinnedModel;
      lrObj.served_model = choice.dial;
      lrObj.model = choice.dial;
    }
    return lr;
  }
  const result = await llmCompletionHandler({ ...ctx, body: { ...body, model: sel.model } } as never);
  try {
    const resObj = result as Record<string, unknown>;
    if (pinnedModel !== undefined && sel.model !== pinnedModel && resObj.resolved === true && resObj.fallback_from === undefined) {
      resObj.fallback_from = pinnedModel;
      resObj.served_model = sel.model;
      resObj.model = sel.model;
    }
    resObj.model_selection = sel.meta;
    const gateLine = gateLogLine(providerStanding.providerOf(sel.model), sel.model, sel.meta, result as Record<string, unknown>);
    if (gateLine) console.log(gateLine);
    const DRAFTING_TASK_TYPES = new Set(["feature_compose", "patch_with_tools"]);
    const armFailed = (result as { resolved?: boolean }).resolved !== true;
    const providerLevelFailure = armFailed && isFailoverError((result as { error?: unknown }).error);
    const budgetRefusal = (result as { dispatch_budget_exhausted?: unknown }).dispatch_budget_exhausted === true;
    const servedModel = servedArmOf(sel.model, result as Record<string, unknown>);
    const answered = completionAnswered(result as Record<string, unknown>);
    let gradedModel: string | null = null;
    if (!DRAFTING_TASK_TYPES.has(body.task_type ?? "") && !providerLevelFailure && !budgetRefusal && servedModel !== null) {
      gradedModel = servedModel;
      if (servedModel === sel.model) {
        await recordArmOutcome(sel.model, answered, body.task_type);
      } else {
        await recordArmOutcome(servedModel, answered, body.task_type);
      }
    } else if (providerLevelFailure) {
      console.log(
        `[llm-resolver-vessel] NOT grading ${sel.model} — provider-level failure (billing/unreachable), not a quality outcome`,
      );
    } else if (servedModel === null) {
      console.log(`[llm-resolver-vessel] NOT grading ${sel.model} — a fallback served it and did not name the model`);
    }
    if (!DRAFTING_TASK_TYPES.has(body.task_type ?? "")) {
      for (const m of emptyArmsToCharge(result as Record<string, unknown>, gradedModel)) await chargeEmptyCompletion(m, body.task_type);
    }
  } catch (err) {
    console.warn("[llm-resolver-vessel] policy outcome record failed (non-fatal):", err);
  }
  return result;
};

const runtime = new ExecutionRuntime({
  attachedVessels: [
    { id: VESSEL_ID, kind: "custom" as never, resolverIds: ["llm_completion"] },
  ],
});

const executor = new ActivityExecutor(runtime);

const SPEND_WINDOW_MS = 3600_000;
interface SpendTotals { calls: number; input_tokens: number; output_tokens: number; cost_usd: number }
interface SpendKeyTotals extends SpendTotals { model: string; provider: string; task_type: string; caller: string }
interface SpendWindow extends SpendTotals { window_start: string; by_key: Record<string, SpendKeyTotals>; outcomes?: Record<string, number> }
const newSpendWindow = (atMs: number): SpendWindow => ({ window_start: new Date(atMs).toISOString(), calls: 0, input_tokens: 0, output_tokens: 0, cost_usd: 0, by_key: {} });
let spendWindowStartMs = Date.now();
let spendCurrent = newSpendWindow(spendWindowStartMs);
let spendPrevious: SpendWindow | null = null;
const spendSinceStart = newSpendWindow(spendWindowStartMs);

function rollSpendWindow(nowMs: number): void {
  if (nowMs - spendWindowStartMs < SPEND_WINDOW_MS) return;
  const w = spendCurrent;
  console.log(`[llm-spend] window ${w.window_start} calls=${w.calls} tokens_in=${w.input_tokens} tokens_out=${w.output_tokens} cost_usd=${w.cost_usd.toFixed(6)}`);
  console.log(`[llm-outcomes] window ${w.window_start} ${Object.entries(w.outcomes ?? {}).map(([k, n]) => `${k}=${n}`).join(" ") || "none"}`);
  spendPrevious = w;
  spendWindowStartMs = nowMs - ((nowMs - spendWindowStartMs) % SPEND_WINDOW_MS);
  spendCurrent = newSpendWindow(spendWindowStartMs);
}

function addSpend(w: SpendWindow, k: { model: string; provider: string; task_type: string; caller: string }, inTok: number, outTok: number, cost: number): void {
  const id = [k.model, k.provider, k.task_type, k.caller].join("|");
  const e = w.by_key[id] ?? (w.by_key[id] = { ...k, calls: 0, input_tokens: 0, output_tokens: 0, cost_usd: 0 });
  for (const t of [w, e] as SpendTotals[]) {
    t.calls += 1; t.input_tokens += inTok; t.output_tokens += outTok; t.cost_usd += cost;
  }
}

const DEFAULT_MAX_INPUT_TOKENS = 200_000;

const dispatchLedger = new DispatchLedger();

function anthropicInputTokens(r: { usage: unknown }): number {
  const u = (r.usage ?? {}) as { input_tokens?: number; cache_creation_input_tokens?: number; cache_read_input_tokens?: number };
  return (u.input_tokens ?? 0) + (u.cache_creation_input_tokens ?? 0) + (u.cache_read_input_tokens ?? 0);
}

async function readMaxInputTokens(): Promise<number> {
  const policy = (await loadPolicy()) as Awaited<ReturnType<typeof loadPolicy>> & { max_input_tokens?: unknown };
  const v = policy.max_input_tokens;
  return typeof v === "number" && Number.isFinite(v) && v >= 1000 ? v : DEFAULT_MAX_INPUT_TOKENS;
}

function estimateInputTokens(...parts: unknown[]): number {
  let chars = 0;
  for (const p of parts) {
    if (p === undefined || p === null) continue;
    chars += typeof p === "string" ? p.length : (JSON.stringify(p, (_k: string, v: unknown) =>
      v !== null && typeof v === "object" && (v as { type?: unknown }).type === "base64" ? null : v) ?? "").length;
  }
  return Math.ceil(chars / 4);
}

function promptCeilingRefusal(body: LlmCompletionRequest, model: string, estimate: number, ceiling: number, turn?: number): Record<string, unknown> {
  const turnTag = turn === undefined ? "" : ` turn=${turn}`;
  console.warn(`[llm-resolver-vessel] prompt ceiling refused: model=${model} est_input_tokens=${estimate} ceiling=${ceiling} caller=${body.caller ?? "unknown"} task_type=${body.task_type ?? "unknown"} execution_id=${body.execution_id ?? "none"}${turnTag}`);
  const where = turn === undefined ? "" : ` at tool-loop turn ${turn}`;
  return {
    resolved: false, shape: "llmCompletion", prompt_ceiling: true,
    error: `prompt too large${where}: ~${estimate} estimated input tokens exceeds the ${ceiling}-token ceiling (llmModelPolicy.max_input_tokens); refused before the provider call, no fallback`,
  };
}

const llmCompletionMeteredHandler: ResolverHandler = async (ctx) => {
  const ceilingBody = (ctx.body ?? {}) as LlmCompletionRequest;
  const entryCeiling = await readMaxInputTokens();
  const entryEstimate = estimateInputTokens(ceilingBody.prompt, ceilingBody.system, ceilingBody.tools);
  if (entryEstimate > entryCeiling) {
    const entryModel = typeof ceilingBody.model === "string" && ceilingBody.model.length > 0 ? ceilingBody.model : "auto";
    return promptCeilingRefusal(ceilingBody, entryModel, entryEstimate, entryCeiling);
  }
  const entryKey = dispatchKeyOf(ceilingBody);
  if (entryKey === null) {
    dispatchLedger.noteMissingId(typeof ceilingBody.caller === "string" ? ceilingBody.caller : "unknown");
  }
  const result = await llmCompletionWithPolicyHandler(ctx);
  rollSpendWindow(Date.now());
  for (const w of [spendCurrent, spendSinceStart]) countOutcome(w.outcomes ??= {}, result, (ctx.body as LlmCompletionRequest | undefined)?.model);
  try {
    const r = result as Record<string, unknown>;
    if (r.resolved === true || isEmptyCompletion(r)) {
      const usage = (r.usage && typeof r.usage === "object"
        ? r.usage
        : (r.usage = {})) as { input_tokens?: number; output_tokens?: number; cost_usd?: number };
      const body = ctx.body as LlmCompletionRequest;
      const model = typeof r.served_model === "string" && r.served_model.length > 0
        ? r.served_model
        : (typeof r.model === "string" && r.model.length > 0 ? r.model : String(body.model ?? DEFAULT_MODEL));
      if (r.resolved === true) r.served_model = model;
      const rawIn = Number(usage.input_tokens ?? 0);
      const inTok = Number.isFinite(rawIn) && rawIn > 0 ? rawIn : estimateInputTokens(body.prompt, body.system, body.tools);
      const rawOut = Number(usage.output_tokens ?? 0);
      const outTok = Number.isFinite(rawOut) && rawOut >= 0 ? rawOut : 0;
      usage.input_tokens = inTok;
      usage.output_tokens = outTok;
      let costUsd = typeof usage.cost_usd === "number" && Number.isFinite(usage.cost_usd) && usage.cost_usd >= 0
        ? usage.cost_usd
        : -1;
      if (costUsd < 0 || costUsd === 0) {
        const policy = await loadPolicy();
        const rate = costPerMtok(model, policy);
        costUsd = costUsd < 0 || rate > 0 ? ((inTok + outTok) / 1e6) * rate : 0;
      }
      usage.cost_usd = costUsd;
      const key = {
        model, provider: String(r.provider ?? "unknown"), task_type: body.task_type ?? "unknown",
        caller: typeof body.caller === "string" && body.caller.length > 0 ? body.caller : "unknown",
      };
      rollSpendWindow(Date.now());
      addSpend(spendCurrent, key, inTok, outTok, costUsd);
      addSpend(spendSinceStart, key, inTok, outTok, costUsd);
    }
  } catch (err) {
    console.warn("[llm-resolver-vessel] spend accounting failed (non-fatal)", err instanceof Error ? err.message : String(err));
  }
  return result;
};

const llmSpendSummaryHandler: ResolverHandler = async () => {
  rollSpendWindow(Date.now());
  return {
    resolved: true, shape: "llmSpendSummary",
    body: { window_ms: SPEND_WINDOW_MS, current: spendCurrent, previous: spendPrevious, since_start: spendSinceStart, malformed_requests: malformedRequestSummary(), dispatch_budget: { ...dispatchLedger.snapshot(), cap_input_tokens: await readMaxInputTokensPerDispatch() } },
  };
};

const resolvers = new Map<string, ResolverHandler> ([
  ["llm_completion", llmCompletionMeteredHandler],
  ["llmCompletion", llmCompletionMeteredHandler],
    ["llmCompletion", llmCompletionMeteredHandler],
  ["llmSpendSummary", llmSpendSummaryHandler],
  ["llmModelPolicy", llmModelPolicyHandler as never],
  ["llmModelPolicy_write", llmModelPolicyWriteHandler as never],
  ["llmArmOutcome_write", (async (ctx: { body: unknown }) => {
    const b = ctx.body as { model?: string; reached?: boolean; task_type?: string };
    if (!b || typeof b.model !== "string" || typeof b.reached !== "boolean") {
      return { resolved: false, shape: "llmArmOutcomeWriteResult", error: "body must include model as a string and reached as a boolean" };
    }
    await recordArmOutcome(b.model, b.reached, b.task_type);
    return { resolved: true, shape: "llmArmOutcomeWriteResult", body: { graded: b.model, reached: b.reached } };
  }) as never],
  ["llmArmOutcome_write", (async (ctx: { body: unknown }) => {
    const b = ctx.body as { model?: string; reached?: boolean; task_type?: string };
    if (!b || typeof b.model !== "string" || typeof b.reached !== "boolean") {
      return { resolved: false, shape: "llmArmOutcomeWriteResult", error: "body must include model as a string and reached as a boolean" };
    }
    await recordArmOutcome(b.model, b.reached, b.task_type);
    return { resolved: true, shape: "llmArmOutcomeWriteResult", body: { graded: b.model, reached: b.reached, task_type: b.task_type ?? null } };
  }) as never],
  ["llmQuotaState", (llmQuotaStateHandler) as never],
]);
for (const [shape, handler] of resolvers) {
  resolvers.set(shape, (ctx: Parameters<ResolverHandler>[0]) => handler({ ...ctx, body: unwrapPointerBody(ctx.body) }));
}

const LLM_COMPLETION_INPUT_SCHEMA: Record<string, unknown> = {
  type: "object",
  required: ["prompt"],
  properties: {
    prompt: { type: "string", minLength: 1 },
    system: { type: "string" },
    model: { type: "string" },
    max_tokens: { type: "number" },
    task_type: { type: "string" },
    caller: { type: "string" },
    dispatch_id: { type: "string" },
    execution_id: { type: "string" },
  },
};

const LLM_SHAPE_INPUTS: Record<string, Record<string, unknown>> = {
  llm_completion: LLM_COMPLETION_INPUT_SCHEMA,
  llmCompletion: LLM_COMPLETION_INPUT_SCHEMA,
  llmModelPolicy: { type: "object", properties: {} },
  llmModelPolicy_write: {
    type: "object",
    properties: {
      cost_weight: { type: "number" },
      max_input_tokens: { type: ["number", "null"] },
      max_input_tokens_per_dispatch: { type: ["number", "null"] },
      fallback_order: { type: ["array", "null"], items: { type: "string" } },
      denied_models: { type: ["array", "null"], items: { type: "string" } },
      arms: { type: "array", items: { type: "object" } },
    },
  },
  llmQuotaState: { type: "object", properties: {} },
  llmSpendSummary: { type: "object", properties: {} },
};

const LLM_SHAPE_DESCRIPTIONS: Record<string, string> = {
  llm_completion: "Generate an LLM completion via the configured model policy and provider failover chain.",
  llmCompletion: "Alias for llm_completion: generate an LLM completion via the configured model policy.",
  llmModelPolicy: "Read the active LLM model routing policy, arm posteriors, fallback order, and cost weights.",
  llmModelPolicy_write: "Update LLM model routing policy parameters (cost_weight, fallback_order, denied_models, arms).",
  llmQuotaState: "Read current LLM provider availability, cooldowns, and standing gates.",
  llmSpendSummary: "Read metered LLM call counts, token totals, spend windows, and per-dispatch token telemetry.",
};

const LLM_SHAPE_ANSWERS: Record<string, string> = {
  llm_completion: "llmCompletion",
  llmCompletion: "llmCompletion",
  llmModelPolicy: "llmModelPolicy",
  llmModelPolicy_write: "llmModelPolicyWriteResult",
  llmQuotaState: "llmQuotaState",
  llmSpendSummary: "llmSpendSummary",
};

const daemon = new VesselDaemon({
  port: PORT,
  vesselId: VESSEL_ID,
  vesselName: "LLM Resolver Vessel",
  shapes: ["llm_completion", "llmCompletion", "llmModelPolicy", "llmModelPolicy_write", "llmQuotaState", "llmSpendSummary"],
  shapeInputs: LLM_SHAPE_INPUTS,
  shapeDescriptions: LLM_SHAPE_DESCRIPTIONS,
  shapeAnswers: LLM_SHAPE_ANSWERS,
  executor,
  resolvers,
  discoveryEndpoint: DISCOVERY_ENDPOINT,
  apiKey: API_KEY,
  version: "0.2.0",
  enforceCompositionChain: false,
  resolveTimeoutMs: 300_000,
});

await daemon.start();

const SELF_HOSTED_ONLY_MODELS = SELF_HOSTED_VLLM_MODELS.filter((m) => !RUNPOD_MODEL_SET.has(m));
if (SELF_HOSTED_ONLY_MODELS.length > 0) {
  try {
    const added = await ensureArmsForModels(SELF_HOSTED_ONLY_MODELS);
    console.log(`[llm-resolver-vessel] self-hosted vLLM models registered as policy arms (${added} new): ${SELF_HOSTED_ONLY_MODELS.join(", ")}`);
  } catch (err) {
    console.warn("[llm-resolver-vessel] failed to seed vLLM policy arms (non-fatal):", err);
  }
}

if (RUNPOD_ENDPOINT_ID && cleanEnv(process.env.RUNPOD_API_KEY)) {
  try {
    const note = "runpod serverless (metered; gated while cold)";
    const added = await ensureArmsForModels(RUNPOD_MODELS, RUNPOD_COST_PER_MTOK, note);
    console.log(`[llm-resolver-vessel] runpod-serverless models registered as policy arms (${added} new) at ${RUNPOD_COST_PER_MTOK}/Mtok: ${RUNPOD_MODELS.join(", ")}`);
    for (const m of RUNPOD_MODELS) {
      if (await repriceSeededArm(m, RUNPOD_COST_PER_MTOK, "self-hosted vLLM", note)) {
        console.log(`[llm-resolver-vessel] repriced '${m}' 0 -> ${RUNPOD_COST_PER_MTOK}/Mtok (was seeded cost-blind as generic self-hosted vLLM)`);
      }
    }
  } catch (err) {
    console.warn("[llm-resolver-vessel] failed to seed runpod policy arms (non-fatal):", err);
  }
}

const FUNDED_ARM_COST: Record<string, number> = {
  "llama-3.3-70b-versatile": 0.6, "moonshotai/kimi-k2-instruct": 1.0, "qwen/qwen3-32b": 0.5,
  "mistral-small-latest": 0.2, "codestral-latest": 0.3, "mistral-large-latest": 2.0,
  "google/gemini-2.5-flash": 0.3, "openai/gpt-4o-mini": 0.15,
  "deepseek/deepseek-chat-v3-0324": 0.3,
  "nvidia/nemotron-3-ultra-550b-a55b:free": 0, "nvidia/nemotron-3-nano-30b-a3b:free": 0,
  "cohere/north-mini-code:free": 0,
  "anthropic/claude-opus-5.5": 4, "moonshotai/kimi-k3.1-pro": 2, "openai/gpt-6.1-sol": 2,
  "deepseek/deepseek-v4.1-flash-1017": 0.15,
  "google/gemini-3.8-flash": 0.825, "google/gemini-4-hydrogen": 1.5,
  "google/gemini-4-carbon": 2, "google/gemini-4-neon": 3,
  "deepseek/deepseek-v4-pro-0813": 0.111, "z-ai/glm-5.3": 0.07,
  "qwen/qwen3.8-flash": 0.15, "qwen/qwen4-max": 1.425,
  "zai-org/GLM-5.3": 0.25, "deepseek-ai/DeepSeek-V4.1-Flash-1017": 0.15, "deepseek-ai/DeepSeek-V4-Pro-0813": 0.4,
  "moonshotai/Kimi-K2.6-TEE": 0.3, "moonshotai/Kimi-K2.7-Code": 0.3, "zai-org/GLM-5.2-TEE": 0.25, "Qwen/Qwen3.8-Max-0902": 0.3,
};
const SEED_SKIP_PROVIDERS = new Set(["runpod-serverless"]);
for (const provId of OPENAI_WIRE_PROVIDERS.map((pr) => pr.id).filter((id) => !SEED_SKIP_PROVIDERS.has(id))) {
  const prov = OPENAI_WIRE_PROVIDERS.find((pr) => pr.id === provId);
  if (!prov || !cleanEnv(process.env[prov.apiKeyEnv])) continue;
  let seeded = 0;
  for (const m of prov.models) {
    if (prov.routeOnly?.includes(m)) continue;
    try { seeded += await ensureArmsForModels([m], FUNDED_ARM_COST[m] ?? 0.6, `keyed ${provId}`); }
    catch (err) { console.warn(`[llm-resolver-vessel] failed to seed ${provId} arm '${m}' (non-fatal):`, err); }
  }
  console.log(`[llm-resolver-vessel] keyed ${provId} models registered as policy arms (${seeded} new): ${prov.models.join(", ")}`);
}

const providers: string[] = [];
if (anthropic) providers.push("anthropic");
if (openaiClient) {
  const base = OPENAI_BASE_URL ?? "https://api.openai.com/v1";
  const label = base.includes("11434") ? "ollama" : base.includes("groq") ? "groq" : base.includes("together") ? "together" : base.includes("1234") ? "lm-studio" : "openai-compat";
  providers.push(`${label} (${base})`);
}
console.log(
  `[llm-resolver-vessel] started port=${PORT} providers=[${providers.join(", ") || "NONE"}] default_model=${DEFAULT_MODEL} discovery=${DISCOVERY_ENDPOINT}`,
);

const GC_INTERVAL_MS = parseInt(process.env.LLM_RESOLVER_GC_INTERVAL_MS ?? "30000", 10);
interface BunGlobal { Bun?: { gc?: (force: boolean) => number } }
const bunGlobal = globalThis as unknown as BunGlobal;
setInterval(() => {
  const gc = bunGlobal.Bun?.gc;
  if (typeof gc === "function") {
    try {
      const freed = gc(true);
      const rssMB = (process.memoryUsage().rss / 1024 / 1024).toFixed(1);
      console.log(`[gc-tick] vessel=llm-resolver-vessel freed=${freed}B rss_after=${rssMB}MB`);
    } catch (err) {
      console.warn(`[gc-tick] Bun.gc failed: ${(err as Error).message}`);
    }
  }
}, GC_INTERVAL_MS).unref();
