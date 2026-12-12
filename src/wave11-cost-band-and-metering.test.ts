import { describe, expect, test } from "bun:test";
import { loadIndexDeclarations } from "./index-fn-harness";
import { ECONOMY_BAND_MAX, costPerMtok, withinCostBand } from "./model-policy";
import { isUnreachableProviderError, isFailoverError } from "./provider-errors";
import { completionChain, textTurn } from "./completion-chain-harness";
import * as providerErrors from "./provider-errors";
import * as emptyCompletion from "./empty-completion";
import * as exhaustionReason from "./exhaustion-reason";
import * as stopReason from "./stop-reason";
import { fallbackWalkOrder } from "./model-policy";
import { dispatchKeyOf } from "./dispatch-budget";

describe("Wave 11A: pricing, cost-banded fallback, bare-400 failover & probe hygiene", () => {
  test("[MUST-FAIL] costPerMtok prices SOTA OpenRouter models accurately when absent from policy.arms", () => {
    expect(costPerMtok("google/gemini-3.8-flash")).toBe(0.30);
    expect(costPerMtok("z-ai/glm-5.3")).toBe(0.60);
    expect(costPerMtok("deepseek/deepseek-v4.1-flash-1017")).toBe(0.15);
    expect(costPerMtok("openai/gpt-6.1-sol")).toBe(2.00);
    expect(costPerMtok("anthropic/claude-opus-5.5")).toBe(4.00);
    expect(costPerMtok("unknown/model-x")).toBe(ECONOMY_BAND_MAX);
    // Explicit positive policy arm overrides built-in table
    expect(costPerMtok("google/gemini-3.8-flash", { arms: [{ model: "google/gemini-3.8-flash", cost_per_mtok: 0.42, alpha: 1, beta: 1 }] })).toBe(0.42);
  });

  test("[MUST-FAIL] withinCostBand blocks economy calls from escalating to >$0.80/Mtok lanes while allowing frontier cross-band fallback", () => {
    expect(withinCostBand("google/gemini-3.8-flash", "deepseek/deepseek-v4.1-flash-1017")).toBe(true);
    expect(withinCostBand("google/gemini-3.8-flash", "openai/gpt-6.1-sol")).toBe(false);
    expect(withinCostBand("google/gemini-3.8-flash", "anthropic/claude-opus-5.5")).toBe(false);
    expect(withinCostBand("z-ai/glm-5.3", "openai/gpt-6.1-sol")).toBe(false);
    expect(withinCostBand("openai/gpt-6.1-sol", "deepseek/deepseek-v4.1-flash-1017")).toBe(true);
  });

  test("[MUST-FAIL] walkFallbackModels refuses $2-$4/Mtok fallback for an economy channel request", async () => {
    const chain = completionChain({
      models: [
        ["google/gemini-3.8-flash", [new Error("402 Insufficient credits")]],
        ["openai/gpt-6.1-sol", [textTurn("expensive sol answer")]],
        ["anthropic/claude-opus-5.5", [textTurn("expensive opus answer")]],
        ["deepseek/deepseek-v4.1-flash-1017", [textTurn("cheap flash answer")]],
      ],
    });
    const r = await chain.fns.llmCompletionHandler({ body: { type: "llm_completion", prompt: "p", model: "google/gemini-3.8-flash" } });
    expect(r.resolved).toBe(true);
    expect(r.served_model).toBe("deepseek/deepseek-v4.1-flash-1017");
    expect(chain.calls).not.toContain("openai/gpt-6.1-sol");
    expect(chain.calls).not.toContain("anthropic/claude-opus-5.5");
  });

  test("[MUST-FAIL] economy request returns unserved error instead of silently falling back to $2-$4/Mtok when no economy model can serve", async () => {
    const chain = completionChain({
      models: [
        ["google/gemini-3.8-flash", [new Error("402 Insufficient credits")]],
        ["openai/gpt-6.1-sol", [textTurn("expensive sol answer")]],
        ["anthropic/claude-opus-5.5", [textTurn("expensive opus answer")]],
      ],
    });
    const r = await chain.fns.llmCompletionHandler({ body: { type: "llm_completion", prompt: "p", model: "google/gemini-3.8-flash" } });
    expect(r.resolved).toBe(false);
    expect(chain.calls).not.toContain("openai/gpt-6.1-sol");
    expect(chain.calls).not.toContain("anthropic/claude-opus-5.5");
  });

  test("[CONTROL] frontier request on openai/gpt-6.1-sol can still fall back across bands", async () => {
    const chain = completionChain({
      models: [
        ["openai/gpt-6.1-sol", [new Error("429 Rate limit")]],
        ["anthropic/claude-opus-5.5", [textTurn("frontier rescue")]],
      ],
    });
    const r = await chain.fns.llmCompletionHandler({ body: { type: "llm_completion", prompt: "p", model: "openai/gpt-6.1-sol" } });
    expect(r.resolved).toBe(true);
    expect(r.served_model).toBe("anthropic/claude-opus-5.5");
  });

  test("[MUST-FAIL] bare 400 Provider returned error is failover-eligible so dead arms cool and fall back", () => {
    const err = new Error("400 Provider returned error");
    expect(isUnreachableProviderError(err)).toBe(true);
    expect(isFailoverError(err)).toBe(true);
  });

  test("[MUST-FAIL] PROBE_BODY requires >= 256 tokens and wire pin check uses providerKeyOf rather than anthropic fallback", () => {
    const openrouterClient = { baseURL: "https://openrouter.ai/api/v1" };
    const modelClientMap = new Map<string, unknown>([["google/gemini-3.8-flash", openrouterClient]]);
    const picked: string[] = [];
    const fns = loadIndexDeclarations(["PROBE_BODY", "isModelWilling", "llmCompletionWithPolicyHandler"], {
      ...providerErrors, ...emptyCompletion, ...exhaustionReason, ...stopReason,
      fallbackWalkOrder, withinCostBand, costPerMtok, ECONOMY_BAND_MAX, lastPolicy: () => null, dispatchKeyOf,
      modelClientMap, openrouterClient, OPENROUTER_MODEL_SET: new Set(["google/gemini-3.8-flash", "deepseek/deepseek-v4.1-flash-1017"]), anthropic: { messages: {} },
      DEFAULT_MODEL: "claude-sonnet-5",
      inModelCooldown: () => false,
      inCooldown: (k: string) => k === "https://openrouter.ai/api/v1",
      isDenied: () => false,
      isRunpodCold: () => false,
      providerKeyOf: (c: { baseURL?: string }) => String(c.baseURL),
      pickProvider: (m: string) => { picked.push(m); return "anthropic"; },
      validateCompletionRequest: () => null,
      llmCompletionHandler: async () => ({ resolved: false, error: "openrouter cooling" }),
      loadPolicy: async () => ({ arms: [{ model: "deepseek/deepseek-v4.1-flash-1017", cost_per_mtok: 0.15, alpha: 1, beta: 1 }] }),
      selectArm: async () => null,
      decideLastResort: () => ({ refuse: "none willing" }),
      markExhausted: () => {},
      recordPinnedOutcome: () => {},
      console: { log() {}, warn() {}, error() {} },
    });
    expect((fns.PROBE_BODY as { max_tokens: number }).max_tokens).toBe(256);
    expect(fns.isModelWilling("google/gemini-3.8-flash")).toBe(false);
    // verify pin check does NOT invoke pickProvider("google/gemini-3.8-flash") when OpenRouter is cooling
    return fns.llmCompletionWithPolicyHandler({ body: { type: "llm_completion", prompt: "hi", model: "google/gemini-3.8-flash" } }).then((res: Record<string, unknown>) => {
      expect(picked).toEqual([]);
      expect(res.resolved).toBe(false);
    });
  });

  test("[MUST-FAIL] llmCompletionMeteredHandler populates positive usage.{input_tokens,output_tokens,cost_usd} for un-armed OpenRouter models", async () => {
    const spent: Array<{ model: string; inTok: number; outTok: number; costUsd: number }> = [];
    const spendCurrent = { outcomes: {} };
    const spendSinceStart = { outcomes: {} };
    const fns = loadIndexDeclarations(["llmCompletionMeteredHandler"], {
      readMaxInputTokens: async () => 128_000,
      readMaxInputTokensPerDispatch: async () => 400_000,
      estimateInputTokens: (p?: string) => Math.max(10, Math.ceil((p ?? "").length / 4)),
      promptCeilingRefusal: () => ({ resolved: false, error: "ceiling" }),
      dispatchKeyOf: () => "d-1",
      dispatchLedger: { noteMissingId() {} },
      checkDispatchBudget: () => null,
      dispatchBudgetRefusal: () => ({ resolved: false, error: "budget" }),
      llmCompletionWithPolicyHandler: async (ctx: { body: { case?: string } }) =>
        ctx.body.case === "no-usage"
          ? { resolved: true, served_model: "google/gemini-3.8-flash", model: "google/gemini-3.8-flash", provider: "openrouter", text: "ok" }
          : { resolved: true, served_model: "google/gemini-3.8-flash", model: "google/gemini-3.8-flash", provider: "openrouter", text: "ok", usage: { input_tokens: 0, output_tokens: 100 } },
      rollSpendWindow: () => {},
      spendCurrent,
      spendSinceStart,
      countOutcome: () => {},
      isEmptyCompletion: emptyCompletion.isEmptyCompletion,
      DEFAULT_MODEL: "claude-sonnet-5",
      loadPolicy: async () => ({ arms: [{ model: "anthropic/claude-opus-5.5", cost_per_mtok: 4.0, alpha: 1, beta: 1 }] }),
      costPerMtok,
      addSpend: (windowObj: unknown, key: { model: string }, inTok: number, outTok: number, costUsd: number) => {
        if (windowObj === spendCurrent) spent.push({ model: key.model, inTok, outTok, costUsd });
      },
      console: { log() {}, warn() {}, error() {} },
    });
    const r1 = await fns.llmCompletionMeteredHandler({ body: { type: "llm_completion", prompt: "hello world prompt", task_type: "gap", caller: "walk", case: "zero-in" } });
    expect(r1.usage.input_tokens).toBeGreaterThan(0);
    expect(r1.usage.output_tokens).toBe(100);
    expect(r1.usage.cost_usd).toBeGreaterThan(0);
    const r2 = await fns.llmCompletionMeteredHandler({ body: { type: "llm_completion", prompt: "hello world prompt", task_type: "gap", caller: "walk", case: "no-usage" } });
    expect(r2.usage.input_tokens).toBeGreaterThan(0);
    expect(r2.usage.output_tokens).toBe(0);
    expect(r2.usage.cost_usd).toBeGreaterThan(0);
    expect(spent.length).toBe(2);
    expect(spent.every((s) => s.model === "google/gemini-3.8-flash" && s.inTok > 0 && s.costUsd > 0)).toBe(true);
  });

  test("[MUST-FAIL] costPerMtok prices wire-stripped SOTA models accurately and honors $0 self-hosted vLLM and :free arms", () => {
    expect(costPerMtok("gpt-6.1-sol")).toBe(2.00);
    expect(costPerMtok("gpt-5")).toBe(2.50);
    expect(costPerMtok("gpt-6-luna")).toBe(1.50);
    expect(costPerMtok("claude-opus-5.5")).toBe(4.00);
    expect(costPerMtok("claude-haiku-5.5")).toBe(1.00);
    expect(withinCostBand("google/gemini-3.8-flash", "gpt-6.1-sol")).toBe(false);
    expect(withinCostBand("google/gemini-3.8-flash", "claude-opus-5.5")).toBe(false);
    expect(costPerMtok("some/new-trial:free")).toBe(0);
    expect(costPerMtok("qwen/self-hosted-vllm", { arms: [{ model: "qwen/self-hosted-vllm", cost_per_mtok: 0, alpha: 1, beta: 1 }] })).toBe(0);
  });

  test("[MUST-FAIL] cooling economy pin never selects a willing $2-$4/Mtok arm or cools frontier lanes", async () => {
    const openrouterClient = { baseURL: "https://openrouter.ai/api/v1" };
    const modelClientMap = new Map<string, unknown>([
      ["google/gemini-3.8-flash", openrouterClient],
      ["anthropic/claude-opus-5.5", openrouterClient],
    ]);
    const cooledLanes: string[] = [];
    const seenPools: string[][] = [];
    let handlerCalledWith: string | undefined;
    const fns = loadIndexDeclarations(["llmCompletionWithPolicyHandler"], {
      ...providerErrors, ...emptyCompletion, ...exhaustionReason, ...stopReason,
      fallbackWalkOrder, withinCostBand, costPerMtok, ECONOMY_BAND_MAX, lastPolicy: () => null, dispatchKeyOf,
      modelClientMap, openrouterClient, OPENROUTER_MODEL_SET: new Set(["google/gemini-3.8-flash", "anthropic/claude-opus-5.5"]),
      anthropic: { messages: {} },
      DEFAULT_MODEL: "claude-sonnet-5",
      inModelCooldown: (m: string) => m === "google/gemini-3.8-flash",
      inCooldown: () => false,
      isDenied: () => false,
      isRunpodCold: () => false,
      providerKeyOf: (c: { baseURL?: string }) => String(c.baseURL),
      pickProvider: () => null,
      isModelWilling: (m: string) => m !== "google/gemini-3.8-flash",
      validateCompletionRequest: () => null,
      llmCompletionHandler: async (ctx: { body: { model?: string } }) => {
        handlerCalledWith = ctx.body.model;
        return { resolved: false, cooling: true };
      },
      loadPolicy: async () => ({
        arms: [
          { model: "google/gemini-3.8-flash", cost_per_mtok: 0.30, alpha: 1, beta: 1 },
          { model: "anthropic/claude-opus-5.5", cost_per_mtok: 4.00, alpha: 10, beta: 1 },
        ],
      }),
      selectArm: async (_t: string, models: string[]) => {
        seenPools.push([...models]);
        return models.length > 0 ? { model: models[0] } : null;
      },
      decideLastResort: () => ({ refuse: "should not be reached for economy pin" }),
      markExhausted: (lane: string) => { cooledLanes.push(lane); },
      recordPinnedOutcome: () => {},
      console: { log() {}, warn() {}, error() {} },
    });
    const res = await fns.llmCompletionWithPolicyHandler({ body: { type: "llm_completion", prompt: "hi", model: "google/gemini-3.8-flash" } });
    expect(seenPools).toEqual([[]]);
    expect(cooledLanes).toEqual([]);
    expect(handlerCalledWith).toBe("google/gemini-3.8-flash");
    expect(res.resolved).toBe(false);
  });

  test("[MUST-FAIL] live anthropic/claude-sonnet-5 pin (not in modelClientMap) honors anthropic provider while google/ still skips pickProvider", async () => {
    const openrouterClient = { baseURL: "https://openrouter.ai/api/v1" };
    const modelClientMap = new Map<string, unknown>([["google/gemini-3.8-flash", openrouterClient]]);
    const picked: string[] = [];
    const pinHits: string[] = [];
    const fns = loadIndexDeclarations(["llmCompletionWithPolicyHandler"], {
      ...providerErrors, ...emptyCompletion, ...exhaustionReason, ...stopReason,
      fallbackWalkOrder, withinCostBand, costPerMtok, ECONOMY_BAND_MAX, lastPolicy: () => null, dispatchKeyOf,
      modelClientMap, openrouterClient, OPENROUTER_MODEL_SET: new Set(["google/gemini-3.8-flash"]),
      anthropic: { messages: {} },
      DEFAULT_MODEL: "claude-sonnet-5",
      inModelCooldown: () => false,
      inCooldown: (k: string) => k === "https://openrouter.ai/api/v1",
      isDenied: () => false,
      isRunpodCold: () => false,
      providerKeyOf: (c: { baseURL?: string }) => String(c.baseURL),
      pickProvider: (m: string) => {
        picked.push(m);
        return m.startsWith("anthropic/") ? "anthropic" : null;
      },
      isModelWilling: () => false,
      validateCompletionRequest: () => null,
      llmCompletionHandler: async (ctx: { body: { model?: string } }) => {
        pinHits.push(String(ctx.body.model));
        return ctx.body.model === "anthropic/claude-sonnet-5" ? { resolved: true, served_model: "anthropic/claude-sonnet-5" } : { resolved: false };
      },
      loadPolicy: async () => ({ arms: [] }),
      selectArm: async () => null,
      decideLastResort: () => ({ refuse: "none" }),
      markExhausted: () => {},
      recordPinnedOutcome: () => {},
      console: { log() {}, warn() {}, error() {} },
    });
    const claudeRes = await fns.llmCompletionWithPolicyHandler({ body: { type: "llm_completion", prompt: "hi", model: "anthropic/claude-sonnet-5" } });
    expect(claudeRes.resolved).toBe(true);
    expect(pinHits).toContain("anthropic/claude-sonnet-5");
    expect(picked).toEqual(["anthropic/claude-sonnet-5"]);
    picked.length = 0;
    const googleRes = await fns.llmCompletionWithPolicyHandler({ body: { type: "llm_completion", prompt: "hi", model: "google/gemini-3.8-flash" } });
    expect(googleRes.resolved).toBe(false);
    expect(picked).toEqual([]);
  });
});
