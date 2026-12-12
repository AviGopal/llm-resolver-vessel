// Pins honest per-dispatch input-token metering (no in-code refusal gates, CLAUDE.md Law 4)
// and verifies that all 6 VesselDaemon shapes declare shapeInputs, shapeDescriptions, and shapeAnswers.
import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { DispatchLedger, budgetedProviderCall, dispatchKeyOf } from "./dispatch-budget";

function mockProvider(reportedInputTokens: number) {
  const state = { calls: 0 };
  const call = async () => { state.calls += 1; return { usage: { prompt_tokens: reportedInputTokens } }; };
  return { state, call, inputTokensOf: (r: { usage: { prompt_tokens: number } }) => r.usage.prompt_tokens };
}

describe("honest per-dispatch token metering (Law 4: no in-code refusal gate)", () => {
  test("charges provider-reported input tokens across turns and calls without refusing", async () => {
    const ledger = new DispatchLedger();
    const p = mockProvider(30_000);
    for (let turn = 0; turn < 3; turn++) {
      const r = await budgetedProviderCall({ ledger, id: "d-1", estimate: 25_000, call: p.call, inputTokensOf: p.inputTokensOf });
      expect("response" in r).toBe(true);
    }
    expect(ledger.used("d-1")).toBe(90_000);
    const again = await budgetedProviderCall({ ledger, id: "d-1", estimate: 500_000, call: p.call, inputTokensOf: p.inputTokensOf });
    expect("response" in again).toBe(true);
    expect(ledger.used("d-1")).toBe(120_000);
    expect(p.state.calls).toBe(4);
  });

  test("the reservation is refunded when the provider call throws", async () => {
    const ledger = new DispatchLedger();
    await expect(budgetedProviderCall({
      ledger, id: "d-3", estimate: 10_000,
      call: async () => { throw new Error("boom"); }, inputTokensOf: () => 0,
    })).rejects.toThrow("boom");
    expect(ledger.used("d-3")).toBe(0);
  });

  test("concurrent calls of the same dispatch both run and settle accurately", async () => {
    const ledger = new DispatchLedger();
    let release!: () => void;
    const gate = new Promise<void>((r) => { release = r; });
    const first = budgetedProviderCall({
      ledger, id: "d-4", estimate: 300_000,
      call: async () => { await gate; return { usage: { prompt_tokens: 250_000 } }; },
      inputTokensOf: (r) => r.usage.prompt_tokens,
    });
    await new Promise((r) => setTimeout(r, 0));
    expect(ledger.used("d-4")).toBe(300_000);
    const p = mockProvider(100_000);
    const second = await budgetedProviderCall({ ledger, id: "d-4", estimate: 120_000, call: p.call, inputTokensOf: p.inputTokensOf });
    expect("response" in second).toBe(true);
    expect(p.state.calls).toBe(1);
    release();
    await first;
    expect(ledger.used("d-4")).toBe(350_000);
  });

  test("no id means plain call and no ledger charge", async () => {
    const ledger = new DispatchLedger();
    const p = mockProvider(900_000);
    const r = await budgetedProviderCall({ ledger, id: null, estimate: 900_000, call: p.call, inputTokensOf: p.inputTokensOf });
    expect("response" in r).toBe(true);
    expect(p.state.calls).toBe(1);
    expect(ledger.size).toBe(0);
  });

  test("dispatchKeyOf reads dispatch_id else execution_id and notes missing ids", () => {
    expect(dispatchKeyOf({ dispatch_id: "a", execution_id: "b" })).toBe("a");
    expect(dispatchKeyOf({ execution_id: "b" })).toBe("b");
    expect(dispatchKeyOf({ dispatch_id: "  ", execution_id: "" })).toBeNull();
    expect(dispatchKeyOf(undefined)).toBeNull();
    const ledger = new DispatchLedger();
    ledger.noteMissingId("walk");
    ledger.noteMissingId("");
    expect(ledger.snapshot().requests_without_id_by_caller).toEqual({ walk: 1, unknown: 1 });
  });

  test("ledger expires idle entries and evicts oldest beyond maxEntries", () => {
    let now = 1_000_000;
    const ledger = new DispatchLedger({ ttlMs: 60_000, maxEntries: 2, now: () => now });
    ledger.charge("a", 10, true);
    now += 30_000;
    ledger.charge("b", 20, true);
    ledger.charge("c", 30, true);
    expect(ledger.size).toBe(2);
    expect(ledger.used("a")).toBe(0);
    now += 61_000;
    expect(ledger.used("b")).toBe(0);
  });
});

describe("source: every provider call is metered and all 6 advertised shapes declare shapeInputs", () => {
  const src = readFileSync(join(import.meta.dir, "index.ts"), "utf-8");

  test("every provider create call in index.ts runs through budgetedProviderCall without dispatchBudgetRefusal blocking", () => {
    const creates = [...src.matchAll(/\.(messages|chat\.completions)\.create\(/g)];
    expect(creates.length).toBeGreaterThan(0);
    for (const m of creates) {
      const before = src.slice(Math.max(0, m.index! - 40), m.index!);
      expect(before).toMatch(/call: \(\) => (anthropic!|client)$/);
    }
    expect(src).not.toContain("return dispatchBudgetRefusal(");
  });

  test("VesselDaemon registers shapeInputs, shapeDescriptions, and shapeAnswers for all 6 shapes", () => {
    for (const sh of ["llm_completion", "llmCompletion", "llmModelPolicy", "llmModelPolicy_write", "llmQuotaState", "llmSpendSummary"]) {
      expect(src).toContain(`${sh}:`);
    }
    expect(src).toContain("shapeInputs: LLM_SHAPE_INPUTS");
    expect(src).toContain("shapeDescriptions: LLM_SHAPE_DESCRIPTIONS");
    expect(src).toContain("shapeAnswers: LLM_SHAPE_ANSWERS");
  });
});
