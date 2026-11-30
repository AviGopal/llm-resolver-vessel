// The harness's dispatch ledger stub is a null-prototype Record: "in" lookups on it must not see
// Object.prototype keys (proto-dict), as the shipped accumulator it stands in for does not.
import { describe, expect, test } from "bun:test";
import { completionChain } from "./completion-chain-harness";

describe("the harness's dispatch ledger stub", () => {
  test("[MUST-FAIL] has a null prototype: no toString/constructor under \"in\"", () => {
    const c = completionChain({ models: [] });
    expect(Object.getPrototypeOf(c.dispatchLedger)).toBe(null);
    expect("toString" in c.dispatchLedger).toBe(false);
    expect("constructor" in c.dispatchLedger).toBe(false);
    expect("hasOwnProperty" in c.dispatchLedger).toBe(false);
  });
});
