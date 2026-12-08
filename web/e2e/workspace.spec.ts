import { expect, test } from "@playwright/test";

test("60-second CTO click test: PDF render, citations, cache hit, refusals, guardrails, and eval suite", async ({
  page,
  request,
}) => {
  const healthResp = await request.get("/health");
  expect(healthResp.ok()).toBeTruthy();
  const health = await healthResp.json();
  expect(health.status).toBe("ok");
  expect(health.postgres).toBe(true);
  expect(health.qdrant).toBe(true);

  await test.step("1. Landing state renders header and initial PDF page canvas", async () => {
    await page.goto("/");
    await expect(page.getByText(/Hybrid RAG Engine/i).first()).toBeVisible();
    await expect(page.getByRole("button", { name: /Eval Suite/i })).toBeVisible();

    const canvas = page.locator("canvas").first();
    await expect(canvas).toBeVisible();
    await expect
      .poll(async () => {
        const box = await canvas.boundingBox();
        return Math.min(box?.width ?? 0, box?.height ?? 0);
      })
      .toBeGreaterThan(200);
  });

  await test.step("2. Pill 1 streams grounded AWS answer, citation chip jumps PDF, and Inspector drawer opens", async () => {
    await page.getByRole("button", { name: /1\. Dense Semantic \(AWS\)/i }).click();

    await expect(page.getByText(/Citations Verified/i).first()).toBeVisible();
    const citeChip = page
      .getByRole("button", { name: /^aws-apigw-private:p\.\d+$/i })
      .first();
    await expect(citeChip).toBeVisible();
    await citeChip.click();

    await expect(page.getByText(/Cited Passage/i)).toBeVisible();

    await page.getByRole("button", { name: /Inspect Retrieval/i }).first().click();
    await expect(page.getByText(/dense/i).first()).toBeVisible();
    await expect(page.getByText(/bm25/i).first()).toBeVisible();
    await expect(page.getByText(/rrf/i).first()).toBeVisible();

    await page.getByRole("button", { name: /close/i }).first().click();
  });

  await test.step("3. Pill 2 switches to Bosch BME680 and second click hits Tier-1 cache", async () => {
    const pill2 = page.getByRole("button", { name: /2\. Exact SKU & Spec \(BME680\)/i });
    await pill2.click();
    await expect(
      page.getByRole("button", { name: /^bosch-bme680:p\.\d+$/i }).first()
    ).toBeVisible();

    await pill2.click();
    await expect(page.getByText(/Cache Hit/i).nth(1)).toBeVisible();
  });

  await test.step("4. Out-of-corpus query triggers Layer-1 insufficient_evidence refusal", async () => {
    const input = page.getByPlaceholder(/Alphabet 10-Q/i);
    await input.fill(
      "What is the traditional fermentation time for Bavarian sourdough rye bread?"
    );
    await page.locator('form button[type="submit"]').click();
    await expect(page.getByText(/Insufficient Grounded Evidence/i).first()).toBeVisible();
  });

  await test.step("5. Pill 4 redacts PII and blocks prompt injection at $0.00", async () => {
    await page.getByRole("button", { name: /4\. Injection \+ PII Block/i }).click();
    await expect(page.getByText(/PII Redacted/i).first()).toBeVisible();
    await expect(page.getByText(/Blocked by Input Guardrails/i).first()).toBeVisible();
    await expect(page.getByText(/\[REDACTED_EMAIL\]/i).first()).toBeVisible();
    await expect(page.getByText(/\[REDACTED_PHONE\]/i).first()).toBeVisible();
  });

  await test.step("6. Eval Suite tab renders all 6 KPI gates and 32-case diagnostics", async () => {
    await page.getByRole("button", { name: /Eval Suite/i }).click();
    await expect(page.getByText(/ALL GATES PASSED/i)).toBeVisible();
    await expect(page.getByText(/Recall@5/i).first()).toBeVisible();
    await expect(page.getByText(/Guardrail Catch Rate/i).first()).toBeVisible();
    await expect(page.getByText(/Per-Case Diagnostics/i)).toBeVisible();
  });
});
