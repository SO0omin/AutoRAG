import { describe, expect, it, vi } from "vitest";
import { validateJudgeBatch } from "../../src/project-relations/evidence.ts";
import { planJudgeRequests } from "../../src/project-relations/judge-input.ts";
import { createQwenRelationJudge } from "../../src/project-relations/qwen.ts";
import type { Candidate, Clue, Excerpt, JudgeInput } from "../../src/project-relations/types.ts";
import { createExcerptId } from "../../src/project-relations/versions.ts";
import { judgeInput } from "./contract-examples.ts";

function largeInput(count = 10): JudgeInput {
	const candidates: Candidate[] = Array.from({ length: count }, (_, candidateIndex) => {
		const resource = { ...judgeInput.candidates[0].resource, resourceId: `candidate-${candidateIndex}` };
		const excerpts: Excerpt[] = Array.from({ length: 50 }, (_, index) => {
			const body = {
				resourceId: resource.resourceId,
				contentVersion: resource.contentVersion,
				location: { viewId: "document:v1", startLine: index + 1, endLine: index + 1 },
				text: `${judgeInput.project.label} HNB-2601 ${candidateIndex}/${index} ${"x".repeat(500)}`,
			};
			return { ...body, excerptId: createExcerptId(body) };
		});
		const clues: Clue[] = excerpts.flatMap((excerpt) =>
			Array.from({ length: 3 }, () => ({
				kind: "identifier" as const,
				value: "HNB-2601",
				origin: "content" as const,
				excerptId: excerpt.excerptId,
				quote: excerpt.text,
			})),
		);
		return { resource, excerpts, clues };
	});
	return { ...judgeInput, candidates };
}

const environment = {
	QWEN_API_KEY: "test-only-credential",
	QWEN_BASE_URL: "https://qwen.example/v1",
	QWEN_MODEL: "test-model",
	AUTORAG_RELATIONS_ALLOW_REMOTE: "1",
};

function response(input: JudgeInput): Response {
	return Response.json({
		choices: [
			{
				finish_reason: "stop",
				message: {
					content: JSON.stringify({
						decisions: input.candidates.map((candidate) => ({
							resourceId: candidate.resource.resourceId,
							relation: "member",
							modelConfidence: 0.8,
							evidence: [{ excerptId: candidate.excerpts[0]!.excerptId, quote: candidate.excerpts[0]!.text }],
						})),
					}),
				},
			},
		],
		usage: { prompt_tokens: 100, completion_tokens: 20, total_tokens: 120 },
	});
}

function requestInput(options: RequestInit | undefined): JudgeInput {
	const body = JSON.parse(String(options?.body)) as { messages: { content: string }[] };
	return JSON.parse(body.messages[1]!.content) as JudgeInput;
}

describe("relation input budgeting", () => {
	it("leaves inputs within the limit unchanged", () => {
		const plan = planJudgeRequests(judgeInput, 64_000);
		expect(plan.requests).toEqual([judgeInput]);
		expect(plan.requests[0]).toBe(judgeInput);
		expect(plan.diagnostics).toEqual([]);
	});

	it("bounds every request and retains each candidate exactly once without changing source references", () => {
		const input = largeInput();
		const before = JSON.stringify(input);
		const originals = new Map(
			[...input.anchorExcerpts, ...input.candidates.flatMap((candidate) => candidate.excerpts)].map((excerpt) => [
				excerpt.excerptId,
				excerpt,
			]),
		);
		const plan = planJudgeRequests(input, 64_000);
		expect(plan.requests.length).toBe(3);
		expect(
			plan.requests.flatMap((request) => request.candidates.map((candidate) => candidate.resource.resourceId)),
		).toEqual(input.candidates.map((candidate) => candidate.resource.resourceId));
		for (const request of plan.requests) {
			expect(JSON.stringify(request).length).toBeLessThanOrEqual(64_000);
			expect(request.project).toBe(input.project);
			for (const excerpt of [
				...request.anchorExcerpts,
				...request.candidates.flatMap((candidate) => candidate.excerpts),
			]) {
				expect(excerpt).toBe(originals.get(excerpt.excerptId));
				expect(excerpt.excerptId).toBe(createExcerptId(excerpt));
			}
			for (const candidate of request.candidates) {
				const ids = new Set(candidate.excerpts.map((excerpt) => excerpt.excerptId));
				expect(candidate.clues.every((clue) => ids.has(clue.excerptId))).toBe(true);
				expect(new Set(candidate.clues.map((clue) => JSON.stringify(clue))).size).toBe(candidate.clues.length);
			}
		}
		expect(JSON.stringify(input)).toBe(before);
		expect(plan.diagnostics.map((diagnostic) => diagnostic.code)).toEqual(["relation-input-budgeted"]);
	});

	it("does not clip a single oversized evidence excerpt or reuse its ID for different text", () => {
		const candidate = judgeInput.candidates[0];
		const body = { ...candidate.excerpts[0]!, text: "x".repeat(100_000) };
		const excerpt = { ...body, excerptId: createExcerptId(body) };
		expect(() =>
			planJudgeRequests({ ...judgeInput, candidates: [{ ...candidate, excerpts: [excerpt] }] }, 64_000),
		).toThrow();
	});

	it("rejects conflicting excerpt identities", () => {
		const input = largeInput(1);
		const candidate = input.candidates[0]!;
		const first = candidate.excerpts[0]!;
		expect(() =>
			planJudgeRequests(
				{
					...input,
					candidates: [{ ...candidate, excerpts: [...candidate.excerpts, { ...first, text: "different" }] }],
				},
				64_000,
			),
		).toThrow();
	});

	it("aggregates batched decisions and usage with evidence verifiable against the original input", async () => {
		const input = largeInput();
		const fetcher = vi
			.fn<typeof fetch>()
			.mockImplementation(async (_url, options) => response(requestInput(options)));
		const result = await createQwenRelationJudge({ env: environment, fetch: fetcher })(input);
		expect(fetcher).toHaveBeenCalledTimes(3);
		expect(result.modelCalls).toBe(3);
		expect(result.usage).toEqual({ inputTokens: 300, outputTokens: 60, totalTokens: 360 });
		const checked = validateJudgeBatch(input, result, "2026-12-10T08:00:00.000Z");
		expect(checked).toHaveLength(10);
		expect(checked.every((decision) => decision.validationStatus === "valid")).toBe(true);
		for (const decision of checked) {
			const original = input.candidates.find((candidate) => candidate.resource.resourceId === decision.resourceId)!;
			for (const evidence of decision.evidence) {
				if (evidence.status !== "valid") throw new Error("Invalid evidence");
				expect(evidence.contentVersion).toBe(original.resource.contentVersion);
				expect(evidence.location).toEqual(
					original.excerpts.find((excerpt) => excerpt.excerptId === evidence.excerptId)!.location,
				);
			}
		}
	});

	it("rejects citations to excerpts omitted from the provider request", async () => {
		const input = largeInput();
		const fetcher = vi.fn<typeof fetch>().mockImplementation(async (_url, options) => {
			const sent = requestInput(options);
			const sentIds = new Set(sent.candidates[0]!.excerpts.map((excerpt) => excerpt.excerptId));
			const omitted = input.candidates[0]!.excerpts.find((excerpt) => !sentIds.has(excerpt.excerptId))!;
			const value = (await response(sent).json()) as { choices: { message: { content: string } }[] };
			const parsed = JSON.parse(value.choices[0]!.message.content);
			parsed.decisions[0].evidence = [{ excerptId: omitted.excerptId, quote: omitted.text }];
			value.choices[0]!.message.content = JSON.stringify(parsed);
			return Response.json(value);
		});
		await expect(createQwenRelationJudge({ env: environment, fetch: fetcher })(input)).rejects.toThrow();
	});

	it("stops before the next batch after cancellation", async () => {
		const controller = new AbortController();
		const reason = new Error("cancelled-by-test");
		const fetcher = vi.fn<typeof fetch>().mockImplementation(async (_url, options) => {
			controller.abort(reason);
			return response(requestInput(options));
		});
		await expect(
			createQwenRelationJudge({ env: environment, fetch: fetcher })(largeInput(), { signal: controller.signal }),
		).rejects.toBe(reason);
		expect(fetcher).toHaveBeenCalledTimes(1);
	});

	it("preserves later provider failures instead of returning partial decisions", async () => {
		const fetcher = vi
			.fn<typeof fetch>()
			.mockImplementationOnce(async (_url, options) => response(requestInput(options)))
			.mockResolvedValueOnce(new Response("provider-unavailable", { status: 503 }));
		await expect(createQwenRelationJudge({ env: environment, fetch: fetcher })(largeInput())).rejects.toThrow();
		expect(fetcher).toHaveBeenCalledTimes(2);
	});
});
