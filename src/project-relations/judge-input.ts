import type { Clue, Excerpt, JudgeInput, Project, RelationDiagnostic } from "./types.ts";

export interface JudgeRequestPlan {
	readonly requests: readonly JudgeInput[];
	readonly diagnostics: readonly RelationDiagnostic[];
}

function size(value: unknown): number {
	return JSON.stringify(value).length;
}

function rankedExcerpts(excerpts: readonly Excerpt[], clues: readonly Clue[], project: Project): Excerpt[] {
	const unique = new Map<string, Excerpt>();
	for (const excerpt of excerpts) {
		const existing = unique.get(excerpt.excerptId);
		if (existing !== undefined && JSON.stringify(existing) !== JSON.stringify(excerpt)) {
			throw new Error(`Conflicting input excerpt ID: ${excerpt.excerptId}`);
		}
		unique.set(excerpt.excerptId, excerpt);
	}
	const terms = [project.label, project.profile.customer, project.profile.task, ...(project.profile.identifiers ?? [])]
		.filter((term): term is string => typeof term === "string" && term.trim().length > 1)
		.map((term) => term.toLocaleLowerCase());
	const kinds = new Map<string, Set<string>>();
	for (const clue of clues) {
		const values = kinds.get(clue.excerptId) ?? new Set<string>();
		values.add(clue.kind);
		kinds.set(clue.excerptId, values);
	}
	const priority = (excerpt: Excerpt) => {
		if (excerpt.location.viewId === "source-metadata:v1") return -1;
		const text = excerpt.text.toLocaleLowerCase();
		return terms.filter((term) => text.includes(term)).length * 10 + (kinds.get(excerpt.excerptId)?.size ?? 0);
	};
	return [...unique.values()].sort((left, right) => priority(right) - priority(left));
}

function selectEvidence(
	excerpts: readonly Excerpt[],
	clues: readonly Clue[],
	project: Project,
	budget: number,
): { excerpts: Excerpt[]; clues: Clue[] } {
	const ranked = rankedExcerpts(excerpts, clues, project);
	const selected: { excerpts: Excerpt[]; clues: Clue[] } = { excerpts: [], clues: [] };
	const used = new Set<string>();
	const resources = new Set(ranked.map((excerpt) => excerpt.resourceId));
	const append = (excerpt: Excerpt, limit: number): boolean => {
		if (used.has(excerpt.excerptId)) return true;
		if (size({ ...selected, excerpts: [...selected.excerpts, excerpt] }) > limit) return false;
		selected.excerpts.push(excerpt);
		used.add(excerpt.excerptId);
		return true;
	};
	for (const resourceId of resources) {
		const content = ranked.filter(
			(excerpt) => excerpt.resourceId === resourceId && excerpt.location.viewId !== "source-metadata:v1",
		);
		const candidates = content.length > 0 ? content : ranked.filter((excerpt) => excerpt.resourceId === resourceId);
		if (!candidates.some((excerpt) => append(excerpt, budget))) {
			throw new RangeError(`No complete evidence excerpt fits the request budget for resource ${resourceId}`);
		}
	}
	for (const excerpt of ranked) append(excerpt, Math.floor(budget * 0.8));
	const seenClues = new Set<string>();
	for (const clue of clues) {
		if (!used.has(clue.excerptId)) continue;
		const key = JSON.stringify(clue);
		if (seenClues.has(key)) continue;
		seenClues.add(key);
		if (size({ ...selected, clues: [...selected.clues, clue] }) <= budget) selected.clues.push(clue);
	}
	return selected;
}

export function planJudgeRequests(input: JudgeInput, maxInputCharacters: number): JudgeRequestPlan {
	const originalCharacters = size(input);
	if (originalCharacters <= maxInputCharacters) return { requests: [input], diagnostics: [] };
	const base = { project: input.project, anchorExcerpts: [], anchorClues: [], candidates: [] };
	const available = maxInputCharacters - size(base) - 2048;
	if (available < 1024 || input.candidates.length === 0) {
		throw new RangeError(
			`Relation input exceeds configured character limit: ${originalCharacters} > ${maxInputCharacters}`,
		);
	}
	const anchorBudget = Math.min(12_000, Math.floor(available * 0.25));
	const candidateBudget = Math.min(
		12_000,
		Math.floor((available - anchorBudget) / Math.min(4, input.candidates.length)),
	);
	const anchors = selectEvidence(input.anchorExcerpts, input.anchorClues, input.project, anchorBudget);
	const candidates = input.candidates.map((candidate) => ({
		resource: candidate.resource,
		...selectEvidence(candidate.excerpts, candidate.clues, input.project, candidateBudget),
	}));
	const requests: JudgeInput[] = [];
	let current: JudgeInput = {
		project: input.project,
		anchorExcerpts: anchors.excerpts,
		anchorClues: anchors.clues,
		candidates: [],
	};
	for (const candidate of candidates) {
		const next = { ...current, candidates: [...current.candidates, candidate] };
		if (size(next) > maxInputCharacters || current.candidates.length === 4) {
			if (current.candidates.length > 0) requests.push(current);
			current = { ...current, candidates: [candidate] };
		} else current = next;
		if (size(current) > maxInputCharacters) {
			throw new RangeError(
				`Relation request exceeds configured character limit for ${candidate.resource.resourceId}`,
			);
		}
	}
	if (current.candidates.length > 0) requests.push(current);
	const retained = new Set(
		requests
			.flatMap((request) => [
				...request.anchorExcerpts,
				...request.candidates.flatMap((candidate) => candidate.excerpts),
			])
			.map((excerpt) => excerpt.excerptId),
	);
	return {
		requests,
		diagnostics: [
			{
				code: "relation-input-budgeted",
				severity: "warning",
				message: JSON.stringify({
					originalCharacters,
					maxInputCharacters,
					requests: requests.length,
					largestRequestCharacters: Math.max(...requests.map(size)),
					originalExcerpts:
						input.anchorExcerpts.length +
						input.candidates.reduce((sum, candidate) => sum + candidate.excerpts.length, 0),
					retainedExcerpts: retained.size,
					selection:
						"whole original excerpts; at most four candidates per request; no source text or identities rewritten",
				}),
			},
		],
	};
}
