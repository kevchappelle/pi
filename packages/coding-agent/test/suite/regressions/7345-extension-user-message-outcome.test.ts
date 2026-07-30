import type { AgentTool, StreamFn } from "@earendil-works/pi-agent-core";
import {
	type AssistantMessage,
	createAssistantMessageEventStream,
	fauxAssistantMessage,
	fauxToolCall,
} from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { afterEach, describe, expect, it, vi } from "vitest";
import { createHarness, getUserTexts, type Harness, type HarnessOptions } from "../harness.ts";

interface HostError {
	event: string;
	error: string;
}

function createDeferred(): {
	promise: Promise<void>;
	resolve: () => void;
	reject: (reason: unknown) => void;
} {
	let resolve!: () => void;
	let reject!: (reason: unknown) => void;
	const promise = new Promise<void>((resolvePromise, rejectPromise) => {
		resolve = resolvePromise;
		reject = rejectPromise;
	});
	return { promise, resolve, reject };
}

function createUsage(totalTokens: number) {
	return {
		input: totalTokens,
		output: 0,
		cacheRead: 0,
		cacheWrite: 0,
		totalTokens,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
	};
}

function seedPrePromptCompaction(harness: Harness): void {
	const now = Date.now();
	const model = harness.getModel();
	harness.sessionManager.appendMessage({
		role: "user",
		content: [{ type: "text", text: "previous prompt" }],
		timestamp: now - 1000,
	});
	const assistant: AssistantMessage = {
		...fauxAssistantMessage("previous response", { stopReason: "length", timestamp: now - 500 }),
		api: model.api,
		provider: model.provider,
		model: model.id,
		usage: createUsage(model.contextWindow),
	};
	harness.sessionManager.appendMessage(assistant);
	harness.session.agent.state.messages = harness.sessionManager.buildSessionContext().messages;
}

function useScriptedStream(harness: Harness, script: AssistantMessage[]): void {
	let index = 0;
	const streamFunction: StreamFn = (model) => {
		const message = script[index] ?? script[script.length - 1]!;
		index++;
		const stream = createAssistantMessageEventStream();
		queueMicrotask(() => {
			const response = { ...message, api: model.api, provider: model.provider, model: model.id };
			if (response.stopReason === "pending") {
				const error: AssistantMessage = {
					...response,
					stopReason: "error",
					errorMessage: "Scripted response ended without a stop reason",
				};
				stream.push({ type: "error", reason: "error", error });
			} else if (response.stopReason === "error" || response.stopReason === "aborted") {
				stream.push({ type: "error", reason: response.stopReason, error: response });
			} else {
				stream.push({ type: "done", reason: response.stopReason, message: response });
			}
		});
		return stream;
	};
	harness.session.agent.streamFunction = streamFunction;
}

async function createApiHarness(options: HarnessOptions = {}): Promise<{
	harness: Harness;
	pi: ExtensionAPI;
	hostErrors: HostError[];
}> {
	let extensionApi: ExtensionAPI | undefined;
	const harness = await createHarness({
		...options,
		extensionFactories: [
			...(options.extensionFactories ?? []),
			(pi) => {
				extensionApi = pi;
			},
		],
	});
	const hostErrors: HostError[] = [];
	await harness.session.bindExtensions({
		onError: (error) => hostErrors.push({ event: error.event, error: error.error }),
	});
	if (!extensionApi) {
		throw new Error("Extension API was not captured");
	}
	return { harness, pi: extensionApi, hostErrors };
}

async function createBusyHarness(deliverAs: "steer" | "followUp"): Promise<{
	harness: Harness;
	pi: ExtensionAPI;
	release: () => void;
	run: Promise<void>;
}> {
	const toolGate = createDeferred();
	const waitTool: AgentTool = {
		name: "wait",
		label: "Wait",
		description: "Wait for release",
		parameters: Type.Object({}),
		execute: async () => {
			await toolGate.promise;
			return { content: [{ type: "text", text: "released" }], details: {} };
		},
	};
	const { harness, pi } = await createApiHarness({ tools: [waitTool] });
	harness.setResponses(
		deliverAs === "steer"
			? [fauxAssistantMessage(fauxToolCall("wait", {}), { stopReason: "toolUse" }), fauxAssistantMessage("steered")]
			: [
					fauxAssistantMessage(fauxToolCall("wait", {}), { stopReason: "toolUse" }),
					fauxAssistantMessage("original complete"),
					fauxAssistantMessage("follow-up complete"),
				],
	);
	const toolStarted = new Promise<void>((resolve) => {
		const unsubscribe = harness.session.subscribe((event) => {
			if (event.type === "tool_execution_start" && event.toolName === "wait") {
				unsubscribe();
				resolve();
			}
		});
	});
	const run = harness.session.prompt("start");
	await toolStarted;
	return { harness, pi, release: toolGate.resolve, run };
}

describe.sequential("#7345 extension user-message submission outcome", () => {
	const harnesses: Harness[] = [];

	afterEach(() => {
		vi.useRealTimers();
		vi.restoreAllMocks();
		while (harnesses.length > 0) {
			harnesses.pop()?.cleanup();
		}
	});

	it("preserves legacy void return and reports rejection through the host", async () => {
		const { harness, pi, hostErrors } = await createApiHarness({ withConfiguredAuth: false });
		harnesses.push(harness);

		expect(pi.sendUserMessage("legacy")).toBeUndefined();
		await vi.waitFor(() => expect(hostErrors).toHaveLength(1));

		expect(hostErrors[0]).toMatchObject({ event: "send_user_message" });
		expect(hostErrors[0]?.error).toContain("No API key found");
	});

	it("resolves an idle submission after its logical run settles", async () => {
		const { harness, pi, hostErrors } = await createApiHarness();
		harnesses.push(harness);
		harness.setResponses([fauxAssistantMessage("done")]);

		await expect(pi.submitUserMessage("idle submission")).resolves.toBeUndefined();

		expect(getUserTexts(harness)).toEqual(["idle submission"]);
		expect(harness.eventsOfType("agent_settled")).toHaveLength(1);
		expect(hostErrors).toEqual([]);
	});

	it.each(["followUp", "steer"] as const)(
		"resolves busy %s submission when the selected queue accepts it",
		async (deliverAs) => {
			const busy = await createBusyHarness(deliverAs);
			const { harness, pi, release, run } = busy;
			harnesses.push(harness);

			await expect(pi.submitUserMessage(`queued ${deliverAs}`, { deliverAs })).resolves.toBeUndefined();
			expect(harness.session.pendingMessageCount).toBe(1);
			expect(getUserTexts(harness)).toEqual(["start"]);

			release();
			await run;
			expect(getUserTexts(harness)).toContain(`queued ${deliverAs}`);
		},
	);

	it.each(["model", "authentication"] as const)("rejects a missing %s with the original error", async (kind) => {
		const { harness, pi, hostErrors } = await createApiHarness({ withConfiguredAuth: kind !== "authentication" });
		harnesses.push(harness);
		if (kind === "model") {
			harness.session.agent.state.model = undefined as never;
		}

		const submission = pi.submitUserMessage(`missing ${kind}`);
		const error = await submission.catch((reason: unknown) => reason);

		expect(error).toBeInstanceOf(Error);
		expect((error as Error).message).toContain(kind === "model" ? "No model selected" : "No API key found");
		await vi.waitFor(() => expect(hostErrors).toHaveLength(1));
		expect(hostErrors[0]?.error).toBe((error as Error).message);
	});

	it("treats input handled by an extension as a successful submission", async () => {
		const { harness, pi, hostErrors } = await createApiHarness({
			extensionFactories: [
				(extension) => {
					extension.on("input", (event) =>
						event.source === "extension" ? { action: "handled" } : { action: "continue" },
					);
				},
			],
		});
		harnesses.push(harness);

		await expect(pi.submitUserMessage("handled")).resolves.toBeUndefined();
		expect(harness.session.messages).toEqual([]);
		expect(harness.eventsOfType("agent_settled")).toEqual([]);
		expect(hostErrors).toEqual([]);
	});

	it("waits through slow pre-prompt compaction without timeout semantics", async () => {
		vi.useFakeTimers();
		const compactionGate = createDeferred();
		const compactionStarted = createDeferred();
		const { harness, pi } = await createApiHarness({
			models: [{ id: "faux-1", contextWindow: 100, maxTokens: 100 }],
			settings: { compaction: { enabled: true, keepRecentTokens: 1, reserveTokens: 0 } },
			extensionFactories: [
				(extension) => {
					extension.on("session_before_compact", async (event) => {
						compactionStarted.resolve();
						await compactionGate.promise;
						return {
							compaction: {
								summary: "slow summary",
								firstKeptEntryId: event.preparation.firstKeptEntryId,
								tokensBefore: event.preparation.tokensBefore,
							},
						};
					});
				},
			],
		});
		harnesses.push(harness);
		seedPrePromptCompaction(harness);
		harness.setResponses([fauxAssistantMessage("continued")]);
		let settled = false;

		const submission = pi.submitUserMessage("after slow compaction").finally(() => {
			settled = true;
		});
		await compactionStarted.promise;
		await vi.advanceTimersByTimeAsync(300_000);
		expect(settled).toBe(false);

		compactionGate.resolve();
		await vi.advanceTimersByTimeAsync(0);
		await expect(submission).resolves.toBeUndefined();
		expect(getUserTexts(harness)).toContain("after slow compaction");
	});

	it("continues when Pi recovers a pre-prompt compaction error", async () => {
		const { harness, pi, hostErrors } = await createApiHarness({
			models: [{ id: "faux-1", contextWindow: 100, maxTokens: 100 }],
			settings: {
				compaction: { enabled: true, keepRecentTokens: 1, reserveTokens: 0 },
				retry: { enabled: false },
			},
		});
		harnesses.push(harness);
		seedPrePromptCompaction(harness);
		useScriptedStream(harness, [
			fauxAssistantMessage("", { stopReason: "error", errorMessage: "summary failed" }),
			fauxAssistantMessage("prompt continued"),
		]);

		await expect(pi.submitUserMessage("continue after compaction error")).resolves.toBeUndefined();

		expect(harness.eventsOfType("compaction_end").at(-1)?.errorMessage).toContain("summary failed");
		expect(getUserTexts(harness)).toContain("continue after compaction error");
		expect(hostErrors).toEqual([]);
	});

	it("keeps a rejection after message start correlated to that submission", async () => {
		const { harness, pi, hostErrors } = await createApiHarness();
		harnesses.push(harness);
		harness.setResponses([fauxAssistantMessage("started")]);
		const originalSendUserMessage = harness.session.sendUserMessage.bind(harness.session);
		const failure = new Error("failed after activation");
		let sawMessageStart = false;
		harness.session.subscribe((event) => {
			if (event.type === "message_start" && event.message.role === "user") {
				sawMessageStart = true;
			}
		});
		vi.spyOn(harness.session, "sendUserMessage").mockImplementation(async (content, options) => {
			await originalSendUserMessage(content, options);
			throw failure;
		});

		const observed = await pi.submitUserMessage("activated").catch((error: unknown) => error);

		expect(observed).toBe(failure);
		expect(sawMessageStart).toBe(true);
		await vi.waitFor(() => expect(hostErrors).toHaveLength(1));
		expect(hostErrors[0]?.error).toBe(failure.message);
	});

	it("preserves exact per-call correlation across concurrent submissions", async () => {
		const { harness, pi, hostErrors } = await createApiHarness();
		harnesses.push(harness);
		const first = createDeferred();
		const second = createDeferred();
		const firstFailure = new Error("first failed");
		vi.spyOn(harness.session, "sendUserMessage").mockImplementation((content) =>
			content === "first" ? first.promise : second.promise,
		);

		const firstSubmission = pi.submitUserMessage("first");
		const secondSubmission = pi.submitUserMessage("second");
		expect(firstSubmission).toBe(first.promise);
		expect(secondSubmission).toBe(second.promise);

		second.resolve();
		await expect(secondSubmission).resolves.toBeUndefined();
		first.reject(firstFailure);
		await expect(firstSubmission).rejects.toBe(firstFailure);
		await vi.waitFor(() => expect(hostErrors).toHaveLength(1));
		expect(hostErrors[0]?.error).toBe(firstFailure.message);
	});

	it("does not emit unhandledRejection when the returned promise is ignored", async () => {
		const { harness, pi, hostErrors } = await createApiHarness({ withConfiguredAuth: false });
		harnesses.push(harness);
		const unhandled: unknown[] = [];
		const onUnhandled = (reason: unknown) => unhandled.push(reason);
		process.on("unhandledRejection", onUnhandled);
		try {
			void pi.submitUserMessage("ignored");
			await vi.waitFor(() => expect(hostErrors).toHaveLength(1));
			await new Promise((resolve) => setTimeout(resolve, 10));
			expect(unhandled).toEqual([]);
			expect(hostErrors).toHaveLength(1);
		} finally {
			process.off("unhandledRejection", onUnhandled);
		}
	});

	it("keeps host error reporting when the extension awaits and catches rejection", async () => {
		const { harness, pi, hostErrors } = await createApiHarness({ withConfiguredAuth: false });
		harnesses.push(harness);

		const caught = await pi.submitUserMessage("caught").catch((error: unknown) => error);

		expect(caught).toBeInstanceOf(Error);
		await vi.waitFor(() => expect(hostErrors).toHaveLength(1));
		expect(hostErrors[0]?.error).toBe((caught as Error).message);
	});
});
