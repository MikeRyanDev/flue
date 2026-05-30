import { fauxAssistantMessage, fauxText, fauxToolCall, type Model, registerFauxProvider } from '@earendil-works/pi-ai';
import { Hono } from 'hono';
import { describe, expect, it } from 'vitest';
import { createAgent } from '../src/agent-definition.ts';
import { flue } from '../src/app.ts';
import {
	configureFlueRuntime,
	createDirectAgentHandler,
	createFlueContext,
	createRunSubscriberRegistry,
	InMemoryDispatchQueue,
	InMemoryRunRegistry,
	InMemoryRunStore,
	InMemorySessionStore,
} from '../src/internal.ts';
import type { DirectAgentToolDeclaration, FlueEvent, FlueHarness, FlueSession, SessionData, SessionEnv, SessionStore } from '../src/types.ts';

type PromptRecord = { session: string; message: string; tools?: DirectAgentToolDeclaration[] };

describe('direct attached agent delivery', () => {
	it('routes direct HTTP through init and the default session without dispatch', async () => {
		const initCalls: string[] = [];
		const prompts: PromptRecord[] = [];
		const dispatches: unknown[] = [];

		const agent = createAgent(({ id, payload }) => {
			initCalls.push(`${id}:${String(payload)}`);
			return { model: false };
		});
		const initialize = (id: string, runId: string | undefined, payload: unknown, req: Request) => {
			const ctx = createTestContext(id, runId, payload, req);
			ctx.initializeCreatedAgent = async (created, agentPayload) => {
				await created.initialize({ id: ctx.id, env: {}, payload: agentPayload });
				return fakeHarness(prompts);
			};
			return ctx;
		};

		configureFlueRuntime({
			target: 'node',
			manifest: {
				agents: [{ name: 'assistant', transports: { http: true }, created: true }],
			},
			handlers: { assistant: createDirectAgentHandler(agent) },
			dispatchQueue: new InMemoryDispatchQueue({
				process(input) {
					dispatches.push(input);
				},
			}),
			createContext: initialize,
			runStore: new InMemoryRunStore(),
			runRegistry: new InMemoryRunRegistry(),
			runSubscribers: createRunSubscriberRegistry(),
		});

		const app = new Hono();
		app.route('/', flue());

		const res = await app.fetch(
			new Request('http://localhost/agents/assistant/inst-1', {
				method: 'POST',
				headers: { 'content-type': 'application/json' },
				body: JSON.stringify({ message: 'hello' }),
			}),
		);

		expect(res.status).toBe(200);
		expect((await res.json()) as unknown).toEqual({ result: { text: 'reply:hello', usage: {}, model: { provider: 'test-provider', id: 'test' } } });
		expect(res.headers.get('x-flue-run-id')).toBeNull();
		expect(initCalls).toEqual(['inst-1:undefined']);
		expect(prompts).toEqual([{ session: 'default', message: 'hello' }]);
		expect(dispatches).toEqual([]);
	});

	it('preserves agent JSON bodies after exported route middleware reads them', async () => {
		const prompts: PromptRecord[] = [];
		let verifiedBody = '';
		configureFlueRuntime({
			target: 'node',
			manifest: { agents: [{ name: 'assistant', transports: { http: true }, created: true }] },
			handlers: { assistant: createDirectAgentHandler(createAgent(() => ({ model: false }))) },
			agentRouteMiddleware: {
				assistant: async (c, next) => {
					verifiedBody = await c.req.text();
					await next();
				},
			},
			createContext: createFakeContext(prompts),
		});
		const app = new Hono();
		app.route('/', flue());
		const rawBody = JSON.stringify({ message: 'signed' });
		const response = await app.fetch(new Request('http://localhost/agents/assistant/inst-1', {
			method: 'POST',
			headers: { 'content-type': 'application/json' },
			body: rawBody,
		}));

		expect(response.status).toBe(200);
		expect(verifiedBody).toBe(rawBody);
		expect(prompts).toEqual([{ session: 'default', message: 'signed' }]);
	});

	it('documents the attached message/session body and attached SSE response', async () => {
		configureFlueRuntime({
			target: 'node',
			manifest: {
				agents: [{ name: 'assistant', transports: { http: true }, created: true }],
			},
			handlers: { assistant: createDirectAgentHandler(createAgent(() => ({ model: false }))) },
			createContext: createFakeContext([]),
		});

		const app = new Hono();
		app.route('/', flue());
		const spec = (await (await app.fetch(new Request('http://localhost/openapi.json'))).json()) as {
			paths: Record<string, { post?: { requestBody?: { required?: boolean; content?: Record<string, { schema?: unknown }> }; responses?: Record<string, { content?: Record<string, unknown> }> } }>;
		};
		const operation = spec.paths['/agents/{name}/{id}']?.post;
		expect(operation?.requestBody?.required).toBe(true);
		expect(operation?.requestBody?.content?.['application/json']?.schema).toMatchObject({
			type: 'object',
			oneOf: [
				{ required: ['message'] },
				{ required: ['toolResult'] },
			],
			properties: {
				message: { type: 'string' },
				session: { type: 'string', minLength: 1, pattern: '.*\\S.*' },
				tools: {
					type: 'array',
					items: {
						type: 'object',
						required: ['name', 'description', 'parameters'],
						properties: {
							name: { type: 'string', minLength: 1 },
							description: { type: 'string', minLength: 1 },
							parameters: { type: 'object', additionalProperties: true },
							kind: { type: 'string', enum: ['client', 'deferred'] },
						},
					},
				},
				toolResult: {
					type: 'object',
					required: ['toolCallId', 'name'],
				},
			},
		});
		expect(operation?.responses?.['200']?.content?.['application/json']).toBeDefined();
		expect(operation?.responses?.['200']?.content?.['text/event-stream']).toBeDefined();
		expect(operation?.responses?.['200']?.content?.['text/event-stream']).toMatchObject({
			schema: { description: expect.stringContaining('terminal event: error frame') },
		});
	});

	it('routes direct HTTP to a supplied session', async () => {
		const prompts: PromptRecord[] = [];

		configureFlueRuntime({
			target: 'node',
			manifest: {
				agents: [{ name: 'assistant', transports: { http: true }, created: true }],
			},
			handlers: { assistant: createDirectAgentHandler(createAgent(() => ({ model: false }))) },
			createContext: createFakeContext(prompts),
			runStore: new InMemoryRunStore(),
			runRegistry: new InMemoryRunRegistry(),
			runSubscribers: createRunSubscriberRegistry(),
		});

		const app = new Hono();
		app.route('/', flue());

		const res = await app.fetch(
			new Request('http://localhost/agents/assistant/inst-1', {
				method: 'POST',
				headers: { 'content-type': 'application/json' },
				body: JSON.stringify({ message: 'hello', session: 'case:123' }),
			}),
		);

		expect(res.status).toBe(200);
		expect(prompts).toEqual([{ session: 'case:123', message: 'hello' }]);
	});

	it('keeps SSE streaming behavior for direct HTTP callers', async () => {
		configureFlueRuntime({
			target: 'node',
			manifest: {
				agents: [{ name: 'assistant', transports: { http: true }, created: true }],
			},
			handlers: { assistant: createDirectAgentHandler(createAgent(() => ({ model: false }))) },
			createContext: createFakeContext([]),
			runStore: new InMemoryRunStore(),
			runRegistry: new InMemoryRunRegistry(),
			runSubscribers: createRunSubscriberRegistry(),
		});

		const app = new Hono();
		app.route('/', flue());

		const res = await app.fetch(
			new Request('http://localhost/agents/assistant/inst-1', {
				method: 'POST',
				headers: { 'content-type': 'application/json', accept: 'text/event-stream' },
				body: JSON.stringify({ message: 'hello' }),
			}),
		);

		expect(res.status).toBe(200);
		expect(res.headers.get('content-type')).toContain('text/event-stream');
		const stream = await res.text();
		expect(stream).not.toContain('event: run_start');
		expect(stream).toContain('event: idle');
		expect(stream).toContain('"instanceId":"inst-1"');
		expect(stream).not.toContain('"runId"');
		expect(stream).not.toContain('event: run_end');
	});

	it('plumbs direct HTTP tool declarations to direct input processing', async () => {
		const prompts: PromptRecord[] = [];
		const tools: DirectAgentToolDeclaration[] = [{
			name: 'lookup',
			description: 'Look up client-visible data.',
			parameters: {
				type: 'object',
				properties: { query: { type: 'string' } },
				required: ['query'],
			},
			kind: 'client',
		}];

		configureFlueRuntime({
			target: 'node',
			manifest: {
				agents: [{ name: 'assistant', transports: { http: true }, created: true }],
			},
			handlers: { assistant: createDirectAgentHandler(createAgent(() => ({ model: false }))) },
			createContext: createFakeContext(prompts),
			runStore: new InMemoryRunStore(),
			runRegistry: new InMemoryRunRegistry(),
			runSubscribers: createRunSubscriberRegistry(),
		});

		const app = new Hono();
		app.route('/', flue());

		const res = await app.fetch(
			new Request('http://localhost/agents/assistant/inst-1', {
				method: 'POST',
				headers: { 'content-type': 'application/json' },
				body: JSON.stringify({ message: 'hello', session: 'case:123', tools }),
			}),
		);

		expect(res.status).toBe(200);
		expect(prompts).toEqual([{ session: 'case:123', message: 'hello', tools }]);
	});

	it('emits a pending event instead of executing client direct tools', async () => {
		const provider = `faux-${crypto.randomUUID()}`;
		const modelId = 'direct-tools';
		const modelSpecifier = `${provider}/${modelId}`;
		const registration = registerFauxProvider({ provider, models: [{ id: modelId }] });
		registration.setResponses([
			fauxAssistantMessage(fauxToolCall('lookup', { query: 'rain' }, { id: 'call_lookup' }), { stopReason: 'toolUse' }),
		]);
		const store = new InMemorySessionStore();
		const model = registration.getModel(modelId);
		if (!model) throw new Error('missing faux model');
		const tools = [directLookupTool('client')];

		try {
			configureFlueRuntime({
				target: 'node',
				manifest: { agents: [{ name: 'assistant', transports: { http: true }, created: true }] },
				handlers: { assistant: createDirectAgentHandler(createAgent(() => ({ model: modelSpecifier }))) },
				createContext: createModelContext(store, modelSpecifier, model),
			});

			const app = new Hono();
			app.route('/', flue());
			const res = await app.fetch(new Request('http://localhost/agents/assistant/inst-1', {
				method: 'POST',
				headers: { 'content-type': 'application/json', accept: 'text/event-stream' },
				body: JSON.stringify({ message: 'hello', session: 'case:123', tools }),
			}));

			expect(res.status).toBe(200);
			const events = parseSseEvents(await res.text());
			expect(events).toContainEqual(expect.objectContaining({
				type: 'tool_call_pending',
				toolName: 'lookup',
				toolCallId: 'call_lookup',
				args: { query: 'rain' },
				status: 'pending',
				kind: 'client',
				instanceId: 'inst-1',
				session: 'case:123',
			}));
			expect(events.some((event) => event.type === 'tool_call' && event.toolName === 'lookup')).toBe(false);
			expect(registration.state.callCount).toBe(1);
		} finally {
			registration.unregister();
		}
	});

	it('accepts structured direct tool results and resumes the same session', async () => {
		const provider = `faux-${crypto.randomUUID()}`;
		const modelId = 'direct-resume';
		const modelSpecifier = `${provider}/${modelId}`;
		const registration = registerFauxProvider({ provider, models: [{ id: modelId }] });
		registration.setResponses([
			fauxAssistantMessage(fauxToolCall('lookup', { query: 'rain' }, { id: 'call_lookup' }), { stopReason: 'toolUse' }),
			(context) => {
				const toolResult = context.messages.at(-1);
				const result = toolResult?.role === 'toolResult' && typeof toolResult.details === 'object' && toolResult.details
					? (toolResult.details as { result?: { forecast?: string } }).result
					: undefined;
				return fauxAssistantMessage(fauxText(`resumed:${result?.forecast ?? 'missing'}`));
			},
		]);
		const store = new InMemorySessionStore();
		const model = registration.getModel(modelId);
		if (!model) throw new Error('missing faux model');
		const tools = [directLookupTool('deferred')];

		try {
			configureFlueRuntime({
				target: 'node',
				manifest: { agents: [{ name: 'assistant', transports: { http: true }, created: true }] },
				handlers: { assistant: createDirectAgentHandler(createAgent(() => ({ model: modelSpecifier }))) },
				createContext: createModelContext(store, modelSpecifier, model),
			});

			const app = new Hono();
			app.route('/', flue());
			const first = await app.fetch(new Request('http://localhost/agents/assistant/inst-1', {
				method: 'POST',
				headers: { 'content-type': 'application/json' },
				body: JSON.stringify({ message: 'hello', session: 'case:123', tools }),
			}));
			expect(first.status).toBe(200);

			const resumed = await app.fetch(new Request('http://localhost/agents/assistant/inst-1', {
				method: 'POST',
				headers: { 'content-type': 'application/json' },
				body: JSON.stringify({
					session: 'case:123',
					tools,
					toolResult: {
						toolCallId: 'call_lookup',
						name: 'lookup',
						result: { forecast: 'rain' },
					},
				}),
			}));

			expect(resumed.status).toBe(200);
			expect((await resumed.json()) as unknown).toEqual({
				result: {
					text: 'resumed:rain',
					usage: expect.any(Object),
					model: { provider, id: modelId },
				},
			});
			expect(registration.state.callCount).toBe(2);
		} finally {
			registration.unregister();
		}
	});

	it('streams structured correlated errors for failed attached prompts', async () => {
		configureFlueRuntime({
			target: 'node',
			manifest: { agents: [{ name: 'assistant', transports: { http: true }, created: true }] },
			handlers: { assistant: async () => { throw new Error('do not leak'); } },
			createContext: createTestContext,
		});

		const app = new Hono();
		app.route('/', flue());
		const res = await app.fetch(new Request('http://localhost/agents/assistant/inst-1', {
			method: 'POST',
			headers: { 'content-type': 'application/json', accept: 'text/event-stream' },
			body: JSON.stringify({ message: 'hello' }),
		}));
		const stream = await res.text();
		expect(stream).toContain('event: error');
		expect(stream).toContain('"type":"error"');
		expect(stream).toContain('"instanceId":"inst-1"');
		expect(stream).toContain('"type":"internal_error"');
		expect(stream).not.toContain('do not leak');
	});

	it('rejects non-provisional direct payload shapes clearly', async () => {
		configureFlueRuntime({
			target: 'node',
			manifest: {
				agents: [{ name: 'assistant', transports: { http: true }, created: true }],
			},
			handlers: { assistant: createDirectAgentHandler(createAgent(() => ({ model: false }))) },
			createContext: createTestContext,
		});

		const app = new Hono();
		app.route('/', flue());

		const res = await app.fetch(
			new Request('http://localhost/agents/assistant/inst-1', {
				method: 'POST',
				headers: { 'content-type': 'application/json' },
				body: JSON.stringify({ text: 'wrong' }),
			}),
		);

		expect(res.status).toBe(400);
		expect((await res.json()) as unknown).toMatchObject({ error: { type: 'invalid_request' } });
	});

	it('rejects invalid direct HTTP tool declarations clearly', async () => {
		configureFlueRuntime({
			target: 'node',
			manifest: {
				agents: [{ name: 'assistant', transports: { http: true }, created: true }],
			},
			handlers: { assistant: createDirectAgentHandler(createAgent(() => ({ model: false }))) },
			createContext: createTestContext,
		});

		const app = new Hono();
		app.route('/', flue());

		const res = await app.fetch(
			new Request('http://localhost/agents/assistant/inst-1', {
				method: 'POST',
				headers: { 'content-type': 'application/json' },
				body: JSON.stringify({ message: 'hello', tools: [{ name: 'lookup', description: 'Lookup' }] }),
			}),
		);

		expect(res.status).toBe(400);
		expect((await res.json()) as unknown).toMatchObject({
			error: {
				type: 'invalid_request',
				details: expect.stringContaining('tools[0].parameters'),
			},
		});
	});

	it('passes the target instance id into created-agent sandbox factories', async () => {
		const sandboxCalls: Array<{ id: string; cwd?: string }> = [];
		const prompts: PromptRecord[] = [];
		const store = new RecordingSessionStore();

		configureFlueRuntime({
			target: 'node',
			manifest: {
				agents: [{ name: 'assistant', transports: { http: true }, created: true }],
			},
			handlers: {
				assistant: createDirectAgentHandler(createAgent(() => ({
					profile: { model: false },
					cwd: '/workspace',
					persist: store,
					sandbox: {
						async createSessionEnv(options) {
							sandboxCalls.push(options);
							return fakeEnv();
						},
					},
				}))),
			},
			createContext: createTestContext,
		});

		const app = new Hono();
		app.route('/', flue());

		const res = await app.fetch(
			new Request('http://localhost/agents/assistant/inst-1', {
				method: 'POST',
				headers: { 'content-type': 'application/json' },
				body: JSON.stringify({ message: 'hello' }),
			}),
		);

		expect(res.status).toBe(500);
		expect(sandboxCalls).toEqual([{ id: 'inst-1', cwd: '/workspace' }]);
		expect(store.loadCalls).toContain('agent-session:["inst-1","default","default"]');
		expect(prompts).toEqual([]);
	});
});

function fakeHarness(prompts: PromptRecord[]): FlueHarness {
	return {
		name: 'default',
		session: async (name?: string) => fakeSession(name ?? 'default', prompts),
		sessions: {} as never,
		shell: (() => Promise.resolve({ stdout: '', stderr: '', exitCode: 0 })) as never,
		fs: {} as never,
	};
}

function fakeSession(session: string, prompts: PromptRecord[]): FlueSession & { processDirectInput(input: { message: string; tools?: DirectAgentToolDeclaration[] }): PromiseLike<unknown> } {
	return {
		name: session,
		prompt: (() => Promise.resolve({ text: '', usage: {}, model: { provider: 'test-provider', id: 'test' } })) as never,
		processDirectInput: ({ message, tools }: { message: string; tools?: DirectAgentToolDeclaration[] }) => {
			prompts.push(tools === undefined ? { session, message } : { session, message, tools });
			return Promise.resolve({ text: `reply:${message}`, usage: {}, model: { provider: 'test-provider', id: 'test' } });
		},
		shell: (() => Promise.resolve({ stdout: '', stderr: '', exitCode: 0 })) as never,
		fs: {} as never,
		skill: (() => Promise.resolve({ text: '', usage: {}, model: { provider: 'test-provider', id: 'test' } })) as never,
		task: (() => Promise.resolve({ text: '', usage: {}, model: { provider: 'test-provider', id: 'test' } })) as never,
		compact: async () => {},
		delete: async () => {},
	};
}

function createFakeContext(prompts: PromptRecord[]) {
	return (id: string, runId: string | undefined, payload: unknown, req: Request) => {
		const ctx = createTestContext(id, runId, payload, req);
		ctx.initializeCreatedAgent = async (agent, agentPayload) => {
			await agent.initialize({ id, env: {}, payload: agentPayload });
			return fakeHarness(prompts);
		};
		return ctx;
	};
}

function createTestContext(id: string, runId: string | undefined, payload: unknown, req: Request) {
	return createFlueContext({
		id,
		runId,
		payload,
		env: {},
		req,
		agentConfig: {
			systemPrompt: '',
			skills: {},
			model: undefined,
			resolveModel: () => undefined,
		},
		createDefaultEnv: async () => ({}) as never,
		defaultStore: new InMemorySessionStore(),
	});
}

function createModelContext(store: InMemorySessionStore, modelSpecifier: string, model: Model<any>) {
	return (id: string, runId: string | undefined, payload: unknown, req: Request) =>
		createFlueContext({
			id,
			runId,
			payload,
			env: {},
			req,
			agentConfig: {
				systemPrompt: '',
				skills: {},
				model: undefined,
				resolveModel: (requested) => requested === modelSpecifier ? model : undefined,
			},
			createDefaultEnv: async () => fakeEnv(),
			defaultStore: store,
		});
}

function directLookupTool(kind: 'client' | 'deferred'): DirectAgentToolDeclaration {
	return {
		name: 'lookup',
		description: 'Look up client-visible data.',
		parameters: {
			type: 'object',
			properties: { query: { type: 'string' } },
			required: ['query'],
		},
		kind,
	};
}

function parseSseEvents(stream: string): FlueEvent[] {
	return stream
		.split('\n\n')
		.flatMap((frame) => {
			const data = frame.split('\n').find((line) => line.startsWith('data: '));
			return data ? [JSON.parse(data.slice('data: '.length)) as FlueEvent] : [];
		});
}

function fakeEnv(): SessionEnv {
	return {
		exec: async () => ({ stdout: '', stderr: '', exitCode: 0 }),
		readFile: async () => '',
		readFileBuffer: async () => new Uint8Array(),
		writeFile: async () => {},
		stat: async () => ({ isFile: true, isDirectory: false, isSymbolicLink: false, size: 0, mtime: new Date() }),
		readdir: async () => [],
		exists: async () => false,
		mkdir: async () => {},
		rm: async () => {},
		cwd: '/',
		resolvePath: (path) => path,
	};
}

class RecordingSessionStore implements SessionStore {
	readonly loadCalls: string[] = [];
	async save(_id: string, _data: SessionData): Promise<void> {}
	async load(id: string): Promise<SessionData | null> {
		this.loadCalls.push(id);
		return null;
	}
	async delete(_id: string): Promise<void> {}
}
