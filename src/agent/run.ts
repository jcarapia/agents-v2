import "dotenv/config";
import { generateText, type ModelMessage } from "ai";
import { openai } from "@ai-sdk/openai";
import { tools } from "./tools";
import { executeTool } from "./executeTools";
import { getTracer, Laminar } from "@lmnr-ai/lmnr";

import { SYSTEM_PROMPT } from "./system/prompt";
import type { AgentCallbacks } from "../types";

const MODEL_NAME = "gpt-6-luna";

Laminar.initialize();

export const runAgent = async (
	userMessage: string,
	conversationHistory: ModelMessage[],
	callbacks: AgentCallbacks,
) => {
	const { text } = await generateText({
		model: openai(MODEL_NAME),
		prompt: userMessage,
		system: SYSTEM_PROMPT,
		tools,
		experimental_telemetry: {
			isEnabled: true,
			tracer: getTracer(),
		},
	});

	await Laminar.flush();
	console.log(text);

	// toolCalls.forEach(async (tc) => {
	// 	console.log(await executeTool(tc.toolName, tc.input));
	// });
};

runAgent("hello, how r you?");
