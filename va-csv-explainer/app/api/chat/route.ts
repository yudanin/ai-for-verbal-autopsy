import { notInToolBuild, toolBuild } from "@/app/tool-build";
import Anthropic from "@anthropic-ai/sdk";
import { NextResponse } from "next/server";
import { answerLocally } from "@/lib/explain";
import type { Dataset } from "@/lib/profile";
import { getDataset } from "@/lib/store";

export const runtime = "nodejs";

const MODEL = process.env.CLAUDE_MODEL ?? "claude-opus-5-5";
const SAMPLE_ROWS = 10;

type ChatTurn = { role: "user" | "assistant"; content: string };

const useClaude = () => Boolean(process.env.ANTHROPIC_API_KEY || process.env.ANTHROPIC_AUTH_TOKEN);

export async function POST(req: Request) {
  if (toolBuild()) return notInToolBuild();
  const { datasetId, messages } = (await req.json()) as { datasetId: string; messages: ChatTurn[] };
  const dataset = getDataset(datasetId);
  if (!dataset) {
    return NextResponse.json({ error: "Dataset not found - the server may have restarted. Upload the file again." }, { status: 404 });
  }
  const question = messages[messages.length - 1]?.content ?? "";

  if (!useClaude()) {
    return NextResponse.json({ reply: answerLocally(dataset, question), source: "rules" });
  }

  try {
    return NextResponse.json({ reply: await askClaude(dataset, messages), source: "claude" });
  } catch (err) {
    console.error("Claude request failed", err);
    const reason =
      err instanceof Anthropic.AuthenticationError
        ? "the API key was rejected"
        : err instanceof Anthropic.RateLimitError
          ? "the API rate limit was hit"
          : err instanceof Anthropic.APIConnectionError
            ? "the API could not be reached"
            : "the API returned an error";
    return NextResponse.json({
      reply: `_Claude is unavailable (${reason}); answering from local rules instead._\n\n${answerLocally(dataset, question)}`,
      source: "rules",
    });
  }
}

const client = new Anthropic();

async function askClaude(dataset: Dataset, messages: ChatTurn[]) {
  const response = await client.beta.messages.create({
    model: MODEL,
    max_tokens: 16000,
    betas: ["server-side-fallback-2026-07-01"],
    fallbacks: "default",
    output_config: { effort: "medium" },
    system: [
      { type: "text", text: SYSTEM_PROMPT },
      // Dataset context is identical for every question about this file, so cache it.
      { type: "text", text: datasetContext(dataset), cache_control: { type: "ephemeral" } },
    ],
    messages,
  });

  if (response.stop_reason === "refusal") {
    return "_The model declined to answer this question. Try rephrasing it._";
  }
  return response.content
    .filter((b) => b.type === "text")
    .map((b) => b.text)
    .join("\n");
}

const SYSTEM_PROMPT = `You help a university research team and their professor understand verbal autopsy (VA) CSV files.
Verbal autopsy: an interviewer asks a relative of the deceased structured questions about signs and symptoms before death; the answers are used to assign a probable cause of death.
The team works with public PHMRC (Population Health Metrics Research Consortium) gold-standard VA data and the WHO 2012 VA instrument (InterVA-4 indicators).

You receive a statistical profile of the uploaded file plus a few sample rows. Answer from that context:
- Explain columns in plain language for non-specialists, and use the data dictionary entries when present.
- Quote actual numbers from the profile. If a question needs data the profile doesn't contain (e.g. a cross-tabulation), say so and suggest how the team could compute it.
- When you infer a column's meaning from its name or values rather than from the dictionary, say it is an inference.
- Use Markdown with short sections and tables where they help.`;

function datasetContext(dataset: Dataset) {
  const { profile, rows } = dataset;
  const cols = profile.columns.map((c) => c.name);
  const sample = rows.slice(0, SAMPLE_ROWS).map((r) => cols.map((c) => r[c] ?? "").join(","));
  return [
    "<dataset_profile>",
    JSON.stringify(profile),
    "</dataset_profile>",
    `<sample_rows count="${sample.length}">`,
    cols.join(","),
    ...sample,
    "</sample_rows>",
  ].join("\n");
}
