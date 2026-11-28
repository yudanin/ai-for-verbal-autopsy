import { notInToolBuild, toolBuild } from "@/app/tool-build";
import { configuration, localRequest, startJob } from "@/lib/pipeline";
export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export async function GET(req: Request) {
  if (toolBuild()) return notInToolBuild();
  try { localRequest(req); return Response.json(await configuration()); }
  catch (e) { return Response.json({ error: (e as Error).message }, { status: 400 }); }
}
export async function POST(req: Request) {
  if (toolBuild()) return notInToolBuild();
  try {
    localRequest(req, true);
    if (Number(req.headers.get("content-length") || 0) > 125 * 1024 * 1024) return Response.json({ error: "Upload exceeds 125 MB." }, { status: 413 });
    return Response.json(await startJob(await req.formData()), { status: 202 });
  } catch (e) { return Response.json({ error: (e as Error).message }, { status: 400 }); }
}
