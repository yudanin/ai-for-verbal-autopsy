import { createRun, listRuns, localRequest } from "@/lib/tool";
export const runtime = "nodejs";
export const dynamic = "force-dynamic";
const fail = (e: unknown) => Response.json({ error: (e as Error).message }, { status: 400 });
export async function GET(req: Request) {
  try { localRequest(req); return Response.json(await listRuns(), { headers: { "Cache-Control": "no-store" } }); }
  catch (e) { return fail(e); }
}
export async function POST(req: Request) {
  try {
    localRequest(req, true);
    if (Number(req.headers.get("content-length") || 0) > 420 * 1024 * 1024) {
      return Response.json({ error: "The files are too large." }, { status: 413 });
    }
    return Response.json(await createRun(await req.formData()), { status: 201 });
  } catch (e) { return fail(e); }
}
