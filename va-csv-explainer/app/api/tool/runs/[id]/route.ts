import { deleteRun, localRequest, runDetail, startRun } from "@/lib/tool";
export const runtime = "nodejs";
export const dynamic = "force-dynamic";
type Ctx = { params: Promise<{ id: string }> };
const fail = (e: unknown) => Response.json({ error: (e as Error).message }, { status: 400 });
export async function GET(req: Request, ctx: Ctx) {
  try { localRequest(req); return Response.json(await runDetail((await ctx.params).id), { headers: { "Cache-Control": "no-store" } }); }
  catch (e) { return fail(e); }
}
export async function POST(req: Request, ctx: Ctx) {
  try {
    localRequest(req, true);
    const body = await req.json() as { confirm?: boolean; key?: string; mode?: string };
    return Response.json(await startRun((await ctx.params).id, { confirm: !!body.confirm, key: body.key, mode: body.mode }));
  } catch (e) { return fail(e); }
}
export async function DELETE(req: Request, ctx: Ctx) {
  try { localRequest(req, true); await deleteRun((await ctx.params).id); return Response.json({ deleted: true }); }
  catch (e) { return fail(e); }
}
