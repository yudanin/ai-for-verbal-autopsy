import { addPackage, listPackages, localRequest } from "@/lib/tool";
export const runtime = "nodejs";
export const dynamic = "force-dynamic";
const fail = (e: unknown) => Response.json({ error: (e as Error).message }, { status: 400 });
export async function GET(req: Request) {
  try { localRequest(req); return Response.json(await listPackages(), { headers: { "Cache-Control": "no-store" } }); }
  catch (e) { return fail(e); }
}
export async function POST(req: Request) {
  try { localRequest(req, true); return Response.json({ name: await addPackage(await req.formData()) }); }
  catch (e) { return fail(e); }
}
