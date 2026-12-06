import { localRequest, templateFile } from "@/lib/tool";
export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export async function GET(req: Request, ctx: { params: Promise<{ name: string; file: string }> }) {
  try {
    localRequest(req);
    const { name, file } = await ctx.params;
    const body = await templateFile(decodeURIComponent(name), decodeURIComponent(file));
    const type = file.endsWith(".csv") ? "text/csv; charset=utf-8" : "text/markdown; charset=utf-8";
    return new Response(new Uint8Array(body), { headers: {
      "Content-Type": type, "Content-Disposition": `attachment; filename="${file}"`, "Cache-Control": "no-store",
    } });
  } catch (e) { return Response.json({ error: (e as Error).message }, { status: 400 }); }
}
