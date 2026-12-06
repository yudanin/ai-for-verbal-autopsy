import { localRequest, resultFile } from "@/lib/tool";
export const runtime = "nodejs";
export const dynamic = "force-dynamic";
const types: Record<string, string> = { csv: "text/csv; charset=utf-8", json: "application/json", html: "text/html; charset=utf-8" };
export async function GET(req: Request, ctx: { params: Promise<{ id: string; name: string }> }) {
  try {
    localRequest(req);
    const { id, name } = await ctx.params;
    const body = await resultFile(id, name);
    const inline = new URL(req.url).searchParams.has("view") && name.endsWith(".html");
    return new Response(new Uint8Array(body), { headers: {
      "Content-Type": types[name.split(".").pop() || ""] || "application/octet-stream",
      "Content-Disposition": `${inline ? "inline" : "attachment"}; filename="${name}"`,
      "Cache-Control": "no-store",
      // The report loads nothing from outside and runs no script.
      "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'",
    } });
  } catch (e) { return Response.json({ error: (e as Error).message }, { status: 400 }); }
}
