import { notInToolBuild, toolBuild } from "@/app/tool-build";
import { artifact, jobDetails, localRequest } from "@/lib/pipeline";
export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export async function GET(req: Request, ctx: { params: Promise<{ id: string }> }) {
  if (toolBuild()) return notInToolBuild();
  try {
    localRequest(req);
    const { id } = await ctx.params;
    const download = new URL(req.url).searchParams.get("download");
    if (download) {
      const file = await artifact(id, download);
      return new Response(new Uint8Array(file.content), { headers: {
        "Content-Type": download === "predictions" ? "text/csv" : "application/json",
        "Content-Disposition": `attachment; filename="${file.name}"`, "Cache-Control": "no-store",
      } });
    }
    return Response.json(await jobDetails(id), { headers: { "Cache-Control": "no-store" } });
  } catch (e) { return Response.json({ error: (e as Error).message }, { status: 400 }); }
}
