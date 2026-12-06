import { notInToolBuild, toolBuild } from "@/app/tool-build";
import { randomUUID } from "crypto";
import { NextResponse } from "next/server";
import { overview } from "@/lib/explain";
import { profileDataset } from "@/lib/profile";
import { saveDataset } from "@/lib/store";

export const runtime = "nodejs";

const MAX_BYTES = 100 * 1024 * 1024;

export async function POST(req: Request) {
  if (toolBuild()) return notInToolBuild();
  const form = await req.formData();
  const file = form.get("file");
  if (!(file instanceof File)) {
    return NextResponse.json({ error: "Attach a CSV file in the 'file' field." }, { status: 400 });
  }
  if (file.size > MAX_BYTES) {
    return NextResponse.json({ error: "File is larger than 100 MB." }, { status: 413 });
  }

  const { rows, profile } = profileDataset(file.name, await file.text());
  if (profile.columnCount === 0) {
    return NextResponse.json({ error: "No header row found - is this a CSV file?" }, { status: 400 });
  }

  const id = randomUUID();
  saveDataset({ id, rows, profile });
  return NextResponse.json({ datasetId: id, profile, summary: overview({ id, rows, profile }) });
}
