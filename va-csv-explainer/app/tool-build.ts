// The inference tool's build (VA_TOOL_BUILD=1, set in its container): only /tool is served. The
// CSV explainer and its Claude chat, and the developer pipeline page, are left out (design item 20).
export const toolBuild = () => process.env.VA_TOOL_BUILD === "1";
export const notInToolBuild = () =>
  Response.json({ error: "Not part of the inference tool." }, { status: 404 });
