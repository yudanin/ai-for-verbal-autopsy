import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // The tool's container runs Next.js's standalone server: no build tools in the image.
  output: process.env.VA_TOOL_BUILD === "1" ? "standalone" : undefined,
  // The inference tool's build serves /tool only (app/tool-build.ts).
  async redirects() {
    if (process.env.VA_TOOL_BUILD !== "1") return [];
    return [
      { source: "/", destination: "/tool", permanent: false },
      { source: "/pipeline", destination: "/tool", permanent: false },
    ];
  },
  experimental: {
    agentUpgrade: "security",
  },
};

export default nextConfig;
