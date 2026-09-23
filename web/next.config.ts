import type { NextConfig } from "next";

// Static export: the Vercel site is plain HTML/JS + JSON files, no server.
const nextConfig: NextConfig = {
  output: "export",
};

export default nextConfig;
