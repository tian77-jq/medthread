import type { NextConfig } from 'next';

const nextConfig: NextConfig = {
  // The deterministic engine is plain TypeScript with no native deps.
  poweredByHeader: false,
};

export default nextConfig;
