import type { CapacitorConfig } from "@capacitor/cli";

const config: CapacitorConfig = {
  appId: "com.ayusetu.app",
  appName: "AYUSETU",
  webDir: "dist",
  server: {
    url: "https://ayusetu-deploy.vercel.app",
    cleartext: false,
  },
};

export default config;
