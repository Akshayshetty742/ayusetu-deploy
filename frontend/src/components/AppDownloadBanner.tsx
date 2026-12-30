import { useMemo } from "react";
import { Capacitor } from "@capacitor/core";
import { Download, Smartphone } from "lucide-react";
import { QRCodeSVG } from "qrcode.react";

const APK_DOWNLOAD_URL =
  "https://github.com/Akshayshetty742/ayusetu-deploy/releases/download/latest/AYUSETU-debug.apk";

function isRunningInstalledApp(): boolean {
  if (typeof window === "undefined") {
    return false;
  }
  if (Capacitor.isNativePlatform()) {
    return true;
  }
  const standaloneMedia = window.matchMedia?.("(display-mode: standalone)").matches ?? false;
  const iosStandalone = Boolean((window.navigator as { standalone?: boolean }).standalone);
  return standaloneMedia || iosStandalone;
}

export function AppDownloadBanner() {
  const isInstalled = useMemo(() => isRunningInstalledApp(), []);

  if (isInstalled) {
    return null;
  }

  return (
    <div className="mt-6">
      {/* Mobile: clean full-width Download Android App button */}
      <a
        href={APK_DOWNLOAD_URL}
        download="AYUSETU-debug.apk"
        className="flex md:hidden w-full items-center justify-center gap-2.5 rounded-xl border border-teal-400/30 bg-[#0f172a] px-4 py-3 text-sm font-semibold text-teal-200 transition hover:border-teal-300/50 hover:bg-[#162136]"
      >
        <Smartphone className="h-4 w-4 text-teal-400 shrink-0" />
        <span>Download Android App (.apk)</span>
        <Download className="h-4 w-4 text-teal-400 shrink-0" />
      </a>

      {/* Desktop: compact QR code + direct APK link */}
      <div className="hidden md:flex items-center gap-4 rounded-2xl border border-white/[0.08] bg-[#0f172a]/90 p-3.5 shadow-sm">
        <div className="shrink-0 rounded-xl bg-white p-2 ring-1 ring-teal-400/20">
          <QRCodeSVG
            value={APK_DOWNLOAD_URL}
            size={76}
            level="M"
            bgColor="#ffffff"
            fgColor="#0f172a"
            aria-label="QR code to download AYUSETU Android APK"
          />
        </div>
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-white">
            <Smartphone className="h-3.5 w-3.5 text-teal-400 shrink-0" />
            <span>Scan to install on Android</span>
          </div>
          <p className="mt-1 text-[11px] leading-relaxed text-slate-400">
            Point your phone camera at the QR code to download the APK directly.
          </p>
          <a
            href={APK_DOWNLOAD_URL}
            download="AYUSETU-debug.apk"
            className="mt-2 inline-flex items-center gap-1.5 text-[11px] font-semibold text-teal-400 transition hover:text-teal-300"
          >
            <Download className="h-3.5 w-3.5" />
            <span>Direct Download (.apk)</span>
          </a>
        </div>
      </div>
    </div>
  );
}
