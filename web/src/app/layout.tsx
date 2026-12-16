import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";
import { I18nProvider } from "@/lib/i18n";
import { TitleBar } from "@/components/TitleBar";
import { ThemeBoot } from "@/components/ThemeBoot";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "Suiren Translate",
  description: "Frontend antrean terjemahan manga",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="id"
      data-theme="night"
      className={`${geistSans.variable} ${geistMono.variable} h-full antialiased dark`}
    >
      <head>
        {/* Apply the saved theme before first paint (no light-flash on reload). */}
        <script
          dangerouslySetInnerHTML={{
            __html:
              "try{var t=localStorage.getItem('suiren.theme')||'night';document.documentElement.dataset.theme=t;document.documentElement.classList.toggle('dark',['night','glassy','synth'].indexOf(t)>-1);}catch(e){}",
          }}
        />
      </head>
      <body className="h-dvh flex flex-col overflow-hidden"><ThemeBoot /><TitleBar /><I18nProvider>{children}</I18nProvider></body>
    </html>
  );
}
