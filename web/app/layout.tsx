import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import { Nav } from "@/components/Nav";
import { API, REPO } from "@/lib/site";

import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: { default: "Search Funnel", template: "%s · Search Funnel" },
  description:
    "Multi-stage product search over 1.2M Amazon products, with every stage trained and measured on its own.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}
    >
      <body className="flex min-h-full flex-col">
        <Nav />
        <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-10">{children}</main>
        <footer className="border-t border-hairline">
          <p className="mx-auto w-full max-w-6xl px-4 py-6 text-sm text-ink-2">
            {!API && (
              <>
                This is a static site with saved results. For live search,{" "}
                <a href={REPO} className="text-accent-ink underline underline-offset-2">
                  clone the repo and run it locally
                </a>
                .{" "}
              </>
            )}
            Data: Amazon Shopping Queries Dataset (ESCI), US English.
          </p>
        </footer>
      </body>
    </html>
  );
}
