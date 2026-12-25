import type { Metadata } from "next";
import { Instrument_Sans } from "next/font/google";
import { Nav } from "@/components/Nav";
import { API, REPO } from "@/lib/site";

import "./globals.css";

const instrument = Instrument_Sans({ variable: "--font-instrument", subsets: ["latin"] });

export const metadata: Metadata = {
  title: { default: "Search Funnel", template: "%s | Search Funnel" },
  description:
    "Multi-stage product search over 1.2M Amazon products, with every stage trained and measured on its own.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${instrument.variable} h-full antialiased`}>
      <body className="flex min-h-full flex-col">
        <Nav />
        <main className="flex-1 pb-24">{children}</main>
        <footer className="border-t border-hairline text-ink-2">
          <div className="wrap flex flex-wrap items-baseline justify-between gap-x-10 gap-y-2 py-8 text-sm">
            <p className="max-w-2xl">
              Data: Amazon Shopping Queries Dataset (ESCI), US English.
              {!API && " This site shows saved results. To search with your own words, run it on your computer."}
            </p>
            <a href={REPO} className="link">
              Code and setup on GitHub
            </a>
          </div>
        </footer>
      </body>
    </html>
  );
}
