"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

import { REPO } from "@/lib/site";

const PAGES = [
  ["/", "Explore"],
  ["/results", "Results"],
  ["/failures", "Failures"],
  ["/design", "Design"],
] as const;

export function Nav() {
  const path = usePathname();
  return (
    <nav className="border-b border-hairline bg-surface">
      <div className="mx-auto flex w-full max-w-6xl flex-wrap items-center gap-x-6 gap-y-1 px-4 py-3 text-sm">
        <Link href="/" className="font-semibold">
          Search Funnel
        </Link>
        {PAGES.map(([href, name]) => (
          <Link
            key={href}
            href={href}
            aria-current={path === href ? "page" : undefined}
            className="text-ink-2 hover:text-ink aria-[current=page]:text-ink aria-[current=page]:underline aria-[current=page]:underline-offset-4"
          >
            {name}
          </Link>
        ))}
        <a href={REPO} className="text-ink-2 hover:text-ink sm:ml-auto">
          Code on GitHub
        </a>
      </div>
    </nav>
  );
}
