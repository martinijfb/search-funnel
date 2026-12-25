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
    <nav className="border-b border-hairline" aria-label="Pages">
      <div className="wrap flex flex-wrap items-center gap-x-7 gap-y-1 py-3.5 text-sm">
        <Link href="/" className="flex items-center gap-2 text-base font-semibold max-sm:-order-2 max-sm:basis-[calc(100%-6rem)]">
          <svg width="18" height="16" viewBox="0 0 18 16" fill="var(--accent)" aria-hidden="true">
            <rect width="18" height="3.5" rx="1.75" />
            <rect x="3.5" y="6.25" width="11" height="3.5" rx="1.75" />
            <rect x="6.75" y="12.5" width="4.5" height="3.5" rx="1.75" />
          </svg>
          Search Funnel
        </Link>
        {PAGES.map(([href, name]) => (
          <Link
            key={href}
            href={href}
            aria-current={path === href ? "page" : undefined}
            className="py-1 text-ink-2 hover:text-ink aria-[current=page]:font-semibold aria-[current=page]:text-ink"
          >
            {name}
          </Link>
        ))}
        <a href={REPO} className="py-1 text-ink-2 hover:text-ink max-sm:-order-1 sm:ml-auto">
          GitHub
        </a>
      </div>
    </nav>
  );
}
