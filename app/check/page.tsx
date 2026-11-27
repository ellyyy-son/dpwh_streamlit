import type { Metadata } from "next";
import { PageHeader } from "@/components/ui";
import { CATEGORY_GROUPS, PROGRAMS, REGIONS } from "@/lib/model";
import { CheckForm } from "./CheckForm";

export const metadata: Metadata = { title: "Background Check" };

export default function CheckPage() {
  return (
    <>
      <PageHeader kicker="Background check" title="Does this project blend in?">
        <p>
          Enter a project&apos;s details and we&apos;ll run them past the same Isolation Forest model used across the
          bureau. It learned what ordinary DPWH projects look like, so it can tell you when a new one doesn&apos;t fit
          the pattern.
        </p>
      </PageHeader>
      <CheckForm regions={REGIONS} categories={CATEGORY_GROUPS} programs={PROGRAMS} />
    </>
  );
}
