import Link from "next/link";
import { Empty } from "@/components/ui";

export default function NotFound() {
  return (
    <div className="sheet mx-auto max-w-xl p-6">
      <Empty title="Case not found.">
        This file may have been misplaced, or it never existed.{" "}
        <Link href="/projects">Search the cabinet</Link> instead.
      </Empty>
    </div>
  );
}
