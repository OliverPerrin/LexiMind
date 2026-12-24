import Link from "next/link";
import { Icon } from "@/components/icons";

export default function NotFound() {
  return (
    <main className="page-width about-main">
      <h1>
        This chapter
        <br />
        is missing.
      </h1>
      <p>
        That book or page isn’t in this catalogue. There are plenty of other
        stories waiting on the shelf.
      </p>
      <Link href="/" prefetch={false} className="button button-primary">
        Back to discovery
        <Icon name="arrow" />
      </Link>
    </main>
  );
}
