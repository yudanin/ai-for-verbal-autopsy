import Link from "next/link";

export const metadata = {
  title: "VA cause-of-death tool",
  description: "Assign causes of death to adult verbal autopsies with a checked model package.",
};

export default function ToolLayout({ children }: { children: React.ReactNode }) {
  return (
    <div className="tool">
      <header className="tool-header">
        <span className="tool-title">VA cause-of-death tool</span>
        <nav>
          <Link href="/tool">New run</Link>
          <Link href="/tool/runs">Results</Link>
          <Link href="/tool/models">Models</Link>
        </nav>
      </header>
      <main className="tool-main">{children}</main>
      <footer className="tool-footer">
        For mortality surveillance and research, not for certifying an individual death. Runs on
        this computer; results stay in your va-tool folder.
      </footer>
    </div>
  );
}
