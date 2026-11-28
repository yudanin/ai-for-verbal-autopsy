import Link from "next/link";

export const metadata = {
  title: "Verbal Autopsy Analyzer",
  description: "Estimates the likely cause of death from a verbal autopsy questionnaire.",
};

export default function ToolLayout({ children }: { children: React.ReactNode }) {
  return (
    <div className="tool">
      <header className="tool-header">
        <div className="tool-brand">
          <span className="tool-title">Verbal Autopsy Analyzer</span>
          <span className="tool-tagline">Estimates the likely cause of death from a verbal autopsy questionnaire</span>
        </div>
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
