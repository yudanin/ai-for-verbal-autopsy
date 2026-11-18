import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "VA CSV Explainer",
  description: "Upload a verbal autopsy CSV and ask questions about its contents.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
