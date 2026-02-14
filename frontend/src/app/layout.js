import "./globals.css";

export const metadata = {
  title: "CrewAI Dashboard — Multi-Agent AI Platform",
  description: "Build and run multi-agent AI crews with real-time Google Search",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body className="cds--g100">{children}</body>
    </html>
  );
}
