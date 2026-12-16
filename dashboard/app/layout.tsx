import "./style.css";
export const metadata = {
  icons: { icon: "/yote.svg", apple: "/yote.svg" },
  title: "¥ TradingYote · Neural Trader",
  description: "Private BTC and ETH strategy monitor",
};
export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
