import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./styles/hud.css";
import { App } from "./App";
import { ErrorBoundary } from "./components/ErrorBoundary";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <ErrorBoundary label="J.A.R.V.I.S. HUD">
      <App />
    </ErrorBoundary>
  </StrictMode>,
);
