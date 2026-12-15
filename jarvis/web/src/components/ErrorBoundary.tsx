import { Component, type ErrorInfo, type ReactNode } from "react";

interface ErrorBoundaryProps {
  children: ReactNode;
  label?: string;
}

interface ErrorBoundaryState {
  error: Error | null;
}

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error(`[J.A.R.V.I.S. ${this.props.label || "HUD"}] Uncaught UI error:`, error, info.componentStack);
  }

  private handleReset = (): void => {
    this.setState({ error: null });
  };

  render(): ReactNode {
    if (!this.state.error) {
      return this.props.children;
    }

    return (
      <div
        style={{
          minHeight: "100%",
          height: "100%",
          width: "100%",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          padding: 24,
          background: "var(--bg-0, #04080d)",
          color: "var(--text-0, #e6f4ff)",
          fontFamily: "var(--font-sans, system-ui, sans-serif)",
        }}
      >
        <div
          className="hud-card"
          style={{
            maxWidth: 460,
            width: "100%",
            padding: 20,
            border: "1px solid rgba(255, 77, 109, 0.45)",
            borderRadius: 12,
            background: "rgba(9, 17, 27, 0.92)",
          }}
        >
          <div
            style={{
              fontFamily: "var(--font-mono, monospace)",
              fontSize: 11,
              letterSpacing: "0.12em",
              color: "var(--crimson, #ff4d6d)",
              marginBottom: 8,
            }}
          >
            {this.props.label ? `${this.props.label.toUpperCase()} FAULT` : "HUD RENDER FAULT"}
          </div>
          <p style={{ margin: "0 0 10px", fontSize: 13, lineHeight: 1.5, opacity: 0.9 }}>
            A component encountered an unexpected error. Your backend sessions and threads remain intact.
          </p>
          <pre
            style={{
              margin: "0 0 14px",
              padding: "8px 10px",
              borderRadius: 6,
              background: "rgba(0, 0, 0, 0.35)",
              fontFamily: "var(--font-mono, monospace)",
              fontSize: 11,
              color: "#ffb3c1",
              whiteSpace: "pre-wrap",
              wordBreak: "break-word",
              maxHeight: 140,
              overflow: "auto",
            }}
          >
            {this.state.error.message || String(this.state.error)}
          </pre>
          <div style={{ display: "flex", gap: 8 }}>
            <button type="button" className="btn primary sm" onClick={this.handleReset}>
              Try Again
            </button>
            <button type="button" className="btn ghost sm" onClick={() => window.location.reload()}>
              Reload HUD
            </button>
          </div>
        </div>
      </div>
    );
  }
}
