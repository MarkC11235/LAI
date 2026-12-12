/**
 * Safe Markdown -> HTML renderer shared across ChatView, VoiceFocusHud, and CodingSessionPanel.
 *
 * Escapes all raw HTML tokens and blocks javascript:/data:text/svg schemes so untrusted
 * webpage scrapes or repo diffs can never inject scripts into the authenticated HUD origin.
 */

import { Marked, type Tokens } from "marked";

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function isSafeLinkHref(href: string | null | undefined): boolean {
  if (!href) return false;
  const trimmed = href.trim().toLowerCase();
  return (
    trimmed.startsWith("https://") ||
    trimmed.startsWith("http://") ||
    trimmed.startsWith("mailto:") ||
    trimmed.startsWith("/") ||
    trimmed.startsWith("#")
  );
}

function isSafeImageSrc(href: string | null | undefined): boolean {
  if (!href) return false;
  const trimmed = href.trim().toLowerCase();
  if (trimmed.startsWith("https://") || trimmed.startsWith("http://") || trimmed.startsWith("/")) {
    return true;
  }
  return /^data:image\/(png|jpeg|jpg|webp|gif);base64,/.test(trimmed);
}

const safeMarked = new Marked({
  breaks: true,
  gfm: true,
  renderer: {
    html({ raw }: Tokens.HTML | Tokens.Tag): string {
      return escapeHtml(raw);
    },
    link(token: Tokens.Link): string {
      const label = this.parser.parseInline(token.tokens);
      if (!isSafeLinkHref(token.href)) {
        return label;
      }
      const safeHref = escapeHtml(token.href);
      const titleAttr = token.title ? ` title="${escapeHtml(token.title)}"` : "";
      const isExternal = /^https?:\/\//i.test(token.href);
      const relAttr = isExternal ? ' target="_blank" rel="noopener noreferrer"' : "";
      return `<a href="${safeHref}"${titleAttr}${relAttr}>${label}</a>`;
    },
    image(token: Tokens.Image): string {
      const alt = escapeHtml(token.text || "");
      if (!isSafeImageSrc(token.href)) {
        return alt;
      }
      const safeHref = escapeHtml(token.href);
      const titleAttr = token.title ? ` title="${escapeHtml(token.title)}"` : "";
      return `<img src="${safeHref}" alt="${alt}"${titleAttr} />`;
    },
  },
});

export function renderSafeMarkdown(md: string): string {
  return safeMarked.parse(md || "", { async: false }) as string;
}
