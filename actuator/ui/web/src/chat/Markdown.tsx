// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

// A reply rendered as formatted text with markdown-to-jsx: React elements, no HTML string,
// raw HTML shown as text, unsafe link targets dropped by the library. React keeps the
// elements already drawn, so a streaming reply grows in place instead of being redrawn.

import { Fragment, memo, useState, type AnchorHTMLAttributes, type ReactElement, type ReactNode } from "react";
import Markdown, { type MarkdownToJSX } from "markdown-to-jsx";
import { IconCheck, IconCopy } from "../components/Icons";

type TauriWindow = { __TAURI__?: { core?: { invoke?: (cmd: string, args?: unknown) => Promise<unknown> } } };

/** A link from a reply opens in the person's browser: in the desktop app through the shell
 * plugin's open (the page itself never navigates away), in a browser in a new tab. */
function Link({ href, children, title }: AnchorHTMLAttributes<HTMLAnchorElement>) {
  if (!href) return <span>{children}</span>;
  return (
    <a
      href={href}
      title={title ?? href}
      target="_blank"
      rel="noreferrer noopener"
      onClick={(e) => {
        const invoke = (window as unknown as TauriWindow).__TAURI__?.core?.invoke;
        if (!invoke) return;
        e.preventDefault();
        void invoke("plugin:shell|open", { path: href }).catch(() => {});
      }}
    >
      {children}
    </a>
  );
}

/** A picture in a reply is shown as its link, so a reply never fetches from the network. */
function Picture({ src, alt }: { src?: string; alt?: string }) {
  return <Link href={src}>{alt || src}</Link>;
}

export async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    const ok = document.execCommand("copy");
    area.remove();
    return ok;
  }
}

export function CopyButton({ text, label = "Copy", className }: { text: string; label?: string; className?: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      type="button"
      className={className}
      onClick={() => {
        void copyText(text).then((ok) => {
          if (!ok) return;
          setCopied(true);
          window.setTimeout(() => setCopied(false), 1400);
        });
      }}
    >
      {copied ? <IconCheck size={13} /> : <IconCopy size={13} />}
      <span>{copied ? "Copied" : label}</span>
    </button>
  );
}

function CodeBlock({ children }: { children?: ReactNode }) {
  const code = children as ReactElement<{ className?: string; children?: ReactNode }> | undefined;
  const text = typeof code?.props?.children === "string" ? code.props.children : "";
  const language = /(?:^|\s)lang(?:uage)?-([\w#+.-]+)/.exec(code?.props?.className ?? "")?.[1] ?? "";
  return (
    <div className="cv-code">
      <div className="cv-code-head">
        <span>{language}</span>
        <CopyButton text={text} className="cv-code-copy" />
      </div>
      <pre>
        <code>{text}</code>
      </pre>
    </div>
  );
}

function Table(props: { children?: ReactNode }) {
  return (
    <div className="cv-table">
      <table>{props.children}</table>
    </div>
  );
}

const OPTIONS: MarkdownToJSX.Options = {
  disableParsingRawHTML: true,
  forceBlock: true,
  forceWrapper: true,
  wrapper: Fragment,
  // Headings get no ids, so a reply can never repeat an id the app's page uses.
  slugify: () => "",
  overrides: { a: Link, img: Picture, pre: CodeBlock, table: Table },
};

export const Prose = memo(function Prose({ text }: { text: string }) {
  return (
    <div className="cv-md">
      <Markdown options={OPTIONS}>{text}</Markdown>
    </div>
  );
});
