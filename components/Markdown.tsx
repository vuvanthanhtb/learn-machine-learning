/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import rehypeHighlight from "rehype-highlight";
import type { Element, ElementContent } from "hast";
import CopyButton from "./CopyButton";
import Demo from "./Demo";
import Explainer from "./Explainer";
import Quiz, { type QuizQuestion } from "./Quiz";
import { slugify } from "@/lib/slug";
import { vnMathPlugins } from "@/lib/rehype-vn-math";

function hastText(node: ElementContent | Element): string {
  if (node.type === "text") return node.value;
  if (node.type === "element") return node.children.map(hastText).join("");
  return "";
}

function childText(children: React.ReactNode): string {
  if (typeof children === "string" || typeof children === "number") return String(children);
  if (Array.isArray(children)) return children.map(childText).join("");
  if (children && typeof children === "object" && "props" in children)
    return childText((children as { props: { children?: React.ReactNode } }).props.children);
  return "";
}

const components: Components = {
  pre({ node, children, ...rest }) {
    const code = node?.children.find((c): c is Element => c.type === "element" && c.tagName === "code");
    const cls = (code?.properties?.className as string[] | undefined) ?? [];
    if (code && cls.includes("language-demo")) {
      return <Demo name={hastText(code).trim()} />;
    }
    if (code && cls.includes("language-explainer")) {
      return <Explainer name={hastText(code).trim()} />;
    }
    if (code && cls.includes("language-quiz")) {
      let questions: QuizQuestion[] = [];
      try {
        questions = JSON.parse(hastText(code));
      } catch (e) {
        return <pre className="text-red-400">Lỗi JSON quiz: {String(e)}</pre>;
      }
      return <Quiz questions={questions} />;
    }
    const lang = cls.find((c) => c.startsWith("language-"))?.replace("language-", "");
    const text = code ? hastText(code).replace(/\n$/, "") : "";
    return (
      <div className="code-block group relative">
        <div className="absolute top-2 right-2 z-10 flex items-center gap-2">
          {lang && <span className="pointer-events-none font-mono text-[11px] tracking-wider text-slate-400 uppercase">{lang}</span>}
          {text && (
            <span className="transition sm:opacity-0 sm:group-focus-within:opacity-100 sm:group-hover:opacity-100">
              <CopyButton text={text} />
            </span>
          )}
        </div>
        <pre {...rest}>{children}</pre>
      </div>
    );
  },
  h2({ children }) {
    const id = slugify(childText(children).replace(/[`*_$]/g, ""));
    return (
      <h2 id={id}>
        <a href={`#${id}`} className="!text-inherit !no-underline">
          {children}
        </a>
      </h2>
    );
  },
  table({ children }) {
    return (
      <div className="overflow-x-auto">
        <table>{children}</table>
      </div>
    );
  },
  a({ href, children }) {
    const external = href?.startsWith("http");
    return (
      <a href={href} {...(external ? { target: "_blank", rel: "noreferrer" } : {})}>
        {children}
      </a>
    );
  },
};

export default function Markdown({ source }: { source: string }) {
  const vn = vnMathPlugins();
  return (
    <div className="lesson">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[vn.encode, [rehypeKatex, { strict: false }], vn.decode, [rehypeHighlight, { plainText: ["demo", "explainer", "quiz", "text", "txt"] }]]}
        components={components}
      >
        {source}
      </ReactMarkdown>
    </div>
  );
}
