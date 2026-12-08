/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
// KaTeX tách các chữ có dấu (vd. "ố") thành chữ gốc + các dấu xếp chồng, nên chữ tiếng Việt
// trong \text{...} hiển thị lệch dấu. Hai plugin dưới đây chạy quanh rehype-katex:
//   1. encode: trước KaTeX, thay nội dung \text{...} có ký tự ngoài ASCII bằng mã giữ chỗ ASCII;
//   2. decode: sau KaTeX, trả lại chữ gốc để trình duyệt tự hiển thị bằng font của trang.
// KaTeX không tự đo độ rộng chữ trong \text (trình duyệt dàn trang), nên việc thay chữ là an toàn.
import type { Element, ElementContent, Root, RootContent } from "hast";

type Store = string[];
const TOKEN = /ZQVN(\d+)QZ/g;
const TEXT_ARG = /\\text\{([^{}]*)\}/g;
const MATH_CLASSES = ["language-math", "math-inline", "math-display"];

function isMathElement(node: Element) {
  const cls: unknown = node.properties?.className;
  const list: string[] = Array.isArray(cls) ? cls.map(String) : typeof cls === "string" ? cls.split(" ") : [];
  return list.some((c) => MATH_CLASSES.includes(c));
}

function walk(node: Root | Element, fn: (n: RootContent | ElementContent) => void) {
  for (const child of node.children) {
    fn(child);
    if (child.type === "element") walk(child, fn);
  }
}

/** Tạo cặp plugin dùng chung một bảng mã giữ chỗ cho một lần render. */
export function vnMathPlugins() {
  const store: Store = [];

  const encode = () => (tree: Root) => {
    walk(tree, (n) => {
      if (n.type !== "element" || !isMathElement(n)) return;
      for (const c of n.children) {
        if (c.type !== "text") continue;
        c.value = c.value.replace(TEXT_ARG, (all, inner: string) => {
          if (/^[\x00-\x7f]*$/.test(inner)) return all;
          store.push(inner);
          return `\\text{ZQVN${store.length - 1}QZ}`;
        });
      }
    });
  };

  const decode = () => (tree: Root) => {
    if (!store.length) return;
    walk(tree, (n) => {
      if (n.type === "text" && n.value.includes("ZQVN")) {
        n.value = n.value.replace(TOKEN, (_, i: string) => store[Number(i)] ?? "");
      }
    });
  };

  return { encode, decode };
}
