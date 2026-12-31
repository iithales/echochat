import assert from "node:assert/strict";
import test from "node:test";
import { renderMarkdown } from "../src/lib/markdown.ts";

test("renders headings, lists, blockquotes, inline formatting, and fenced code blocks", () => {
    const md = [
        "## Summary",
        "Use **local** *models* with `qwen3:1.7b`.",
        "",
        "- First item",
        "- Second item",
        "",
        "1. Step one",
        "2. Step two",
        "",
        "> Quoted note",
        "",
        "```ts",
        "const x = a < b && c > d;",
        "```",
    ].join("\n");

    const html = renderMarkdown(md);
    assert.match(html, /<h3>Summary<\/h3>/);
    assert.match(html, /<p>Use <strong>local<\/strong> <em>models<\/em> with <code>qwen3:1\.7b<\/code>\.<\/p>/);
    assert.match(html, /<ul><li>First item<\/li><li>Second item<\/li><\/ul>/);
    assert.match(html, /<ol><li>Step one<\/li><li>Step two<\/li><\/ol>/);
    assert.match(html, /<blockquote>Quoted note<\/blockquote>/);
    assert.match(html, /<pre><code>const x = a &lt; b &amp;&amp; c &gt; d;<\/code><\/pre>/);
});

test("escapes raw HTML tags, attributes, and unsafe link protocols against XSS", () => {
    const payload = '<script>alert("xss")</script> [click](javascript:alert(1)) <img src=x onerror=alert(1)>';
    const html = renderMarkdown(payload);
    assert.doesNotMatch(html, /<script>/i);
    assert.doesNotMatch(html, /<img/i);
    assert.doesNotMatch(html, /href="javascript:/i);
    assert.match(html, /&lt;script&gt;alert\(&quot;xss&quot;\)&lt;\/script&gt;/);
});

test("allows safe https links and handles unclosed streaming code fences", () => {
    const html = renderMarkdown("Docs: [EchoChat](https://example.com/docs)\n\n```js\nconsole.log(1)");
    assert.match(html, /<a href="https:\/\/example\.com\/docs" target="_blank" rel="noopener noreferrer">EchoChat<\/a>/);
    assert.match(html, /<pre><code>console\.log\(1\)<\/code><\/pre>/);
});
