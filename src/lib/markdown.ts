/**
 * Lightweight, XSS-safe Markdown renderer for assistant replies.
 * Escapes all raw HTML before formatting headings, lists, blockquotes,
 * fenced/inline code, emphasis, and safe http(s) links.
 */

function escapeHtml(text: string): string {
    return text
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

function formatInline(raw: string): string {
    const codeTokens: string[] = [];
    // Extract inline code spans before escaping emphasis/links so backtick contents stay verbatim.
    const withoutCode = raw.replace(/`([^`\n]+)`/g, (_, code: string) => {
        const index = codeTokens.push(`<code>${escapeHtml(code)}</code>`) - 1;
        return `\u0000CODE${index}\u0000`;
    });

    let html = escapeHtml(withoutCode);
    // Safe http/https links only (reject javascript:, data:, etc.).
    html = html.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (_match, label: string, url: string) =>
        `<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`
    );
    html = html.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>");

    return html.replace(/\u0000CODE(\d+)\u0000/g, (_match, idx: string) => codeTokens[Number(idx)] ?? "");
}

export function renderMarkdown(source: string): string {
    const normalized = source.replace(/\r\n?/g, "\n").trim();
    if (!normalized) return "";

    const lines = normalized.split("\n");
    const blocks: string[] = [];
    let i = 0;

    while (i < lines.length) {
        const line = lines[i];

        if (!line.trim()) {
            i++;
            continue;
        }

        // Fenced code block (also handles unclosed fences during streaming).
        const fence = line.match(/^```([\w-]*)\s*$/);
        if (fence) {
            const codeLines: string[] = [];
            i++;
            while (i < lines.length && !/^```\s*$/.test(lines[i])) {
                codeLines.push(lines[i]);
                i++;
            }
            if (i < lines.length) i++;
            blocks.push(`<pre><code>${escapeHtml(codeLines.join("\n"))}</code></pre>`);
            continue;
        }

        // Headings (# .. ######) mapped to h3/h4 to preserve page outline.
        const heading = line.match(/^(#{1,6})\s+(.+)$/);
        if (heading) {
            const tag = heading[1].length <= 2 ? "h3" : "h4";
            blocks.push(`<${tag}>${formatInline(heading[2].trim())}</${tag}>`);
            i++;
            continue;
        }

        // Blockquotes
        if (/^>\s?/.test(line)) {
            const quoteLines: string[] = [];
            while (i < lines.length && /^>\s?/.test(lines[i])) {
                quoteLines.push(formatInline(lines[i].replace(/^>\s?/, "")));
                i++;
            }
            blocks.push(`<blockquote>${quoteLines.join("<br>")}</blockquote>`);
            continue;
        }

        // Unordered list
        if (/^\s*[-*•]\s+/.test(line)) {
            const items: string[] = [];
            while (i < lines.length && /^\s*[-*•]\s+/.test(lines[i])) {
                items.push(`<li>${formatInline(lines[i].replace(/^\s*[-*•]\s+/, ""))}</li>`);
                i++;
            }
            blocks.push(`<ul>${items.join("")}</ul>`);
            continue;
        }

        // Ordered list
        if (/^\s*\d+\.\s+/.test(line)) {
            const items: string[] = [];
            while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
                items.push(`<li>${formatInline(lines[i].replace(/^\s*\d+\.\s+/, ""))}</li>`);
                i++;
            }
            blocks.push(`<ol>${items.join("")}</ol>`);
            continue;
        }

        // Paragraph
        const paragraph: string[] = [];
        while (
            i < lines.length
            && lines[i].trim()
            && !/^```/.test(lines[i])
            && !/^#{1,6}\s+/.test(lines[i])
            && !/^>\s?/.test(lines[i])
            && !/^\s*[-*•]\s+/.test(lines[i])
            && !/^\s*\d+\.\s+/.test(lines[i])
        ) {
            paragraph.push(formatInline(lines[i]));
            i++;
        }
        blocks.push(`<p>${paragraph.join("<br>")}</p>`);
    }

    return blocks.join("");
}
