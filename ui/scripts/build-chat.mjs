// Builds web/vendor/duet-chat.js: the CopilotKit chat window (src/chat.tsx) as one file.
//
// CopilotKit's chat renders markdown with optional extras a support chat does not use: code
// highlighting, diagrams, maths, maps, charts, sandboxed apps and its developer inspector. Bundled,
// they take the file from about 1 MB to 17 MB. OPTIONAL lists them; each resolves to an empty
// module, so a reply that would need one shows as plain text instead.
import * as esbuild from "esbuild";

const OPTIONAL = [
  /^shiki($|\/)/, /^@shikijs\//,                       // code highlighting
  /^mermaid($|\/)/, /^@mermaid-js\//, /^cytoscape/,      // diagrams
  /^katex($|\/)/, /^rehype-katex/, /^remark-math/,       // maths
  /^maplibre-gl/, /^recharts/,                           // maps, charts
  /^@copilotkit\/web-inspector/, /^@jetbrains\/websandbox/, /^@copilotkit\/mcp-apps-renderer/,
];

const stubOptional = {
  name: "stub-optional",
  setup(build) {
    build.onResolve({ filter: /.*/ }, (args) =>
      OPTIONAL.some((re) => re.test(args.path)) ? { path: args.path, namespace: "optional" } : undefined);
    // A no-op function in CommonJS: a markdown plugin that is called does nothing, and any named
    // import from it is simply undefined.
    build.onLoad({ filter: /.*/, namespace: "optional" }, () => ({ contents: "module.exports = function optional() {};", loader: "js" }));
  },
};

const result = await esbuild.build({
  entryPoints: ["src/chat.tsx"],
  outfile: "../web/vendor/duet-chat.js",
  bundle: true, format: "esm", minify: !process.argv.includes("--dev"), target: "es2022", jsx: "automatic",
  loader: { ".css": "text" }, legalComments: "eof",
  define: { "process.env.NODE_ENV": '"production"' },
  plugins: [stubOptional], metafile: process.argv.includes("--analyze"),
});
if (result.metafile) console.log(await esbuild.analyzeMetafile(result.metafile, { verbose: false }));
