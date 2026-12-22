// Per-repo settings. Everything else in website/ is the shared docs template
// (templates/docs-fumadocs in the pipeline repo); keep repo-specific values here.
export const site = {
  name: "linear-algebra",
  repo: "mlrcbsousa/linear-algebra",
  branch: "main",
  // label shown as ~/<path> in the header, lowercase like the design system
  path: "linear-algebra",
  description: "A linear algebra library in Rust written from scratch: vectors, matrices, row echelon form, determinants, inverses, rank, projection and complex scalars, compiled to WebAssembly for a playground in the browser.",
  // GitHub Pages project path; overridden by DOCS_BASE_PATH (empty for a custom domain)
  basePath: process.env.DOCS_BASE_PATH ?? "/linear-algebra",
  // the playground lives at <basePath>/demo/ (web/dist copied in by scripts/sync.mjs)
  demo: true,
  portfolio: "https://manuel.software/projects/linear-algebra",
  // public URL of the site (for absolute link-preview URLs); no trailing slash
  url: process.env.SITE_URL ?? "https://mlrcbsousa.github.io/linear-algebra",
  // 1200×630 link-preview card, rendered by web/scripts/og.mjs into docs/assets/
  ogImage: "assets/og.jpg",
  ogAlt: "A linear algebra library in Rust: a 2D transform of the unit square, with the determinant as its area",
};
