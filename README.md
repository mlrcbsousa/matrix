# linear-algebra

A linear algebra library written from scratch in Rust, with no dependencies: vectors and matrices over any scalar type (`f32`, `i32`, complex), from dot products to row echelon form, determinants, inverses and rank. The same code runs in the browser as WebAssembly.

- **Docs:** https://mlrcbsousa.github.io/linear-algebra/
- **Playground:** https://mlrcbsousa.github.io/linear-algebra/demo/ (edit matrices, drag a 2×2 matrix's columns and watch the determinant become an area)
- **API reference:** https://mlrcbsousa.github.io/linear-algebra/reference/matrix/

```rust
use matrix::Matrix;

let a = Matrix::from([[4., 7.], [2., 6.]]);
assert_eq!(a.determinant(), 10.);
let inv = a.inverse().unwrap(); // [[0.6, -0.7], [-0.2, 0.4]]
```

## Use

```sh
cargo run            # the demo: every operation
make test            # cargo test, fmt check, clippy
make docs            # docs site in site/ with the playground and rustdoc
make e2e             # Playwright on the built site
make help            # every target
```

As a dependency:

```toml
[dependencies]
matrix = { git = "https://github.com/mlrcbsousa/linear-algebra" }
```

## Layout

```
src/      the library (scalar, complex, vector, matrix, lerp, projection) and wasm.rs for the browser
web/      the playground: TypeScript calling the WebAssembly module
docs/     the docs pages (MDX)
website/  the docs site template (Fumadocs, static export)
```

Personal learning project, and my first Rust code.

## AI usage

An AI assistant helped build the docs site and the browser playground, write some of the tests, and explain parts of the maths; the library code is my own.
