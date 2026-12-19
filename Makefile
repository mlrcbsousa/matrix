# matrix: a linear algebra library in Rust, its WebAssembly playground and docs site.
WASM := target/wasm32-unknown-unknown/release/matrix.wasm

all: test ## build and check everything Rust

run: ## the demo binary (every operation)
	cargo run

test: ## cargo test, fmt check and clippy
	cargo test
	cargo fmt --check
	cargo clippy --all-targets -- -D warnings

wasm: ## the WebAssembly module for the playground
	cargo build --release --target wasm32-unknown-unknown --lib

web: wasm ## the playground (web/dist)
	cd web && npm ci && npm run build

api: ## rustdoc API reference (target/doc)
	cargo doc --no-deps

docs: web api ## docs site in site/ (playground at /demo/, rustdoc at /reference/)
	cd website && npm ci && npm run build
	rm -rf site && cp -r website/out site
	cp -r target/doc site/reference

docs-serve: web ## live-reload docs at http://localhost:3000
	cd website && npm ci && npm run dev

e2e: docs ## Playwright on the built site (SITE_URL=... for the live one)
	cd web && npx playwright test

help: ## list targets
	@grep -E '^[a-z0-9_-]+:.*##' Makefile | sed 's/:.*##/\t/' | expand -t 14

.PHONY: all run test wasm web api docs docs-serve e2e help
