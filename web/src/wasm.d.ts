// esbuild bundles .wasm files as bytes (loader: binary in build.mjs)
declare module "*.wasm" {
  const bytes: Uint8Array<ArrayBuffer>;
  export default bytes;
}
