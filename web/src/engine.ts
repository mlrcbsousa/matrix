// The Rust library compiled to WebAssembly (src/wasm.rs). The page writes
// matrices into a shared f32 buffer and calls one export per operation:
// A at buf[0..16], B at buf[16..32], the result at buf[32..48], row-major.
import wasm from "../../target/wasm32-unknown-unknown/release/matrix.wasm";

export type M = number[][];

type Exports = {
  memory: WebAssembly.Memory;
  buffer(): number;
  row_echelon(rows: number, cols: number): number;
  determinant(n: number): number;
  inverse(n: number): number;
  rank(rows: number, cols: number): number;
  trace(n: number): number;
  transpose(rows: number, cols: number): number;
  mul_mat(rows: number, inner: number, cols: number): number;
  mul_vec(rows: number, cols: number): number;
};

export type Engine = ReturnType<typeof wrap>;

export async function load(): Promise<Engine> {
  const { instance } = await WebAssembly.instantiate(wasm, {});
  return wrap(instance.exports as unknown as Exports);
}

const size = (m: M) => [m.length, m[0]?.length ?? 0] as const;

function wrap(x: Exports) {
  // The view is made on every call: the allocator may grow memory, which
  // detaches older views of it.
  const buf = () => new Float32Array(x.memory.buffer, x.buffer(), 48);
  const put = (m: M, at: number) => {
    const b = buf(), cols = size(m)[1];
    m.forEach((row, r) => row.forEach((v, c) => (b[at + r * cols + c] = v)));
  };
  const get = (rows: number, cols: number): M => {
    const b = buf();
    return Array.from({ length: rows }, (_, r) => Array.from({ length: cols }, (_, c) => b[32 + r * cols + c]));
  };
  const check = (code: number) => { if (code < 0) throw new Error("sizes from 1×1 to 4×4"); };

  return {
    rref(a: M): M { const [r, c] = size(a); put(a, 0); check(x.row_echelon(r, c)); return get(r, c); },
    det(a: M): number { put(a, 0); return x.determinant(a.length); },
    // null when the matrix is singular (determinant 0)
    inverse(a: M): M | null { const n = a.length; put(a, 0); const code = x.inverse(n); check(code); return code === 1 ? null : get(n, n); },
    rank(a: M): number { const [r, c] = size(a); put(a, 0); const k = x.rank(r, c); check(k); return k; },
    trace(a: M): number { put(a, 0); return x.trace(a.length); },
    transpose(a: M): M { const [r, c] = size(a); put(a, 0); check(x.transpose(r, c)); return get(c, r); },
    mul(a: M, b: M): M { const [r, n] = size(a), k = size(b)[1]; put(a, 0); put(b, 16); check(x.mul_mat(r, n, k)); return get(r, k); },
    mulVec(a: M, v: number[]): number[] { const [r, c] = size(a); put(a, 0); put([v], 16); check(x.mul_vec(r, c)); return get(1, r)[0]; },
  };
}
